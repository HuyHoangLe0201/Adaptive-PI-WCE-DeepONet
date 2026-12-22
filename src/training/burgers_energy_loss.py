"""Physics-informed Burgers WCE loss with signed compressive weighting & energy balance.

Implements Theorem 1 (Paper B v3.0):
  1. Exact periodic spectral x-derivatives and 2nd-order temporal gradient.
  2. Signed compressive-layer collocation weighting w ~ 1 + c * (-d_x u_0)_+^2
     (and baselines: uniform, rad, unsigned_grad).
  3. Scale-invariant WCE second-moment energy-balance conservation regularizer:
       r_eng,m(t) = mean_x [ u_m u_{m,t} + nu u_{m,x}^2 + 0.5 (d_x u_0) u_m^2
                            - sigma psi_m u_0 u_m ]
     normalized by sigma^2 to eliminate radial amplitude contraction (B_tot < 0).
"""

from __future__ import annotations

import math
from typing import Dict

import torch

from src.wce.multi_index import MultiIndexSet
from src.wce.spacetime_basis import eval_spacetime_basis
from src.wce.wick_hermite import WickTripleProduct


def compute_spectral_derivatives(
    u: torch.Tensor,
    t_grid: torch.Tensor,
    domain_length: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Compute exact periodic FFT x-derivatives and 2nd-order t-derivative on (B, J, Nx, Nt)."""
    n_x = u.shape[2]
    freqs = torch.fft.rfftfreq(n_x, d=domain_length / n_x, device=u.device)
    omega = (2.0 * math.pi * freqs).view(1, 1, -1, 1)
    u_hat = torch.fft.rfft(u, dim=2)
    u_x = torch.fft.irfft(1j * omega * u_hat, n=n_x, dim=2)
    u_xx = torch.fft.irfft(-(omega ** 2) * u_hat, n=n_x, dim=2)
    dt_grid = float((t_grid[1] - t_grid[0]).item()) if t_grid.numel() > 1 else 1.0
    u_t = torch.gradient(u, spacing=(dt_grid,), dim=-1)[0]
    return {"u_t": u_t, "u_x": u_x, "u_xx": u_xx}


def compute_compressive_peclet_gate(
    div_u0: torch.Tensor,
    nu: torch.Tensor,
    domain_length: float = 1.0,
    c_comp: float = 2.0,
    spatial_dims: tuple[int, ...] = (1,),
    eps: float = 1.0e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute dimensionless compressive Peclet number and smooth activity gate c_eff(a, t).

    Compares Proposition 1's maximum compressive energy-production rate
    0.5 * max_x (-div F'(u_0))_+ against the fundamental Poincare viscous
    dissipation rate gamma_visc = nu * (2*pi / L)^2 on T_L^d.
    """
    with torch.no_grad():
        comp = torch.clamp(-div_u0.detach(), min=0.0)
        comp_max = comp.amax(dim=spatial_dims)  # (B, Nt)
        gamma_visc = nu.detach().view(-1, 1) * (2.0 * math.pi / domain_length) ** 2
        pe_comp = (0.5 * comp_max) / gamma_visc.clamp_min(eps)
        pe2 = pe_comp.pow(2)
        c_eff = c_comp * (pe2 / (1.0 + pe2))
        return pe_comp, c_eff


def compute_ic_viscous_peclet_gate(
    div_u0_init: torch.Tensor,
    nu: torch.Tensor,
    t_grid: torch.Tensor,
    domain_length: float = 1.0,
    c_comp: float = 2.0,
    spatial_dims: tuple[int, ...] = (1,),
    eps: float = 1.0e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute smoothing-free IC-anchored viscous Peclet number and gate c_eff(a, t).

    Uses the exact lifted initial condition divergence at t = 0 and exact
    Poincare viscous decay gamma_visc = nu * (2*pi / L)^2 on T_L^d:
      Pe_0(a)      = 0.5 * max_x (-div F'(u_0(., 0; a)))_+ / gamma_visc,
      Pe_visc(a,t) = Pe_0(a) * exp(-gamma_visc * t),
      c_eff(a, t)  = c * Pe_visc(a, t)^2 / (1 + Pe_visc(a, t)^2).
    """
    with torch.no_grad():
        comp0 = torch.clamp(-div_u0_init.detach(), min=0.0)
        comp0_max = comp0.amax(dim=spatial_dims).view(-1, 1)  # (B, 1)
        gamma_visc = nu.detach().view(-1, 1) * (2.0 * math.pi / domain_length) ** 2
        pe0 = (0.5 * comp0_max) / gamma_visc.clamp_min(eps)
        pe_visc = pe0 * torch.exp(-gamma_visc * t_grid.detach().view(1, -1))
        pe2 = pe_visc.pow(2)
        c_eff = c_comp * (pe2 / (1.0 + pe2))
        return pe_visc, c_eff


def compute_collocation_weights(
    scheme: str,
    du_dx: torch.Tensor,
    res_sq: torch.Tensor | None = None,
    c_comp: float = 2.0,
    eps: float = 1.0e-8,
    rba_weights: torch.Tensor | None = None,
    rba_gamma: float = 0.999,
    rba_eta: float = 0.01,
    nu: torch.Tensor | None = None,
    domain_length: float = 1.0,
    t_grid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute detached unit-mean space-time weights (B, Nx, Nt) for collocation weighting."""
    with torch.no_grad():
        if scheme == "uniform":
            w = torch.ones_like(du_dx)
        elif scheme == "unsigned_grad":
            g2 = du_dx.pow(2)
            w = 1.0 + c_comp * g2 / (g2.mean() + eps)
        elif scheme == "rad":
            if res_sq is None:
                raise ValueError("res_sq is required for RAD collocation weighting.")
            r_mag = res_sq.detach().sqrt().clamp_min(1.0e-6)
            w = 0.5 + 0.5 * r_mag / (r_mag.mean() + eps)
        elif scheme == "precomputed":
            if rba_weights is None:
                raise ValueError("rba_weights tensor is required for precomputed weighting.")
            w = rba_weights.detach().clamp_min(0.0)
            return w / w.mean(dim=(1, 2), keepdim=True).clamp_min(eps)
        elif scheme == "rba":
            # Residual-based attention (Anagnostopoulos et al., CMAME 2024)
            if rba_weights is not None:
                w = rba_weights.detach().clamp_min(1.0e-6)
            else:
                if res_sq is None:
                    raise ValueError("res_sq or rba_weights is required for RBA weighting.")
                r_mag = res_sq.detach().sqrt().clamp_min(1.0e-8)
                r_max = r_mag.amax(dim=(1, 2), keepdim=True).clamp_min(eps)
                w = 1.0 + c_comp * (r_mag / r_max)
        elif scheme in ("signed_comp", "signed_comp_energy"):
            c2 = torch.clamp(-du_dx, min=0.0).pow(2)
            w = 1.0 + c_comp * c2 / (c2.mean() + eps)
        elif scheme in ("activity_gated_comp", "activity_gated_comp_energy"):
            if nu is None:
                raise ValueError("nu is required for activity-gated compressive weighting.")
            _, c_eff = compute_compressive_peclet_gate(
                du_dx,
                nu=nu,
                domain_length=domain_length,
                c_comp=c_comp,
                spatial_dims=(1,),
                eps=eps,
            )
            c2 = torch.clamp(-du_dx, min=0.0).pow(2)
            c2_norm = c2 / (c2.mean(dim=1, keepdim=True) + eps)
            w = 1.0 + c_eff.unsqueeze(1) * c2_norm
            return w / (w.mean(dim=1, keepdim=True) + eps)
        elif scheme in ("ic_peclet_gated_comp", "ic_peclet_gated_comp_energy"):
            if nu is None or t_grid is None:
                raise ValueError("nu and t_grid are required for IC-anchored Peclet gating.")
            _, c_eff = compute_ic_viscous_peclet_gate(
                du_dx[..., 0],
                nu=nu,
                t_grid=t_grid,
                domain_length=domain_length,
                c_comp=c_comp,
                spatial_dims=(1,),
                eps=eps,
            )
            c2 = torch.clamp(-du_dx, min=0.0).pow(2)
            c2_norm = c2 / (c2.mean(dim=(1, 2), keepdim=True) + eps)
            w = 1.0 + c_eff.unsqueeze(1) * c2_norm
            return w / (w.mean(dim=(1, 2), keepdim=True) + eps)
        else:
            raise ValueError(f"Unsupported collocation scheme: {scheme}")
        return w / (w.mean() + eps)


def update_rba_weights(
    rba_weights: torch.Tensor,
    res_sq: torch.Tensor,
    gamma: float = 0.999,
    eta: float = 0.01,
    eps: float = 1.0e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stateful EMA update for Residual-Based Attention (Anagnostopoulos et al., CMAME 2024).

    Updates persistent per-point multiplier lambda^{(k+1)} = gamma * lambda^{(k)} + eta * |r| / ||r||_inf
    and returns (updated_raw_state, unit_mean_normalized_weights).
    """
    with torch.no_grad():
        r_mag = res_sq.detach().sqrt().clamp_min(eps)
        reduce_dims = tuple(range(1, r_mag.ndim))
        r_max = r_mag.amax(dim=reduce_dims, keepdim=True).clamp_min(eps)
        new_state = gamma * rba_weights.detach() + eta * (r_mag / r_max)
        w_norm = new_state / new_state.mean(dim=reduce_dims, keepdim=True).clamp_min(eps)
        return new_state, w_norm


def compute_rad_resample_weights(
    res_sq: torch.Tensor,
    k: float = 1.0,
    c: float = 1.0,
    eps: float = 1.0e-8,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Stochastic Residual-based Adaptive Distribution (RAD; Wu et al., CMAME 2023).

    Computes density p(x,t) proportional to |r|^k / E[|r|^k] + c on each sample's
    space-time grid and draws an equal-budget empirical collocation resampling mask
    (normalized to unit mean per sample).
    """
    with torch.no_grad():
        r_mag = res_sq.detach().sqrt().clamp_min(eps).pow(k)
        bs = r_mag.shape[0]
        flat = r_mag.reshape(bs, -1)
        n_pts = flat.shape[1]
        mean_r = flat.mean(dim=1, keepdim=True).clamp_min(eps)
        probs = (flat / mean_r) + c
        probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(eps)
        idx = torch.multinomial(probs, num_samples=n_pts, replacement=True, generator=generator)
        counts = torch.zeros_like(flat)
        counts.scatter_add_(1, idx, torch.ones_like(flat))
        return counts.view_as(r_mag)  # exact mean 1.0 per sample


def _causal_time_weights(per_t: torch.Tensor, causal_eps: float) -> torch.Tensor:
    with torch.no_grad():
        per_t_norm = per_t / per_t.sum().clamp_min(1.0e-8)
        cum_prev = torch.cat(
            [
                torch.zeros(1, device=per_t.device, dtype=per_t.dtype),
                torch.cumsum(per_t_norm[:-1], dim=0),
            ]
        )
        w_t = torch.exp(-causal_eps * cum_prev)
        return w_t / w_t.mean().clamp_min(1.0e-8)


def compute_burgers_wce_energy_loss(
    u: torch.Tensor,
    u_t: torch.Tensor,
    u_x: torch.Tensor,
    u_xx: torch.Tensor,
    u0_col: torch.Tensor,
    nu: torch.Tensor,
    sigma: torch.Tensor,
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    index_set: MultiIndexSet,
    triple_product: WickTripleProduct,
    num_modes_kx: int,
    num_modes_kt: int,
    active_order: int = 2,
    collocation_scheme: str = "signed_comp_energy",
    c_comp: float = 2.0,
    lambda_eng: float = 0.5,
    lambda_ic: float = 10.0,
    domain_length: float = 1.0,
    t_max: float = 1.0,
    parseval_loss: bool = True,
    causal_eps: float = 1.0,
    order0_weight: float = 10.0,
    order1_weight: float = 2.0,
    order2_weight: float = 1.0,
    use_triangular_stopgrad: bool = True,
    u_bar: torch.Tensor | None = None,
    du_dx_bar: torch.Tensor | None = None,
    triple_chunk_size: int = 4096,
    weight_mode0: bool = False,
    rba_weights: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor]:
    """Compute label-free Burgers PI-WCE loss with signed compressive weighting & L_eng."""
    device = u.device
    j_act = u.shape[1]

    # 1. Nonlinear convection with triangular stop-gradient
    if use_triangular_stopgrad and j_act > 1:
        conv_0 = u[:, :1] * u_x[:, :1] + (
            u[:, 1:].detach() * u_x[:, 1:].detach()
        ).sum(dim=1, keepdim=True)
        u_det0 = torch.cat([u[:, :1].detach(), u[:, 1:]], dim=1)
        ux_det0 = torch.cat([u_x[:, :1].detach(), u_x[:, 1:]], dim=1)
        conv_hi = triple_product.product(
            u_det0, ux_det0, active_modes_end=j_act, chunk_size=triple_chunk_size
        )[:, 1:]
        conv = torch.cat([conv_0, conv_hi], dim=1)
    else:
        conv = triple_product.product(
            u, u_x, active_modes_end=j_act, chunk_size=triple_chunk_size
        )

    # 2. Space-time Ito noise forcing
    psi = eval_spacetime_basis(
        x_grid,
        t_grid,
        num_modes_kx=num_modes_kx,
        num_modes_kt=num_modes_kt,
        domain_length=domain_length,
        t_max=t_max,
    )  # (M, Nx, Nt)

    forcing = torch.zeros_like(u)
    if index_set.coupling_target.numel() > 0:
        mask = index_set.coupling_target < j_act
        if mask.any():
            tgt = index_set.coupling_target[mask].to(device)
            src = index_set.coupling_source[mask].to(device)
            mode = index_set.coupling_mode[mask].to(device)
            weight = index_set.coupling_weight[mask].to(device)
            u_src = u[:, src].detach() if use_triangular_stopgrad else u[:, src]
            terms = u_src * (weight.view(1, -1, 1, 1) * psi[mode].unsqueeze(0))
            forcing.index_add_(1, tgt, terms)
            forcing = forcing * sigma.view(-1, 1, 1, 1)

    # 3. Scale-invariant strong-form PDE residual
    nu_exp = nu.view(-1, 1, 1, 1)
    residual = u_t + conv - nu_exp * u_xx - forcing
    orders_act = index_set.orders[:j_act].to(device)
    sigma_scale = torch.pow(
        sigma.view(-1, 1), orders_act.float().view(1, -1)
    ).view(-1, j_act, 1, 1)
    norm_residual = residual / sigma_scale.clamp_min(1.0e-6)
    r2 = norm_residual.pow(2)  # (B, J_act, Nx, Nt)

    # 4. Space-time collocation weighting (apply strictly to stochastic modes |alpha| >= 1)
    du_dx_ref = u_x[:, 0].detach() if du_dx_bar is None else du_dx_bar.detach()
    res_sq_agg = r2.mean(dim=1)
    w_colloc = compute_collocation_weights(
        scheme=collocation_scheme,
        du_dx=du_dx_ref,
        res_sq=res_sq_agg,
        c_comp=c_comp,
        rba_weights=rba_weights,
        nu=nu,
        domain_length=domain_length,
        t_grid=t_grid,
    )
    if weight_mode0:
        w_modes = w_colloc.unsqueeze(1)
    else:
        stoch_mask = (orders_act >= 1).view(1, j_act, 1, 1)
        w_modes = torch.where(stoch_mask, w_colloc.unsqueeze(1), torch.ones_like(w_colloc.unsqueeze(1)))
    r2_w = r2 * w_modes

    # 5. Per-order & causal aggregation
    if parseval_loss and j_act > 1:
        mode_weights = torch.ones(j_act, device=device, dtype=u.dtype)
        mode_weights[orders_act == 0] = order0_weight
        mode_weights[orders_act == 1] = order1_weight
        mode_weights[orders_act >= 2] = order2_weight
        per_mode_t = r2_w.mean(dim=(0, 2)) * mode_weights.view(j_act, 1)
        per_t = per_mode_t.sum(dim=0)
        if causal_eps > 0.0 and per_t.numel() > 1:
            loss_pde = (per_t * _causal_time_weights(per_t, causal_eps)).mean()
        else:
            loss_pde = per_t.mean()
    else:
        if causal_eps > 0.0 and r2_w.shape[-1] > 1:
            per_t_det = r2_w.mean(dim=(0, 1, 2))
            r2_w = r2_w * _causal_time_weights(per_t_det, causal_eps).view(1, 1, 1, -1)
        p_weights = {0: order0_weight, 1: order1_weight}
        losses = []
        for p in range(active_order + 1):
            p_mask = orders_act == p
            if p_mask.any():
                losses.append(p_weights.get(p, order2_weight) * r2_w[:, p_mask].mean())
        loss_pde = sum(losses) / len(losses)

    # 6. Second-moment WCE energy-balance conservation regularizer (Theorem 1)
    loss_eng = torch.zeros((), device=device, dtype=u.dtype)
    o1_mask = orders_act == 1
    if lambda_eng > 0.0 and o1_mask.any() and u.shape[-1] > 1:
        u0_det = u[:, 0].detach() if u_bar is None else u_bar.detach()
        u1 = u[:, o1_mask]
        u1_t = u_t[:, o1_mask]
        u1_x = u_x[:, o1_mask]
        o1_ids = torch.nonzero(o1_mask, as_tuple=False).squeeze(-1)
        o1_modes = index_set.alpha_tensor[o1_ids.cpu()].argmax(dim=-1).to(device)
        psi_o1 = psi[o1_modes].unsqueeze(0)  # (1, J_1, Nx, Nt)
        r_eng = (
            u1 * u1_t
            + nu_exp * (u1_x ** 2)
            + 0.5 * du_dx_ref.unsqueeze(1) * (u1 ** 2)
            - sigma.view(-1, 1, 1, 1) * psi_o1 * u0_det.unsqueeze(1) * u1
        )[:, :, :, 1:].mean(dim=2)  # (B, J_1, Nt-1)
        loss_eng = ((r_eng / (sigma.view(-1, 1, 1) ** 2).clamp_min(1.0e-8)) ** 2).mean()

    loss_ic = ((u[:, 0, :, 0] - u0_col) ** 2).mean()
    total_loss = loss_pde + lambda_eng * loss_eng + lambda_ic * loss_ic
    return {
        "total": total_loss,
        "pde": loss_pde,
        "energy": loss_eng,
        "ic": loss_ic,
        "residual": residual.detach(),
        "res_sq_agg": res_sq_agg.detach(),
    }


def init_sapinn_weights(
    num_modes: int,
    n_x: int,
    n_t: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.nn.Parameter:
    """Initialize learnable raw SA-PINN weights (McClenny & Braga-Neto, JCP 2023)."""
    return torch.nn.Parameter(torch.zeros((1, num_modes, n_x, n_t), device=device, dtype=dtype))


def compute_sapinn_positive_weights(
    raw_weights: torch.nn.Parameter,
    max_ratio: float = 10.0,
    eps: float = 1.0e-8,
) -> torch.Tensor:
    """Map raw SA-PINN parameters to smooth positive unit-mean weights.

    Uses softplus activation clipped via bounded range so gradient-ascent updates
    remain numerically stable and apples-to-apples in effective learning-rate scale
    against Uniform, RBA, RAD, and Signed Compressive weighting.
    """
    pos = torch.nn.functional.softplus(raw_weights).clamp(min=1.0 / max_ratio, max=max_ratio)
    mean_v = pos.detach().mean().clamp_min(eps)
    return pos / mean_v


def sapinn_ascent_step(
    raw_weights: torch.nn.Parameter,
    lr_sa: float = 5.0e-2,
    raw_clip: float = 3.0,
) -> None:
    """Perform projected gradient ascent step on learnable SA-PINN residual weights."""
    with torch.no_grad():
        if raw_weights.grad is not None:
            raw_weights.add_(lr_sa * raw_weights.grad)
            raw_weights.clamp_(-raw_clip, raw_clip)
            raw_weights.grad.zero_()
