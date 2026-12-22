"""Physics-informed loss for 1D periodic stochastic cubic-flux Modified Burgers.

SPDE on T_1 = [0, 1], t in [0, T]:
    du + d_x(u^3 / 3) dt = nu u_{xx} dt + sigma u dW_{K_x}.

Here F(u) = u^3 / 3, F'(u_bar) = u_bar^2, and the exact Proposition 1 flux-velocity
divergence is -d_x F'(u_bar) = -2 u_bar d_x u_bar, which reverses sign relative to
naive quadratic Burgers slope (-d_x u_bar) wherever u_bar < 0.
"""

from __future__ import annotations

import math
from typing import Dict

import torch

from src.training.burgers_energy_loss import _causal_time_weights, compute_ic_viscous_peclet_gate
from src.wce.multi_index import MultiIndexSet
from src.wce.spacetime_basis import eval_spacetime_basis
from src.wce.wick_hermite import WickTripleProduct


def sample_sign_changing_periodic_ics(
    batch_size: int,
    x_grid: torch.Tensor,
    max_abs: float = 1.35,
    min_lobe: float = 0.25,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample periodic ICs guaranteed to contain both positive and negative lobes.

    Uses u_0(x) = c_0 + a_1 cos(2pi x) + b_1 sin(2pi x) + a_2 cos(4pi x) + b_2 sin(4pi x)
    with c_0 ~ U[-0.45, 0.45], a_1, b_1 ~ U[-0.75, 0.75], a_2, b_2 ~ U[-0.30, 0.30].
    If either lobe amplitude falls below ``min_lobe``, re-centers c_0 toward the
    midpoint with mild jitter; rescales to keep max|u_0| <= ``max_abs`` for clean
    spectral resolution at N_x = 64, nu >= 0.015.
    """
    dev = x_grid.device
    dt = x_grid.dtype
    two_pi_x = 2.0 * math.pi * x_grid.unsqueeze(0)  # (1, Nx)
    four_pi_x = 4.0 * math.pi * x_grid.unsqueeze(0)

    def _u(lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand((batch_size, 1), device=dev, dtype=dt, generator=generator)

    c0 = _u(-0.45, 0.45)
    a1 = _u(-0.75, 0.75)
    b1 = _u(-0.75, 0.75)
    a2 = _u(-0.30, 0.30)
    b2 = _u(-0.30, 0.30)

    osc = (
        a1 * torch.cos(two_pi_x)
        + b1 * torch.sin(two_pi_x)
        + a2 * torch.cos(four_pi_x)
        + b2 * torch.sin(four_pi_x)
    )
    u0 = c0 + osc

    # Ensure non-trivial positive and negative lobes so F'(u)=u^2 reverses sign vs Burgers
    osc_max = osc.amax(dim=1, keepdim=True)
    osc_min = osc.amin(dim=1, keepdim=True)
    osc_span = osc_max - osc_min
    too_flat = osc_span < (2.5 * min_lobe)
    if too_flat.any():
        scale_up = (2.5 * min_lobe) / osc_span.clamp_min(1.0e-6)
        osc = torch.where(too_flat, osc * scale_up, osc)
        u0 = c0 + osc

    bad_lobe = (u0.amax(dim=1, keepdim=True) < min_lobe) | (u0.amin(dim=1, keepdim=True) > -min_lobe)
    if bad_lobe.any():
        mid = -0.5 * (osc.amax(dim=1, keepdim=True) + osc.amin(dim=1, keepdim=True))
        jitter = _u(-0.08, 0.08)
        u0 = torch.where(bad_lobe, mid + jitter + osc, u0)

    peak = u0.abs().amax(dim=1, keepdim=True)
    over = peak > max_abs
    if over.any():
        u0 = torch.where(over, u0 * (max_abs / peak.clamp_min(1.0e-8)), u0)
    return u0


def compute_cubic_flux_collocation_weights(
    scheme: str,
    u_bar: torch.Tensor,
    du_dx_bar: torch.Tensor,
    c_comp: float = 2.0,
    nu: torch.Tensor | None = None,
    domain_length: float = 1.0,
    t_grid: torch.Tensor | None = None,
    eps: float = 1.0e-8,
) -> torch.Tensor:
    """Compute detached unit-mean space-time weights (B, Nx, Nt) for cubic-flux SPDE.

    Schemes:
      - ``uniform``: constant weight 1.
      - ``naive_slope``: wrong Burgers-only sign (-d_x u_bar)_+^2 (unbounded).
      - ``naive_slope_sat``: wrong Burgers-only sign (-d_x u_bar)_+^2 with Eq. (14) rational saturation.
      - ``unsigned_flux_grad``: (2 u_bar d_x u_bar)^2 (unbounded).
      - ``unsigned_flux_sat``: (2 u_bar d_x u_bar)^2 with Eq. (14) rational saturation.
      - ``unsigned_flux_ic_pe_sat_energy``: IC-anchored viscous Peclet gate on Eq. (14) rationally saturated (2 u_bar d_x u_bar)^2.
      - ``prop1_flux_comp`` / ``prop1_unbounded``: exact Proposition 1 signed divergence (-2 u_bar d_x u_bar)_+^2 (unbounded).
      - ``prop1_sat``: exact Proposition 1 signed divergence (-2 u_bar d_x u_bar)_+^2 with Eq. (14) rational saturation (fixed c_comp, no Peclet gate).
      - ``prop1_flux_comp_energy``: IC-anchored viscous Peclet gate on unbounded (-2 u_bar d_x u_bar)_+^2.
      - ``prop1_sat_energy``: IC-anchored viscous Peclet gate on Eq. (14) rationally saturated (-2 u_bar d_x u_bar)_+^2.
    """
    with torch.no_grad():
        div_fp = 2.0 * u_bar.detach() * du_dx_bar.detach()
        if scheme == "uniform":
            return torch.ones_like(div_fp)
        if scheme == "naive_slope":
            c2 = torch.clamp(-du_dx_bar.detach(), min=0.0).pow(2)
            w = 1.0 + c_comp * c2 / (c2.mean() + eps)
            return w / (w.mean() + eps)
        if scheme == "naive_slope_sat":
            c2 = torch.clamp(-du_dx_bar.detach(), min=0.0).pow(2)
            m = c2.mean(dim=(1, 2), keepdim=True)
            w = 1.0 + c_comp * c2 / (m + c2 + eps)
            return w / (w.mean(dim=(1, 2), keepdim=True) + eps)
        if scheme == "unsigned_flux_grad":
            g2 = div_fp.pow(2)
            w = 1.0 + c_comp * g2 / (g2.mean() + eps)
            return w / (w.mean() + eps)
        if scheme == "unsigned_flux_sat":
            g2 = div_fp.pow(2)
            m = g2.mean(dim=(1, 2), keepdim=True)
            w = 1.0 + c_comp * g2 / (m + g2 + eps)
            return w / (w.mean(dim=(1, 2), keepdim=True) + eps)
        if scheme == "unsigned_flux_ic_pe_sat_energy":
            if nu is None or t_grid is None:
                raise ValueError("nu and t_grid are required for unsigned_flux_ic_pe_sat_energy.")
            _, c_eff = compute_ic_viscous_peclet_gate(
                div_fp[..., 0],
                nu=nu,
                t_grid=t_grid,
                domain_length=domain_length,
                c_comp=c_comp,
                spatial_dims=(1,),
                eps=eps,
            )
            g2 = div_fp.pow(2)
            m = g2.mean(dim=(1, 2), keepdim=True)
            w = 1.0 + c_eff.unsqueeze(1) * g2 / (m + g2 + eps)
            return w / (w.mean(dim=(1, 2), keepdim=True) + eps)
        if scheme == "prop1_sat":
            c2 = torch.clamp(-div_fp, min=0.0).pow(2)
            m = c2.mean(dim=(1, 2), keepdim=True)
            w = 1.0 + c_comp * c2 / (m + c2 + eps)
            return w / (w.mean(dim=(1, 2), keepdim=True) + eps)
        if scheme == "prop1_flux_comp":
            c2 = torch.clamp(-div_fp, min=0.0).pow(2)
            w = 1.0 + c_comp * c2 / (c2.mean() + eps)
            return w / (w.mean() + eps)
        if scheme == "prop1_unbounded":
            c2 = torch.clamp(-div_fp, min=0.0).pow(2)
            w = 1.0 + c_comp * c2 / (c2.mean(dim=(1, 2), keepdim=True) + eps)
            return w / (w.mean(dim=(1, 2), keepdim=True) + eps)
        if scheme == "prop1_flux_comp_energy":
            if nu is None or t_grid is None:
                raise ValueError("nu and t_grid are required for prop1_flux_comp_energy.")
            _, c_eff = compute_ic_viscous_peclet_gate(
                div_fp[..., 0],
                nu=nu,
                t_grid=t_grid,
                domain_length=domain_length,
                c_comp=c_comp,
                spatial_dims=(1,),
                eps=eps,
            )
            c2 = torch.clamp(-div_fp, min=0.0).pow(2)
            c2_norm = c2 / (c2.mean(dim=(1, 2), keepdim=True) + eps)
            w = 1.0 + c_eff.unsqueeze(1) * c2_norm
            return w / (w.mean(dim=(1, 2), keepdim=True) + eps)
        if scheme == "prop1_sat_energy":
            if nu is None or t_grid is None:
                raise ValueError("nu and t_grid are required for prop1_sat_energy.")
            _, c_eff = compute_ic_viscous_peclet_gate(
                div_fp[..., 0],
                nu=nu,
                t_grid=t_grid,
                domain_length=domain_length,
                c_comp=c_comp,
                spatial_dims=(1,),
                eps=eps,
            )
            c2 = torch.clamp(-div_fp, min=0.0).pow(2)
            m = c2.mean(dim=(1, 2), keepdim=True)
            w = 1.0 + c_eff.unsqueeze(1) * c2 / (m + c2 + eps)
            return w / (w.mean(dim=(1, 2), keepdim=True) + eps)
        raise ValueError(f"Unsupported cubic-flux collocation scheme: {scheme}")


def _dealiased_cubic_flux_dx(
    u: torch.Tensor,
    domain_length: float = 1.0,
    dealias_half: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (1/2-rule dealiased u, spectral x-derivative helper freq vector)."""
    n_x = u.shape[2]
    freqs = torch.fft.rfftfreq(n_x, d=domain_length / n_x, device=u.device)
    omega = (2.0 * math.pi * freqs).view(1, 1, -1, 1)
    if dealias_half:
        mask = (freqs <= (n_x // 4)).view(1, 1, -1, 1).to(dtype=u.dtype)
        u_d = torch.fft.irfft(torch.fft.rfft(u, dim=2) * mask, n=n_x, dim=2)
        return u_d, omega * mask
    return u, omega


def compute_cubic_flux_wce_loss(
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
    triple_product: WickTripleProduct | None = None,
    num_modes_kx: int = 3,
    num_modes_kt: int = 3,
    active_order: int = 2,
    collocation_scheme: str = "prop1_flux_comp_energy",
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
    dealias_half: bool = True,
) -> Dict[str, torch.Tensor]:
    """Compute label-free PI-WCE loss for 1D periodic stochastic cubic-flux Burgers."""
    device = u.device
    j_act = u.shape[1]
    n_x = u.shape[2]
    orders_act = index_set.orders[:j_act].to(device)
    has_order2 = int((orders_act >= 2).sum().item()) > 0

    # 1. Exact 1/2-rule dealiased cubic flux d_x(C_{P,2}(u) / 3) with triangular stop-grad
    u_d, omega_masked = _dealiased_cubic_flux_dx(u, domain_length=domain_length, dealias_half=dealias_half)
    if not has_order2:
        u0 = u_d[:, :1]
        u1 = u_d[:, 1:]
        if use_triangular_stopgrad and j_act > 1:
            var1_d = (u1.detach() ** 2).sum(dim=1, keepdim=True)
            u3_0 = u0 ** 3 + 3.0 * u0 * var1_d
            u3_1 = 3.0 * (u0.detach() ** 2) * u1
        else:
            var1 = (u1 ** 2).sum(dim=1, keepdim=True)
            u3_0 = u0 ** 3 + 3.0 * u0 * var1
            u3_1 = 3.0 * (u0 ** 2) * u1
        u3 = torch.cat([u3_0, u3_1], dim=1) if j_act > 1 else u3_0
    else:
        if triple_product is None:
            triple_product = WickTripleProduct(index_set).to(device)
        if use_triangular_stopgrad:
            u0 = u_d[:, :1]
            u0_d = u0.detach()
            u_det0 = torch.cat([u0_d, u_d[:, 1:]], dim=1)
            u2_det0 = triple_product.product(
                u_det0, u_det0, active_modes_end=j_act, chunk_size=triple_chunk_size
            )
            u3_det0 = triple_product.product(
                u_det0, u2_det0, active_modes_end=j_act, chunk_size=triple_chunk_size
            )
            var_hi = (u_d[:, 1:].detach() ** 2).sum(dim=1, keepdim=True)
            u3_0 = u3_det0[:, :1].detach() + (u0 ** 3 - u0_d ** 3) + 3.0 * (u0 - u0_d) * var_hi
            u3 = torch.cat([u3_0, u3_det0[:, 1:]], dim=1)
        else:
            u2 = triple_product.product(u_d, u_d, active_modes_end=j_act, chunk_size=triple_chunk_size)
            u3 = triple_product.product(u_d, u2, active_modes_end=j_act, chunk_size=triple_chunk_size)

    flux_dx = torch.fft.irfft(1j * omega_masked * torch.fft.rfft(u3 / 3.0, dim=2), n=n_x, dim=2)

    # 2. Space-time Ito multiplicative noise forcing
    psi = eval_spacetime_basis(
        x_grid,
        t_grid,
        num_modes_kx=num_modes_kx,
        num_modes_kt=num_modes_kt,
        domain_length=domain_length,
        t_max=t_max,
    )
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

    # 3. Strong-form scale-invariant residual
    nu_exp = nu.view(-1, 1, 1, 1)
    residual = u_t + flux_dx - nu_exp * u_xx - forcing
    sigma_scale = torch.pow(
        sigma.view(-1, 1), orders_act.float().view(1, -1)
    ).view(-1, j_act, 1, 1)
    r2 = (residual / sigma_scale.clamp_min(1.0e-6)).pow(2)

    # 4. Mode-0-unweighted collocation weighting
    u0_ref = u[:, 0].detach() if u_bar is None else u_bar.detach()
    du_dx_ref = u_x[:, 0].detach() if du_dx_bar is None else du_dx_bar.detach()
    w_colloc = compute_cubic_flux_collocation_weights(
        scheme=collocation_scheme,
        u_bar=u0_ref,
        du_dx_bar=du_dx_ref,
        c_comp=c_comp,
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
        per_t = (r2_w.mean(dim=(0, 2)) * mode_weights.view(j_act, 1)).sum(dim=0)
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

    # 6. Exact Proposition 1 cubic-flux energy regularizer for order-1 modes:
    #    r_eng,m = mean_x [ u_m u_{m,t} + nu u_{m,x}^2 + (u_bar u_{bar,x}) u_m^2 - sigma psi_m u_bar u_m ]
    loss_eng = torch.zeros((), device=device, dtype=u.dtype)
    o1_mask = orders_act == 1
    if lambda_eng > 0.0 and o1_mask.any() and u.shape[-1] > 1:
        u1 = u[:, o1_mask]
        u1_t = u_t[:, o1_mask]
        u1_x = u_x[:, o1_mask]
        o1_ids = torch.nonzero(o1_mask, as_tuple=False).squeeze(-1)
        o1_modes = index_set.alpha_tensor[o1_ids.cpu()].argmax(dim=-1).to(device)
        psi_o1 = psi[o1_modes].unsqueeze(0)
        r_eng = (
            u1 * u1_t
            + nu_exp * (u1_x ** 2)
            + (u0_ref * du_dx_ref).unsqueeze(1) * (u1 ** 2)
            - sigma.view(-1, 1, 1, 1) * psi_o1 * u0_ref.unsqueeze(1) * u1
        )[:, :, :, 1:].mean(dim=2)
        loss_eng = ((r_eng / (sigma.view(-1, 1, 1) ** 2).clamp_min(1.0e-8)) ** 2).mean()

    loss_ic = ((u[:, 0, :, 0] - u0_col) ** 2).mean()
    total_loss = loss_pde + lambda_eng * loss_eng + lambda_ic * loss_ic
    return {
        "total": total_loss,
        "pde": loss_pde,
        "energy": loss_eng,
        "ic": loss_ic,
        "residual": residual.detach(),
    }
