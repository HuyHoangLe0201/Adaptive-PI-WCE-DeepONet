"""2D periodic stochastic Allen-Cahn SPDE: Classical WCE, Ito MC, and Separable PI-WCE-DeepONet.

SPDE on T_1^2:
    du/dt = eps^2 * (d_xx u + d_yy u) + u - u^3 + sigma * u * dW(t, x, y)

Extends Pillar 2 (D_P-gated intermediate closure enrichment C_{2, Q}) to d = 2 dimensions
with exact EnrichedCubicContraction, separable order-0/1/2 DeepONet heads, and no
periodic mean subtraction (Allen-Cahn is non-conservative).
"""

from __future__ import annotations

import math
from typing import Dict, Sequence

import torch
import torch.nn as nn

from src.models.burgers_2d_wce import (
    _make_2d_spectral_ops,
    eval_2d_spatial_basis,
    eval_2d_spacetime_basis,
    spectral_derivatives_2d,
)
from src.models.transport_aligned_deeponet import ModifiedMLP
from src.training.burgers_energy_loss import _causal_time_weights
from src.wce.enriched_cubic import EnrichedCubicContraction
from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import WickTripleProduct


def sample_2d_allencahn_ics(
    n_samples: int,
    x_grid: torch.Tensor,
    y_grid: torch.Tensor,
    generator: torch.Generator | None = None,
    c0_range: tuple[float, float] = (-0.30, 0.30),
    amp_xy: float = 0.22,
    amp_diag: float = 0.18,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample smooth periodic 2D ICs for Allen-Cahn with amplitudes inside [-0.95, 0.95].

    Returns:
        u0: (n_samples, Nx, Ny)
        coeffs: (n_samples, 6) containing [c0, a1, a2, a3, a4, a5]
    """
    nx = x_grid.numel()
    ny = y_grid.numel()
    device = x_grid.device
    dtype = x_grid.dtype

    def _u(lo: float, hi: float) -> torch.Tensor:
        r = torch.rand(n_samples, generator=generator, dtype=dtype).to(device)
        return lo + (hi - lo) * r

    c0 = _u(c0_range[0], c0_range[1])
    a1 = _u(-amp_xy, amp_xy)
    a2 = _u(-amp_xy, amp_xy)
    a3 = _u(-amp_xy, amp_xy)
    a4 = _u(-amp_xy, amp_xy)
    a5 = _u(-amp_diag, amp_diag)
    coeffs = torch.stack([c0, a1, a2, a3, a4, a5], dim=-1)

    xx, yy = torch.meshgrid(x_grid, y_grid, indexing="ij")
    tp = 2.0 * math.pi
    u0 = (
        c0[:, None, None]
        + a1[:, None, None] * torch.cos(tp * xx)[None]
        + a2[:, None, None] * torch.sin(tp * xx)[None]
        + a3[:, None, None] * torch.cos(tp * yy)[None]
        + a4[:, None, None] * torch.sin(tp * yy)[None]
        + a5[:, None, None] * torch.cos(tp * (xx + yy))[None]
    ).clamp(-0.95, 0.95)
    assert u0.shape == (n_samples, nx, ny)
    return u0, coeffs


def solve_classical_wce_allencahn_2d(
    u0_batch: torch.Tensor,
    eps: float,
    sigma: float,
    kx: int = 3,
    kt: int = 3,
    max_order_p: int = 2,
    closure_q_order: int = 4,
    dt: float = 5.0e-3,
    t_max: float = 1.0,
    t_record: torch.Tensor | None = None,
    domain_length: float = 1.0,
    chunk_size: int = 256,
) -> torch.Tensor:
    """2/3-dealiased integrating-factor Heun Classical WCE solver for 2D Allen-Cahn.

    Supports max_order_p=1 or max_order_p=2 (with exact EnrichedCubicContraction Q in {2,3,4}).
    Returns shape (B, J, Nx, Ny, Nt_rec).
    """
    if max_order_p not in (1, 2):
        raise ValueError(f"max_order_p must be 1 or 2, got {max_order_p}.")
    if max_order_p == 2 and closure_q_order not in (2, 3, 4):
        raise ValueError(f"closure_q_order must be in {{2, 3, 4}}, got {closure_q_order}.")

    bs, nx, ny = u0_batch.shape
    device, dtype = u0_batch.device, u0_batch.dtype
    idx_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=max_order_p)
    j_modes = idx_set.num_indices
    n_steps = int(round(t_max / dt))

    ec = EnrichedCubicContraction(idx_set).to(device) if max_order_p == 2 else None

    x_grid = torch.linspace(0.0, domain_length, nx + 1, device=device, dtype=dtype)[:-1]
    y_grid = torch.linspace(0.0, domain_length, ny + 1, device=device, dtype=dtype)[:-1]
    t_all = torch.linspace(0.0, t_max, n_steps + 1, device=device, dtype=dtype)
    psi_all = eval_2d_spacetime_basis(
        x_grid, y_grid, t_all, kx=kx, kt=kt, domain_length=domain_length, t_max=t_max
    )

    _, _, k2, dealias = _make_2d_spectral_ops(nx, ny, device, dtype, domain_length)
    exp_full = torch.exp(-(eps ** 2) * k2 * dt)

    tgt = idx_set.coupling_target.to(device)
    src = idx_set.coupling_source.to(device)
    mode = idx_set.coupling_mode.to(device)
    weight = idx_set.coupling_weight.to(device, dtype=dtype)

    def _reaction(u_s: torch.Tensor) -> torch.Tensor:
        if max_order_p == 1:
            u0 = u_s[:, :1]
            u1 = u_s[:, 1:]
            var1 = (u1 ** 2).sum(dim=1, keepdim=True)
            u3_0 = u0 ** 3 + 3.0 * u0 * var1
            u3_1 = 3.0 * (u0 ** 2) * u1
            u3 = torch.cat([u3_0, u3_1], dim=1) if u1.shape[1] > 0 else u3_0
        else:
            assert ec is not None
            u3 = ec.eval_cubic(u_s, q_order=closure_q_order, chunk_size=chunk_size)
        raw = u_s - u3
        raw_hat = torch.fft.rfft2(raw, dim=(-2, -1)) * dealias
        return torch.fft.irfft2(raw_hat, s=(nx, ny), dim=(-2, -1))

    def _forcing(u_s: torch.Tensor, psi_t: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(u_s)
        if tgt.numel() > 0:
            terms = u_s[:, src] * (weight.view(1, -1, 1, 1) * psi_t[mode].unsqueeze(0))
            out.index_add_(1, tgt, terms)
            out = out * sigma
        return out

    u = torch.zeros((bs, j_modes, nx, ny), device=device, dtype=dtype)
    u[:, 0] = u0_batch

    rec_map: Dict[int, list[int]] = {}
    u_rec: torch.Tensor | None = None
    if t_record is not None:
        u_rec = torch.zeros((bs, j_modes, nx, ny, int(t_record.numel())), device=device, dtype=dtype)
        for oi, tv in enumerate(t_record.detach().cpu().tolist()):
            rec_map.setdefault(int(round(float(tv) / dt)), []).append(oi)
        for oi in rec_map.get(0, []):
            u_rec[..., oi] = u

    for step in range(n_steps):
        psi0 = psi_all[..., step]
        psi1 = psi_all[..., step + 1]

        k1 = _reaction(u) + _forcing(u, psi0)
        u_stage = torch.fft.irfft2(
            torch.fft.rfft2(u + dt * k1, dim=(-2, -1)) * exp_full,
            s=(nx, ny),
            dim=(-2, -1),
        )
        k2_rhs = _reaction(u_stage) + _forcing(u_stage, psi1)
        u_diff = torch.fft.irfft2(
            torch.fft.rfft2(u + 0.5 * dt * k1, dim=(-2, -1)) * exp_full,
            s=(nx, ny),
            dim=(-2, -1),
        )
        u = u_diff + 0.5 * dt * k2_rhs

        if u_rec is not None:
            for oi in rec_map.get(step + 1, []):
                u_rec[..., oi] = u

    return u_rec if u_rec is not None else u


def solve_mc_allencahn_2d(
    u0: torch.Tensor,
    eps: float,
    sigma: float,
    n_mc: int = 1024,
    kx: int = 3,
    dt: float = 5.0e-3,
    t_max: float = 1.0,
    seed: int = 42,
    t_record: torch.Tensor | None = None,
    batch_chunk: int = 128,
    domain_length: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Vectorized 2/3-dealiased pseudo-spectral Heun + exact log-normal Ito MC for 2D Allen-Cahn."""
    device, dtype = u0.device, u0.dtype
    nx, ny = u0.shape
    n_steps = int(round(t_max / dt))
    if t_record is None:
        t_record = torch.tensor([t_max], device=device, dtype=dtype)
    nt_rec = int(t_record.numel())

    x_grid = torch.linspace(0.0, domain_length, nx + 1, device=device, dtype=dtype)[:-1]
    y_grid = torch.linspace(0.0, domain_length, ny + 1, device=device, dtype=dtype)[:-1]
    e_xy = eval_2d_spatial_basis(x_grid, y_grid, kx=kx, domain_length=domain_length)  # (Kx, Nx, Ny)
    var_rate = (e_xy ** 2).sum(dim=0)  # (Nx, Ny)
    ito_drift = -0.5 * (sigma ** 2) * var_rate * dt
    sqrt_dt = math.sqrt(dt)

    _, _, k2, dealias = _make_2d_spectral_ops(nx, ny, device, dtype, domain_length)
    exp_full = torch.exp(-(eps ** 2) * k2 * dt)

    rec_map: Dict[int, list[int]] = {}
    for oi, tv in enumerate(t_record.detach().cpu().tolist()):
        rec_map.setdefault(int(round(float(tv) / dt)), []).append(oi)

    def _react(u_s: torch.Tensor) -> torch.Tensor:
        r_hat = torch.fft.rfft2(u_s - u_s ** 3, dim=(-2, -1)) * dealias
        return torch.fft.irfft2(r_hat, s=(nx, ny), dim=(-2, -1))

    sum_u = torch.zeros((nx, ny, nt_rec), device=device, dtype=torch.float64)
    sum_u2 = torch.zeros((nx, ny, nt_rec), device=device, dtype=torch.float64)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    done = 0
    while done < n_mc:
        b = min(batch_chunk, n_mc - done)
        u = u0.unsqueeze(0).expand(b, nx, ny).clone()
        if 0 in rec_map:
            for oi in rec_map[0]:
                sum_u[..., oi] += u.double().sum(dim=0)
                sum_u2[..., oi] += (u.double() ** 2).sum(dim=0)
        for step in range(n_steps):
            k1 = _react(u)
            u_stage = torch.fft.irfft2(
                torch.fft.rfft2(u + dt * k1, dim=(-2, -1)) * exp_full,
                s=(nx, ny),
                dim=(-2, -1),
            )
            k2_rhs = _react(u_stage)
            u_det = (
                torch.fft.irfft2(
                    torch.fft.rfft2(u + 0.5 * dt * k1, dim=(-2, -1)) * exp_full,
                    s=(nx, ny),
                    dim=(-2, -1),
                )
                + 0.5 * dt * k2_rhs
            )
            z = torch.randn((b, kx), generator=gen, dtype=dtype).to(device)
            dw = torch.einsum("bk,kxy->bxy", z, e_xy) * sqrt_dt
            log_mult = (ito_drift.unsqueeze(0) + sigma * dw).clamp(-10.0, 10.0)
            u = u_det * torch.exp(log_mult)
            if (step + 1) in rec_map:
                for oi in rec_map[step + 1]:
                    sum_u[..., oi] += u.double().sum(dim=0)
                    sum_u2[..., oi] += (u.double() ** 2).sum(dim=0)
        done += b

    u_mean = (sum_u / n_mc).to(dtype)
    u_var = ((sum_u2 / n_mc) - (u_mean.double() ** 2)).clamp_min(0.0).to(dtype)
    return {"u_mean": u_mean, "u_var": u_var}


class SeparableWCE2DAllenCahnDeepONet(nn.Module):
    """Separable 2D PI-WCE-DeepONet for Allen-Cahn with dedicated order-0, order-1, and order-2 heads.

    No periodic mean subtraction is applied because Allen-Cahn is non-conservative.
    Enforces exact initial condition: u_0(x, y, 0) = u_0(x, y) and u_alpha(x, y, 0) = 0 for |alpha| >= 1,
    with physical amplitude scaling sigma^{|alpha|}.
    """

    def __init__(
        self,
        branch_in_dim: int = 8,
        chaos_feat_dim: int = 11,
        latent_dim: int = 48,
        hidden_dims: Sequence[int] = (96, 96),
        domain_length: float = 1.0,
        t_max: float = 1.0,
        max_wce_modes: int = 128,
    ) -> None:
        super().__init__()
        self.domain_length = domain_length
        self.t_max = t_max
        self.latent_dim = latent_dim

        n_xf = 8
        n_tf = 7

        # Order-0 head (no mean subtraction)
        self.branch_0 = ModifiedMLP(branch_in_dim, hidden_dims, latent_dim)
        self.trunk_x0 = ModifiedMLP(n_xf, (64, 64), latent_dim)
        self.trunk_y0 = ModifiedMLP(n_xf, (64, 64), latent_dim)
        self.trunk_t0 = ModifiedMLP(n_tf, (64, 64), latent_dim)

        # Order-1 head
        self.branch_1 = ModifiedMLP(branch_in_dim, hidden_dims, latent_dim)
        self.trunk_x1 = ModifiedMLP(n_xf, (64, 64), latent_dim)
        self.trunk_y1 = ModifiedMLP(n_xf, (64, 64), latent_dim)
        self.trunk_t1 = ModifiedMLP(n_tf, (64, 64), latent_dim)
        self.chaos_mlp_1 = ModifiedMLP(chaos_feat_dim, (48, 48), latent_dim)
        o1_tbl = torch.empty(max_wce_modes, latent_dim)
        nn.init.orthogonal_(o1_tbl, gain=0.8)
        self.order1_mode_embed = nn.Parameter(o1_tbl)

        # Order-2 head
        self.branch_2 = ModifiedMLP(branch_in_dim, hidden_dims, latent_dim)
        self.trunk_x2 = ModifiedMLP(n_xf, (64, 64), latent_dim)
        self.trunk_y2 = ModifiedMLP(n_xf, (64, 64), latent_dim)
        self.trunk_t2 = ModifiedMLP(n_tf, (64, 64), latent_dim)
        self.chaos_mlp_2 = ModifiedMLP(chaos_feat_dim, (64, 64), latent_dim)
        o2_tbl = torch.empty(max_wce_modes, latent_dim)
        nn.init.orthogonal_(o2_tbl, gain=0.8)
        self.order2_mode_embed = nn.Parameter(o2_tbl)

    def _enc_space(self, coords: torch.Tensor) -> torch.Tensor:
        feats = []
        for k in (1.0, 2.0, 3.0, 4.0):
            ang = 2.0 * math.pi * k * coords / self.domain_length
            feats.append(torch.cos(ang))
            feats.append(torch.sin(ang))
        return torch.stack(feats, dim=-1)

    def _enc_time(self, t: torch.Tensor) -> torch.Tensor:
        feats = [t / self.t_max]
        for k in (1.0, 2.0, 3.0):
            ang = math.pi * k * t / self.t_max
            feats.append(torch.cos(ang))
            feats.append(torch.sin(ang))
        return torch.stack(feats, dim=-1)

    def forward(
        self,
        branch_in: torch.Tensor,
        u0_grid: torch.Tensor,
        chaos_feats: torch.Tensor,
        orders: torch.Tensor,
        x_grid: torch.Tensor,
        y_grid: torch.Tensor,
        t_grid: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        """Return (B, J, Nx, Ny, Nt) enforcing exact IC without mean subtraction."""
        bs = branch_in.shape[0]
        j_total = chaos_feats.shape[0]
        nx = x_grid.numel()
        ny = y_grid.numel()
        nt = t_grid.numel()

        fx = self._enc_space(x_grid)
        fy = self._enc_space(y_grid)
        ft = self._enc_time(t_grid)
        t_scale = t_grid.view(1, 1, 1, -1)

        # Order 0 (exact IC, NO mean subtraction)
        b0 = self.branch_0(branch_in)
        tx0 = self.trunk_x0(fx)
        ty0 = self.trunk_y0(fy)
        tt0 = self.trunk_t0(ft)
        tilde_0 = torch.einsum("br,xr,yr,tr->bxyt", b0, tx0, ty0, tt0)
        u0_hat = u0_grid.unsqueeze(-1) + t_scale * tilde_0

        u_out = torch.empty((bs, j_total, nx, ny, nt), dtype=u0_hat.dtype, device=u0_hat.device)
        m0 = orders == 0
        m1 = orders == 1
        m2 = orders == 2
        if int(m0.sum().item()) != 1:
            raise ValueError("Expected exactly one order-0 mode in orders tensor.")
        u_out[:, m0] = u0_hat.unsqueeze(1)

        if m1.any():
            b1 = self.branch_1(branch_in)
            cm1 = self.chaos_mlp_1(chaos_feats[m1]) + self.order1_mode_embed[: int(m1.sum().item())]
            tx1 = self.trunk_x1(fx)
            ty1 = self.trunk_y1(fy)
            tt1 = self.trunk_t1(ft)
            bc1 = b1.unsqueeze(1) * cm1.unsqueeze(0)
            tilde_1 = torch.einsum("bmr,xr,yr,tr->bmxyt", bc1, tx1, ty1, tt1)
            u_out[:, m1] = (t_grid.view(1, 1, 1, 1, -1) * sigma.view(-1, 1, 1, 1, 1)) * tilde_1

        if m2.any():
            b2 = self.branch_2(branch_in)
            cm2 = self.chaos_mlp_2(chaos_feats[m2]) + self.order2_mode_embed[: int(m2.sum().item())]
            tx2 = self.trunk_x2(fx)
            ty2 = self.trunk_y2(fy)
            tt2 = self.trunk_t2(ft)
            bc2 = b2.unsqueeze(1) * cm2.unsqueeze(0)
            tilde_2 = torch.einsum("bmr,xr,yr,tr->bmxyt", bc2, tx2, ty2, tt2)
            u_out[:, m2] = (t_grid.view(1, 1, 1, 1, -1) * (sigma ** 2).view(-1, 1, 1, 1, 1)) * tilde_2

        return u_out


def compute_2d_allencahn_wce_loss(
    u_pred: torch.Tensor,
    eps: torch.Tensor,
    sigma: torch.Tensor,
    psi_all: torch.Tensor,
    t_grid: torch.Tensor,
    index_set: MultiIndexSet,
    triple_product: WickTripleProduct | None = None,
    enriched_cubic: EnrichedCubicContraction | None = None,
    closure_q_order: int = 2,
    parseval_loss: bool = True,
    causal_eps: float = 1.0,
    order0_weight: float = 10.0,
    order1_weight: float = 2.0,
    order2_weight: float = 1.0,
    use_triangular_stopgrad: bool = True,
    domain_length: float = 1.0,
    chunk_size: int = 256,
) -> Dict[str, torch.Tensor]:
    """Compute label-free physics-informed WCE loss for 2D Stochastic Allen-Cahn."""
    device = u_pred.device
    j_act = u_pred.shape[1]
    orders_act = index_set.orders[:j_act].to(device)
    has_order2 = int((orders_act >= 2).sum().item()) > 0

    derivs = spectral_derivatives_2d(u_pred, t_grid, domain_length=domain_length)
    u_t = derivs["u_t"]
    lap_u = derivs["lap_u"]

    # 1. Cubic nonlinearity (u^3)_gamma
    if not has_order2:
        u0 = u_pred[:, :1]
        u1 = u_pred[:, 1:]
        if use_triangular_stopgrad and j_act > 1:
            var1_d = (u1.detach() ** 2).sum(dim=1, keepdim=True)
            u3_0 = u0 ** 3 + 3.0 * u0 * var1_d
            u3_1 = 3.0 * (u0.detach() ** 2) * u1
        else:
            var1 = (u1 ** 2).sum(dim=1, keepdim=True)
            u3_0 = u0 ** 3 + 3.0 * u0 * var1
            u3_1 = 3.0 * (u0 ** 2) * u1
        u3 = torch.cat([u3_0, u3_1], dim=1) if j_act > 1 else u3_0
    elif enriched_cubic is not None and closure_q_order >= 3:
        if use_triangular_stopgrad:
            u0 = u_pred[:, :1]
            u0_d = u0.detach()
            u_det0 = torch.cat([u0_d, u_pred[:, 1:]], dim=1)
            u3_det0 = enriched_cubic.eval_cubic(
                u_det0, q_order=closure_q_order, chunk_size=chunk_size
            )
            var_hi = (u_pred[:, 1:].detach() ** 2).sum(dim=1, keepdim=True)
            u3_0 = (
                u3_det0[:, :1].detach()
                + (u0 ** 3 - u0_d ** 3)
                + 3.0 * (u0 - u0_d) * var_hi
            )
            u3 = torch.cat([u3_0, u3_det0[:, 1:]], dim=1)
        else:
            u3 = enriched_cubic.eval_cubic(
                u_pred, q_order=closure_q_order, chunk_size=chunk_size
            )
    else:
        if triple_product is None:
            triple_product = WickTripleProduct(index_set).to(device)
        if use_triangular_stopgrad:
            u0 = u_pred[:, :1]
            u0_d = u0.detach()
            u_det0 = torch.cat([u0_d, u_pred[:, 1:]], dim=1)
            u2_det0 = triple_product.product(
                u_det0, u_det0, active_modes_end=j_act, chunk_size=chunk_size
            )
            u3_det0 = triple_product.product(
                u_det0, u2_det0, active_modes_end=j_act, chunk_size=chunk_size
            )
            var_hi = (u_pred[:, 1:].detach() ** 2).sum(dim=1, keepdim=True)
            u3_0 = (
                u3_det0[:, :1].detach()
                + (u0 ** 3 - u0_d ** 3)
                + 3.0 * (u0 - u0_d) * var_hi
            )
            u3 = torch.cat([u3_0, u3_det0[:, 1:]], dim=1)
        else:
            u2 = triple_product.product(
                u_pred, u_pred, active_modes_end=j_act, chunk_size=chunk_size
            )
            u3 = triple_product.product(
                u_pred, u2, active_modes_end=j_act, chunk_size=chunk_size
            )

    # 2. Space-time Ito multiplicative noise forcing
    forcing = torch.zeros_like(u_pred)
    if index_set.coupling_target.numel() > 0:
        mask = index_set.coupling_target < j_act
        if mask.any():
            tgt = index_set.coupling_target[mask].to(device)
            src = index_set.coupling_source[mask].to(device)
            mode = index_set.coupling_mode[mask].to(device)
            weight = index_set.coupling_weight[mask].to(device, dtype=u_pred.dtype)
            u_src = u_pred[:, src].detach() if use_triangular_stopgrad else u_pred[:, src]
            terms = u_src * (weight.view(1, -1, 1, 1, 1) * psi_all[mode].unsqueeze(0))
            forcing.index_add_(1, tgt, terms)
            forcing = forcing * sigma.view(-1, 1, 1, 1, 1)

    eps2_exp = (eps ** 2).view(-1, 1, 1, 1, 1)
    residual = u_t - eps2_exp * lap_u - u_pred + u3 - forcing
    sigma_scale = torch.pow(
        sigma.view(-1, 1), orders_act.float().view(1, -1)
    ).view(-1, j_act, 1, 1, 1)
    r2 = (residual / sigma_scale.clamp_min(1.0e-6)).pow(2)

    if parseval_loss and j_act > 1:
        mode_weights = torch.ones(j_act, device=device, dtype=u_pred.dtype)
        mode_weights[orders_act == 0] = order0_weight
        mode_weights[orders_act == 1] = order1_weight
        mode_weights[orders_act >= 2] = order2_weight
        per_t = (r2.mean(dim=(0, 2, 3)) * mode_weights.view(j_act, 1)).sum(dim=0)
        if causal_eps > 0.0 and per_t.numel() > 1:
            loss_pde = (per_t * _causal_time_weights(per_t, causal_eps)).mean()
        else:
            loss_pde = per_t.mean()
    else:
        if causal_eps > 0.0 and r2.shape[-1] > 1:
            per_t_det = r2.mean(dim=(0, 1, 2, 3))
            r2 = r2 * _causal_time_weights(per_t_det, causal_eps).view(1, 1, 1, 1, -1)
        losses = []
        p_weights = {0: order0_weight, 1: order1_weight}
        for p in range(int(orders_act.max().item()) + 1):
            p_mask = orders_act == p
            if p_mask.any():
                losses.append(p_weights.get(p, order2_weight) * r2[:, p_mask].mean())
        loss_pde = sum(losses) / len(losses)

    return {
        "total": loss_pde,
        "pde": loss_pde.detach(),
        "loss_0": r2[:, orders_act == 0].mean().detach(),
        "loss_1": r2[:, orders_act == 1].mean().detach()
        if (orders_act == 1).any()
        else torch.zeros((), device=device, dtype=u_pred.dtype),
        "loss_2": r2[:, orders_act >= 2].mean().detach()
        if (orders_act >= 2).any()
        else torch.zeros((), device=device, dtype=u_pred.dtype),
        "residual": residual.detach(),
    }
