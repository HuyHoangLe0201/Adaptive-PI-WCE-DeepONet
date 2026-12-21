"""Non-periodic 1D homogeneous Dirichlet stochastic viscous Burgers SPDE.

Domain D = [0, 1] with strict homogeneous Dirichlet BCs u(0, t) = u(1, t) = 0,
2nd-order central finite differences on interior nodes (zero FFTs), orthonormal
Dirichlet sine noise basis m_j(x) = sqrt(2) * sin(j * pi * x), classical IMEX-FD
WCE solver, independent Euler-Maruyama Ito MC solver, hard-lifted PI-WCE-DeepONet
(zero mass lifting, delta_cons = 0), Proposition 1 energy loss with Dirichlet
Poincare eigenvalue lambda_1(D) = pi^2, and backward homogeneous Dirichlet 3-way
hybrid DWR estimator.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

import torch
import torch.nn as nn

from src.diagnostics.dwr_wce import (
    _eval_shell_qois,
    _interp_time,
    compute_qois,
    embed_active_state_into_ref,
    fast_wick_triple_product,
    partition_truncation_shells,
)
from src.models.transport_aligned_deeponet import ModifiedMLP
from src.wce.basis import eval_cosine_basis
from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import WickTripleProduct


def fd_d1_dirichlet(u: torch.Tensor, dx: float, dim: int = -1) -> torch.Tensor:
    """2nd-order central 1st derivative on interior nodes with u=0 at endpoints.

    Input has full grid shape (..., Nx) with u[..., 0] = u[..., -1] = 0.
    Output has the same shape with boundary derivative values left zeroed
    (exterior points are never used in interior residuals or integrals).
    """
    out = torch.zeros_like(u)
    if dim < 0:
        dim = u.ndim + dim
    sl_c = [slice(None)] * u.ndim
    sl_p = [slice(None)] * u.ndim
    sl_m = [slice(None)] * u.ndim
    sl_c[dim] = slice(1, -1)
    sl_p[dim] = slice(2, None)
    sl_m[dim] = slice(0, -2)
    out[tuple(sl_c)] = (u[tuple(sl_p)] - u[tuple(sl_m)]) / (2.0 * dx)
    return out


def fd_d2_dirichlet(u: torch.Tensor, dx: float, dim: int = -1) -> torch.Tensor:
    """2nd-order central 2nd derivative on interior nodes with u=0 at endpoints."""
    out = torch.zeros_like(u)
    if dim < 0:
        dim = u.ndim + dim
    sl_c = [slice(None)] * u.ndim
    sl_p = [slice(None)] * u.ndim
    sl_m = [slice(None)] * u.ndim
    sl_c[dim] = slice(1, -1)
    sl_p[dim] = slice(2, None)
    sl_m[dim] = slice(0, -2)
    out[tuple(sl_c)] = (u[tuple(sl_p)] - 2.0 * u[tuple(sl_c)] + u[tuple(sl_m)]) / (dx * dx)
    return out


def eval_dirichlet_spatial_basis(
    x_grid: torch.Tensor, num_modes_kx: int, domain_length: float = 1.0
) -> torch.Tensor:
    """Orthonormal Dirichlet sine basis m_j(x) = sqrt(2/L) sin(j pi x / L), (Nx, Kx)."""
    scale = math.sqrt(2.0 / domain_length)
    modes = [
        scale * torch.sin((j * math.pi / domain_length) * x_grid)
        for j in range(1, num_modes_kx + 1)
    ]
    out = torch.stack(modes, dim=-1)
    out[0] = 0.0
    out[-1] = 0.0
    return out


def eval_dirichlet_spacetime_basis(
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    num_modes_kx: int,
    num_modes_kt: int,
    domain_length: float = 1.0,
    t_max: float = 1.0,
) -> torch.Tensor:
    """Evaluate space-time noise basis psi_m(x, t) = m_i(t) * e_j(x), shape (Kt*Kx, Nx, Nt)."""
    e_x = eval_dirichlet_spatial_basis(x_grid, num_modes_kx, domain_length=domain_length)
    m_t = eval_cosine_basis(t_grid, num_modes_kt, t_max=t_max)
    psi = torch.einsum("ti,xj->ijxt", m_t, e_x)
    return psi.reshape(num_modes_kt * num_modes_kx, x_grid.numel(), t_grid.numel())


def sample_dirichlet_burgers_ics(
    batch_size: int,
    x_grid: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample asymmetric sine-mode ICs producing interior and near-x=1 compressive layers.

    Returns:
        u0: (B, Nx) with exact u0[:, 0] = u0[:, -1] = 0.
        coeffs: (B, 3) containing [a1, a2, a3].
    """
    device = x_grid.device
    dtype = x_grid.dtype

    def _u(lo: float, hi: float) -> torch.Tensor:
        r = torch.rand(batch_size, generator=generator, dtype=dtype).to(device)
        return lo + (hi - lo) * r

    a1 = _u(0.40, 1.00)
    a2 = _u(-0.45, 0.45)
    a3 = _u(-0.25, 0.25)
    coeffs = torch.stack([a1, a2, a3], dim=-1)
    u0 = (
        a1[:, None] * torch.sin(math.pi * x_grid)[None]
        + a2[:, None] * torch.sin(2.0 * math.pi * x_grid)[None]
        + a3[:, None] * torch.sin(3.0 * math.pi * x_grid)[None]
    )
    u0[:, 0] = 0.0
    u0[:, -1] = 0.0
    return u0, coeffs


def sample_dirichlet_burgers_interior_shock_ics(
    batch_size: int,
    x_grid: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample interior-shock sine-mode ICs with expansion at both Dirichlet walls.

    Draws a2 ~ U[0.35, 0.65], a1 ~ U[-0.12, 0.12], a3 ~ U[-0.08, 0.08].
    Since 2*a2 >= 0.70 > |a1| + 3*|a3| <= 0.36, du0/dx > 0 at x=0 and x=1
    (pure expansion walls, zero wall compression), while opposing waves collide
    at an interior shock near x ~ 0.5 where stochastic variance peaks.
    Cell Reynolds number at nu = 0.008, Nx = 65 is Re_dx <= 1.27 < 2.0.
    """
    device = x_grid.device
    dtype = x_grid.dtype

    def _u(lo: float, hi: float) -> torch.Tensor:
        r = torch.rand(batch_size, generator=generator, dtype=dtype).to(device)
        return lo + (hi - lo) * r

    a1 = _u(-0.12, 0.12)
    a2 = _u(0.35, 0.65)
    a3 = _u(-0.08, 0.08)
    coeffs = torch.stack([a1, a2, a3], dim=-1)
    u0 = (
        a1[:, None] * torch.sin(math.pi * x_grid)[None]
        + a2[:, None] * torch.sin(2.0 * math.pi * x_grid)[None]
        + a3[:, None] * torch.sin(3.0 * math.pi * x_grid)[None]
    )
    u0[:, 0] = 0.0
    u0[:, -1] = 0.0
    return u0, coeffs


def _build_cn_step_matrix(
    n_int: int, dx: float, nu: float, dt: float, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact Crank-Nicolson diffusion step matrices M_lhs^{-1} and M_rhs in float64."""
    eye = torch.eye(n_int, device=device, dtype=torch.float64)
    d2 = -2.0 * eye
    if n_int > 1:
        idx = torch.arange(n_int - 1, device=device)
        d2[idx, idx + 1] = 1.0
        d2[idx + 1, idx] = 1.0
    d2 = d2 / (dx * dx)
    a_lhs = eye - 0.5 * dt * nu * d2
    b_rhs = eye + 0.5 * dt * nu * d2
    cn_mat = torch.linalg.solve(a_lhs, b_rhs)
    be_inv = torch.linalg.inv(eye - dt * nu * d2)
    return cn_mat.to(dtype=dtype), be_inv.to(dtype=dtype)


def _build_be_inv_matrix(
    n_int: int, dx: float, nu: float, dt: float, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Build backward-Euler diffusion resolvent (I - dt*nu*D2)^{-1} on interior nodes."""
    eye = torch.eye(n_int, device=device, dtype=torch.float64)
    d2 = -2.0 * eye
    if n_int > 1:
        idx = torch.arange(n_int - 1, device=device)
        d2[idx, idx + 1] = 1.0
        d2[idx + 1, idx] = 1.0
    d2 = d2 / (dx * dx)
    return torch.linalg.inv(eye - dt * nu * d2).to(dtype=dtype)


def _apply_interior_mat(field: torch.Tensor, mat: torch.Tensor) -> torch.Tensor:
    """Multiply interior nodes field[..., 1:-1] by (n_int, n_int) matrix, keeping BCs = 0."""
    out = torch.zeros_like(field)
    out[..., 1:-1] = torch.matmul(field[..., 1:-1], mat.t())
    return out


def compute_top20_grad_mask_dirichlet(u0_mean: torch.Tensor) -> torch.Tensor:
    """Binary mask (B, Nx, Nt) selecting top-20% interior |d_x u_0| cells per IC."""
    bs, nx, _nt = u0_mean.shape
    dx = 1.0 / (nx - 1)
    du_dx = fd_d1_dirichlet(u0_mean, dx=dx, dim=1)
    abs_g = du_dx.abs()
    q80 = torch.quantile(abs_g[:, 1:-1, :].reshape(bs, -1), 0.80, dim=1, keepdim=True).reshape(bs, 1, 1)
    mask = (abs_g >= q80).to(u0_mean.dtype)
    mask[:, 0, :] = 0.0
    mask[:, -1, :] = 0.0
    return mask


def compute_qois_dirichlet(
    u_wce: torch.Tensor,
    t_grid: torch.Tensor,
    loc_mask: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor]:
    """Compute (Q_st, Q_T, Q_loc) quadratic variance QoIs using interior quadrature."""
    if loc_mask is None:
        loc_mask = compute_top20_grad_mask_dirichlet(u_wce[:, 0])
    var = (u_wce[:, 1:] ** 2).sum(dim=1)  # (B, Nx, Nt)
    nx = u_wce.shape[2]
    dx = 1.0 / (nx - 1)
    var_int = var[:, 1:-1, :].sum(dim=1) * dx
    loc_int = (var * loc_mask)[:, 1:-1, :].sum(dim=1) * dx
    return {
        "Q_st": torch.trapezoid(var_int, t_grid, dim=1),
        "Q_T": var_int[:, -1],
        "Q_loc": torch.trapezoid(loc_int, t_grid, dim=1),
    }


def _eval_shell_qois_dirichlet(
    e_shell: torch.Tensor, t_grid: torch.Tensor, loc_mask: torch.Tensor
) -> Dict[str, torch.Tensor]:
    var = (e_shell ** 2).sum(dim=1)
    nx = e_shell.shape[2]
    dx = 1.0 / (nx - 1)
    var_int = var[:, 1:-1, :].sum(dim=1) * dx
    loc_int = (var * loc_mask)[:, 1:-1, :].sum(dim=1) * dx
    return {
        "Q_st": torch.trapezoid(var_int, t_grid, dim=1),
        "Q_T": var_int[:, -1],
        "Q_loc": torch.trapezoid(loc_int, t_grid, dim=1),
    }


def solve_classical_wce_burgers_dirichlet(
    u0_batch: torch.Tensor,
    nu: float,
    sigma: float,
    index_set: MultiIndexSet,
    triple_product: WickTripleProduct,
    kx: int,
    kt: int,
    dt: float = 2.0e-3,
    t_max: float = 1.0,
    t_record: torch.Tensor | None = None,
) -> torch.Tensor:
    """Non-periodic IMEX-FD (CN/BE diffusion + Heun conservative advection) WCE solver."""
    bs, nx = u0_batch.shape
    dx = 1.0 / (nx - 1)
    n_int = nx - 2
    device = u0_batch.device
    dtype = u0_batch.dtype
    j_modes = index_set.num_indices
    n_steps = int(round(t_max / dt))

    x_grid = torch.linspace(0.0, 1.0, nx, device=device, dtype=dtype)
    t_all = torch.linspace(0.0, t_max, n_steps + 1, device=device, dtype=dtype)
    psi_all = eval_dirichlet_spacetime_basis(x_grid, t_all, kx, kt, t_max=t_max)

    cn_mat, be_inv = _build_cn_step_matrix(n_int, dx, nu, dt, device, dtype)

    tgt = index_set.coupling_target.to(device)
    src = index_set.coupling_source.to(device)
    mode = index_set.coupling_mode.to(device)
    weight = index_set.coupling_weight.to(device).view(1, -1, 1, 1)
    psi_weighted = sigma * weight * psi_all[mode].unsqueeze(0)

    u = torch.zeros((bs, j_modes, nx), device=device, dtype=dtype)
    u[:, 0, 1:-1] = u0_batch[:, 1:-1]

    rec_map: Dict[int, List[int]] = {}
    u_rec: torch.Tensor | None = None
    if t_record is not None:
        u_rec = torch.zeros((bs, j_modes, nx, int(t_record.numel())), device=device, dtype=dtype)
        for out_idx, tv in enumerate(t_record.detach().cpu().tolist()):
            rec_map.setdefault(int(round(float(tv) / dt)), []).append(out_idx)
        for out_idx in rec_map.get(0, []):
            u_rec[:, :, :, out_idx] = u

    def _rhs_explicit(state: torch.Tensor, st_idx: int) -> torch.Tensor:
        sq = fast_wick_triple_product(state, state, triple_product)
        rhs = -0.5 * fd_d1_dirichlet(sq, dx=dx, dim=-1)
        if tgt.numel() > 0:
            rhs.index_add_(1, tgt, state[:, src] * psi_weighted[:, :, :, st_idx])
        rhs[..., 0] = 0.0
        rhs[..., -1] = 0.0
        return rhs

    for step in range(n_steps):
        k1 = _rhs_explicit(u, step)
        u_stage = _apply_interior_mat(u + dt * k1, be_inv)
        k2 = _rhs_explicit(u_stage, step + 1)
        u = _apply_interior_mat(u, cn_mat) + 0.5 * dt * _apply_interior_mat(k1 + k2, be_inv)
        u[..., 0] = 0.0
        u[..., -1] = 0.0
        if u_rec is not None:
            for out_idx in rec_map.get(step + 1, []):
                u_rec[:, :, :, out_idx] = u

    return u_rec if u_rec is not None else u.unsqueeze(-1)


def solve_mc_burgers_dirichlet(
    u0: torch.Tensor,
    nu: float,
    sigma: float,
    n_mc: int = 4000,
    kx: int = 3,
    dt: float = 2.0e-3,
    t_max: float = 1.0,
    t_record: torch.Tensor | None = None,
    seed: int = 1234,
    chunk_size: int = 500,
) -> Dict[str, torch.Tensor]:
    """Independent non-periodic IMEX-Euler-Maruyama Ito MC solver with Dirichlet BCs."""
    nx = u0.numel()
    dx = 1.0 / (nx - 1)
    n_int = nx - 2
    device = u0.device
    dtype = u0.dtype
    n_steps = int(round(t_max / dt))
    sqrt_dt = math.sqrt(dt)

    x_grid = torch.linspace(0.0, 1.0, nx, device=device, dtype=dtype)
    e_x = eval_dirichlet_spatial_basis(x_grid, kx)  # (Nx, Kx)
    sum_ex2 = (e_x ** 2).sum(dim=1)
    ito_drift = -0.5 * (sigma ** 2) * sum_ex2 * dt

    be_inv = _build_be_inv_matrix(n_int, dx, nu, dt, device, dtype)

    if t_record is None:
        t_record = torch.linspace(0.0, t_max, 21, device=device, dtype=dtype)
    nt_rec = int(t_record.numel())
    rec_map: Dict[int, List[int]] = {}
    for oi, tv in enumerate(t_record.detach().cpu().tolist()):
        rec_map.setdefault(int(round(float(tv) / dt)), []).append(oi)

    sum_u = torch.zeros((nx, nt_rec), device=device, dtype=torch.float64)
    sum_u2 = torch.zeros((nx, nt_rec), device=device, dtype=torch.float64)
    gen = torch.Generator(device=device).manual_seed(seed)

    done = 0
    while done < n_mc:
        sz = min(chunk_size, n_mc - done)
        done += sz
        u = u0.unsqueeze(0).expand(sz, nx).clone()
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        c_sum = torch.zeros((nx, nt_rec), device=device, dtype=torch.float64)
        c_sum2 = torch.zeros((nx, nt_rec), device=device, dtype=torch.float64)
        for oi in rec_map.get(0, []):
            ud = u.double()
            c_sum[:, oi] += ud.sum(dim=0)
            c_sum2[:, oi] += (ud ** 2).sum(dim=0)

        for step in range(n_steps):
            adv = -0.5 * fd_d1_dirichlet(u * u, dx=dx, dim=-1)
            u_det = _apply_interior_mat(u + dt * adv, be_inv)
            dw = torch.randn((sz, kx), device=device, generator=gen, dtype=dtype) * sqrt_dt
            phi = sigma * (dw @ e_x.t())
            u = u_det * torch.exp(phi + ito_drift.unsqueeze(0))
            u[:, 0] = 0.0
            u[:, -1] = 0.0
            for oi in rec_map.get(step + 1, []):
                ud = u.double()
                c_sum[:, oi] += ud.sum(dim=0)
                c_sum2[:, oi] += (ud ** 2).sum(dim=0)

        sum_u += c_sum
        sum_u2 += c_sum2

    u_mean_d = sum_u / n_mc
    u_var_d = ((sum_u2 - n_mc * (u_mean_d ** 2)) / max(n_mc - 1, 1)).clamp_min(0.0)
    u_mean_d[0] = 0.0
    u_mean_d[-1] = 0.0
    u_var_d[0] = 0.0
    u_var_d[-1] = 0.0
    return {
        "u_mean": u_mean_d.to(dtype=dtype),
        "u_var": u_var_d.to(dtype=dtype),
    }


def compute_ic_viscous_peclet_gate_dirichlet(
    du0_init: torch.Tensor,
    nu: torch.Tensor,
    t_grid: torch.Tensor,
    domain_length: float = 1.0,
    c_comp: float = 2.0,
    eps: float = 1.0e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """IC-anchored viscous Peclet gate using Dirichlet eigenvalue lambda_1(D) = (pi/L)^2."""
    with torch.no_grad():
        comp0 = torch.clamp(-du0_init.detach()[:, 1:-1], min=0.0)
        comp0_max = comp0.amax(dim=1, keepdim=True)  # (B, 1)
        gamma_visc = nu.detach().view(-1, 1) * (math.pi / domain_length) ** 2
        pe0 = (0.5 * comp0_max) / gamma_visc.clamp_min(eps)
        pe_visc = pe0 * torch.exp(-gamma_visc * t_grid.detach().view(1, -1))
        pe2 = pe_visc.pow(2)
        c_eff = c_comp * (pe2 / (1.0 + pe2))
        return pe_visc, c_eff


class DirichletPIWCEDeepONet(nn.Module):
    """Non-periodic PI-WCE-DeepONet with hard homogeneous Dirichlet lifting.

    Enforces exact u_0(x, 0) = u_0(x), u_alpha(x, 0) = 0 (|alpha| >= 1), and
    u_alpha(0, t) = u_alpha(1, t) = 0 for every multi-index alpha via the
    multiplicative envelope t * 4 * x * (1 - x), with zero mass lifting.
    """

    def __init__(
        self,
        branch_in_dim: int,
        chaos_feat_dim: int,
        latent_dim_r: int = 96,
        mean_latent_dim_r: int = 48,
        order1_latent_dim_r: int = 48,
        branch_hidden_dims: Sequence[int] = (128, 128),
        trunk_hidden_dims: Sequence[int] = (128, 128),
        chaos_embed_dims: Sequence[int] = (64, 64),
    ) -> None:
        super().__init__()
        self.latent_dim_r = latent_dim_r
        self.mean_latent_dim_r = mean_latent_dim_r
        self.order1_latent_dim_r = order1_latent_dim_r

        self.mean_branch = ModifiedMLP(branch_in_dim, branch_hidden_dims, mean_latent_dim_r)
        self.mean_trunk = ModifiedMLP(2, trunk_hidden_dims, mean_latent_dim_r)

        self.branch_o1 = ModifiedMLP(branch_in_dim, branch_hidden_dims, order1_latent_dim_r)
        self.trunk_o1 = ModifiedMLP(2, trunk_hidden_dims, order1_latent_dim_r)
        self.chaos_o1 = ModifiedMLP(chaos_feat_dim, chaos_embed_dims, order1_latent_dim_r)

        self.branch_hi = ModifiedMLP(branch_in_dim, branch_hidden_dims, latent_dim_r)
        self.trunk_hi = ModifiedMLP(2, trunk_hidden_dims, latent_dim_r)
        self.chaos_hi = ModifiedMLP(chaos_feat_dim, chaos_embed_dims, latent_dim_r)

    def forward(
        self,
        branch_in: torch.Tensor,
        u0_col: torch.Tensor,
        x_grid: torch.Tensor,
        t_grid: torch.Tensor,
        chaos_feats: torch.Tensor,
        chaos_orders: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        """Return (B, J, Nx, Nt) WCE modes satisfying exact IC and Dirichlet BCs."""
        bs = branch_in.shape[0]
        nx = x_grid.numel()
        nt = t_grid.numel()
        j_act = chaos_feats.shape[0]

        xx, tt = torch.meshgrid(x_grid, t_grid, indexing="ij")
        xt_flat = torch.stack([2.0 * xx - 1.0, 2.0 * tt - 1.0], dim=-1).reshape(nx * nt, 2)
        env = (tt * 4.0 * xx * (1.0 - xx)).view(1, 1, nx, nt)

        b0 = self.mean_branch(branch_in)
        t0 = self.mean_trunk(xt_flat).view(nx * nt, self.mean_latent_dim_r)
        raw0 = (b0 @ t0.t()).view(bs, 1, nx, nt) / math.sqrt(self.mean_latent_dim_r)
        u0_pred = u0_col.view(bs, 1, nx, 1) + env * raw0

        out_modes = [u0_pred]
        o1_mask = chaos_orders == 1
        if o1_mask.any():
            b1 = self.branch_o1(branch_in)
            c1 = self.chaos_o1(chaos_feats[o1_mask])
            t1 = self.trunk_o1(xt_flat)
            raw1 = torch.einsum("br,jr,nr->bjn", b1, c1, t1).view(bs, int(o1_mask.sum()), nx, nt)
            raw1 = raw1 / math.sqrt(self.order1_latent_dim_r)
            s1 = sigma.view(bs, 1, 1, 1)
            out_modes.append(env * s1 * raw1)

        hi_mask = chaos_orders >= 2
        if hi_mask.any():
            bh = self.branch_hi(branch_in)
            ch = self.chaos_hi(chaos_feats[hi_mask])
            th = self.trunk_hi(xt_flat)
            rawh = torch.einsum("br,jr,nr->bjn", bh, ch, th).view(bs, int(hi_mask.sum()), nx, nt)
            rawh = rawh / math.sqrt(self.latent_dim_r)
            ord_h = chaos_orders[hi_mask].float().view(1, -1, 1, 1)
            sh = torch.pow(sigma.view(bs, 1, 1, 1), ord_h)
            out_modes.append(env * sh * rawh)

        u = torch.cat(out_modes, dim=1)
        assert u.shape == (bs, j_act, nx, nt)
        return u


def compute_dirichlet_burgers_loss(
    u: torch.Tensor,
    nu: torch.Tensor,
    sigma: torch.Tensor,
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    index_set: MultiIndexSet,
    triple_product: WickTripleProduct,
    num_modes_kx: int,
    num_modes_kt: int,
    collocation_scheme: str = "ic_peclet_gated_comp_energy",
    c_comp: float = 2.0,
    lambda_eng: float = 0.5,
    order0_weight: float = 10.0,
    order1_weight: float = 2.0,
    order2_weight: float = 1.0,
    causal_eps: float = 1.0,
    use_triangular_stopgrad: bool = True,
    triple_chunk_size: int = 4096,
    eps: float = 1.0e-8,
) -> Dict[str, torch.Tensor]:
    """Label-free non-periodic FD PDE residual + Proposition 1 Dirichlet energy loss."""
    device = u.device
    j_act = u.shape[1]
    nx = x_grid.numel()
    dx = 1.0 / (nx - 1)
    dt_grid = float((t_grid[1] - t_grid[0]).item()) if t_grid.numel() > 1 else 1.0
    t_max = float(t_grid[-1].item())

    u_t = torch.gradient(u, spacing=(dt_grid,), dim=-1)[0]
    u_x = fd_d1_dirichlet(u, dx=dx, dim=2)
    u_xx = fd_d2_dirichlet(u, dx=dx, dim=2)

    if use_triangular_stopgrad and j_act > 1:
        u_det0 = torch.cat([u[:, :1].detach(), u[:, 1:]], dim=1)
        sq_0 = u[:, :1] * u[:, :1] + (u[:, 1:].detach() ** 2).sum(dim=1, keepdim=True)
        sq_hi = triple_product.product(
            u_det0, u_det0, active_modes_end=j_act, chunk_size=triple_chunk_size
        )[:, 1:]
        sq = torch.cat([sq_0, sq_hi], dim=1)
    else:
        sq = triple_product.product(u, u, active_modes_end=j_act, chunk_size=triple_chunk_size)
    conv = 0.5 * fd_d1_dirichlet(sq, dx=dx, dim=2)

    psi = eval_dirichlet_spacetime_basis(
        x_grid, t_grid, num_modes_kx=num_modes_kx, num_modes_kt=num_modes_kt, t_max=t_max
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
            forcing.index_add_(1, tgt, u_src * (weight.view(1, -1, 1, 1) * psi[mode].unsqueeze(0)))
            forcing = forcing * sigma.view(-1, 1, 1, 1)

    nu_exp = nu.view(-1, 1, 1, 1)
    residual = u_t + conv - nu_exp * u_xx - forcing
    # Evaluate strictly on interior nodes (1:-1)
    res_int = residual[:, :, 1:-1, :]
    orders_act = index_set.orders[:j_act].to(device)
    sigma_scale = torch.pow(sigma.view(-1, 1), orders_act.float().view(1, -1)).view(-1, j_act, 1, 1)
    r2 = (res_int / sigma_scale.clamp_min(1.0e-6)).pow(2)

    du0_full = u_x[:, 0].detach()
    du0_int = du0_full[:, 1:-1, :]
    with torch.no_grad():
        if collocation_scheme == "uniform":
            w_col = torch.ones_like(du0_int)
        elif collocation_scheme == "unsigned_grad":
            g2 = du0_int.pow(2)
            w_col = 1.0 + c_comp * g2 / (g2.mean(dim=(1, 2), keepdim=True) + eps)
            w_col = w_col / (w_col.mean(dim=(1, 2), keepdim=True) + eps)
        elif collocation_scheme in ("signed_comp", "signed_comp_energy"):
            c2 = torch.clamp(-du0_int, min=0.0).pow(2)
            w_col = 1.0 + c_comp * c2 / (c2.mean(dim=(1, 2), keepdim=True) + eps)
            w_col = w_col / (w_col.mean(dim=(1, 2), keepdim=True) + eps)
        elif collocation_scheme in ("ic_peclet_gated_comp", "ic_peclet_gated_comp_energy"):
            _, c_eff = compute_ic_viscous_peclet_gate_dirichlet(
                du0_full[..., 0], nu=nu, t_grid=t_grid, c_comp=c_comp, eps=eps
            )
            c2 = torch.clamp(-du0_int, min=0.0).pow(2)
            c2_norm = c2 / (c2.mean(dim=(1, 2), keepdim=True) + eps)
            w_col = 1.0 + c_eff.unsqueeze(1) * c2_norm
            w_col = w_col / (w_col.mean(dim=(1, 2), keepdim=True) + eps)
        elif collocation_scheme == "sat_unsigned_grad":
            g2 = du0_int.pow(2)
            w_col = 1.0 + c_comp * g2 / (g2.mean(dim=(1, 2), keepdim=True) + g2 + eps)
            w_col = w_col / (w_col.mean(dim=(1, 2), keepdim=True) + eps)
        elif collocation_scheme in ("sat_ic_peclet_comp", "sat_ic_peclet_energy"):
            _, c_eff = compute_ic_viscous_peclet_gate_dirichlet(
                du0_full[..., 0], nu=nu, t_grid=t_grid, c_comp=c_comp, eps=eps
            )
            c2 = torch.clamp(-du0_int, min=0.0).pow(2)
            w_col = 1.0 + c_eff.unsqueeze(1) * c2 / (c2.mean(dim=(1, 2), keepdim=True) + c2 + eps)
            w_col = w_col / (w_col.mean(dim=(1, 2), keepdim=True) + eps)
        else:
            raise ValueError(f"Unsupported Dirichlet collocation scheme: {collocation_scheme}")

    # Apply weighting strictly to stochastic modes (|alpha| >= 1)
    stoch_mask = (orders_act >= 1).view(1, j_act, 1, 1)
    w_modes = torch.where(stoch_mask, w_col.unsqueeze(1), torch.ones_like(w_col.unsqueeze(1)))
    r2_w = r2 * w_modes

    mode_weights = torch.ones(j_act, device=device, dtype=u.dtype)
    mode_weights[orders_act == 0] = order0_weight
    mode_weights[orders_act == 1] = order1_weight
    mode_weights[orders_act >= 2] = order2_weight
    per_t = (r2_w.mean(dim=(0, 2)) * mode_weights.view(j_act, 1)).sum(dim=0)
    if causal_eps > 0.0 and per_t.numel() > 1:
        with torch.no_grad():
            ptn = per_t / per_t.sum().clamp_min(1.0e-8)
            cum_prev = torch.cat([torch.zeros(1, device=device, dtype=u.dtype), torch.cumsum(ptn[:-1], dim=0)])
            wt = torch.exp(-causal_eps * cum_prev)
            wt = wt / wt.mean().clamp_min(1.0e-8)
        loss_pde = (per_t * wt).mean()
    else:
        loss_pde = per_t.mean()

    loss_eng = torch.zeros((), device=device, dtype=u.dtype)
    o1_mask = orders_act == 1
    use_eng = collocation_scheme.endswith("_energy") and lambda_eng > 0.0
    if use_eng and o1_mask.any() and u.shape[-1] > 1:
        u0_det = u[:, 0, 1:-1, :].detach()
        u1 = u[:, o1_mask, 1:-1, :]
        u1_t = u_t[:, o1_mask, 1:-1, :]
        u1_x = u_x[:, o1_mask, 1:-1, :]
        o1_ids = torch.nonzero(o1_mask, as_tuple=False).squeeze(-1)
        o1_modes = index_set.alpha_tensor[o1_ids.cpu()].argmax(dim=-1).to(device)
        psi_o1 = psi[o1_modes, 1:-1, :].unsqueeze(0)
        r_eng = (
            u1 * u1_t
            + nu_exp * (u1_x ** 2)
            + 0.5 * du0_int.unsqueeze(1) * (u1 ** 2)
            - sigma.view(-1, 1, 1, 1) * psi_o1 * u0_det.unsqueeze(1) * u1
        )[:, :, :, 1:].sum(dim=2) * dx
        loss_eng = ((r_eng / (sigma.view(-1, 1, 1) ** 2).clamp_min(1.0e-8)) ** 2).mean()

    total = loss_pde + lambda_eng * loss_eng
    return {
        "total": total,
        "pde": loss_pde,
        "energy": loss_eng,
        "residual": residual.detach(),
    }


def solve_active_adjoint_burgers_dirichlet(
    u_act: torch.Tensor,
    idx_act: MultiIndexSet,
    triple_act: WickTripleProduct,
    kx: int,
    kt_act: int,
    t_rec: torch.Tensor,
    loc_mask: torch.Tensor,
    nu: float,
    sigma: float,
    qname: str,
    dt: float = 4.0e-3,
) -> torch.Tensor:
    """Backward linearized adjoint z_act with exact homogeneous Dirichlet BCs."""
    bs, j_act, nx, nt_rec = u_act.shape
    dx = 1.0 / (nx - 1)
    n_int = nx - 2
    device = u_act.device
    dtype = u_act.dtype
    n_steps = int(round(1.0 / dt))
    x_grid = torch.linspace(0.0, 1.0, nx, device=device, dtype=dtype)
    t_all = torch.linspace(0.0, 1.0, n_steps + 1, device=device, dtype=dtype)
    psi_all = eval_dirichlet_spacetime_basis(x_grid, t_all, kx, kt_act, t_max=1.0)
    cn_mat, be_inv = _build_cn_step_matrix(n_int, dx, nu, dt, device, dtype)

    tgt = idx_act.coupling_target.to(device)
    src = idx_act.coupling_source.to(device)
    mode = idx_act.coupling_mode.to(device)
    weight = idx_act.coupling_weight.to(device).view(1, -1, 1, 1)
    psi_w = sigma * weight * psi_all[mode].unsqueeze(0)

    z = torch.zeros((bs, j_act, nx), device=device, dtype=dtype)
    if qname == "Q_T":
        z[:, 1:, 1:-1] = 2.0 * u_act[:, 1:, 1:-1, -1]

    z_rec = torch.zeros((bs, j_act, nx, nt_rec), device=device, dtype=dtype)
    rec_map = {int(round(float(tv) / dt)): oi for oi, tv in enumerate(t_rec.tolist())}
    if n_steps in rec_map:
        z_rec[:, :, :, rec_map[n_steps]] = z

    def _adj_rhs(st_t_idx: int, t_val: float, z_cur: torch.Tensor) -> torch.Tensor:
        uc_t = _interp_time(u_act, t_rec, t_val)
        zx = fd_d1_dirichlet(z_cur, dx=dx, dim=-1)
        rhs = fast_wick_triple_product(uc_t, zx, triple_act)
        if tgt.numel() > 0:
            rhs.index_add_(1, src, z_cur[:, tgt] * psi_w[:, :, :, st_t_idx])
        if qname == "Q_st":
            rhs[:, 1:, 1:-1] += 2.0 * uc_t[:, 1:, 1:-1]
        elif qname == "Q_loc":
            lm_t = _interp_time(loc_mask, t_rec, t_val).unsqueeze(1)
            rhs[:, 1:, 1:-1] += 2.0 * lm_t[:, :, 1:-1] * uc_t[:, 1:, 1:-1]
        rhs[..., 0] = 0.0
        rhs[..., -1] = 0.0
        return rhs

    for tau_step in range(n_steps):
        st_t0 = n_steps - tau_step
        st_t1 = st_t0 - 1
        t0, t1 = st_t0 * dt, st_t1 * dt
        k1 = _adj_rhs(st_t0, t0, z)
        z_stage = _apply_interior_mat(z + dt * k1, be_inv)
        k2 = _adj_rhs(st_t1, t1, z_stage)
        z = _apply_interior_mat(z, cn_mat) + 0.5 * dt * _apply_interior_mat(k1 + k2, be_inv)
        z[..., 0] = 0.0
        z[..., -1] = 0.0
        if st_t1 in rec_map:
            z_rec[:, :, :, rec_map[st_t1]] = z
    return z_rec


def solve_active_tangent_burgers_dirichlet(
    u_act: torch.Tensor,
    res_act: torch.Tensor,
    u0_col: torch.Tensor,
    idx_act: MultiIndexSet,
    triple_act: WickTripleProduct,
    kx: int,
    kt_act: int,
    t_rec: torch.Tensor,
    nu: float,
    sigma: float,
    dt: float = 4.0e-3,
) -> torch.Tensor:
    """Forward linearized active-subspace tangent PDE for neural error e_NN."""
    bs, j_act, nx, nt_rec = u_act.shape
    dx = 1.0 / (nx - 1)
    n_int = nx - 2
    device = u_act.device
    dtype = u_act.dtype
    n_steps = int(round(1.0 / dt))
    x_grid = torch.linspace(0.0, 1.0, nx, device=device, dtype=dtype)
    t_all = torch.linspace(0.0, 1.0, n_steps + 1, device=device, dtype=dtype)
    psi_all = eval_dirichlet_spacetime_basis(x_grid, t_all, kx, kt_act, t_max=1.0)
    cn_mat, be_inv = _build_cn_step_matrix(n_int, dx, nu, dt, device, dtype)

    tgt = idx_act.coupling_target.to(device)
    src = idx_act.coupling_source.to(device)
    mode = idx_act.coupling_mode.to(device)
    weight = idx_act.coupling_weight.to(device).view(1, -1, 1, 1)
    psi_w = sigma * weight * psi_all[mode].unsqueeze(0)

    e_state = torch.zeros((bs, j_act, nx), device=device, dtype=dtype)
    e_state[:, 0, 1:-1] = u0_col[:, 1:-1] - u_act[:, 0, 1:-1, 0]
    if j_act > 1:
        e_state[:, 1:, 1:-1] = -u_act[:, 1:, 1:-1, 0]

    rec_map: Dict[int, List[int]] = {}
    for oi, tv in enumerate(t_rec.tolist()):
        rec_map.setdefault(int(round(float(tv) / dt)), []).append(oi)
    out_rec = torch.zeros((bs, j_act, nx, nt_rec), device=device, dtype=dtype)
    for oi in rec_map.get(0, []):
        out_rec[:, :, :, oi] = e_state

    def _rhs(st_idx: int, tv: float, state: torch.Tensor) -> torch.Tensor:
        uc_t = _interp_time(u_act, t_rec, tv)
        r_t = _interp_time(res_act, t_rec, tv)
        prod = fast_wick_triple_product(uc_t, state, triple_act)
        rhs_val = -fd_d1_dirichlet(prod, dx=dx, dim=-1) - r_t
        if tgt.numel() > 0:
            rhs_val.index_add_(1, tgt, state[:, src] * psi_w[:, :, :, st_idx])
        rhs_val[..., 0] = 0.0
        rhs_val[..., -1] = 0.0
        return rhs_val

    for step in range(n_steps):
        t0, t1 = step * dt, (step + 1) * dt
        k1 = _rhs(step, t0, e_state)
        stage = _apply_interior_mat(e_state + dt * k1, be_inv)
        k2 = _rhs(step + 1, t1, stage)
        e_state = _apply_interior_mat(e_state, cn_mat) + 0.5 * dt * _apply_interior_mat(k1 + k2, be_inv)
        e_state[..., 0] = 0.0
        e_state[..., -1] = 0.0
        for oi in rec_map.get(step + 1, []):
            out_rec[:, :, :, oi] = e_state
    return out_rec


def solve_tangent_shell_burgers_dirichlet(
    u_act_emb: torch.Tensor,
    idx_ref: MultiIndexSet,
    parts: Dict[str, torch.Tensor],
    kx: int,
    kt_ref: int,
    t_rec: torch.Tensor,
    nu: float,
    sigma: float,
    triple_ref: WickTripleProduct,
    dt: float = 4.0e-3,
) -> torch.Tensor:
    """Decoupled lower-triangular tangent PDE on omitted shells with Dirichlet BCs."""
    bs, j_ref, nx, nt_rec = u_act_emb.shape
    dx = 1.0 / (nx - 1)
    n_int = nx - 2
    device = u_act_emb.device
    dtype = u_act_emb.dtype
    shell_mask = parts["shell"].to(device)
    max_ord = int(idx_ref.p)

    n_steps = int(round(1.0 / dt))
    x_grid = torch.linspace(0.0, 1.0, nx, device=device, dtype=dtype)
    t_all = torch.linspace(0.0, 1.0, n_steps + 1, device=device, dtype=dtype)
    psi_all = eval_dirichlet_spacetime_basis(x_grid, t_all, kx, kt_ref, t_max=1.0)
    cn_mat, be_inv = _build_cn_step_matrix(n_int, dx, nu, dt, device, dtype)

    tgt = idx_ref.coupling_target.to(device)
    src = idx_ref.coupling_source.to(device)
    mode = idx_ref.coupling_mode.to(device)
    weight = idx_ref.coupling_weight.to(device).view(1, -1, 1, 1)
    psi_weighted = sigma * weight * psi_all[mode].unsqueeze(0)

    rec_map: Dict[int, List[int]] = {}
    for oi, tv in enumerate(t_rec.tolist()):
        rec_map.setdefault(int(round(float(tv) / dt)), []).append(oi)
    u_base = u_act_emb[:, 0]

    def _run_shell_pass(target_mask: torch.Tensor, source_field_rec: torch.Tensor) -> torch.Tensor:
        ids = torch.nonzero(target_mask, as_tuple=False).squeeze(-1)
        out_rec = torch.zeros((bs, ids.numel(), nx, nt_rec), device=device, dtype=dtype)
        if ids.numel() == 0:
            return out_rec

        sf_flat = source_field_rec.permute(0, 3, 1, 2).reshape(bs * nt_rec, j_ref, nx)
        nl_sq = fast_wick_triple_product(sf_flat, sf_flat, triple_ref)
        nl_rec = (
            -0.5 * fd_d1_dirichlet(nl_sq, dx=dx, dim=-1)
        ).reshape(bs, nt_rec, j_ref, nx).permute(0, 2, 3, 1)[:, ids]

        in_ids_map = torch.full((j_ref,), -1, dtype=torch.long, device=device)
        in_ids_map[ids] = torch.arange(ids.numel(), device=device)
        e_mask = in_ids_map[tgt] >= 0
        e_tgt_local = in_ids_map[tgt[e_mask]]
        e_src = src[e_mask]
        e_psi = psi_weighted[:, e_mask]

        e_state = torch.zeros((bs, ids.numel(), nx), device=device, dtype=dtype)
        for oi in rec_map.get(0, []):
            out_rec[:, :, :, oi] = e_state

        def _rhs(st_idx: int, tv: float, state: torch.Tensor) -> torch.Tensor:
            u0_t = _interp_time(u_base, t_rec, tv).unsqueeze(1)
            nl_t = _interp_time(nl_rec, t_rec, tv)
            rhs_val = -fd_d1_dirichlet(u0_t * state, dx=dx, dim=-1) + nl_t
            if e_tgt_local.numel() > 0:
                sr_t = _interp_time(source_field_rec, t_rec, tv)
                rhs_val.index_add_(1, e_tgt_local, sr_t[:, e_src] * e_psi[:, :, :, st_idx])
            rhs_val[..., 0] = 0.0
            rhs_val[..., -1] = 0.0
            return rhs_val

        for step in range(n_steps):
            t0, t1 = step * dt, (step + 1) * dt
            k1 = _rhs(step, t0, e_state)
            stage = _apply_interior_mat(e_state + dt * k1, be_inv)
            k2 = _rhs(step + 1, t1, stage)
            e_state = _apply_interior_mat(e_state, cn_mat) + 0.5 * dt * _apply_interior_mat(k1 + k2, be_inv)
            e_state[..., 0] = 0.0
            e_state[..., -1] = 0.0
            for oi in rec_map.get(step + 1, []):
                out_rec[:, :, :, oi] = e_state
        return out_rec

    u_ext = u_act_emb.clone()
    e_shell_all = torch.zeros_like(u_act_emb)
    orders_d = idx_ref.orders.to(device)
    for ord_p in range(1, max_ord + 1):
        ord_mask = shell_mask & (orders_d == ord_p)
        if ord_mask.any():
            e_p = _run_shell_pass(ord_mask, u_ext)
            u_ext[:, ord_mask] = e_p
            e_shell_all[:, ord_mask] = e_p
    return e_shell_all


def _compute_dirichlet_nl_act(
    u_state_rec: torch.Tensor, triple_ref: WickTripleProduct, act_all_ids: torch.Tensor
) -> torch.Tensor:
    bs, j_ref, nx, nt_rec = u_state_rec.shape
    dx = 1.0 / (nx - 1)
    flat = u_state_rec.permute(0, 3, 1, 2).reshape(bs * nt_rec, j_ref, nx)
    nl_sq = fast_wick_triple_product(flat, flat, triple_ref)
    nl = 0.5 * fd_d1_dirichlet(nl_sq, dx=dx, dim=-1)
    return nl.reshape(bs, nt_rec, j_ref, nx).permute(0, 2, 3, 1)[:, act_all_ids]


def estimate_3way_dwr_burgers_dirichlet(
    u_act: torch.Tensor,
    u_ref: torch.Tensor,
    u0_col: torch.Tensor,
    idx_act: MultiIndexSet,
    idx_ref: MultiIndexSet,
    triple_act: WickTripleProduct,
    triple_ref: WickTripleProduct,
    kx: int,
    kt_act: int,
    kt_ref: int,
    t_rec: torch.Tensor,
    loc_mask: torch.Tensor,
    nu: float,
    sigma: float,
    dt_adj: float = 4.0e-3,
    compute_nn_second_order: bool = True,
    zero_active_residual: bool = False,
) -> Dict[str, Dict[str, float]]:
    """Hybrid first+second-order three-way DWR estimator on non-periodic Dirichlet domain.

    Set ``zero_active_residual=True`` for clean-shell classical WCE truncation audits
    so coarse-grid finite-difference recording error does not inject spurious active
    neural residual into ``eta_NN``.
    """
    bs, j_act, nx, nt_rec = u_act.shape
    dx = 1.0 / (nx - 1)
    device = u_act.device
    parts = partition_truncation_shells(idx_ref, kx, kt_act, idx_act.p)
    u_act_emb = embed_active_state_into_ref(u_act, idx_act, idx_ref, kx, kt_act, kt_ref)
    act_all_ids = torch.nonzero(parts["act_all"].to(device), as_tuple=False).squeeze(-1)

    if zero_active_residual:
        res_act = torch.zeros_like(u_act)
        e_ic = torch.zeros((bs, j_act, nx), device=device, dtype=u_act.dtype)
    else:
        dt_rec = float((t_rec[1] - t_rec[0]).item()) if nt_rec > 1 else 1.0
        u_t = torch.gradient(u_act, spacing=(dt_rec,), dim=-1)[0]
        u_xx = fd_d2_dirichlet(u_act, dx=dx, dim=2)
        flat_a = u_act.permute(0, 3, 1, 2).reshape(bs * nt_rec, j_act, nx)
        conv_a = (
            0.5 * fd_d1_dirichlet(fast_wick_triple_product(flat_a, flat_a, triple_act), dx=dx, dim=-1)
        ).reshape(bs, nt_rec, j_act, nx).permute(0, 2, 3, 1)

        x_grid = torch.linspace(0.0, 1.0, nx, device=device, dtype=u_act.dtype)
        psi_a = eval_dirichlet_spacetime_basis(x_grid, t_rec, kx, kt_act, t_max=1.0)
        forcing_a = torch.zeros_like(u_act)
        if idx_act.coupling_target.numel() > 0:
            tgt_a = idx_act.coupling_target.to(device)
            src_a = idx_act.coupling_source.to(device)
            mode_a = idx_act.coupling_mode.to(device)
            w_a = idx_act.coupling_weight.to(device).view(1, -1, 1, 1)
            forcing_a.index_add_(1, tgt_a, u_act[:, src_a] * (sigma * w_a * psi_a[mode_a].unsqueeze(0)))
        res_act = u_t + conv_a - nu * u_xx - forcing_a
        res_act[:, :, 0, :] = 0.0
        res_act[:, :, -1, :] = 0.0

        e_ic = torch.zeros((bs, j_act, nx), device=device, dtype=u_act.dtype)
        e_ic[:, 0, 1:-1] = u0_col[:, 1:-1] - u_act[:, 0, 1:-1, 0]
        if j_act > 1:
            e_ic[:, 1:, 1:-1] = -u_act[:, 1:, 1:-1, 0]

    e_shell_all = solve_tangent_shell_burgers_dirichlet(
        u_act_emb, idx_ref, parts, kx, kt_ref, t_rec, nu, sigma, triple_ref, dt=dt_adj
    )
    e_kt = torch.zeros_like(u_act_emb)
    e_p = torch.zeros_like(u_act_emb)
    e_corner = torch.zeros_like(u_act_emb)
    m_kt = parts["Kt"].to(device)
    m_p = parts["P"].to(device)
    m_co = parts["corner"].to(device)
    if m_kt.any():
        e_kt[:, m_kt] = e_shell_all[:, m_kt]
    if m_p.any():
        e_p[:, m_p] = e_shell_all[:, m_p]
    if m_co.any():
        e_corner[:, m_co] = e_shell_all[:, m_co]

    q_kt = _eval_shell_qois_dirichlet(e_kt, t_rec, loc_mask)
    q_p = _eval_shell_qois_dirichlet(e_p, t_rec, loc_mask)
    q_co = _eval_shell_qois_dirichlet(e_corner, t_rec, loc_mask)
    q_ref = compute_qois_dirichlet(u_ref, t_rec, loc_mask)
    q_act = compute_qois_dirichlet(u_act, t_rec, loc_mask)
    q_ref_emb = compute_qois_dirichlet(u_ref[:, act_all_ids], t_rec, loc_mask)

    nl_base = _compute_dirichlet_nl_act(u_act_emb, triple_ref, act_all_ids)
    fb_kt = _compute_dirichlet_nl_act(u_act_emb + e_kt, triple_ref, act_all_ids) - nl_base
    fb_p = _compute_dirichlet_nl_act(u_act_emb + e_p, triple_ref, act_all_ids) - nl_base
    fb_tot = _compute_dirichlet_nl_act(u_act_emb + e_shell_all, triple_ref, act_all_ids) - nl_base
    fb_co = fb_tot - fb_kt - fb_p

    if compute_nn_second_order and not zero_active_residual:
        e_nn_lin = solve_active_tangent_burgers_dirichlet(
            u_act, res_act, u0_col, idx_act, triple_act, kx, kt_act, t_rec, nu, sigma, dt=dt_adj
        )
        q_e_nn = compute_qois_dirichlet(
            torch.cat([torch.zeros_like(e_nn_lin[:, :1]), e_nn_lin[:, 1:]], dim=1), t_rec, loc_mask
        )
        flat_e = e_nn_lin.permute(0, 3, 1, 2).reshape(bs * nt_rec, j_act, nx)
        nl_ee = (
            0.5 * fd_d1_dirichlet(fast_wick_triple_product(flat_e, flat_e, triple_act), dx=dx, dim=-1)
        ).reshape(bs, nt_rec, j_act, nx).permute(0, 2, 3, 1)
    else:
        q_e_nn = {k: torch.zeros(bs, device=device, dtype=u_act.dtype) for k in ("Q_st", "Q_T", "Q_loc")}
        nl_ee = None

    def _int_st(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.trapezoid((a * b)[:, :, 1:-1, :].sum(dim=(1, 2)) * dx, t_rec, dim=1)

    out: Dict[str, Dict[str, float]] = {}
    for qname in ("Q_st", "Q_T", "Q_loc"):
        z_act = solve_active_adjoint_burgers_dirichlet(
            u_act, idx_act, triple_act, kx, kt_act, t_rec, loc_mask, nu, sigma, qname, dt=dt_adj
        )
        eta_nn_1 = -_int_st(z_act, res_act) + (z_act[:, :, 1:-1, 0] * e_ic[:, :, 1:-1]).sum(dim=(1, 2)) * dx
        eta_hess = -_int_st(z_act, nl_ee) if nl_ee is not None else torch.zeros_like(eta_nn_1)
        eta_nn_2 = eta_nn_1 + q_e_nn[qname] + eta_hess
        eta_fb_kt = -_int_st(z_act, fb_kt)
        eta_fb_p = -_int_st(z_act, fb_p)
        eta_fb_co = -_int_st(z_act, fb_co)
        eta_kt_net = q_kt[qname] + eta_fb_kt
        eta_p_net = q_p[qname] + eta_fb_p
        eta_co_net = q_co[qname] + eta_fb_co
        dq_true = q_ref[qname] - q_act[qname]
        dq_nn_true = q_ref_emb[qname] - q_act[qname]
        eta_tot_2 = eta_nn_2 + eta_kt_net + eta_p_net + eta_co_net
        eps_d = 1.0e-12
        dq_mean = float(dq_true.mean().item())
        eta_tot_mean = float(eta_tot_2.mean().item())
        i_tot_signed = eta_tot_mean / dq_mean if abs(dq_mean) > eps_d else 0.0
        i_nn_2 = (eta_nn_2 / (dq_nn_true.abs() + eps_d) * dq_nn_true.sign()).median().item()
        out[qname] = {
            "dQ_true": dq_mean,
            "dQ_nn_true": float(dq_nn_true.mean().item()),
            "eta_NN_1": float(eta_nn_1.mean().item()),
            "eta_NN_2": float(eta_nn_2.mean().item()),
            "eta_Kt_net": float(eta_kt_net.mean().item()),
            "eta_P_net": float(eta_p_net.mean().item()),
            "eta_corner_net": float(eta_co_net.mean().item()),
            "eta_tot_2": eta_tot_mean,
            "I_tot_2": float(i_tot_signed),
            "I_tot_2_unsigned": float((eta_tot_2.abs().mean() / (dq_true.abs().mean() + eps_d)).item()),
            "I_NN_2_per_ic_med": float(abs(i_nn_2)),
            "I_Kt_net": float((eta_kt_net.sum() / ((q_ref[qname] - q_ref_emb[qname]).sum() + eps_d)).item()),
            "dQ_shell_true": float((q_ref[qname] - q_ref_emb[qname]).mean().item()),
            "rho_lin": float(
                (
                    (q_e_nn[qname] + eta_hess).mean().abs()
                    / (eta_nn_1.mean().abs() + (q_e_nn[qname] + eta_hess).mean().abs() + eps_d)
                ).item()
            ) if (compute_nn_second_order and not zero_active_residual) else 0.0,
            "Q_ref_mean": float(q_ref[qname].mean().item()),
        }
    return out
