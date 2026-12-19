"""Three-Way Hybrid Goal-Oriented DWR Estimator for 2D Periodic Stochastic Burgers.

Extends `src/diagnostics/dwr_wce.py` to d = 2 dimensions on T_1^2:
    du/dt + d_x(0.5 u^2) + d_y(0.5 u^2) = nu * (d_xx u + d_yy u) + sigma * u * dW_{Kx}(t, x, y)

CRITICAL MODE-ORDERING INVARIANT:
    All routines in this module use *temporal-outer* mode ordering `m = it * kx + ix`,
    matching `partition_truncation_shells` in `src/diagnostics/dwr_wce.py` so zero-padding
    `alpha + (0,) * (kx * (kt_ref - kt_act))` embeds active multi-indices cleanly into
    the refined multi-index set. Use `permute_2d_p1_x_outer_to_t_outer` to convert
    outputs of `SeparableWCE2DDeepONet` (which follow `eval_2d_spacetime_basis`,
    `m = ix * kt + it`) into temporal-outer order.
"""

from __future__ import annotations

import math
from typing import Dict, List

import torch

from src.diagnostics.dwr_wce import (
    _interp_time,
    fast_wick_triple_product,
    partition_truncation_shells,
    recommend_refinement_axis,
)
from src.models.burgers_2d_wce import (
    _make_2d_spectral_ops,
    eval_2d_spatial_basis,
    spectral_derivatives_2d,
)
from src.wce.basis import eval_cosine_basis
from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import WickTripleProduct


def eval_2d_spacetime_basis_t_outer(
    x_grid: torch.Tensor,
    y_grid: torch.Tensor,
    t_grid: torch.Tensor,
    kx: int = 3,
    kt: int = 3,
    domain_length: float = 1.0,
    t_max: float = 1.0,
) -> torch.Tensor:
    """Return temporal-outer 2D noise basis `psi[m, nx, ny, nt]` with `m = it * kx + ix`."""
    e_xy = eval_2d_spatial_basis(x_grid, y_grid, kx=kx, domain_length=domain_length)  # (Kx, Nx, Ny)
    e_t = eval_cosine_basis(t_grid, num_modes_k=kt, t_max=t_max).t()  # (Kt, Nt)
    psi = e_t[:, None, None, None, :] * e_xy[None, :, :, :, None]  # (Kt, Kx, Nx, Ny, Nt)
    return psi.reshape(kt * kx, x_grid.numel(), y_grid.numel(), t_grid.numel())


def permute_2d_p1_x_outer_to_t_outer(
    u_pred: torch.Tensor,
    kx: int,
    kt: int,
) -> torch.Tensor:
    """Convert P=1 tensor `(B, 1+kx*kt, ...)` from `ix*kt+it` order to `it*kx+ix` order."""
    expected = 1 + kx * kt
    if u_pred.shape[1] != expected:
        raise ValueError(f"Expected {expected} modes for P=1 (kx={kx}, kt={kt}), got {u_pred.shape[1]}")
    perm = [0]
    for it in range(kt):
        for ix in range(kx):
            perm.append(1 + ix * kt + it)
    idx = torch.tensor(perm, device=u_pred.device, dtype=torch.long)
    return u_pred.index_select(1, idx)


def compute_2d_top20_grad_mask(u0_mean: torch.Tensor, domain_length: float = 1.0) -> torch.Tensor:
    """Return binary mask `(B, Nx, Ny, Nt)` selecting top-20% `|grad u_0|` cells per IC."""
    bs, nx, ny, _nt = u0_mean.shape
    dx = domain_length / nx
    dy = domain_length / ny
    du_dx = (torch.roll(u0_mean, -1, dims=1) - torch.roll(u0_mean, 1, dims=1)) / (2.0 * dx)
    du_dy = (torch.roll(u0_mean, -1, dims=2) - torch.roll(u0_mean, 1, dims=2)) / (2.0 * dy)
    mag = torch.sqrt(du_dx ** 2 + du_dy ** 2 + 1.0e-12)
    q80 = torch.quantile(mag.reshape(bs, -1), 0.80, dim=1, keepdim=True).reshape(bs, 1, 1, 1)
    return (mag >= q80).to(u0_mean.dtype)


def compute_2d_qois(
    u_wce: torch.Tensor,
    t_grid: torch.Tensor,
    loc_mask: torch.Tensor | None = None,
    domain_length: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Compute `(Q_st, Q_T, Q_loc)` quadratic variance QoIs on `(B, J, Nx, Ny, Nt)`."""
    if loc_mask is None:
        loc_mask = compute_2d_top20_grad_mask(u_wce[:, 0], domain_length=domain_length)
    var = (u_wce[:, 1:] ** 2).sum(dim=1)  # (B, Nx, Ny, Nt)
    return {
        "Q_st": torch.trapezoid(var.mean(dim=(1, 2)), t_grid, dim=-1),
        "Q_T": var[..., -1].mean(dim=(1, 2)),
        "Q_loc": torch.trapezoid((var * loc_mask).mean(dim=(1, 2)), t_grid, dim=-1),
    }


def _eval_2d_shell_qois(
    e_shell: torch.Tensor,
    t_grid: torch.Tensor,
    loc_mask: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    var = (e_shell ** 2).sum(dim=1)  # (B, Nx, Ny, Nt)
    return {
        "Q_st": torch.trapezoid(var.mean(dim=(1, 2)), t_grid, dim=-1),
        "Q_T": var[..., -1].mean(dim=(1, 2)),
        "Q_loc": torch.trapezoid((var * loc_mask).mean(dim=(1, 2)), t_grid, dim=-1),
    }


def _conv_2d_conservative(
    u_state: torch.Tensor,
    triple_product: WickTripleProduct,
    div_op: torch.Tensor,
    dealias: torch.Tensor,
    nx: int,
    ny: int,
) -> torch.Tensor:
    """Evaluate `-0.5 * (d_x + d_y) Pi(u^2)` in conservative 2/3-dealiased spectral form."""
    u2 = fast_wick_triple_product(u_state, u_state, triple_product)
    u2_hat = torch.fft.rfft2(u2, dim=(-2, -1)) * dealias
    return -0.5 * torch.fft.irfft2(div_op * u2_hat, s=(nx, ny), dim=(-2, -1))


def solve_classical_wce_burgers_2d_general(
    u0_batch: torch.Tensor,
    nu: float,
    sigma: float,
    index_set: MultiIndexSet,
    triple_product: WickTripleProduct,
    kx: int,
    kt: int,
    dt: float = 5.0e-3,
    t_max: float = 1.0,
    t_record: torch.Tensor | None = None,
    domain_length: float = 1.0,
) -> torch.Tensor:
    """General-order Heun + exact spectral diffusion Classical WCE solver for 2D periodic Burgers.

    Uses temporal-outer mode ordering `m = it * kx + ix`.
    Returns `(B, J, Nx, Ny, Nt_rec)` when `t_record` is provided, else `(B, J, Nx, Ny)`.
    """
    bs, nx, ny = u0_batch.shape
    device, dtype = u0_batch.device, u0_batch.dtype
    j_modes = index_set.num_indices
    n_steps = int(round(t_max / dt))

    x_grid = torch.linspace(0.0, domain_length, nx + 1, device=device, dtype=dtype)[:-1]
    y_grid = torch.linspace(0.0, domain_length, ny + 1, device=device, dtype=dtype)[:-1]
    t_all = torch.linspace(0.0, t_max, n_steps + 1, device=device, dtype=dtype)
    psi_all = eval_2d_spacetime_basis_t_outer(
        x_grid, y_grid, t_all, kx=kx, kt=kt, domain_length=domain_length, t_max=t_max
    )

    ikx, iky, k2, dealias = _make_2d_spectral_ops(nx, ny, device, dtype, domain_length)
    exp_full = torch.exp(-nu * k2 * dt)
    div_op = ikx + iky

    tgt = index_set.coupling_target.to(device)
    src = index_set.coupling_source.to(device)
    mode = index_set.coupling_mode.to(device)
    weight = index_set.coupling_weight.to(device).view(1, -1, 1, 1, 1)
    psi_w = sigma * weight * psi_all[mode].unsqueeze(0)  # (1, E, Nx, Ny, Nt_all)

    u = torch.zeros((bs, j_modes, nx, ny), device=device, dtype=dtype)
    u[:, 0] = u0_batch

    rec_map: Dict[int, List[int]] = {}
    u_rec: torch.Tensor | None = None
    if t_record is not None:
        u_rec = torch.zeros((bs, j_modes, nx, ny, int(t_record.numel())), device=device, dtype=dtype)
        for oi, tv in enumerate(t_record.detach().cpu().tolist()):
            rec_map.setdefault(int(round(float(tv) / dt)), []).append(oi)
        for oi in rec_map.get(0, []):
            u_rec[..., oi] = u

    for step in range(n_steps):
        k1 = _conv_2d_conservative(u, triple_product, div_op, dealias, nx, ny)
        if tgt.numel() > 0:
            k1.index_add_(1, tgt, u[:, src] * psi_w[..., step])

        u_stage = torch.fft.irfft2(
            torch.fft.rfft2(u + dt * k1, dim=(-2, -1)) * exp_full, s=(nx, ny), dim=(-2, -1)
        )
        k2_rhs = _conv_2d_conservative(u_stage, triple_product, div_op, dealias, nx, ny)
        if tgt.numel() > 0:
            k2_rhs.index_add_(1, tgt, u_stage[:, src] * psi_w[..., step + 1])

        u_diff = torch.fft.irfft2(
            torch.fft.rfft2(u + 0.5 * dt * k1, dim=(-2, -1)) * exp_full, s=(nx, ny), dim=(-2, -1)
        )
        u = u_diff + 0.5 * dt * k2_rhs

        if u_rec is not None:
            for oi in rec_map.get(step + 1, []):
                u_rec[..., oi] = u

    return u_rec if u_rec is not None else u


def embed_active_state_into_ref_2d(
    u_act: torch.Tensor,
    idx_act: MultiIndexSet,
    idx_ref: MultiIndexSet,
    kx: int,
    kt_act: int,
    kt_ref: int,
) -> torch.Tensor:
    """Zero-extend active 2D WCE state `(B, J_act, Nx, Ny, Nt)` into `(B, J_ref, Nx, Ny, Nt)`."""
    bs, _ja, nx, ny, nt = u_act.shape
    out = torch.zeros((bs, idx_ref.num_indices, nx, ny, nt), device=u_act.device, dtype=u_act.dtype)
    pad = (0,) * (kx * (kt_ref - kt_act))
    map_ids = torch.tensor(
        [idx_ref.index_to_id[a + pad] for a in idx_act.indices],
        device=u_act.device,
        dtype=torch.long,
    )
    out[:, map_ids] = u_act
    return out


def compute_2d_burgers_wce_residual(
    u_act: torch.Tensor,
    nu: float,
    sigma: float,
    idx_act: MultiIndexSet,
    triple_act: WickTripleProduct,
    kx: int,
    kt: int,
    t_grid: torch.Tensor,
    domain_length: float = 1.0,
    t_max: float = 1.0,
) -> torch.Tensor:
    """Compute exact 2D WCE strong-form PDE residual `(B, J_act, Nx, Ny, Nt)` in t-outer order."""
    bs, ja, nx, ny, nt = u_act.shape
    device, dtype = u_act.device, u_act.dtype
    x_grid = torch.linspace(0.0, domain_length, nx + 1, device=device, dtype=dtype)[:-1]
    y_grid = torch.linspace(0.0, domain_length, ny + 1, device=device, dtype=dtype)[:-1]
    psi_all = eval_2d_spacetime_basis_t_outer(
        x_grid, y_grid, t_grid, kx=kx, kt=kt, domain_length=domain_length, t_max=t_max
    )

    derivs = spectral_derivatives_2d(u_act, t_grid, domain_length=domain_length)
    ikx, iky, _k2, dealias = _make_2d_spectral_ops(nx, ny, device, dtype, domain_length)
    div_op = ikx + iky

    u_flat = u_act.permute(0, 4, 1, 2, 3).reshape(bs * nt, ja, nx, ny)
    u2_flat = fast_wick_triple_product(u_flat, u_flat, triple_act)
    u2_hat = torch.fft.rfft2(u2_flat, dim=(-2, -1)) * dealias
    conv_flat = 0.5 * torch.fft.irfft2(div_op * u2_hat, s=(nx, ny), dim=(-2, -1))
    conv = conv_flat.reshape(bs, nt, ja, nx, ny).permute(0, 2, 3, 4, 1)

    forcing = torch.zeros_like(u_act)
    tgt = idx_act.coupling_target.to(device)
    src = idx_act.coupling_source.to(device)
    mode = idx_act.coupling_mode.to(device)
    weight = idx_act.coupling_weight.to(device).view(1, -1, 1, 1, 1)
    if tgt.numel() > 0:
        terms = u_act[:, src] * (sigma * weight * psi_all[mode].unsqueeze(0))
        forcing.index_add_(1, tgt, terms)

    return derivs["u_t"] + conv - nu * derivs["lap_u"] - forcing


def solve_active_adjoint_burgers_2d(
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
    dt: float = 5.0e-3,
    t_max: float = 1.0,
    domain_length: float = 1.0,
) -> torch.Tensor:
    """Solve backward linearized 2D adjoint `z_act` on `J_act` for QoI in `{Q_st, Q_T, Q_loc}`."""
    bs, j_act, nx, ny, nt_rec = u_act.shape
    device, dtype = u_act.device, u_act.dtype
    n_steps = int(round(t_max / dt))
    x_grid = torch.linspace(0.0, domain_length, nx + 1, device=device, dtype=dtype)[:-1]
    y_grid = torch.linspace(0.0, domain_length, ny + 1, device=device, dtype=dtype)[:-1]
    t_all = torch.linspace(0.0, t_max, n_steps + 1, device=device, dtype=dtype)
    psi_all = eval_2d_spacetime_basis_t_outer(
        x_grid, y_grid, t_all, kx=kx, kt=kt_act, domain_length=domain_length, t_max=t_max
    )

    ikx, iky, k2, dealias = _make_2d_spectral_ops(nx, ny, device, dtype, domain_length)
    exp_full = torch.exp(-nu * k2 * dt)
    div_op = ikx + iky

    tgt = idx_act.coupling_target.to(device)
    src = idx_act.coupling_source.to(device)
    mode = idx_act.coupling_mode.to(device)
    weight = idx_act.coupling_weight.to(device).view(1, -1, 1, 1, 1)
    psi_w = sigma * weight * psi_all[mode].unsqueeze(0)

    z = torch.zeros((bs, j_act, nx, ny), device=device, dtype=dtype)
    if qname == "Q_T":
        z[:, 1:] = 2.0 * u_act[:, 1:, :, :, -1]

    z_rec = torch.zeros((bs, j_act, nx, ny, nt_rec), device=device, dtype=dtype)
    rec_map = {int(round(float(tv) / dt)): oi for oi, tv in enumerate(t_rec.detach().cpu().tolist())}
    if n_steps in rec_map:
        z_rec[..., rec_map[n_steps]] = z

    t_scale = float(t_max)

    def _adj_rhs(st_t_idx: int, t_val: float, z_cur: torch.Tensor) -> torch.Tensor:
        uc_t = _interp_time(u_act, t_rec, t_val / t_scale)
        z_hat = torch.fft.rfft2(z_cur, dim=(-2, -1)) * dealias
        div_z = torch.fft.irfft2(div_op * z_hat, s=(nx, ny), dim=(-2, -1))
        rhs = fast_wick_triple_product(uc_t, div_z, triple_act)
        if tgt.numel() > 0:
            rhs.index_add_(1, src, z_cur[:, tgt] * psi_w[..., st_t_idx])
        if qname == "Q_st":
            rhs[:, 1:] += 2.0 * uc_t[:, 1:]
        elif qname == "Q_loc":
            lm_t = _interp_time(loc_mask, t_rec, t_val / t_scale).unsqueeze(1)
            rhs[:, 1:] += 2.0 * lm_t * uc_t[:, 1:]
        return rhs

    for tau_step in range(n_steps):
        st_t0 = n_steps - tau_step
        st_t1 = st_t0 - 1
        t0, t1 = st_t0 * dt, st_t1 * dt
        k1 = _adj_rhs(st_t0, t0, z)
        z_stage = torch.fft.irfft2(
            torch.fft.rfft2(z + dt * k1, dim=(-2, -1)) * exp_full, s=(nx, ny), dim=(-2, -1)
        )
        k2_rhs = _adj_rhs(st_t1, t1, z_stage)
        z_diff = torch.fft.irfft2(
            torch.fft.rfft2(z + 0.5 * dt * k1, dim=(-2, -1)) * exp_full, s=(nx, ny), dim=(-2, -1)
        )
        z = z_diff + 0.5 * dt * k2_rhs
        if st_t1 in rec_map:
            z_rec[..., rec_map[st_t1]] = z
    return z_rec


def solve_tangent_shell_burgers_2d(
    u_act_emb: torch.Tensor,
    idx_ref: MultiIndexSet,
    parts: Dict[str, torch.Tensor],
    kx: int,
    kt_ref: int,
    t_rec: torch.Tensor,
    nu: float,
    sigma: float,
    triple_ref: WickTripleProduct,
    dt: float = 5.0e-3,
    t_max: float = 1.0,
    domain_length: float = 1.0,
) -> torch.Tensor:
    """Solve decoupled lower-triangular 2D tangent PDE on omitted shells (order 1 then 2)."""
    bs, j_ref, nx, ny, nt_rec = u_act_emb.shape
    device, dtype = u_act_emb.device, u_act_emb.dtype
    shell_mask = parts["shell"].to(device)
    ord1_shell = shell_mask & (idx_ref.orders.to(device) == 1)
    ord2_shell = shell_mask & (idx_ref.orders.to(device) == 2)

    n_steps = int(round(t_max / dt))
    x_grid = torch.linspace(0.0, domain_length, nx + 1, device=device, dtype=dtype)[:-1]
    y_grid = torch.linspace(0.0, domain_length, ny + 1, device=device, dtype=dtype)[:-1]
    t_all = torch.linspace(0.0, t_max, n_steps + 1, device=device, dtype=dtype)
    psi_all = eval_2d_spacetime_basis_t_outer(
        x_grid, y_grid, t_all, kx=kx, kt=kt_ref, domain_length=domain_length, t_max=t_max
    )

    ikx, iky, k2, dealias = _make_2d_spectral_ops(nx, ny, device, dtype, domain_length)
    exp_full = torch.exp(-nu * k2 * dt)
    div_op = ikx + iky

    tgt = idx_ref.coupling_target.to(device)
    src = idx_ref.coupling_source.to(device)
    mode = idx_ref.coupling_mode.to(device)
    weight = idx_ref.coupling_weight.to(device).view(1, -1, 1, 1, 1)
    psi_w = sigma * weight * psi_all[mode].unsqueeze(0)

    rec_map: Dict[int, List[int]] = {}
    for oi, tv in enumerate(t_rec.detach().cpu().tolist()):
        rec_map.setdefault(int(round(float(tv) / dt)), []).append(oi)
    u_base = u_act_emb[:, 0]
    t_scale = float(t_max)

    def _run_shell_pass(target_mask: torch.Tensor, source_field_rec: torch.Tensor) -> torch.Tensor:
        ids = torch.nonzero(target_mask, as_tuple=False).squeeze(-1)
        out_rec = torch.zeros((bs, ids.numel(), nx, ny, nt_rec), device=device, dtype=dtype)
        if ids.numel() == 0:
            return out_rec

        # Source nonlinear forcing -0.5 * div Pi(u_src^2) restricted to target shell modes
        sf_flat = source_field_rec.permute(0, 4, 1, 2, 3).reshape(bs * nt_rec, j_ref, nx, ny)
        u2_flat = fast_wick_triple_product(sf_flat, sf_flat, triple_ref)[:, ids]
        u2_hat = torch.fft.rfft2(u2_flat, dim=(-2, -1)) * dealias
        nl_flat = -0.5 * torch.fft.irfft2(div_op * u2_hat, s=(nx, ny), dim=(-2, -1))
        nl_rec = nl_flat.reshape(bs, nt_rec, ids.numel(), nx, ny).permute(0, 2, 3, 4, 1)

        in_ids_map = torch.full((j_ref,), -1, dtype=torch.long, device=device)
        in_ids_map[ids] = torch.arange(ids.numel(), device=device)
        e_mask = in_ids_map[tgt] >= 0
        e_tgt_local = in_ids_map[tgt[e_mask]]
        e_src = src[e_mask]
        e_psi = psi_w[:, e_mask]

        e_state = torch.zeros((bs, ids.numel(), nx, ny), device=device, dtype=dtype)
        for oi in rec_map.get(0, []):
            out_rec[..., oi] = e_state

        def _rhs(st_idx: int, tv: float, state: torch.Tensor) -> torch.Tensor:
            tn = tv / t_scale
            u0_t = _interp_time(u_base, t_rec, tn).unsqueeze(1)
            nl_t = _interp_time(nl_rec, t_rec, tn)
            prod_hat = torch.fft.rfft2(u0_t * state, dim=(-2, -1)) * dealias
            rhs_val = -torch.fft.irfft2(div_op * prod_hat, s=(nx, ny), dim=(-2, -1)) + nl_t
            if e_tgt_local.numel() > 0:
                sr_t = _interp_time(source_field_rec, t_rec, tn)
                rhs_val.index_add_(1, e_tgt_local, sr_t[:, e_src] * e_psi[..., st_idx])
            return rhs_val

        for step in range(n_steps):
            t0, t1 = step * dt, (step + 1) * dt
            k1 = _rhs(step, t0, e_state)
            stage = torch.fft.irfft2(
                torch.fft.rfft2(e_state + dt * k1, dim=(-2, -1)) * exp_full,
                s=(nx, ny), dim=(-2, -1),
            )
            k2_rhs = _rhs(step + 1, t1, stage)
            e_diff = torch.fft.irfft2(
                torch.fft.rfft2(e_state + 0.5 * dt * k1, dim=(-2, -1)) * exp_full,
                s=(nx, ny), dim=(-2, -1),
            )
            e_state = e_diff + 0.5 * dt * k2_rhs
            for oi in rec_map.get(step + 1, []):
                out_rec[..., oi] = e_state
        return out_rec

    e1_rec = _run_shell_pass(ord1_shell, u_act_emb)
    u_ext = u_act_emb.clone()
    if ord1_shell.any():
        u_ext[:, ord1_shell] = e1_rec
    e2_rec = _run_shell_pass(ord2_shell, u_ext)
    e_shell_all = torch.zeros_like(u_act_emb)
    if ord1_shell.any():
        e_shell_all[:, ord1_shell] = e1_rec
    if ord2_shell.any():
        e_shell_all[:, ord2_shell] = e2_rec
    return e_shell_all


def _compute_2d_burgers_nl_act(
    u_state_rec: torch.Tensor,
    triple_ref: WickTripleProduct,
    act_all_ids: torch.Tensor,
    div_op: torch.Tensor,
    dealias: torch.Tensor,
    nx: int,
    ny: int,
) -> torch.Tensor:
    bs, j_ref, _nx, _ny, nt_rec = u_state_rec.shape
    flat = u_state_rec.permute(0, 4, 1, 2, 3).reshape(bs * nt_rec, j_ref, nx, ny)
    u2_flat = fast_wick_triple_product(flat, flat, triple_ref)[:, act_all_ids]
    u2_hat = torch.fft.rfft2(u2_flat, dim=(-2, -1)) * dealias
    nl_flat = 0.5 * torch.fft.irfft2(div_op * u2_hat, s=(nx, ny), dim=(-2, -1))
    return nl_flat.reshape(bs, nt_rec, act_all_ids.numel(), nx, ny).permute(0, 2, 3, 4, 1)


def solve_active_tangent_burgers_2d(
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
    dt: float = 5.0e-3,
    t_max: float = 1.0,
    domain_length: float = 1.0,
) -> torch.Tensor:
    """Solve forward linearized 2D active-subspace tangent PDE for neural error `e_NN`."""
    bs, j_act, nx, ny, nt_rec = u_act.shape
    device, dtype = u_act.device, u_act.dtype
    n_steps = int(round(t_max / dt))
    x_grid = torch.linspace(0.0, domain_length, nx + 1, device=device, dtype=dtype)[:-1]
    y_grid = torch.linspace(0.0, domain_length, ny + 1, device=device, dtype=dtype)[:-1]
    t_all = torch.linspace(0.0, t_max, n_steps + 1, device=device, dtype=dtype)
    psi_all = eval_2d_spacetime_basis_t_outer(
        x_grid, y_grid, t_all, kx=kx, kt=kt_act, domain_length=domain_length, t_max=t_max
    )

    ikx, iky, k2, dealias = _make_2d_spectral_ops(nx, ny, device, dtype, domain_length)
    exp_full = torch.exp(-nu * k2 * dt)
    div_op = ikx + iky

    tgt = idx_act.coupling_target.to(device)
    src = idx_act.coupling_source.to(device)
    mode = idx_act.coupling_mode.to(device)
    weight = idx_act.coupling_weight.to(device).view(1, -1, 1, 1, 1)
    psi_w = sigma * weight * psi_all[mode].unsqueeze(0)

    e_state = torch.zeros((bs, j_act, nx, ny), device=device, dtype=dtype)
    e_state[:, 0] = u0_col - u_act[:, 0, :, :, 0]
    if j_act > 1:
        e_state[:, 1:] = -u_act[:, 1:, :, :, 0]

    rec_map: Dict[int, List[int]] = {}
    for oi, tv in enumerate(t_rec.detach().cpu().tolist()):
        rec_map.setdefault(int(round(float(tv) / dt)), []).append(oi)
    out_rec = torch.zeros((bs, j_act, nx, ny, nt_rec), device=device, dtype=dtype)
    for oi in rec_map.get(0, []):
        out_rec[..., oi] = e_state

    t_scale = float(t_max)

    def _rhs(st_idx: int, tv: float, state: torch.Tensor) -> torch.Tensor:
        tn = tv / t_scale
        uc_t = _interp_time(u_act, t_rec, tn)
        r_t = _interp_time(res_act, t_rec, tn)
        prod = fast_wick_triple_product(uc_t, state, triple_act)
        prod_hat = torch.fft.rfft2(prod, dim=(-2, -1)) * dealias
        rhs_val = -torch.fft.irfft2(div_op * prod_hat, s=(nx, ny), dim=(-2, -1)) - r_t
        if tgt.numel() > 0:
            rhs_val.index_add_(1, tgt, state[:, src] * psi_w[..., st_idx])
        return rhs_val

    for step in range(n_steps):
        t0, t1 = step * dt, (step + 1) * dt
        k1 = _rhs(step, t0, e_state)
        stage = torch.fft.irfft2(
            torch.fft.rfft2(e_state + dt * k1, dim=(-2, -1)) * exp_full, s=(nx, ny), dim=(-2, -1)
        )
        k2_rhs = _rhs(step + 1, t1, stage)
        e_diff = torch.fft.irfft2(
            torch.fft.rfft2(e_state + 0.5 * dt * k1, dim=(-2, -1)) * exp_full, s=(nx, ny), dim=(-2, -1)
        )
        e_state = e_diff + 0.5 * dt * k2_rhs
        for oi in rec_map.get(step + 1, []):
            out_rec[..., oi] = e_state
    return out_rec


def estimate_3way_dwr_burgers_2d(
    u_act: torch.Tensor,
    res_act: torch.Tensor | None,
    u0_col: torch.Tensor,
    idx_act: MultiIndexSet,
    idx_ref: MultiIndexSet,
    kx: int,
    kt_act: int,
    kt_ref: int,
    p_act: int,
    t_rec: torch.Tensor,
    nu: float,
    sigma: float,
    qname: str = "Q_st",
    loc_mask: torch.Tensor | None = None,
    dt: float = 5.0e-3,
    t_max: float = 1.0,
    domain_length: float = 1.0,
    triple_act: WickTripleProduct | None = None,
    triple_ref: WickTripleProduct | None = None,
) -> Dict[str, object]:
    """Full 2D Three-Way Hybrid Goal-Oriented DWR estimator (Theorem 1 in d = 2)."""
    bs, ja, nx, ny, nt_rec = u_act.shape
    device, dtype = u_act.device, u_act.dtype
    if triple_act is None:
        triple_act = WickTripleProduct(idx_act).to(device)
    if triple_ref is None:
        triple_ref = WickTripleProduct(idx_ref).to(device)
    if loc_mask is None:
        loc_mask = compute_2d_top20_grad_mask(u_act[:, 0], domain_length=domain_length)

    parts = partition_truncation_shells(idx_ref, kx, kt_act, p_act)
    u_emb = embed_active_state_into_ref_2d(u_act, idx_act, idx_ref, kx, kt_act, kt_ref)

    e_shell = solve_tangent_shell_burgers_2d(
        u_act_emb=u_emb,
        idx_ref=idx_ref,
        parts=parts,
        kx=kx,
        kt_ref=kt_ref,
        t_rec=t_rec,
        nu=nu,
        sigma=sigma,
        triple_ref=triple_ref,
        dt=dt,
        t_max=t_max,
        domain_length=domain_length,
    )
    eta_kt = _eval_2d_shell_qois(e_shell[:, parts["Kt"].to(device)], t_rec, loc_mask)[qname]
    eta_p = _eval_2d_shell_qois(e_shell[:, parts["P"].to(device)], t_rec, loc_mask)[qname]
    eta_corner = _eval_2d_shell_qois(e_shell[:, parts["corner"].to(device)], t_rec, loc_mask)[qname]

    z_act = solve_active_adjoint_burgers_2d(
        u_act=u_act,
        idx_act=idx_act,
        triple_act=triple_act,
        kx=kx,
        kt_act=kt_act,
        t_rec=t_rec,
        loc_mask=loc_mask,
        nu=nu,
        sigma=sigma,
        qname=qname,
        dt=dt,
        t_max=t_max,
        domain_length=domain_length,
    )

    ikx, iky, _k2, dealias = _make_2d_spectral_ops(nx, ny, device, dtype, domain_length)
    div_op = ikx + iky

    if res_act is not None:
        integrand_nn = -(res_act * z_act).sum(dim=1).mean(dim=(1, 2))
        eta_pde = torch.trapezoid(integrand_nn, t_rec, dim=-1)
        eta_ic = ((u0_col - u_act[:, 0, :, :, 0]) * z_act[:, 0, :, :, 0]).mean(dim=(1, 2))
        if ja > 1:
            eta_ic = eta_ic + ((-u_act[:, 1:, :, :, 0]) * z_act[:, 1:, :, :, 0]).sum(dim=1).mean(dim=(1, 2))
        eta_nn = eta_pde + eta_ic
        e_nn_tan = solve_active_tangent_burgers_2d(
            u_act=u_act,
            res_act=res_act,
            u0_col=u0_col,
            idx_act=idx_act,
            triple_act=triple_act,
            kx=kx,
            kt_act=kt_act,
            t_rec=t_rec,
            nu=nu,
            sigma=sigma,
            dt=dt,
            t_max=t_max,
            domain_length=domain_length,
        )
        eta_nn_quad = _eval_2d_shell_qois(e_nn_tan[:, 1:], t_rec, loc_mask)[qname]
        # Free O(||e_NN||^2) 2D PDE-Hessian contraction: 0.5 * (d_x + d_y) Pi_act(e_tan^2)
        e_flat = e_nn_tan.permute(0, 4, 1, 2, 3).reshape(bs * nt_rec, ja, nx, ny)
        e2_flat = fast_wick_triple_product(e_flat, e_flat, triple_act)
        e2_hat = torch.fft.rfft2(e2_flat, dim=(-2, -1)) * dealias
        nl_hess_flat = 0.5 * torch.fft.irfft2(div_op * e2_hat, s=(nx, ny), dim=(-2, -1))
        nl_hess = nl_hess_flat.reshape(bs, nt_rec, ja, nx, ny).permute(0, 2, 3, 4, 1)
        eta_nn_hess = torch.trapezoid(-(nl_hess * z_act).sum(dim=1).mean(dim=(1, 2)), t_rec, dim=-1)
    else:
        eta_nn = torch.zeros(bs, device=device, dtype=dtype)
        eta_nn_quad = torch.zeros(bs, device=device, dtype=dtype)
        eta_nn_hess = torch.zeros(bs, device=device, dtype=dtype)

    # Active-mode nonlinear back-reaction from omitted shells
    pad = (0,) * (kx * (kt_ref - kt_act))
    act_all_ids = torch.tensor(
        [idx_ref.index_to_id[a + pad] for a in idx_act.indices],
        device=device,
        dtype=torch.long,
    )
    nl_base = _compute_2d_burgers_nl_act(u_emb, triple_ref, act_all_ids, div_op, dealias, nx, ny)
    fb: Dict[str, torch.Tensor] = {}
    for sname in ("Kt", "P", "corner", "shell"):
        smask = parts[sname].to(device)
        if smask.any():
            u_plus = u_emb.clone()
            u_plus[:, smask] = e_shell[:, smask]
            delta_nl = (
                _compute_2d_burgers_nl_act(u_plus, triple_ref, act_all_ids, div_op, dealias, nx, ny)
                - nl_base
            )
            integrand = -(delta_nl * z_act).sum(dim=1).mean(dim=(1, 2))
            fb[sname] = torch.trapezoid(integrand, t_rec, dim=-1)
        else:
            fb[sname] = torch.zeros(bs, device=device, dtype=dtype)

    eta_nn_v2_ic = eta_nn + eta_nn_quad + eta_nn_hess
    eta_nn_ho_ic = eta_nn_quad + eta_nn_hess
    rho_lin_ic = eta_nn_ho_ic.abs() / (eta_nn.abs() + eta_nn_ho_ic.abs() + 1.0e-12)
    eta_kt_net_ic = eta_kt + fb["Kt"]
    eta_p_net_ic = eta_p + fb["P"]
    eta_corner_net_ic = eta_corner + fb["corner"]
    eta_total_net_ic = eta_nn + eta_kt + eta_p + eta_corner + fb["shell"]
    eta_total_net_v2_ic = eta_nn_v2_ic + eta_kt_net_ic + eta_p_net_ic + eta_corner_net_ic

    eta_nn_m = float(eta_nn.mean().item())
    eta_nn_q_m = float(eta_nn_quad.mean().item())
    eta_nn_h_m = float(eta_nn_hess.mean().item())
    eta_nn_net_m = float(eta_nn_v2_ic.mean().item())
    rho_lin = abs(eta_nn_q_m + eta_nn_h_m) / (abs(eta_nn_m) + abs(eta_nn_q_m + eta_nn_h_m) + 1.0e-12)
    ekt_dir = float(eta_kt.mean().item())
    ep_dir = float(eta_p.mean().item())
    ecorn_dir = float(eta_corner.mean().item())
    ekt_net = float(eta_kt_net_ic.mean().item())
    ep_net = float(eta_p_net_ic.mean().item())
    ecorn_net = float(eta_corner_net_ic.mean().item())
    efb_tot = float(fb["shell"].mean().item())

    return {
        "eta_NN_adj": eta_nn_m,
        "eta_NN_quad": eta_nn_q_m,
        "eta_NN_hess": eta_nn_h_m,
        "eta_NN_net": eta_nn_net_m,
        "eta_NN_net_abs_mean": float(eta_nn_v2_ic.abs().mean().item()),
        "rho_lin": rho_lin,
        "rho_lin_ic_mean": float(rho_lin_ic.mean().item()),
        "eta_Kt_direct": ekt_dir,
        "eta_P_direct": ep_dir,
        "eta_corner_direct": ecorn_dir,
        "eta_Kt_net": ekt_net,
        "eta_P_net": ep_net,
        "eta_corner_net": ecorn_net,
        "eta_fb_total": efb_tot,
        "eta_total_direct": eta_nn_m + ekt_dir + ep_dir + ecorn_dir,
        "eta_total_net": float(eta_total_net_ic.mean().item()),
        "eta_total_net_v2": float(eta_total_net_v2_ic.mean().item()),
        "recommended_axis_v1": recommend_refinement_axis(eta_nn_m, ekt_net, ep_net),
        "recommended_axis": recommend_refinement_axis(eta_nn_net_m, ekt_net, ep_net),
        "eta_NN_adj_ic": [float(v) for v in eta_nn.detach().cpu().tolist()],
        "eta_NN_net_ic": [float(v) for v in eta_nn_v2_ic.detach().cpu().tolist()],
        "eta_Kt_net_ic": [float(v) for v in eta_kt_net_ic.detach().cpu().tolist()],
        "eta_P_net_ic": [float(v) for v in eta_p_net_ic.detach().cpu().tolist()],
        "eta_corner_net_ic": [float(v) for v in eta_corner_net_ic.detach().cpu().tolist()],
        "eta_total_net_ic": [float(v) for v in eta_total_net_ic.detach().cpu().tolist()],
        "eta_total_net_v2_ic": [float(v) for v in eta_total_net_v2_ic.detach().cpu().tolist()],
        "rho_lin_ic": [float(v) for v in rho_lin_ic.detach().cpu().tolist()],
    }
