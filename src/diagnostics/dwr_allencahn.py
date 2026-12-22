"""Allen-Cahn Classical WCE, Monte Carlo, and 3-Way Hybrid DWR Estimator (Theorem 2)."""

from __future__ import annotations

import math
from typing import Callable, Dict, List

import torch

from src.diagnostics.dwr_wce import (
    _eval_shell_qois,
    _interp_time,
    compute_top20_grad_mask,
    embed_active_state_into_ref,
    fast_wick_triple_product,
    partition_truncation_shells,
    recommend_refinement_axis,
)
from src.wce.multi_index import MultiIndexSet
from src.wce.spacetime_basis import eval_spatial_fourier_basis, eval_spacetime_basis
from src.wce.wick_hermite import WickTripleProduct


def solve_classical_wce_allencahn(
    u0_batch: torch.Tensor,
    eps: float | torch.Tensor,
    sigma: float | torch.Tensor,
    index_set: MultiIndexSet,
    triple_product: WickTripleProduct | None = None,
    kx: int = 3,
    kt: int = 5,
    dt: float = 4.0e-3,
    t_max: float = 1.0,
    t_record: torch.Tensor | None = None,
) -> torch.Tensor:
    """Heun + spectral diffusion Classical WCE Allen-Cahn solver supporting P=1, P>=2, and batched (eps, sigma)."""
    bs, n_x = u0_batch.shape
    device = u0_batch.device
    j_modes = index_set.num_indices
    n_steps = int(round(t_max / dt))
    if index_set.p >= 2 and triple_product is None:
        triple_product = WickTripleProduct(index_set).to(device)

    x_grid = torch.linspace(0.0, 1.0, n_x + 1, device=device)[:-1]
    t_all = torch.linspace(0.0, t_max, n_steps + 1, device=device)
    psi_all = eval_spacetime_basis(x_grid, t_all, kx, kt, t_max=t_max)

    freqs = torch.fft.rfftfreq(n_x, d=1.0 / n_x, device=device)
    omega = 2.0 * math.pi * freqs
    if isinstance(eps, torch.Tensor):
        if eps.numel() == 1:
            eps_s = float(eps.item())
            exp_full = torch.exp(-(eps_s ** 2) * (omega ** 2) * dt)
        else:
            eps_v = eps.to(device=device, dtype=u0_batch.dtype).view(bs, 1, 1)
            exp_full = torch.exp(-(eps_v ** 2) * (omega.view(1, 1, -1) ** 2) * dt)
    else:
        exp_full = torch.exp(-(float(eps) ** 2) * (omega ** 2) * dt)

    tgt = index_set.coupling_target.to(device)
    src = index_set.coupling_source.to(device)
    mode = index_set.coupling_mode.to(device)
    weight = index_set.coupling_weight.to(device).view(1, -1, 1, 1)
    if isinstance(sigma, torch.Tensor):
        if sigma.numel() == 1:
            psi_weighted = float(sigma.item()) * weight * psi_all[mode].unsqueeze(0)
            sigma_v: torch.Tensor | None = None
        else:
            psi_weighted = weight * psi_all[mode].unsqueeze(0)
            sigma_v = sigma.to(device=device, dtype=u0_batch.dtype).view(bs, 1, 1)
    else:
        psi_weighted = float(sigma) * weight * psi_all[mode].unsqueeze(0)
        sigma_v = None

    def _cubic(u_s: torch.Tensor) -> torch.Tensor:
        if index_set.p <= 1:
            u0 = u_s[:, :1]
            u1 = u_s[:, 1:]
            c0 = u0 ** 3 + 3.0 * u0 * (u1 ** 2).sum(dim=1, keepdim=True)
            c1 = 3.0 * (u0 ** 2) * u1
            return torch.cat([c0, c1], dim=1) if j_modes > 1 else c0
        assert triple_product is not None
        u2 = fast_wick_triple_product(u_s, u_s, triple_product)
        return fast_wick_triple_product(u_s, u2, triple_product)

    u = torch.zeros((bs, j_modes, n_x), device=device, dtype=u0_batch.dtype)
    u[:, 0, :] = u0_batch

    rec_map: Dict[int, List[int]] = {}
    u_rec: torch.Tensor | None = None
    if t_record is not None:
        u_rec = torch.zeros((bs, j_modes, n_x, int(t_record.numel())), device=device, dtype=u.dtype)
        for out_idx, tv in enumerate(t_record.detach().cpu().tolist()):
            rec_map.setdefault(int(round(float(tv) / dt)), []).append(out_idx)
        for out_idx in rec_map.get(0, []):
            u_rec[:, :, :, out_idx] = u

    for step in range(n_steps):
        k1 = u - _cubic(u)
        if tgt.numel() > 0:
            inc1 = u[:, src] * psi_weighted[:, :, :, step]
            if sigma_v is not None:
                inc1 = inc1 * sigma_v
            k1.index_add_(1, tgt, inc1)

        u_stage = torch.fft.irfft(torch.fft.rfft(u + dt * k1, dim=-1) * exp_full, n=n_x, dim=-1)
        k2 = u_stage - _cubic(u_stage)
        if tgt.numel() > 0:
            inc2 = u_stage[:, src] * psi_weighted[:, :, :, step + 1]
            if sigma_v is not None:
                inc2 = inc2 * sigma_v
            k2.index_add_(1, tgt, inc2)

        u_det_diff = torch.fft.irfft(
            torch.fft.rfft(u + 0.5 * dt * k1, dim=-1) * exp_full, n=n_x, dim=-1
        )
        u = u_det_diff + 0.5 * dt * k2

        if u_rec is not None:
            for out_idx in rec_map.get(step + 1, []):
                u_rec[:, :, :, out_idx] = u

    return u_rec if u_rec is not None else u


def solve_mc_allencahn(
    u0: torch.Tensor,
    eps: float,
    sigma: float,
    n_mc: int = 500,
    kx: int = 3,
    dt: float = 4.0e-3,
    t_max: float = 1.0,
    seed: int = 42,
) -> torch.Tensor:
    """Vectorized exponential-splitting Ito Monte Carlo solver returning (n_mc, Nx) at t=t_max."""
    device = u0.device
    n_x = u0.numel()
    n_steps = int(round(t_max / dt))

    x_grid = torch.linspace(0.0, 1.0, n_x + 1, device=device)[:-1]
    e_x = eval_spatial_fourier_basis(x_grid, kx, domain_length=1.0)  # (Nx, Kx)
    freqs = torch.fft.rfftfreq(n_x, d=1.0 / n_x, device=device)
    omega = (2.0 * math.pi * freqs).unsqueeze(0)
    diff_decay = torch.exp(-(eps ** 2) * (omega ** 2) * dt)

    gen = torch.Generator(device=device).manual_seed(seed)
    sqrt_dt = math.sqrt(dt)
    u = u0.unsqueeze(0).expand(n_mc, n_x).clone()

    for _step in range(n_steps):
        k1 = u - u ** 3
        u_mid = u + dt * k1
        k2 = u_mid - u_mid ** 3
        u_react = u + 0.5 * dt * (k1 + k2)
        u_det = torch.fft.irfft(torch.fft.rfft(u_react, dim=-1) * diff_decay, n=n_x, dim=-1)

        dW_modes = torch.randn((n_mc, kx), device=device, generator=gen, dtype=u.dtype) * sqrt_dt
        dW_x = dW_modes @ e_x.t()
        var_rate = (e_x ** 2).sum(dim=-1).unsqueeze(0)
        u = u_det * torch.exp(sigma * dW_x - 0.5 * (sigma ** 2) * var_rate * dt)
    return u


def _allencahn_p1_jvp(u_s: torch.Tensor, v_s: torch.Tensor) -> torch.Tensor:
    """Exact self-adjoint Frechet derivative of P=1 Allen-Cahn cubic (c0 = u0^3 + 3*u0*v1, c1 = 3*u0^2*u1)."""
    u0, u1 = u_s[:, :1], u_s[:, 1:]
    v0, v1 = v_s[:, :1], v_s[:, 1:]
    if u1.shape[1] == 0:
        return 3.0 * (u0 ** 2) * v0
    var1 = (u1 ** 2).sum(dim=1, keepdim=True)
    uv1 = (u1 * v1).sum(dim=1, keepdim=True)
    d0 = 3.0 * (u0 ** 2 + var1) * v0 + 6.0 * u0 * uv1
    d1 = 6.0 * u0 * u1 * v0 + 3.0 * (u0 ** 2) * v1
    return torch.cat([d0, d1], dim=1)


def _allencahn_p1_hess(u_s: torch.Tensor, v_s: torch.Tensor) -> torch.Tensor:
    """Exact 0.5 * D^2 N_{P=1}(u)[v, v] for P=1 Allen-Cahn cubic."""
    u0, u1 = u_s[:, :1], u_s[:, 1:]
    v0, v1 = v_s[:, :1], v_s[:, 1:]
    if u1.shape[1] == 0:
        return 3.0 * u0 * (v0 ** 2)
    vv1 = (v1 ** 2).sum(dim=1, keepdim=True)
    uv1 = (u1 * v1).sum(dim=1, keepdim=True)
    h0 = 3.0 * u0 * (v0 ** 2 + vv1) + 6.0 * v0 * uv1
    h1 = 3.0 * u1 * (v0 ** 2) + 6.0 * u0 * v0 * v1
    return torch.cat([h0, h1], dim=1)


def solve_active_adjoint_allencahn(
    u_act: torch.Tensor,
    idx_act: MultiIndexSet,
    triple_act: WickTripleProduct,
    kx: int,
    kt_act: int,
    t_rec: torch.Tensor,
    loc_mask: torch.Tensor,
    eps: float,
    sigma: float,
    qname: str,
    dt: float = 4.0e-3,
    custom_z_T: torch.Tensor | None = None,
) -> torch.Tensor:
    """Solve backward linearized adjoint z_act on J_act for Allen-Cahn QoI or custom terminal adjoint."""
    bs, j_act, nx, nt_rec = u_act.shape
    device = u_act.device
    n_steps = int(round(1.0 / dt))
    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_all = torch.linspace(0.0, 1.0, n_steps + 1, device=device)
    psi_all = eval_spacetime_basis(x_grid, t_all, kx, kt_act, t_max=1.0)

    freqs = torch.fft.rfftfreq(nx, d=1.0 / nx, device=device)
    omega = 2.0 * math.pi * freqs
    exp_full = torch.exp(-(eps ** 2) * (omega ** 2) * dt)

    tgt = idx_act.coupling_target.to(device)
    src = idx_act.coupling_source.to(device)
    mode = idx_act.coupling_mode.to(device)
    weight = idx_act.coupling_weight.to(device).view(1, -1, 1, 1)
    psi_w = sigma * weight * psi_all[mode].unsqueeze(0)

    uc2_rec = None
    if idx_act.p >= 2:
        uc_flat = u_act.permute(0, 3, 1, 2).reshape(bs * nt_rec, j_act, nx)
        uc2_rec = fast_wick_triple_product(uc_flat, uc_flat, triple_act).reshape(
            bs, nt_rec, j_act, nx
        ).permute(0, 2, 3, 1)

    z = torch.zeros((bs, j_act, nx), device=device, dtype=u_act.dtype)
    if custom_z_T is not None:
        z = custom_z_T.to(device=device, dtype=u_act.dtype).clone()
    elif qname == "Q_T":
        z[:, 1:] = 2.0 * u_act[:, 1:, :, -1]

    z_rec = torch.zeros((bs, j_act, nx, nt_rec), device=device, dtype=u_act.dtype)
    rec_map = {int(round(float(tv) / dt)): oi for oi, tv in enumerate(t_rec.tolist())}
    if n_steps in rec_map:
        z_rec[:, :, :, rec_map[n_steps]] = z

    def _adj_rhs(st_t_idx: int, t_val: float, z_cur: torch.Tensor) -> torch.Tensor:
        uc_t = _interp_time(u_act, t_rec, t_val)
        if idx_act.p <= 1:
            rhs = z_cur - _allencahn_p1_jvp(uc_t, z_cur)
        else:
            assert uc2_rec is not None
            uc2_t = _interp_time(uc2_rec, t_rec, t_val)
            # Exact Frechet adjoint of C_{P,P}(u) = Pi(u * Pi(u^2))
            term1 = fast_wick_triple_product(uc2_t, z_cur, triple_act)
            uz = fast_wick_triple_product(uc_t, z_cur, triple_act)
            term2 = 2.0 * fast_wick_triple_product(uc_t, uz, triple_act)
            rhs = z_cur - term1 - term2
        if tgt.numel() > 0:
            rhs.index_add_(1, src, z_cur[:, tgt] * psi_w[:, :, :, st_t_idx])
        if custom_z_T is None:
            if qname == "Q_st":
                rhs[:, 1:] += 2.0 * uc_t[:, 1:]
            elif qname == "Q_loc":
                lm_t = _interp_time(loc_mask, t_rec, t_val).unsqueeze(1)
                rhs[:, 1:] += 2.0 * lm_t * uc_t[:, 1:]
        return rhs

    for tau_step in range(n_steps):
        st_t0 = n_steps - tau_step
        st_t1 = st_t0 - 1
        t0, t1 = st_t0 * dt, st_t1 * dt
        k1 = _adj_rhs(st_t0, t0, z)
        z_stage = torch.fft.irfft(torch.fft.rfft(z + dt * k1, dim=-1) * exp_full, n=nx, dim=-1)
        k2 = _adj_rhs(st_t1, t1, z_stage)
        z_diff = torch.fft.irfft(
            torch.fft.rfft(z + 0.5 * dt * k1, dim=-1) * exp_full, n=nx, dim=-1
        )
        z = z_diff + 0.5 * dt * k2
        if st_t1 in rec_map:
            z_rec[:, :, :, rec_map[st_t1]] = z
    return z_rec


def solve_tangent_shell_allencahn(
    u_act_emb: torch.Tensor,
    idx_ref: MultiIndexSet,
    parts: Dict[str, torch.Tensor],
    kx: int,
    kt_ref: int,
    t_rec: torch.Tensor,
    eps: float,
    sigma: float,
    triple_ref: WickTripleProduct,
    dt: float = 4.0e-3,
) -> torch.Tensor:
    """Solve decoupled lower-triangular tangent PDE on omitted Allen-Cahn shells."""
    bs, j_ref, nx, nt_rec = u_act_emb.shape
    device = u_act_emb.device
    shell_mask = parts["shell"].to(device)
    ord1_shell = shell_mask & (idx_ref.orders.to(device) == 1)
    ord2_shell = shell_mask & (idx_ref.orders.to(device) == 2)

    n_steps = int(round(1.0 / dt))
    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_all = torch.linspace(0.0, 1.0, n_steps + 1, device=device)
    psi_all = eval_spacetime_basis(x_grid, t_all, kx, kt_ref, t_max=1.0)

    freqs = torch.fft.rfftfreq(nx, d=1.0 / nx, device=device)
    omega = 2.0 * math.pi * freqs
    exp_full = torch.exp(-(eps ** 2) * (omega ** 2) * dt)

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
        out_rec = torch.zeros((bs, ids.numel(), nx, nt_rec), device=device, dtype=u_act_emb.dtype)
        if ids.numel() == 0:
            return out_rec

        sf_flat = source_field_rec.permute(0, 3, 1, 2).reshape(bs * nt_rec, j_ref, nx)
        sf2 = fast_wick_triple_product(sf_flat, sf_flat, triple_ref)
        nl_rec = -fast_wick_triple_product(sf_flat, sf2, triple_ref).reshape(
            bs, nt_rec, j_ref, nx
        ).permute(0, 2, 3, 1)[:, ids]

        in_ids_map = torch.full((j_ref,), -1, dtype=torch.long, device=device)
        in_ids_map[ids] = torch.arange(ids.numel(), device=device)
        e_mask = in_ids_map[tgt] >= 0
        e_tgt_local = in_ids_map[tgt[e_mask]]
        e_src = src[e_mask]
        e_psi = psi_weighted[:, e_mask]
        ac_var1_rec = (source_field_rec[:, idx_ref.orders.to(device) == 1] ** 2).sum(dim=1)

        e_state = torch.zeros((bs, ids.numel(), nx), device=device, dtype=u_act_emb.dtype)
        for oi in rec_map.get(0, []):
            out_rec[:, :, :, oi] = e_state

        def _rhs(st_idx: int, tv: float, state: torch.Tensor) -> torch.Tensor:
            u0_t = _interp_time(u_base, t_rec, tv).unsqueeze(1)
            v1_t = _interp_time(ac_var1_rec, t_rec, tv).unsqueeze(1)
            nl_t = _interp_time(nl_rec, t_rec, tv)
            rhs_val = (1.0 - 3.0 * (u0_t ** 2 + v1_t)) * state + nl_t
            if e_tgt_local.numel() > 0:
                sr_t = _interp_time(source_field_rec, t_rec, tv)
                rhs_val.index_add_(1, e_tgt_local, sr_t[:, e_src] * e_psi[:, :, :, st_idx])
            return rhs_val

        for step in range(n_steps):
            t0, t1 = step * dt, (step + 1) * dt
            k1 = _rhs(step, t0, e_state)
            stage = torch.fft.irfft(torch.fft.rfft(e_state + dt * k1, dim=-1) * exp_full, n=nx, dim=-1)
            k2 = _rhs(step + 1, t1, stage)
            e_diff = torch.fft.irfft(
                torch.fft.rfft(e_state + 0.5 * dt * k1, dim=-1) * exp_full, n=nx, dim=-1
            )
            e_state = e_diff + 0.5 * dt * k2
            for oi in rec_map.get(step + 1, []):
                out_rec[:, :, :, oi] = e_state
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


def solve_active_tangent_allencahn(
    u_act: torch.Tensor,
    res_act: torch.Tensor,
    u0_col: torch.Tensor,
    idx_act: MultiIndexSet,
    triple_act: WickTripleProduct,
    kx: int,
    kt_act: int,
    t_rec: torch.Tensor,
    eps: float,
    sigma: float,
    dt: float = 4.0e-3,
) -> torch.Tensor:
    """Solve forward linearized active-subspace tangent PDE for Allen-Cahn neural error."""
    bs, j_act, nx, nt_rec = u_act.shape
    device = u_act.device
    n_steps = int(round(1.0 / dt))
    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_all = torch.linspace(0.0, 1.0, n_steps + 1, device=device)
    psi_all = eval_spacetime_basis(x_grid, t_all, kx, kt_act, t_max=1.0)

    freqs = torch.fft.rfftfreq(nx, d=1.0 / nx, device=device)
    omega = 2.0 * math.pi * freqs
    exp_full = torch.exp(-(eps ** 2) * (omega ** 2) * dt)

    tgt = idx_act.coupling_target.to(device)
    src = idx_act.coupling_source.to(device)
    mode = idx_act.coupling_mode.to(device)
    weight = idx_act.coupling_weight.to(device).view(1, -1, 1, 1)
    psi_w = sigma * weight * psi_all[mode].unsqueeze(0)

    uc2_rec = None
    if idx_act.p >= 2:
        uc_flat = u_act.permute(0, 3, 1, 2).reshape(bs * nt_rec, j_act, nx)
        uc2_rec = fast_wick_triple_product(uc_flat, uc_flat, triple_act).reshape(
            bs, nt_rec, j_act, nx
        ).permute(0, 2, 3, 1)

    e_state = torch.zeros((bs, j_act, nx), device=device, dtype=u_act.dtype)
    e_state[:, 0] = u0_col - u_act[:, 0, :, 0]
    if j_act > 1:
        e_state[:, 1:] = -u_act[:, 1:, :, 0]

    rec_map: Dict[int, List[int]] = {}
    for oi, tv in enumerate(t_rec.tolist()):
        rec_map.setdefault(int(round(float(tv) / dt)), []).append(oi)
    out_rec = torch.zeros((bs, j_act, nx, nt_rec), device=device, dtype=u_act.dtype)
    for oi in rec_map.get(0, []):
        out_rec[:, :, :, oi] = e_state

    def _rhs(st_idx: int, tv: float, state: torch.Tensor) -> torch.Tensor:
        uc_t = _interp_time(u_act, t_rec, tv)
        r_t = _interp_time(res_act, t_rec, tv)
        if idx_act.p <= 1:
            rhs_val = state - _allencahn_p1_jvp(uc_t, state) - r_t
        else:
            assert uc2_rec is not None
            uc2_t = _interp_time(uc2_rec, t_rec, tv)
            # Exact Frechet derivative of C_{P,P}(u) = Pi(u * Pi(u^2))
            term1 = fast_wick_triple_product(uc2_t, state, triple_act)
            uv = fast_wick_triple_product(uc_t, state, triple_act)
            term2 = 2.0 * fast_wick_triple_product(uc_t, uv, triple_act)
            rhs_val = state - term1 - term2 - r_t
        if tgt.numel() > 0:
            rhs_val.index_add_(1, tgt, state[:, src] * psi_w[:, :, :, st_idx])
        return rhs_val

    for step in range(n_steps):
        t0, t1 = step * dt, (step + 1) * dt
        k1 = _rhs(step, t0, e_state)
        stage = torch.fft.irfft(torch.fft.rfft(e_state + dt * k1, dim=-1) * exp_full, n=nx, dim=-1)
        k2 = _rhs(step + 1, t1, stage)
        e_diff = torch.fft.irfft(
            torch.fft.rfft(e_state + 0.5 * dt * k1, dim=-1) * exp_full, n=nx, dim=-1
        )
        e_state = e_diff + 0.5 * dt * k2
        for oi in rec_map.get(step + 1, []):
            out_rec[:, :, :, oi] = e_state
    return out_rec


def _compute_allencahn_nl_act(
    u_state_rec: torch.Tensor,
    triple_ref: WickTripleProduct,
    act_all_ids: torch.Tensor,
) -> torch.Tensor:
    bs, j_ref, nx, nt_rec = u_state_rec.shape
    flat = u_state_rec.permute(0, 3, 1, 2).reshape(bs * nt_rec, j_ref, nx)
    u2 = fast_wick_triple_product(flat, flat, triple_ref)
    u3 = fast_wick_triple_product(flat, u2, triple_ref)
    return u3.reshape(bs, nt_rec, j_ref, nx).permute(0, 2, 3, 1)[:, act_all_ids]


def estimate_3way_dwr_allencahn(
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
    eps: float,
    sigma: float,
    qname: str = "Q_st",
    loc_mask: torch.Tensor | None = None,
    dt: float = 4.0e-3,
    triple_act: WickTripleProduct | None = None,
    triple_ref: WickTripleProduct | None = None,
) -> Dict[str, object]:
    """Compute 3-way Allen-Cahn DWR decomposition (eta_NN, eta_Kt_net, eta_P_net, axis)."""
    device = u_act.device
    if triple_act is None:
        triple_act = WickTripleProduct(idx_act).to(device)
    if triple_ref is None:
        triple_ref = WickTripleProduct(idx_ref).to(device)
    if loc_mask is None:
        loc_mask = compute_top20_grad_mask(u_act[:, 0])

    parts = partition_truncation_shells(idx_ref, kx, kt_act, p_act)
    u_emb = embed_active_state_into_ref(u_act, idx_act, idx_ref, kx, kt_act, kt_ref)

    e_shell = solve_tangent_shell_allencahn(
        u_act_emb=u_emb,
        idx_ref=idx_ref,
        parts=parts,
        kx=kx,
        kt_ref=kt_ref,
        t_rec=t_rec,
        eps=eps,
        sigma=sigma,
        triple_ref=triple_ref,
        dt=dt,
    )
    eta_kt = _eval_shell_qois(e_shell[:, parts["Kt"].to(device)], t_rec, loc_mask)[qname]
    eta_p = _eval_shell_qois(e_shell[:, parts["P"].to(device)], t_rec, loc_mask)[qname]
    eta_corner = _eval_shell_qois(e_shell[:, parts["corner"].to(device)], t_rec, loc_mask)[qname]

    z_act = solve_active_adjoint_allencahn(
        u_act=u_act,
        idx_act=idx_act,
        triple_act=triple_act,
        kx=kx,
        kt_act=kt_act,
        t_rec=t_rec,
        loc_mask=loc_mask,
        eps=eps,
        sigma=sigma,
        qname=qname,
        dt=dt,
    )

    if res_act is not None:
        integrand_nn = -(res_act * z_act).sum(dim=1).mean(dim=1)
        eta_pde = torch.trapezoid(integrand_nn, t_rec, dim=1)
        eta_ic = ((u0_col - u_act[:, 0, :, 0]) * z_act[:, 0, :, 0]).mean(dim=1)
        if u_act.shape[1] > 1:
            eta_ic = eta_ic + ((-u_act[:, 1:, :, 0]) * z_act[:, 1:, :, 0]).sum(dim=1).mean(dim=1)
        eta_nn = eta_pde + eta_ic
        e_nn_tan = solve_active_tangent_allencahn(
            u_act=u_act,
            res_act=res_act,
            u0_col=u0_col,
            idx_act=idx_act,
            triple_act=triple_act,
            kx=kx,
            kt_act=kt_act,
            t_rec=t_rec,
            eps=eps,
            sigma=sigma,
            dt=dt,
        )
        eta_nn_quad = _eval_shell_qois(e_nn_tan[:, 1:], t_rec, loc_mask)[qname]
        # Free O(||e_NN||^2) PDE-Hessian contraction: 0.5 * D^2 N_act(u)[e_tan, e_tan]
        bs, ja, nx, nt_rec = e_nn_tan.shape
        u_flat = u_act.permute(0, 3, 1, 2).reshape(bs * nt_rec, ja, nx)
        v_flat = e_nn_tan.permute(0, 3, 1, 2).reshape(bs * nt_rec, ja, nx)
        if idx_act.p <= 1:
            nl_hess_flat = _allencahn_p1_hess(u_flat, v_flat)
        else:
            vv = fast_wick_triple_product(v_flat, v_flat, triple_act)
            uv = fast_wick_triple_product(u_flat, v_flat, triple_act)
            nl_hess_flat = (
                fast_wick_triple_product(u_flat, vv, triple_act)
                + 2.0 * fast_wick_triple_product(v_flat, uv, triple_act)
            )
        nl_hess = nl_hess_flat.reshape(bs, nt_rec, ja, nx).permute(0, 2, 3, 1)
        eta_nn_hess = torch.trapezoid(-(nl_hess * z_act).sum(dim=1).mean(dim=1), t_rec, dim=1)
    else:
        eta_nn = torch.zeros(u_act.shape[0], device=device, dtype=u_act.dtype)
        eta_nn_quad = torch.zeros(u_act.shape[0], device=device, dtype=u_act.dtype)
        eta_nn_hess = torch.zeros(u_act.shape[0], device=device, dtype=u_act.dtype)

    pad = (0,) * (kx * (kt_ref - kt_act))
    act_all_ids = torch.tensor(
        [idx_ref.index_to_id[a + pad] for a in idx_act.indices],
        device=device,
        dtype=torch.long,
    )
    nl_base = _compute_allencahn_nl_act(u_emb, triple_ref, act_all_ids)
    if idx_act.p <= 1 and idx_ref.p >= 2:
        u0_a = u_act[:, :1]
        u1_a = u_act[:, 1:]
        c0_a = u0_a ** 3 + 3.0 * u0_a * (u1_a ** 2).sum(dim=1, keepdim=True)
        c1_a = 3.0 * (u0_a ** 2) * u1_a
        nl_act_base = torch.cat([c0_a, c1_a], dim=1) if u_act.shape[1] > 1 else c0_a
    else:
        nl_act_base = nl_base
    fb = {}
    for sname in ("Kt", "P", "corner", "shell"):
        smask = parts[sname].to(device)
        use_model_disc = idx_act.p <= 1 and idx_ref.p >= 2 and sname in ("P", "shell")
        if smask.any() or use_model_disc:
            u_plus = u_emb.clone()
            if smask.any():
                u_plus[:, smask] = e_shell[:, smask]
            base_nl = nl_act_base if use_model_disc else nl_base
            delta_nl = _compute_allencahn_nl_act(u_plus, triple_ref, act_all_ids) - base_nl
            integrand = -(delta_nl * z_act).sum(dim=1).mean(dim=1)
            fb[sname] = torch.trapezoid(integrand, t_rec, dim=1)
        else:
            fb[sname] = torch.zeros(u_act.shape[0], device=device, dtype=u_act.dtype)

    eta_nn_v2_ic = eta_nn + eta_nn_quad + eta_nn_hess
    eta_nn_ho_ic = eta_nn_quad + eta_nn_hess
    rho_lin_ic = eta_nn_ho_ic.abs() / (eta_nn.abs() + eta_nn_ho_ic.abs() + 1.0e-12)

    eta_nn_m = float(eta_nn.mean().item())
    eta_nn_q_m = float(eta_nn_quad.mean().item())
    eta_nn_h_m = float(eta_nn_hess.mean().item())
    eta_nn_net_m = float(eta_nn_v2_ic.mean().item())
    eta_nn_net_abs_m = float(eta_nn_v2_ic.abs().mean().item())
    rho_lin = abs(eta_nn_q_m + eta_nn_h_m) / (abs(eta_nn_m) + abs(eta_nn_q_m + eta_nn_h_m) + 1.0e-12)
    rho_lin_ic_m = float(rho_lin_ic.mean().item())
    ekt_dir = float(eta_kt.mean().item())
    ep_dir = float(eta_p.mean().item())
    ecorn_dir = float(eta_corner.mean().item())
    fb_kt_m = float(fb["Kt"].mean().item())
    fb_p_m = float(fb["P"].mean().item())
    fb_corn_m = float(fb["corner"].mean().item())
    ekt_net = float((eta_kt + fb["Kt"]).mean().item())
    ep_net = float((eta_p + fb["P"]).mean().item())
    ecorn_net = float((eta_corner + fb["corner"]).mean().item())
    efb_tot = float(fb["shell"].mean().item())
    delta_k = 1.0e-12
    kappa_kt = (abs(ekt_dir) + abs(fb_kt_m)) / (abs(ekt_net) + delta_k)
    kappa_p = (abs(ep_dir) + abs(fb_p_m)) / (abs(ep_net) + delta_k)
    kappa_corn = (abs(ecorn_dir) + abs(fb_corn_m)) / (abs(ecorn_net) + delta_k)
    dir_sum = ekt_dir + ep_dir + ecorn_dir
    kappa_shell = (abs(dir_sum) + abs(efb_tot)) / (abs(dir_sum + efb_tot) + delta_k)
    etot_dir = eta_nn_m + dir_sum
    etot_net = eta_nn_m + dir_sum + efb_tot
    etot_net_v2 = eta_nn_net_m + ekt_net + ep_net + ecorn_net
    etot_net_joint = eta_nn_net_m + dir_sum + efb_tot
    inter_shell_fb_gap = efb_tot - (fb_kt_m + fb_p_m + fb_corn_m)

    return {
        "eta_NN_adj": eta_nn_m,
        "eta_NN_quad": eta_nn_q_m,
        "eta_NN_hess": eta_nn_h_m,
        "eta_NN_net": eta_nn_net_m,
        "eta_NN_net_abs_mean": eta_nn_net_abs_m,
        "rho_lin": rho_lin,
        "rho_lin_ic_mean": rho_lin_ic_m,
        "eta_Kt_direct": ekt_dir,
        "eta_P_direct": ep_dir,
        "eta_corner_direct": ecorn_dir,
        "eta_Kt_fb": fb_kt_m,
        "eta_P_fb": fb_p_m,
        "eta_corner_fb": fb_corn_m,
        "eta_Kt_net": ekt_net,
        "eta_P_net": ep_net,
        "eta_corner_net": ecorn_net,
        "eta_fb_total": efb_tot,
        "kappa_Kt": kappa_kt,
        "kappa_P": kappa_p,
        "kappa_corner": kappa_corn,
        "kappa_shell": kappa_shell,
        "inter_shell_fb_gap": inter_shell_fb_gap,
        "eta_total_direct": etot_dir,
        "eta_total_net": etot_net,
        "eta_total_net_v2": etot_net_v2,
        "eta_total_net_joint": etot_net_joint,
        "recommended_axis_v1": recommend_refinement_axis(eta_nn_m, ekt_net, ep_net),
        "recommended_axis": recommend_refinement_axis(eta_nn_net_m, ekt_net, ep_net),
    }


def estimate_ouu_risk_dwr_allencahn(
    u_act: torch.Tensor,
    res_act: torch.Tensor,
    u0_col: torch.Tensor,
    u_tar: torch.Tensor,
    idx_act: MultiIndexSet,
    kx: int,
    kt_act: int,
    t_rec: torch.Tensor,
    eps: float,
    sigma: float,
    beta_risk: float,
    triple_act: WickTripleProduct | None = None,
    eps_sd: float = 1.0e-12,
    dt: float = 4.0e-3,
    var_q2_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> Dict[str, object]:
    """First-order DWR estimate of neural OUU risk error delta R = R(u_ref) - R(u_act).

    Supports arbitrary differentiable `var_q2_fn(u_T)` returning exact `(B,)` WCE variance of
    `Q_2 = ||u(., T)||_{L^2}^2`, automatically propagating both quadratic `E[Q_1]` and quartic
    `Var[Q_2]` sensitivities into the linearized Allen-Cahn adjoint terminal condition.
    """
    device = u_act.device
    if triple_act is None:
        triple_act = WickTripleProduct(idx_act).to(device)
    nx = u_act.shape[2]
    u_tar_b = u_tar.unsqueeze(0) if u_tar.dim() == 1 else u_tar
    u_T_var = u_act[:, :, :, -1].detach().clone().requires_grad_(True)
    diff0 = u_T_var[:, 0, :] - u_tar_b
    e_q1 = (diff0 ** 2).mean(dim=-1)
    if u_T_var.shape[1] > 1:
        e_q1 = e_q1 + (u_T_var[:, 1:, :] ** 2).sum(dim=1).mean(dim=-1)
    if var_q2_fn is not None:
        var_q2 = var_q2_fn(u_T_var)
    elif u_T_var.shape[1] > 1:
        # Exact Wick chaos projection of Q_2 = int u^2 dx using triple_act
        u2_T = fast_wick_triple_product(u_T_var, u_T_var, triple_act)
        q2_modes = u2_T.mean(dim=-1)  # (B, J)
        var_q2 = (q2_modes[:, 1:] ** 2).sum(dim=-1)
    else:
        var_q2 = torch.zeros_like(e_q1)

    risk_b = e_q1 + beta_risk * torch.sqrt(var_q2 + eps_sd)
    grad_uT = torch.autograd.grad(risk_b.sum(), u_T_var)[0]
    z_T = (float(nx) * grad_uT).detach()

    dummy_mask = torch.zeros((u_act.shape[0], nx, u_act.shape[-1]), device=device, dtype=u_act.dtype)
    z_act = solve_active_adjoint_allencahn(
        u_act=u_act,
        idx_act=idx_act,
        triple_act=triple_act,
        kx=kx,
        kt_act=kt_act,
        t_rec=t_rec,
        loc_mask=dummy_mask,
        eps=eps,
        sigma=sigma,
        qname="Q_T",
        dt=dt,
        custom_z_T=z_T,
    )
    integrand = -(res_act * z_act).sum(dim=1).mean(dim=1)
    eta_pde = torch.trapezoid(integrand, t_rec, dim=1)
    eta_ic = ((u0_col - u_act[:, 0, :, 0]) * z_act[:, 0, :, 0]).mean(dim=1)
    if u_act.shape[1] > 1:
        eta_ic = eta_ic + ((-u_act[:, 1:, :, 0]) * z_act[:, 1:, :, 0]).sum(dim=1).mean(dim=1)
    eta_risk = eta_pde + eta_ic
    return {
        "risk_surr": risk_b.detach(),
        "eta_risk_NN": eta_risk.detach(),
        "eta_risk_pde": eta_pde.detach(),
        "eta_risk_ic": eta_ic.detach(),
        "z_T_norm": float(z_T.norm().item()),
    }


def run_algorithm1_loop(
    states_by_node: Dict[tuple[int, int], torch.Tensor],
    u_ref: torch.Tensor,
    idx_ref: MultiIndexSet,
    u0_col: torch.Tensor,
    eps: float,
    sigma: float,
    kx: int,
    kt_ref: int,
    t_rec: torch.Tensor,
    qname: str,
    tau_qoi: float,
    loc_mask: torch.Tensor | None = None,
    res_by_node: Dict[tuple[int, int], torch.Tensor | None] | None = None,
    start_node: tuple[int, int] = (3, 1),
    kt_ladder: tuple[int, ...] = (3, 5),
    p_ladder: tuple[int, ...] = (1, 2),
    max_iters: int = 4,
    dt: float = 4.0e-3,
    triple_ref: WickTripleProduct | None = None,
    on_refine_nn: Callable[[tuple[int, int], int], tuple[torch.Tensor, torch.Tensor] | None] | None = None,
) -> Dict[str, object]:
    """Programmatic while-loop implementation of Algorithm 1 (3-way adaptive DWR).

    Stopping matches Algorithm 1 strictly: `sum_k |eta_k| <= tau_qoi` (no sign cancellation).
    When `corner` dominates, both `Kt` and `P` are refined if available. When `NN` dominates
    and `on_refine_nn` is supplied, live neural fine-tuning is executed and the loop re-audits.
    The true QoI error `Q(u_ref) - Q(u_cur)` is logged for post-hoc verification only.
    """
    from src.diagnostics.dwr_wce import compute_qois

    device = u_ref.device
    if triple_ref is None:
        triple_ref = WickTripleProduct(idx_ref).to(device)
    if loc_mask is None:
        loc_mask = compute_top20_grad_mask(u_ref[:, 0])
    q_ref_val = float(compute_qois(u_ref, t_rec, loc_mask=loc_mask)[qname].mean().item())

    cur_kt, cur_p = start_node
    trace: List[Dict[str, object]] = []
    converged = False
    step = 0

    while step < max_iters:
        node = (cur_kt, cur_p)
        if node not in states_by_node:
            trace.append({"step": step, "node": list(node), "action": "missing_node"})
            break
        u_cur = states_by_node[node]
        res_cur = None if res_by_node is None else res_by_node.get(node, None)
        idx_cur = MultiIndexSet(num_modes_k=kx * cur_kt, max_order_p=cur_p)
        tri_cur = WickTripleProduct(idx_cur).to(device)

        dwr = estimate_3way_dwr_allencahn(
            u_act=u_cur,
            res_act=res_cur,
            u0_col=u0_col,
            idx_act=idx_cur,
            idx_ref=idx_ref,
            kx=kx,
            kt_act=cur_kt,
            kt_ref=kt_ref,
            p_act=cur_p,
            t_rec=t_rec,
            eps=eps,
            sigma=sigma,
            qname=qname,
            loc_mask=loc_mask,
            dt=dt,
            triple_act=tri_cur,
            triple_ref=triple_ref,
        )
        q_cur_val = float(compute_qois(u_cur, t_rec, loc_mask=loc_mask)[qname].mean().item())
        true_err = q_ref_val - q_cur_val
        eta_tot = float(dwr["eta_total_net_v2"])  # type: ignore[arg-type]
        eta_tot_joint = float(dwr.get("eta_total_net_joint", eta_tot))  # type: ignore[arg-type]
        rec_axis = str(dwr["recommended_axis"])

        eta_nn_v = float(dwr["eta_NN_net"])  # type: ignore[arg-type]
        eta_kt_v = float(dwr["eta_Kt_net"])  # type: ignore[arg-type]
        eta_p_v = float(dwr["eta_P_net"])  # type: ignore[arg-type]
        eta_corner_v = float(dwr["eta_corner_net"])  # type: ignore[arg-type]
        eta_abs_sum = abs(eta_nn_v) + abs(eta_kt_v) + abs(eta_p_v) + abs(eta_corner_v)

        entry: Dict[str, object] = {
            "step": step,
            "node": [cur_kt, cur_p],
            "eta_NN_net": eta_nn_v,
            "eta_Kt_net": eta_kt_v,
            "eta_P_net": eta_p_v,
            "eta_corner_net": eta_corner_v,
            "kappa_Kt": float(dwr.get("kappa_Kt", float("nan"))),  # type: ignore[arg-type]
            "kappa_P": float(dwr.get("kappa_P", float("nan"))),  # type: ignore[arg-type]
            "kappa_corner": float(dwr.get("kappa_corner", float("nan"))),  # type: ignore[arg-type]
            "kappa_shell": float(dwr.get("kappa_shell", float("nan"))),  # type: ignore[arg-type]
            "rho_lin": float(dwr.get("rho_lin", float("nan"))),  # type: ignore[arg-type]
            "eta_abs_sum": eta_abs_sum,
            "eta_total_net_v2": eta_tot,
            "eta_total_net_joint": eta_tot_joint,
            "true_err": true_err,
            "effectivity_tot": (eta_tot / true_err) if abs(true_err) > 1.0e-12 else None,
            "effectivity_tot_joint": (eta_tot_joint / true_err) if abs(true_err) > 1.0e-12 else None,
            "recommended_axis": rec_axis,
        }

        if eta_abs_sum <= tau_qoi:
            entry["action"] = "STOP"
            trace.append(entry)
            converged = True
            break

        # Ordered candidate axis list including corner tie-breaker (excluding NN if res_cur is None)
        axis_scores = [
            ("Kt", abs(eta_kt_v)),
            ("P", abs(eta_p_v)),
            ("corner", abs(eta_corner_v)),
        ]
        if res_cur is not None:
            axis_scores.append(("NN", abs(eta_nn_v)))
        axis_scores.sort(key=lambda item: item[1], reverse=True)

        next_node: tuple[int, int] | None = None
        chosen_action = "boundary_reached"
        for rank_idx, (axis_name, axis_score) in enumerate(axis_scores):
            if rank_idx > 0 and axis_score <= 0.5 * tau_qoi:
                break
            if axis_name == "Kt":
                larger_kt = [k for k in kt_ladder if k > cur_kt and (k, cur_p) in states_by_node]
                if larger_kt:
                    next_node = (min(larger_kt), cur_p)
                    chosen_action = f"refine_Kt_to_{next_node[0]}"
                    break
            elif axis_name == "P":
                larger_p = [p for p in p_ladder if p > cur_p and (cur_kt, p) in states_by_node]
                if larger_p:
                    next_node = (cur_kt, min(larger_p))
                    chosen_action = f"refine_P_to_{next_node[1]}"
                    break
            elif axis_name == "corner":
                larger_kt = [k for k in kt_ladder if k > cur_kt]
                larger_p = [p for p in p_ladder if p > cur_p]
                if larger_kt and larger_p and (min(larger_kt), min(larger_p)) in states_by_node:
                    next_node = (min(larger_kt), min(larger_p))
                    chosen_action = f"refine_KtP_to_{next_node[0]}_{next_node[1]}"
                    break
            elif axis_name == "NN":
                if on_refine_nn is not None:
                    updated = on_refine_nn(node, step)
                    if updated is not None:
                        u_new, res_new = updated
                        states_by_node[node] = u_new
                        if res_by_node is not None:
                            res_by_node[node] = res_new
                        chosen_action = "refine_NN_live"
                        next_node = node
                        break
                chosen_action = "refine_NN_stop"
                next_node = None
                break
            # Dominant axis is unavailable and alone exceeds tau_qoi: never fall through to a subordinate axis.
            if rank_idx == 0 and axis_score > tau_qoi:
                chosen_action = f"ladder_exhausted_{axis_name}"
                next_node = None
                break

        entry["action"] = chosen_action
        trace.append(entry)
        if next_node is None:
            break
        cur_kt, cur_p = next_node
        step += 1

    return {
        "qname": qname,
        "tau_qoi": float(tau_qoi),
        "start_node": list(start_node),
        "final_node": [cur_kt, cur_p],
        "converged": converged,
        "steps_taken": len(trace),
        "q_ref": q_ref_val,
        "trace": trace,
    }


def solve_adjoint_risk_grad_allencahn(
    u0_vec: torch.Tensor,
    d_u0_da: torch.Tensor,
    u_tar: torch.Tensor,
    a_vec: torch.Tensor,
    eps: float,
    sigma: float,
    beta: float,
    reg_lam: float,
    idx_act: MultiIndexSet,
    triple_act: WickTripleProduct,
    kx: int = 3,
    kt: int = 5,
    dt: float = 4.0e-3,
    t_max: float = 1.0,
    eps_sd: float = 1.0e-12,
) -> tuple[float, torch.Tensor]:
    """Exact discrete backward adjoint for Allen-Cahn WCE risk-averse OUU objective.

    Computes (risk_val, grad_a) for
        R(u_T, a) = E[Q_1] + beta * sqrt(Var[Q_2] + eps_sd) + reg_lam * ||a||_2^2
    under torch.no_grad() by matching the exact forward Heun + spectral diffusion
    stepping of solve_classical_wce_allencahn (no autograd tape, no time-interp bias).

    Args:
        u0_vec: Initial mean field (Nx,) or (1, Nx).
        d_u0_da: Jacobian du_0 / da of shape (d_a, Nx).
        u_tar: Target mean field (Nx,).
        a_vec: Current design vector (d_a,).
    """
    with torch.no_grad():
        if u0_vec.ndim == 1:
            u0 = u0_vec.unsqueeze(0)
        else:
            u0 = u0_vec
        bs, n_x = u0.shape
        if bs != 1:
            raise ValueError(f"Expected single design evaluation (B=1), got B={bs}.")
        device = u0.device
        dtype = u0.dtype
        j_modes = idx_act.num_indices
        n_steps = int(round(t_max / dt))

        x_grid = torch.linspace(0.0, 1.0, n_x + 1, device=device, dtype=dtype)[:-1]
        t_all = torch.linspace(0.0, t_max, n_steps + 1, device=device, dtype=dtype)
        psi_all = eval_spacetime_basis(x_grid, t_all, kx, kt, t_max=t_max).to(dtype=dtype)

        freqs = torch.fft.rfftfreq(n_x, d=1.0 / n_x, device=device, dtype=dtype)
        omega = 2.0 * math.pi * freqs
        exp_full = torch.exp(-(eps ** 2) * (omega ** 2) * dt)

        tgt = idx_act.coupling_target.to(device)
        src = idx_act.coupling_source.to(device)
        mode = idx_act.coupling_mode.to(device)
        weight = idx_act.coupling_weight.to(device, dtype=dtype).view(1, -1, 1, 1)
        has_coup = tgt.numel() > 0
        if has_coup:
            psi_w = sigma * weight * psi_all[mode].unsqueeze(0)  # (1, E, Nx, n_steps+1)
        else:
            psi_w = None

        use_p2 = idx_act.p >= 2

        def _cubic_and_sq(u_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
            if not use_p2:
                u0_m = u_s[:, :1]
                u1_m = u_s[:, 1:]
                c0 = u0_m ** 3 + 3.0 * u0_m * (u1_m ** 2).sum(dim=1, keepdim=True)
                c1 = 3.0 * (u0_m ** 2) * u1_m
                return (torch.cat([c0, c1], dim=1) if j_modes > 1 else c0), None
            u2 = fast_wick_triple_product(u_s, u_s, triple_act)
            c = fast_wick_triple_product(u_s, u2, triple_act)
            return c, u2

        def _jvp_rhs_t(
            v_s: torch.Tensor, v2_s: torch.Tensor | None, bar_k: torch.Tensor, st_idx: int
        ) -> torch.Tensor:
            if not use_p2:
                out = bar_k - _allencahn_p1_jvp(v_s, bar_k)
            else:
                assert v2_s is not None
                term1 = fast_wick_triple_product(v2_s, bar_k, triple_act)
                vw = fast_wick_triple_product(v_s, bar_k, triple_act)
                term2 = 2.0 * fast_wick_triple_product(v_s, vw, triple_act)
                out = bar_k - term1 - term2
            if has_coup and psi_w is not None:
                out.index_add_(1, src, bar_k[:, tgt] * psi_w[:, :, :, st_idx])
            return out

        def _diffuse(v_s: torch.Tensor) -> torch.Tensor:
            return torch.fft.irfft(torch.fft.rfft(v_s, dim=-1) * exp_full, n=n_x, dim=-1)

        # Forward pass caching exact states u_n and u_stage_n (and u2 caches for P>=2)
        u_hist = torch.empty((n_steps, bs, j_modes, n_x), device=device, dtype=dtype)
        us_hist = torch.empty((n_steps, bs, j_modes, n_x), device=device, dtype=dtype)
        u2_hist = torch.empty((n_steps, bs, j_modes, n_x), device=device, dtype=dtype) if use_p2 else None
        u2s_hist = torch.empty((n_steps, bs, j_modes, n_x), device=device, dtype=dtype) if use_p2 else None

        u = torch.zeros((bs, j_modes, n_x), device=device, dtype=dtype)
        u[:, 0, :] = u0
        for step in range(n_steps):
            u_hist[step] = u
            c1, u2_1 = _cubic_and_sq(u)
            if use_p2 and u2_hist is not None and u2_1 is not None:
                u2_hist[step] = u2_1
            k1 = u - c1
            if has_coup and psi_w is not None:
                k1.index_add_(1, tgt, u[:, src] * psi_w[:, :, :, step])

            u_stage = _diffuse(u + dt * k1)
            us_hist[step] = u_stage
            c2, u2_2 = _cubic_and_sq(u_stage)
            if use_p2 and u2s_hist is not None and u2_2 is not None:
                u2s_hist[step] = u2_2
            k2 = u_stage - c2
            if has_coup and psi_w is not None:
                k2.index_add_(1, tgt, u_stage[:, src] * psi_w[:, :, :, step + 1])

            u = _diffuse(u + 0.5 * dt * k1) + 0.5 * dt * k2

        # Exact risk objective and terminal adjoint z_T = dR / du_T
        u_T = u[0]  # (J, Nx)
        e_q1 = ((u_T[0] - u_tar) ** 2).mean() + (u_T[1:] ** 2).sum(dim=0).mean()
        y_m = fast_wick_triple_product(u, u, triple_act)[0].mean(dim=-1)  # (J,)
        var_q2 = y_m[1:].pow(2).sum()
        sd_val = torch.sqrt(var_q2 + eps_sd)
        a_d = a_vec.to(device=device, dtype=dtype)
        risk_val = float((e_q1 + beta * sd_val + reg_lam * (a_d ** 2).sum()).item())

        z = torch.zeros_like(u)
        z[0, 0] = (2.0 / n_x) * (u_T[0] - u_tar)
        z[0, 1:] = (2.0 / n_x) * u_T[1:]
        if beta != 0.0 and j_modes > 1:
            g_sd = beta / sd_val
            dy = torch.zeros_like(u)
            dy[0, 1:] = ((g_sd / n_x) * y_m[1:]).unsqueeze(-1)
            z = z + 2.0 * fast_wick_triple_product(u, dy, triple_act)

        # Exact reverse-mode adjoint loop over Heun + spectral diffusion steps
        for step in range(n_steps - 1, -1, -1):
            bar_k2 = 0.5 * dt * z
            bar_u_det = _diffuse(z)
            v2_s = u2s_hist[step] if (use_p2 and u2s_hist is not None) else None
            bar_u_stage = _jvp_rhs_t(us_hist[step], v2_s, bar_k2, step + 1)
            bar_a = _diffuse(bar_u_stage)
            bar_k1 = 0.5 * dt * bar_u_det + dt * bar_a
            v2_0 = u2_hist[step] if (use_p2 and u2_hist is not None) else None
            z = bar_u_det + bar_a + _jvp_rhs_t(u_hist[step], v2_0, bar_k1, step)

        grad_u0 = z[0, 0]  # (Nx,)
        grad_a = (d_u0_da.to(device=device, dtype=dtype) @ grad_u0) + 2.0 * reg_lam * a_d
        return risk_val, grad_a


def compute_goal_oriented_closure_indicator(
    u_act: torch.Tensor,
    z_act: torch.Tensor,
    enriched_cubic: object,
    t_grid: torch.Tensor,
    eta_nn2: float | None = None,
    chunk_size: int = 2048,
) -> Dict[str, object]:
    """Unit-consistent goal-oriented algebraic closure indicator for C_{2,2} -> C_{2,3}.

    Computes
        eta_cl^{(2,3)} = - integral_0^T < C_{2,3}(u) - C_{2,2}(u), z_act >_{L^2(D)} dt
    and its Cauchy-Schwarz upper bound based on D_{2,2} - D_{2,3} = 0.25 ||r_3||^2.
    Note: uses sign convention of Allen-Cahn residual u_t - eps^2 u_xx - u + C(u) - f = 0.
    """
    with torch.no_grad():
        bs, j_modes, n_x, n_t = u_act.shape
        device = u_act.device
        orders = enriched_cubic.index_set.orders.to(device)
        ord1_mask = orders == 1

        u_flat = u_act.permute(0, 3, 1, 2).reshape(bs * n_t, j_modes, n_x)
        u2_3 = enriched_cubic._eval_tail_u2(
            u_flat, enriched_cubic.sq3, enriched_cubic.n_tail3, chunk_size=chunk_size
        )
        delta_c_flat = enriched_cubic._contract_tail(
            u_flat, u2_3, enriched_cubic.cb3, chunk_size=chunk_size
        )
        delta_c = delta_c_flat.reshape(bs, n_t, j_modes, n_x).permute(0, 2, 3, 1)

        # Space-time inner product - integral_0^T <delta_C, z_act>_{L^2(D)} dt
        integrand = -(delta_c * z_act).sum(dim=1).mean(dim=1)  # (B, Nt)
        eta_per_sample = torch.trapezoid(integrand, t_grid, dim=-1)  # (B,)
        eta_cl = float(eta_per_sample.mean().item())

        # D_{2,2} - D_{2,3} = 0.25 ||u^2_{|b|=3}||^2_L2(P)
        d_diff_pt = 0.25 * (u2_3 ** 2).sum(dim=1).reshape(bs, n_t, n_x).permute(0, 2, 1)  # (B, Nx, Nt)
        d_diff_mean = float(d_diff_pt.mean().item())

        # Rigorous spatial-L^infty + Prop. S1 hypercontractive bound:
        # At each x, ||delta_C(x)||_{L^2(P)}^2 = ||delta_C_{(1)}||^2 + ||delta_C_{(2)}||^2
        #   <= (3 * 3^{1/4})^2 * (||u_{(1)}(x)||^2 + ||u_{(2)}(x)||^2) * ||r_3(x)||^2
        # Taking spatial L^2(D) via Holder (L^infty, L^2) yields the exact valid bound.
        ord2_mask = orders == 2
        z_norm = z_act.pow(2).sum(dim=1).mean(dim=1).sqrt()  # (B, Nt)
        r3_norm = (4.0 * d_diff_pt).mean(dim=1).sqrt()  # (B, Nt)
        u_ord1_linf = (
            u_act[:, ord1_mask].pow(2).sum(dim=1).sqrt().amax(dim=1)
            if ord1_mask.any()
            else torch.zeros_like(z_norm)
        )
        u_ord2_linf = (
            u_act[:, ord2_mask].pow(2).sum(dim=1).sqrt().amax(dim=1)
            if ord2_mask.any()
            else torch.zeros_like(z_norm)
        )
        dc_norm = delta_c.pow(2).sum(dim=1).mean(dim=1).sqrt()  # (B, Nt)
        exact_cs_per_sample = torch.trapezoid(z_norm * dc_norm, t_grid, dim=-1)
        c_hyp = 3.0 * (3.0 ** 0.25)
        u_st_linf = torch.sqrt(u_ord1_linf ** 2 + u_ord2_linf ** 2)
        shell_cs_integrand = c_hyp * z_norm * r3_norm * u_st_linf
        shell_cs_per_sample = torch.trapezoid(shell_cs_integrand, t_grid, dim=-1)

        out: Dict[str, object] = {
            "eta_cl": eta_cl,
            "eta_cl_abs": float(eta_per_sample.abs().mean().item()),
            "eta_cl_per_sample": [float(v) for v in eta_per_sample.tolist()],
            "d22_minus_d23_mean": d_diff_mean,
            "exact_cs_bound": float(exact_cs_per_sample.mean().item()),
            "shell_cs_bound": float(shell_cs_per_sample.mean().item()),
            "delta_c_l2_mean": float(dc_norm.mean().item()),
        }
        if eta_nn2 is not None:
            out["crossover_ratio"] = abs(eta_cl) / max(abs(float(eta_nn2)), 1.0e-12)
            out["crossover_ratio_abs"] = float(eta_per_sample.abs().mean().item()) / max(
                abs(float(eta_nn2)), 1.0e-12
            )
        return out
