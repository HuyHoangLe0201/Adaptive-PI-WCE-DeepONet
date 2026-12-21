"""Classical WCE, Itô MC, and 3-Way Hybrid DWR for 1D periodic cubic-flux Burgers.

SPDE on T_1 = [0, 1], t in [0, T]:
    du + d_x(u^3 / 3) dt = nu u_{xx} dt + sigma u dW_{K_x}.

Uses exact 1/2-rule spectral dealiasing (``freqs <= Nx // 4``) consistently across
forward WCE, Itô MC, linearized Jacobian, discrete adjoint, and active PDE Hessian.
NOTE: ``torch.fft.rfftfreq(n_x, d=1.0 / n_x)`` returns integer frequencies 0..n_x//2.
"""

from __future__ import annotations

import math
from typing import Dict, List

import torch

from src.diagnostics.dwr_allencahn import _allencahn_p1_hess, _allencahn_p1_jvp
from src.diagnostics.dwr_wce import (
    _eval_shell_qois,
    _interp_time,
    compute_top20_grad_mask,
    embed_active_state_into_ref,
    fast_wick_triple_product,
    partition_truncation_shells,
    recommend_refinement_axis,
)
from src.wce.enriched_cubic import EnrichedCubicContraction
from src.wce.multi_index import MultiIndexSet
from src.wce.spacetime_basis import eval_spatial_fourier_basis, eval_spacetime_basis
from src.wce.wick_hermite import WickTripleProduct


def _cubic_flux_spectral_ops(
    n_x: int, device: torch.device, real_dtype: torch.dtype, domain_length: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (omega, dealias_half_mask, omega_masked) on rfft grid."""
    freqs = torch.fft.rfftfreq(n_x, d=domain_length / n_x, device=device)
    omega = (2.0 * math.pi * freqs).to(dtype=real_dtype)
    dealias_mask = (freqs <= (n_x // 4)).to(dtype=real_dtype)
    return omega, dealias_mask, omega * dealias_mask


def apply_dealias_half(f: torch.Tensor, dealias_mask: torch.Tensor) -> torch.Tensor:
    """Apply 1/2-rule low-pass spectral filter along last dimension."""
    n_x = f.shape[-1]
    return torch.fft.irfft(torch.fft.rfft(f, dim=-1) * dealias_mask, n=n_x, dim=-1)


def apply_dx_dealiased(f: torch.Tensor, omega_masked: torch.Tensor) -> torch.Tensor:
    """Apply dealiased periodic spectral d_x along last dimension."""
    n_x = f.shape[-1]
    return torch.fft.irfft(1j * omega_masked * torch.fft.rfft(f, dim=-1), n=n_x, dim=-1)


def cubic_contraction(
    u_s: torch.Tensor,
    index_set: MultiIndexSet,
    triple_product: WickTripleProduct | None = None,
    enriched_cubic: EnrichedCubicContraction | None = None,
    closure_q: int = 2,
) -> torch.Tensor:
    """Evaluate C_{P, q}(u) for P=1 (analytic) or P=2 (q in {2, 3, 4})."""
    if index_set.p <= 1:
        u0 = u_s[:, :1]
        u1 = u_s[:, 1:]
        c0 = u0 ** 3 + 3.0 * u0 * (u1 ** 2).sum(dim=1, keepdim=True)
        c1 = 3.0 * (u0 ** 2) * u1
        return torch.cat([c0, c1], dim=1) if u_s.shape[1] > 1 else c0
    if closure_q >= 3:
        if enriched_cubic is None:
            raise ValueError(f"enriched_cubic is required for closure_q={closure_q}.")
        return enriched_cubic.eval_cubic(u_s, q_order=closure_q)
    if triple_product is None:
        raise ValueError("triple_product is required for P>=2 with closure_q=2.")
    u2 = fast_wick_triple_product(u_s, u_s, triple_product)
    return fast_wick_triple_product(u_s, u2, triple_product)


def cubic_flux_nl_op(
    u_s: torch.Tensor,
    index_set: MultiIndexSet,
    omega_masked: torch.Tensor,
    dealias_mask: torch.Tensor,
    triple_product: WickTripleProduct | None = None,
    enriched_cubic: EnrichedCubicContraction | None = None,
    closure_q: int = 2,
) -> torch.Tensor:
    """Evaluate N(u) = (1/3) D_{1/2} d_x C_{P, q}(D_{1/2} u) on (B, J, Nx)."""
    u_d = apply_dealias_half(u_s, dealias_mask)
    c_val = cubic_contraction(
        u_d,
        index_set=index_set,
        triple_product=triple_product,
        enriched_cubic=enriched_cubic,
        closure_q=closure_q,
    )
    return apply_dx_dealiased(c_val / 3.0, omega_masked)


def cubic_flux_jvp(
    u_s: torch.Tensor,
    v_s: torch.Tensor,
    index_set: MultiIndexSet,
    omega_masked: torch.Tensor,
    dealias_mask: torch.Tensor,
    triple_product: WickTripleProduct | None = None,
    u_d_sq_cache: torch.Tensor | None = None,
    u_d_cache: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact Frechet derivative J_N(u)[v] of N(u) = (1/3) D_{1/2} d_x C_{P,2}(D_{1/2} u)."""
    u_d = apply_dealias_half(u_s, dealias_mask) if u_d_cache is None else u_d_cache
    v_d = apply_dealias_half(v_s, dealias_mask)
    if index_set.p <= 1:
        dc = _allencahn_p1_jvp(u_d, v_d)
    else:
        assert triple_product is not None
        u2_d = fast_wick_triple_product(u_d, u_d, triple_product) if u_d_sq_cache is None else u_d_sq_cache
        uv_d = fast_wick_triple_product(u_d, v_d, triple_product)
        dc = (
            fast_wick_triple_product(u2_d, v_d, triple_product)
            + 2.0 * fast_wick_triple_product(u_d, uv_d, triple_product)
        )
    return apply_dx_dealiased(dc / 3.0, omega_masked)


def cubic_flux_vjp(
    u_s: torch.Tensor,
    z_s: torch.Tensor,
    index_set: MultiIndexSet,
    omega_masked: torch.Tensor,
    dealias_mask: torch.Tensor,
    triple_product: WickTripleProduct | None = None,
    u_d_sq_cache: torch.Tensor | None = None,
    u_d_cache: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact discrete adjoint J_N(u)^T[z] = -(1/3) D_{1/2} D C_{P,2}(u_d)[D_{1/2} d_x z]."""
    u_d = apply_dealias_half(u_s, dealias_mask) if u_d_cache is None else u_d_cache
    zx_d = apply_dx_dealiased(z_s, omega_masked)
    if index_set.p <= 1:
        dc = _allencahn_p1_jvp(u_d, zx_d)
    else:
        assert triple_product is not None
        u2_d = fast_wick_triple_product(u_d, u_d, triple_product) if u_d_sq_cache is None else u_d_sq_cache
        uz = fast_wick_triple_product(u_d, zx_d, triple_product)
        dc = (
            fast_wick_triple_product(u2_d, zx_d, triple_product)
            + 2.0 * fast_wick_triple_product(u_d, uz, triple_product)
        )
    return apply_dealias_half(-dc / 3.0, dealias_mask)


def cubic_flux_hess_half(
    u_s: torch.Tensor,
    v_s: torch.Tensor,
    index_set: MultiIndexSet,
    omega_masked: torch.Tensor,
    dealias_mask: torch.Tensor,
    triple_product: WickTripleProduct | None = None,
) -> torch.Tensor:
    """Exact 0.5 * D^2 N(u)[v, v] for N(u) = (1/3) D_{1/2} d_x C_{P,2}(D_{1/2} u)."""
    u_d = apply_dealias_half(u_s, dealias_mask)
    v_d = apply_dealias_half(v_s, dealias_mask)
    if index_set.p <= 1:
        h_c = _allencahn_p1_hess(u_d, v_d)
    else:
        assert triple_product is not None
        vv = fast_wick_triple_product(v_d, v_d, triple_product)
        uv = fast_wick_triple_product(u_d, v_d, triple_product)
        h_c = (
            fast_wick_triple_product(u_d, vv, triple_product)
            + 2.0 * fast_wick_triple_product(v_d, uv, triple_product)
        )
    return apply_dx_dealiased(h_c / 3.0, omega_masked)


def solve_classical_wce_cubic_flux(
    u0_batch: torch.Tensor,
    nu: float,
    sigma: float,
    index_set: MultiIndexSet,
    triple_product: WickTripleProduct | None = None,
    enriched_cubic: EnrichedCubicContraction | None = None,
    closure_q: int = 2,
    kx: int = 3,
    kt: int = 3,
    dt: float = 1.0e-3,
    t_max: float = 1.0,
    t_record: torch.Tensor | None = None,
) -> torch.Tensor:
    """Heun + exact spectral diffusion Classical WCE solver for cubic-flux Modified Burgers."""
    bs, n_x = u0_batch.shape
    device = u0_batch.device
    dtype = u0_batch.dtype
    j_modes = index_set.num_indices
    n_steps = int(round(t_max / dt))
    if index_set.p >= 2 and closure_q == 2 and triple_product is None:
        triple_product = WickTripleProduct(index_set).to(device)
    if index_set.p >= 2 and closure_q >= 3 and enriched_cubic is None:
        enriched_cubic = EnrichedCubicContraction(index_set).to(device)

    x_grid = torch.linspace(0.0, 1.0, n_x + 1, device=device, dtype=dtype)[:-1]
    t_all = torch.linspace(0.0, t_max, n_steps + 1, device=device, dtype=dtype)
    psi_all = eval_spacetime_basis(x_grid, t_all, kx, kt, t_max=t_max).to(dtype=dtype)

    omega, dealias_mask, omega_masked = _cubic_flux_spectral_ops(n_x, device, dtype)
    exp_full = torch.exp(-nu * (omega ** 2) * dt)

    tgt = index_set.coupling_target.to(device)
    src = index_set.coupling_source.to(device)
    mode = index_set.coupling_mode.to(device)
    weight = index_set.coupling_weight.to(device=device, dtype=dtype).view(1, -1, 1, 1)
    psi_weighted = sigma * weight * psi_all[mode].unsqueeze(0)

    u = torch.zeros((bs, j_modes, n_x), device=device, dtype=dtype)
    u[:, 0, :] = u0_batch

    rec_map: Dict[int, List[int]] = {}
    u_rec: torch.Tensor | None = None
    if t_record is not None:
        u_rec = torch.zeros((bs, j_modes, n_x, int(t_record.numel())), device=device, dtype=dtype)
        for out_idx, tv in enumerate(t_record.detach().cpu().tolist()):
            rec_map.setdefault(int(round(float(tv) / dt)), []).append(out_idx)
        for out_idx in rec_map.get(0, []):
            u_rec[:, :, :, out_idx] = u

    for step in range(n_steps):
        k1 = -cubic_flux_nl_op(
            u, index_set, omega_masked, dealias_mask, triple_product, enriched_cubic, closure_q
        )
        if tgt.numel() > 0:
            k1.index_add_(1, tgt, u[:, src] * psi_weighted[:, :, :, step])

        u_stage = torch.fft.irfft(torch.fft.rfft(u + dt * k1, dim=-1) * exp_full, n=n_x, dim=-1)
        k2 = -cubic_flux_nl_op(
            u_stage, index_set, omega_masked, dealias_mask, triple_product, enriched_cubic, closure_q
        )
        if tgt.numel() > 0:
            k2.index_add_(1, tgt, u_stage[:, src] * psi_weighted[:, :, :, step + 1])

        u_det_diff = torch.fft.irfft(
            torch.fft.rfft(u + 0.5 * dt * k1, dim=-1) * exp_full, n=n_x, dim=-1
        )
        u = u_det_diff + 0.5 * dt * k2

        if u_rec is not None:
            for out_idx in rec_map.get(step + 1, []):
                u_rec[:, :, :, out_idx] = u

    return u_rec if u_rec is not None else u


def solve_mc_cubic_flux(
    u0: torch.Tensor,
    nu: float,
    sigma: float,
    n_mc: int = 4000,
    kx: int = 3,
    dt: float = 1.0e-3,
    t_max: float = 1.0,
    seed: int = 42,
    t_record: torch.Tensor | None = None,
    batch_chunk: int = 1000,
    loc_mask: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor]:
    """Chunked vectorized exponential-splitting Ito MC solver for 1D periodic cubic-flux Burgers."""
    device = u0.device
    dtype = u0.dtype
    n_x = u0.numel()
    n_steps = int(round(t_max / dt))
    if t_record is None:
        t_record = torch.linspace(0.0, t_max, 32, device=device, dtype=dtype)
    nt_rec = int(t_record.numel())
    rec_map: Dict[int, List[int]] = {}
    for oi, tv in enumerate(t_record.detach().cpu().tolist()):
        rec_map.setdefault(int(round(float(tv) / dt)), []).append(oi)

    x_grid = torch.linspace(0.0, 1.0, n_x + 1, device=device, dtype=dtype)[:-1]
    e_x = eval_spatial_fourier_basis(x_grid, kx, domain_length=1.0).to(dtype=dtype)
    var_rate = (e_x ** 2).sum(dim=-1).unsqueeze(0)
    omega, dealias_mask, omega_masked = _cubic_flux_spectral_ops(n_x, device, dtype)
    exp_full = torch.exp(-nu * (omega ** 2) * dt)
    sqrt_dt = math.sqrt(dt)

    sum_u = torch.zeros((n_x, nt_rec), device=device, dtype=torch.float64)
    sum_u2 = torch.zeros((n_x, nt_rec), device=device, dtype=torch.float64)
    q_st_reps: List[float] = []
    q_t_reps: List[float] = []
    q_loc_reps: List[float] = []
    n_reps = 4
    rep_size = max(1, n_mc // n_reps)
    gen = torch.Generator(device=device).manual_seed(seed)

    def _flux_rhs(u_s: torch.Tensor) -> torch.Tensor:
        u_d = apply_dealias_half(u_s, dealias_mask)
        return -apply_dx_dealiased((u_d ** 3) / 3.0, omega_masked)

    for rep in range(n_reps):
        rep_n = rep_size if rep < n_reps - 1 else (n_mc - rep_size * (n_reps - 1))
        rep_sum = torch.zeros((n_x, nt_rec), device=device, dtype=torch.float64)
        rep_sum2 = torch.zeros((n_x, nt_rec), device=device, dtype=torch.float64)
        done = 0
        while done < rep_n:
            ch = min(batch_chunk, rep_n - done)
            u = u0.unsqueeze(0).expand(ch, n_x).clone()
            for oi in rec_map.get(0, []):
                rep_sum[:, oi] += u.sum(dim=0, dtype=torch.float64)
                rep_sum2[:, oi] += (u ** 2).sum(dim=0, dtype=torch.float64)
            for step in range(n_steps):
                k1 = _flux_rhs(u)
                u_stage = torch.fft.irfft(torch.fft.rfft(u + dt * k1, dim=-1) * exp_full, n=n_x, dim=-1)
                k2 = _flux_rhs(u_stage)
                u_det = torch.fft.irfft(torch.fft.rfft(u + 0.5 * dt * k1, dim=-1) * exp_full, n=n_x, dim=-1) + 0.5 * dt * k2
                dW_modes = torch.randn((ch, kx), device=device, generator=gen, dtype=dtype) * sqrt_dt
                dW_x = dW_modes @ e_x.t()
                u = u_det * torch.exp(sigma * dW_x - 0.5 * (sigma ** 2) * var_rate * dt)
                for oi in rec_map.get(step + 1, []):
                    rep_sum[:, oi] += u.sum(dim=0, dtype=torch.float64)
                    rep_sum2[:, oi] += (u ** 2).sum(dim=0, dtype=torch.float64)
            done += ch
        sum_u += rep_sum
        sum_u2 += rep_sum2
        rm = rep_sum / rep_n
        rv = ((rep_sum2 - rep_n * rm ** 2) / max(rep_n - 1, 1)).clamp_min(0.0).to(dtype=dtype)
        t_d = t_record.to(dtype=dtype)
        q_st_reps.append(float(torch.trapezoid(rv.mean(dim=0), t_d).item()))
        q_t_reps.append(float(rv[:, -1].mean().item()))
        if loc_mask is not None:
            lm = loc_mask.to(device=device, dtype=dtype)
            q_loc_reps.append(float(torch.trapezoid((rv * lm).mean(dim=0), t_d).item()))
        else:
            q_loc_reps.append(q_st_reps[-1])

    mean_u = (sum_u / n_mc).to(dtype=dtype)
    var_u = ((sum_u2 - n_mc * (sum_u / n_mc) ** 2) / max(n_mc - 1, 1)).clamp_min(0.0).to(dtype=dtype)

    def _se(vals: List[float]) -> float:
        if len(vals) <= 1:
            return 0.0
        m = sum(vals) / len(vals)
        return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) * (len(vals) - 1)))

    q_st = torch.trapezoid(var_u.mean(dim=0), t_record)
    q_t = var_u[:, -1].mean()
    if loc_mask is not None:
        q_loc = torch.trapezoid((var_u * loc_mask.to(device=device, dtype=dtype)).mean(dim=0), t_record)
    else:
        q_loc = q_st
    return {
        "mean": mean_u,
        "var": var_u,
        "Q_st": q_st,
        "Q_T": q_t,
        "Q_loc": q_loc,
        "Q_st_se": torch.tensor(_se(q_st_reps), device=device, dtype=dtype),
        "Q_T_se": torch.tensor(_se(q_t_reps), device=device, dtype=dtype),
        "Q_loc_se": torch.tensor(_se(q_loc_reps), device=device, dtype=dtype),
    }


def solve_active_adjoint_cubic_flux(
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
    dt: float = 1.0e-3,
    custom_z_T: torch.Tensor | None = None,
) -> torch.Tensor:
    """Solve backward linearized adjoint z_act on J_act for cubic-flux Modified Burgers."""
    bs, j_act, nx, nt_rec = u_act.shape
    device = u_act.device
    dtype = u_act.dtype
    n_steps = int(round(1.0 / dt))
    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device, dtype=dtype)[:-1]
    t_all = torch.linspace(0.0, 1.0, n_steps + 1, device=device, dtype=dtype)
    psi_all = eval_spacetime_basis(x_grid, t_all, kx, kt_act, t_max=1.0).to(dtype=dtype)

    omega, dealias_mask, omega_masked = _cubic_flux_spectral_ops(nx, device, dtype)
    exp_full = torch.exp(-nu * (omega ** 2) * dt)

    tgt = idx_act.coupling_target.to(device)
    src = idx_act.coupling_source.to(device)
    mode = idx_act.coupling_mode.to(device)
    weight = idx_act.coupling_weight.to(device=device, dtype=dtype).view(1, -1, 1, 1)
    psi_w = sigma * weight * psi_all[mode].unsqueeze(0)

    u_flat = u_act.permute(0, 3, 1, 2).reshape(bs * nt_rec, j_act, nx)
    u_d_rec = apply_dealias_half(u_flat, dealias_mask).reshape(bs, nt_rec, j_act, nx).permute(0, 2, 3, 1)
    uc2_rec = None
    if idx_act.p >= 2:
        ud_flat = u_d_rec.permute(0, 3, 1, 2).reshape(bs * nt_rec, j_act, nx)
        uc2_rec = fast_wick_triple_product(ud_flat, ud_flat, triple_act).reshape(
            bs, nt_rec, j_act, nx
        ).permute(0, 2, 3, 1)

    z = torch.zeros((bs, j_act, nx), device=device, dtype=dtype)
    if custom_z_T is not None:
        z = custom_z_T.to(device=device, dtype=dtype).clone()
    elif qname == "Q_T":
        z[:, 1:] = 2.0 * u_act[:, 1:, :, -1]

    z_rec = torch.zeros((bs, j_act, nx, nt_rec), device=device, dtype=dtype)
    rec_map = {int(round(float(tv) / dt)): oi for oi, tv in enumerate(t_rec.tolist())}
    if n_steps in rec_map:
        z_rec[:, :, :, rec_map[n_steps]] = z

    def _adj_rhs(st_t_idx: int, t_val: float, z_cur: torch.Tensor) -> torch.Tensor:
        ud_t = _interp_time(u_d_rec, t_rec, t_val)
        uc2_t = None if uc2_rec is None else _interp_time(uc2_rec, t_rec, t_val)
        rhs = -cubic_flux_vjp(
            ud_t, z_cur, idx_act, omega_masked, dealias_mask, triple_act,
            u_d_sq_cache=uc2_t, u_d_cache=ud_t,
        )
        if tgt.numel() > 0:
            rhs.index_add_(1, src, z_cur[:, tgt] * psi_w[:, :, :, st_t_idx])
        if custom_z_T is None:
            uc_t = _interp_time(u_act, t_rec, t_val)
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
        z_diff = torch.fft.irfft(torch.fft.rfft(z + 0.5 * dt * k1, dim=-1) * exp_full, n=nx, dim=-1)
        z = z_diff + 0.5 * dt * k2
        if st_t1 in rec_map:
            z_rec[:, :, :, rec_map[st_t1]] = z
    return z_rec


def solve_active_tangent_cubic_flux(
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
    dt: float = 1.0e-3,
) -> torch.Tensor:
    """Solve forward active tangent PDE for neural error e_NN on cubic-flux Burgers."""
    bs, j_act, nx, nt_rec = u_act.shape
    device = u_act.device
    dtype = u_act.dtype
    n_steps = int(round(1.0 / dt))
    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device, dtype=dtype)[:-1]
    t_all = torch.linspace(0.0, 1.0, n_steps + 1, device=device, dtype=dtype)
    psi_all = eval_spacetime_basis(x_grid, t_all, kx, kt_act, t_max=1.0).to(dtype=dtype)

    omega, dealias_mask, omega_masked = _cubic_flux_spectral_ops(nx, device, dtype)
    exp_full = torch.exp(-nu * (omega ** 2) * dt)

    tgt = idx_act.coupling_target.to(device)
    src = idx_act.coupling_source.to(device)
    mode = idx_act.coupling_mode.to(device)
    weight = idx_act.coupling_weight.to(device=device, dtype=dtype).view(1, -1, 1, 1)
    psi_w = sigma * weight * psi_all[mode].unsqueeze(0)

    u_flat = u_act.permute(0, 3, 1, 2).reshape(bs * nt_rec, j_act, nx)
    u_d_rec = apply_dealias_half(u_flat, dealias_mask).reshape(bs, nt_rec, j_act, nx).permute(0, 2, 3, 1)
    uc2_rec = None
    if idx_act.p >= 2:
        ud_flat = u_d_rec.permute(0, 3, 1, 2).reshape(bs * nt_rec, j_act, nx)
        uc2_rec = fast_wick_triple_product(ud_flat, ud_flat, triple_act).reshape(
            bs, nt_rec, j_act, nx
        ).permute(0, 2, 3, 1)

    e_state = torch.zeros((bs, j_act, nx), device=device, dtype=dtype)
    e_state[:, 0] = u0_col - u_act[:, 0, :, 0]
    if j_act > 1:
        e_state[:, 1:] = -u_act[:, 1:, :, 0]

    out_rec = torch.zeros((bs, j_act, nx, nt_rec), device=device, dtype=dtype)
    rec_map = {int(round(float(tv) / dt)): oi for oi, tv in enumerate(t_rec.tolist())}
    if 0 in rec_map:
        out_rec[:, :, :, rec_map[0]] = e_state

    def _rhs(st_idx: int, tv: float, st: torch.Tensor) -> torch.Tensor:
        ud_t = _interp_time(u_d_rec, t_rec, tv)
        uc2_t = None if uc2_rec is None else _interp_time(uc2_rec, t_rec, tv)
        r_t = _interp_time(res_act, t_rec, tv)
        rhs = -cubic_flux_jvp(
            ud_t, st, idx_act, omega_masked, dealias_mask, triple_act,
            u_d_sq_cache=uc2_t, u_d_cache=ud_t,
        ) - r_t
        if tgt.numel() > 0:
            rhs.index_add_(1, tgt, st[:, src] * psi_w[:, :, :, st_idx])
        return rhs

    for step in range(n_steps):
        t0, t1 = step * dt, (step + 1) * dt
        k1 = _rhs(step, t0, e_state)
        stage = torch.fft.irfft(torch.fft.rfft(e_state + dt * k1, dim=-1) * exp_full, n=nx, dim=-1)
        k2 = _rhs(step + 1, t1, stage)
        e_diff = torch.fft.irfft(torch.fft.rfft(e_state + 0.5 * dt * k1, dim=-1) * exp_full, n=nx, dim=-1)
        e_state = e_diff + 0.5 * dt * k2
        if (step + 1) in rec_map:
            out_rec[:, :, :, rec_map[step + 1]] = e_state
    return out_rec


def solve_tangent_shell_cubic_flux(
    u_act_emb: torch.Tensor,
    idx_ref: MultiIndexSet,
    parts: Dict[str, torch.Tensor],
    kx: int,
    kt_ref: int,
    t_rec: torch.Tensor,
    nu: float,
    sigma: float,
    triple_ref: WickTripleProduct,
    dt: float = 1.0e-3,
) -> torch.Tensor:
    """Solve decoupled lower-triangular tangent PDE on omitted cubic-flux Burgers shells."""
    bs, j_ref, nx, nt_rec = u_act_emb.shape
    device = u_act_emb.device
    dtype = u_act_emb.dtype
    shell_mask = parts["shell"].to(device)
    ord1_shell = shell_mask & (idx_ref.orders.to(device) == 1)
    ord2_shell = shell_mask & (idx_ref.orders.to(device) == 2)

    n_steps = int(round(1.0 / dt))
    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device, dtype=dtype)[:-1]
    t_all = torch.linspace(0.0, 1.0, n_steps + 1, device=device, dtype=dtype)
    psi_all = eval_spacetime_basis(x_grid, t_all, kx, kt_ref, t_max=1.0).to(dtype=dtype)

    omega, dealias_mask, omega_masked = _cubic_flux_spectral_ops(nx, device, dtype)
    exp_full = torch.exp(-nu * (omega ** 2) * dt)

    tgt = idx_ref.coupling_target.to(device)
    src = idx_ref.coupling_source.to(device)
    mode = idx_ref.coupling_mode.to(device)
    weight = idx_ref.coupling_weight.to(device=device, dtype=dtype).view(1, -1, 1, 1)
    psi_weighted = sigma * weight * psi_all[mode].unsqueeze(0)

    rec_map: Dict[int, List[int]] = {}
    for oi, tv in enumerate(t_rec.tolist()):
        rec_map.setdefault(int(round(float(tv) / dt)), []).append(oi)
    u_base_d = apply_dealias_half(u_act_emb[:, 0].permute(0, 2, 1), dealias_mask).permute(0, 2, 1)
    u_base_sq_d = u_base_d ** 2

    def _run_shell_pass(target_mask: torch.Tensor, source_field_rec: torch.Tensor) -> torch.Tensor:
        ids = torch.nonzero(target_mask, as_tuple=False).squeeze(-1)
        out_rec = torch.zeros((bs, ids.numel(), nx, nt_rec), device=device, dtype=dtype)
        if ids.numel() == 0:
            return out_rec

        sf_flat = source_field_rec.permute(0, 3, 1, 2).reshape(bs * nt_rec, j_ref, nx)
        nl_flat = -cubic_flux_nl_op(sf_flat, idx_ref, omega_masked, dealias_mask, triple_ref)
        nl_rec = nl_flat.reshape(bs, nt_rec, j_ref, nx).permute(0, 2, 3, 1)[:, ids]

        in_ids_map = torch.full((j_ref,), -1, dtype=torch.long, device=device)
        in_ids_map[ids] = torch.arange(ids.numel(), device=device)
        e_mask = in_ids_map[tgt] >= 0
        e_tgt_local = in_ids_map[tgt[e_mask]]
        e_src = src[e_mask]
        e_psi = psi_weighted[:, e_mask]

        # Active-space order-1 variance contribution: d_x(u0^2 e_s + ...) -> leading diagonal term u0^2 e_s
        e_state = torch.zeros((bs, ids.numel(), nx), device=device, dtype=dtype)
        for oi in rec_map.get(0, []):
            out_rec[:, :, :, oi] = e_state

        def _rhs(st_idx: int, tv: float, state: torch.Tensor) -> torch.Tensor:
            u0_sq_t = _interp_time(u_base_sq_d, t_rec, tv).unsqueeze(1)
            sf_t = _interp_time(source_field_rec, t_rec, tv)
            st_d = apply_dealias_half(state, dealias_mask)
            # Linearized diagonal advection -d_x(u_bar^2 * e_alpha) + inhomogeneous shell residual
            rhs_val = -apply_dx_dealiased(u0_sq_t * st_d, omega_masked) + _interp_time(nl_rec, t_rec, tv)
            if e_tgt_local.numel() > 0:
                rhs_val.index_add_(1, e_tgt_local, sf_t[:, e_src] * e_psi[:, :, :, st_idx])
            return rhs_val

        for step in range(n_steps):
            t0, t1 = step * dt, (step + 1) * dt
            k1 = _rhs(step, t0, e_state)
            stage = torch.fft.irfft(torch.fft.rfft(e_state + dt * k1, dim=-1) * exp_full, n=nx, dim=-1)
            k2 = _rhs(step + 1, t1, stage)
            e_diff = torch.fft.irfft(torch.fft.rfft(e_state + 0.5 * dt * k1, dim=-1) * exp_full, n=nx, dim=-1)
            e_state = e_diff + 0.5 * dt * k2
            for oi in rec_map.get(step + 1, []):
                out_rec[:, :, :, oi] = e_state
        return out_rec

    e_shell = torch.zeros_like(u_act_emb)
    e1 = _run_shell_pass(ord1_shell, u_act_emb)
    if ord1_shell.any():
        e_shell[:, ord1_shell] = e1
    if ord2_shell.any():
        u_plus_1 = u_act_emb.clone()
        if ord1_shell.any():
            u_plus_1[:, ord1_shell] = e1
        e2 = _run_shell_pass(ord2_shell, u_plus_1)
        e_shell[:, ord2_shell] = e2
    return e_shell


def _compute_cubic_flux_nl_act(
    u_state_rec: torch.Tensor,
    idx_ref: MultiIndexSet,
    triple_ref: WickTripleProduct,
    omega_masked: torch.Tensor,
    dealias_mask: torch.Tensor,
    act_all_ids: torch.Tensor,
) -> torch.Tensor:
    bs, j_ref, nx, nt_rec = u_state_rec.shape
    flat = u_state_rec.permute(0, 3, 1, 2).reshape(bs * nt_rec, j_ref, nx)
    nl = cubic_flux_nl_op(flat, idx_ref, omega_masked, dealias_mask, triple_ref)
    return nl.reshape(bs, nt_rec, j_ref, nx).permute(0, 2, 3, 1)[:, act_all_ids]


def estimate_3way_dwr_cubic_flux(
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
    dt: float = 1.0e-3,
    triple_act: WickTripleProduct | None = None,
    triple_ref: WickTripleProduct | None = None,
) -> Dict[str, object]:
    """Compute Theorem 1 3-way hybrid DWR decomposition on cubic-flux Modified Burgers."""
    device = u_act.device
    dtype = u_act.dtype
    nx = u_act.shape[2]
    if triple_act is None:
        triple_act = WickTripleProduct(idx_act).to(device)
    if triple_ref is None:
        triple_ref = WickTripleProduct(idx_ref).to(device)
    if loc_mask is None:
        loc_mask = compute_top20_grad_mask(u_act[:, 0])

    _, dealias_mask, omega_masked = _cubic_flux_spectral_ops(nx, device, dtype)
    parts = partition_truncation_shells(idx_ref, kx, kt_act, p_act)
    u_emb = embed_active_state_into_ref(u_act, idx_act, idx_ref, kx, kt_act, kt_ref)

    e_shell = solve_tangent_shell_cubic_flux(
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
    )
    eta_kt = _eval_shell_qois(e_shell[:, parts["Kt"].to(device)], t_rec, loc_mask)[qname]
    eta_p = _eval_shell_qois(e_shell[:, parts["P"].to(device)], t_rec, loc_mask)[qname]
    eta_corner = _eval_shell_qois(e_shell[:, parts["corner"].to(device)], t_rec, loc_mask)[qname]

    z_act = solve_active_adjoint_cubic_flux(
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
    )

    if res_act is not None:
        integrand_nn = -(res_act * z_act).sum(dim=1).mean(dim=1)
        eta_pde = torch.trapezoid(integrand_nn, t_rec, dim=1)
        eta_ic = ((u0_col - u_act[:, 0, :, 0]) * z_act[:, 0, :, 0]).mean(dim=1)
        if u_act.shape[1] > 1:
            eta_ic = eta_ic + ((-u_act[:, 1:, :, 0]) * z_act[:, 1:, :, 0]).sum(dim=1).mean(dim=1)
        eta_nn = eta_pde + eta_ic
        e_nn_tan = solve_active_tangent_cubic_flux(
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
        )
        eta_nn_quad = _eval_shell_qois(e_nn_tan[:, 1:], t_rec, loc_mask)[qname]
        bs, ja, _, nt_rec = e_nn_tan.shape
        u_flat = u_act.permute(0, 3, 1, 2).reshape(bs * nt_rec, ja, nx)
        v_flat = e_nn_tan.permute(0, 3, 1, 2).reshape(bs * nt_rec, ja, nx)
        nl_hess_flat = cubic_flux_hess_half(
            u_flat, v_flat, idx_act, omega_masked, dealias_mask, triple_act
        )
        nl_hess = nl_hess_flat.reshape(bs, nt_rec, ja, nx).permute(0, 2, 3, 1)
        eta_nn_hess = torch.trapezoid(-(nl_hess * z_act).sum(dim=1).mean(dim=1), t_rec, dim=1)
    else:
        eta_nn = torch.zeros(u_act.shape[0], device=device, dtype=dtype)
        eta_nn_quad = torch.zeros(u_act.shape[0], device=device, dtype=dtype)
        eta_nn_hess = torch.zeros(u_act.shape[0], device=device, dtype=dtype)

    pad = (0,) * (kx * (kt_ref - kt_act))
    act_all_ids = torch.tensor(
        [idx_ref.index_to_id[a + pad] for a in idx_act.indices],
        device=device,
        dtype=torch.long,
    )
    nl_base = _compute_cubic_flux_nl_act(u_emb, idx_ref, triple_ref, omega_masked, dealias_mask, act_all_ids)
    if idx_act.p <= 1 and idx_ref.p >= 2:
        bs, ja, _, nt_rec = u_act.shape
        ua_flat = u_act.permute(0, 3, 1, 2).reshape(bs * nt_rec, ja, nx)
        nl_act_flat = cubic_flux_nl_op(ua_flat, idx_act, omega_masked, dealias_mask, triple_act)
        nl_act_base = nl_act_flat.reshape(bs, nt_rec, ja, nx).permute(0, 2, 3, 1)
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
            delta_nl = _compute_cubic_flux_nl_act(
                u_plus, idx_ref, triple_ref, omega_masked, dealias_mask, act_all_ids
            ) - base_nl
            integrand = -(delta_nl * z_act).sum(dim=1).mean(dim=1)
            fb[sname] = torch.trapezoid(integrand, t_rec, dim=1)
        else:
            fb[sname] = torch.zeros(u_act.shape[0], device=device, dtype=dtype)

    eta_nn_v2_ic = eta_nn + eta_nn_quad + eta_nn_hess
    eta_nn_ho_ic = eta_nn_quad + eta_nn_hess
    rho_lin_ic = eta_nn_ho_ic.abs() / (eta_nn.abs() + eta_nn_ho_ic.abs() + 1.0e-12)

    eta_nn_m = float(eta_nn.mean().item())
    eta_nn_q_m = float(eta_nn_quad.mean().item())
    eta_nn_h_m = float(eta_nn_hess.mean().item())
    eta_nn_net_m = float(eta_nn_v2_ic.mean().item())
    rho_lin = abs(eta_nn_q_m + eta_nn_h_m) / (abs(eta_nn_m) + abs(eta_nn_q_m + eta_nn_h_m) + 1.0e-12)

    ekt_dir = float(eta_kt.mean().item())
    ep_dir = float(eta_p.mean().item())
    ecorn_dir = float(eta_corner.mean().item())
    ekt_net = float((eta_kt + fb["Kt"]).mean().item())
    ep_net = float((eta_p + fb["P"]).mean().item())
    ecorn_net = float((eta_corner + fb["corner"]).mean().item())
    efb_tot = float(fb["shell"].mean().item())

    return {
        "eta_NN_adj": eta_nn_m,
        "eta_NN_quad": eta_nn_q_m,
        "eta_NN_hess": eta_nn_h_m,
        "eta_NN_net": eta_nn_net_m,
        "eta_NN_net_ic": eta_nn_v2_ic.detach(),
        "eta_NN_adj_ic": eta_nn.detach(),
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
        "eta_total_net": eta_nn_m + ekt_dir + ep_dir + ecorn_dir + efb_tot,
        "eta_total_net_v2": eta_nn_net_m + ekt_net + ep_net + ecorn_net,
        "recommended_axis_v1": recommend_refinement_axis(eta_nn_m, ekt_net, ep_net),
        "recommended_axis": recommend_refinement_axis(eta_nn_net_m, ekt_net, ep_net),
    }
