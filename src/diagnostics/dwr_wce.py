"""Hybrid First+Second-Order Three-Way Goal-Oriented DWR Estimator for WCE Burgers.

Implements Theorem 2 (Paper B v3.0):
  Q(u_ref) - Q(u_hat) = eta_NN^(1) + eta_Kt^net + eta_P^net + eta_corner^net + Q(e_NN) + R_ho
separating neural residual error (via backward active-mode linearized adjoint z_act),
omitted temporal-mode shell error (Delta K_t), and omitted chaos-order shell error (Delta P),
including nonlinear active-mode back-reaction feedback eta_S^fb.
"""

from __future__ import annotations

import math
from typing import Dict, List

import torch

from src.wce.multi_index import MultiIndexSet
from src.wce.spacetime_basis import eval_spatial_fourier_basis, eval_spacetime_basis
from src.wce.wick_hermite import WickTripleProduct


def fast_wick_triple_product(
    u_modes: torch.Tensor,
    v_modes: torch.Tensor,
    triple_product: WickTripleProduct,
    chunk_size: int = 16384,
) -> torch.Tensor:
    """Chunked sparse Wick triple product along mode dim=1."""
    out = torch.zeros_like(u_modes)
    idx_a, idx_b, idx_c, vals = (
        triple_product.idx_a,
        triple_product.idx_b,
        triple_product.idx_c,
        triple_product.values,
    )
    n_nnz = idx_a.numel()
    view_shape = (1, -1) + (1,) * (u_modes.ndim - 2)
    for start in range(0, n_nnz, chunk_size):
        end = min(start + chunk_size, n_nnz)
        terms = (
            u_modes[:, idx_a[start:end]]
            * v_modes[:, idx_b[start:end]]
            * vals[start:end].view(view_shape).to(dtype=u_modes.dtype)
        )
        out.index_add_(1, idx_c[start:end], terms)
    return out


def solve_classical_wce_burgers(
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
    """Heun + spectral-diffusion Classical WCE solver for 1D periodic Itô Burgers."""
    bs, n_x = u0_batch.shape
    device = u0_batch.device
    j_modes = index_set.num_indices
    n_steps = int(round(t_max / dt))

    x_grid = torch.linspace(0.0, 1.0, n_x + 1, device=device)[:-1]
    t_all = torch.linspace(0.0, t_max, n_steps + 1, device=device)
    psi_all = eval_spacetime_basis(x_grid, t_all, kx, kt, t_max=t_max)

    freqs = torch.fft.rfftfreq(n_x, d=1.0 / n_x, device=device)
    omega = 2.0 * math.pi * freqs
    dealias_mask = (freqs.abs() <= (n_x // 3)).to(torch.complex64)
    exp_full = torch.exp(-nu * (omega ** 2) * dt)

    tgt = index_set.coupling_target.to(device)
    src = index_set.coupling_source.to(device)
    mode = index_set.coupling_mode.to(device)
    weight = index_set.coupling_weight.to(device).view(1, -1, 1, 1)
    psi_weighted = sigma * weight * psi_all[mode].unsqueeze(0)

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
        u_hat1 = torch.fft.rfft(u, dim=-1) * dealias_mask
        ux1 = torch.fft.irfft(1j * omega * u_hat1, n=n_x, dim=-1)
        k1 = -fast_wick_triple_product(u, ux1, triple_product)
        if tgt.numel() > 0:
            k1.index_add_(1, tgt, u[:, src] * psi_weighted[:, :, :, step])

        u_stage = torch.fft.irfft(torch.fft.rfft(u + dt * k1, dim=-1) * exp_full, n=n_x, dim=-1)
        u_hat2 = torch.fft.rfft(u_stage, dim=-1) * dealias_mask
        ux2 = torch.fft.irfft(1j * omega * u_hat2, n=n_x, dim=-1)
        k2 = -fast_wick_triple_product(u_stage, ux2, triple_product)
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


def solve_mc_burgers(
    u0: torch.Tensor,
    nu: float,
    sigma: float,
    n_mc: int = 4000,
    kx: int = 3,
    dt: float = 2.0e-3,
    t_max: float = 1.0,
    seed: int = 42,
    t_record: torch.Tensor | None = None,
    batch_chunk: int = 1000,
    loc_mask: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor]:
    """Chunked vectorized exponential-splitting Ito Monte Carlo solver for 1D periodic Burgers.

    Returns mean field `(Nx, Nt_rec)`, unbiased variance `(Nx, Nt_rec)`, and variance-based
    QoIs `(Q_st, Q_T, Q_loc)` with replicate standard errors `(Q_st_se, Q_T_se, Q_loc_se)`.
    """
    device = u0.device
    dtype = u0.dtype
    n_x = u0.numel()
    n_steps = int(round(t_max / dt))
    if t_record is None:
        t_record = torch.tensor([t_max], device=device, dtype=dtype)
    nt_rec = int(t_record.numel())

    x_grid = torch.linspace(0.0, 1.0, n_x + 1, device=device, dtype=dtype)[:-1]
    e_x = eval_spatial_fourier_basis(x_grid, kx, domain_length=1.0).to(dtype=dtype)  # (Nx, Kx)
    ito_drift = -0.5 * (sigma ** 2) * dt * (e_x ** 2).sum(dim=-1).unsqueeze(0)  # (1, Nx)

    freqs = torch.fft.rfftfreq(n_x, d=1.0 / n_x, device=device)
    omega = 2.0 * math.pi * freqs
    dealias_mask = (freqs.abs() <= (n_x // 3)).to(torch.complex128 if dtype == torch.float64 else torch.complex64)
    exp_full = torch.exp(-nu * (omega ** 2) * dt).to(dtype=dtype)
    sqrt_dt = math.sqrt(dt)

    rec_map: Dict[int, List[int]] = {}
    for oi, tv in enumerate(t_record.detach().cpu().tolist()):
        rec_map.setdefault(int(round(float(tv) / dt)), []).append(oi)

    # Split n_mc into chunks of at most batch_chunk and at least 4 replicates (when possible) for SE
    n_rep_target = min(8, n_mc)
    eff_chunk = max(1, min(batch_chunk, int(math.ceil(n_mc / n_rep_target))))
    chunk_sizes: List[int] = []
    rem = n_mc
    while rem > 0:
        sz = min(eff_chunk, rem)
        chunk_sizes.append(sz)
        rem -= sz

    sum_u = torch.zeros((n_x, nt_rec), device=device, dtype=torch.float64)
    sum_u2 = torch.zeros((n_x, nt_rec), device=device, dtype=torch.float64)
    rep_vars: List[torch.Tensor] = []

    for c_idx, sz in enumerate(chunk_sizes):
        gen = torch.Generator(device=device).manual_seed(seed + c_idx)
        u = u0.unsqueeze(0).expand(sz, n_x).clone()
        c_sum = torch.zeros((n_x, nt_rec), device=device, dtype=torch.float64)
        c_sum2 = torch.zeros((n_x, nt_rec), device=device, dtype=torch.float64)

        for oi in rec_map.get(0, []):
            ud = u.double()
            c_sum[:, oi] += ud.sum(dim=0)
            c_sum2[:, oi] += (ud ** 2).sum(dim=0)

        for step in range(n_steps):
            u_hat1 = torch.fft.rfft(u, dim=-1) * dealias_mask
            ux1 = torch.fft.irfft(1j * omega * u_hat1, n=n_x, dim=-1)
            k1 = -u * ux1

            u_stage = torch.fft.irfft(torch.fft.rfft(u + dt * k1, dim=-1) * exp_full, n=n_x, dim=-1)
            u_hat2 = torch.fft.rfft(u_stage, dim=-1) * dealias_mask
            ux2 = torch.fft.irfft(1j * omega * u_hat2, n=n_x, dim=-1)
            k2 = -u_stage * ux2

            u_det_diff = torch.fft.irfft(
                torch.fft.rfft(u + 0.5 * dt * k1, dim=-1) * exp_full, n=n_x, dim=-1
            )
            u_det = u_det_diff + 0.5 * dt * k2

            dW = torch.randn((sz, kx), device=device, generator=gen, dtype=dtype) * sqrt_dt
            phi = sigma * (dW @ e_x.t())
            u = u_det * torch.exp(phi + ito_drift)

            for oi in rec_map.get(step + 1, []):
                ud = u.double()
                c_sum[:, oi] += ud.sum(dim=0)
                c_sum2[:, oi] += (ud ** 2).sum(dim=0)

        sum_u += c_sum
        sum_u2 += c_sum2
        if sz > 1:
            c_mean = c_sum / sz
            c_var = ((c_sum2 - sz * (c_mean ** 2)) / (sz - 1)).clamp_min(0.0)
            rep_vars.append(c_var.to(dtype=dtype))

    u_mean_d = sum_u / n_mc
    denom = max(n_mc - 1, 1)
    u_var_d = ((sum_u2 - n_mc * (u_mean_d ** 2)) / denom).clamp_min(0.0)
    u_mean = u_mean_d.to(dtype=dtype)
    u_var = u_var_d.to(dtype=dtype)

    if loc_mask is None:
        loc_mask = compute_top20_grad_mask(u_mean.unsqueeze(0))[0]
    else:
        loc_mask = loc_mask.to(device=device, dtype=dtype)

    def _q_from_var(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if nt_rec > 1:
            q_st = torch.trapezoid(v.mean(dim=0), t_record, dim=0)
            q_loc = torch.trapezoid((v * loc_mask).mean(dim=0), t_record, dim=0)
        else:
            q_st = v.mean(dim=0)[0]
            q_loc = (v * loc_mask).mean(dim=0)[0]
        q_t = v[:, -1].mean(dim=0)
        return q_st, q_t, q_loc

    q_st, q_t, q_loc = _q_from_var(u_var)
    if len(rep_vars) >= 2:
        q_st_r = torch.stack([_q_from_var(rv)[0] for rv in rep_vars])
        q_t_r = torch.stack([_q_from_var(rv)[1] for rv in rep_vars])
        q_loc_r = torch.stack([_q_from_var(rv)[2] for rv in rep_vars])
        inv_sqrt = 1.0 / math.sqrt(len(rep_vars))
        q_st_se = q_st_r.std(unbiased=True) * inv_sqrt
        q_t_se = q_t_r.std(unbiased=True) * inv_sqrt
        q_loc_se = q_loc_r.std(unbiased=True) * inv_sqrt
    else:
        zero = torch.zeros((), device=device, dtype=dtype)
        q_st_se = zero
        q_t_se = zero
        q_loc_se = zero

    return {
        "u_mean": u_mean,
        "u_var": u_var,
        "Q_st": q_st,
        "Q_T": q_t,
        "Q_loc": q_loc,
        "Q_st_se": q_st_se,
        "Q_T_se": q_t_se,
        "Q_loc_se": q_loc_se,
    }


def compute_top20_grad_mask(u0_mean: torch.Tensor) -> torch.Tensor:
    """Return binary mask (B, Nx, Nt) selecting top-20% |d_x u_0| cells per IC."""
    bs, nx, _nt = u0_mean.shape
    dx = 1.0 / nx
    du_dx = (torch.roll(u0_mean, -1, dims=1) - torch.roll(u0_mean, 1, dims=1)) / (2.0 * dx)
    abs_g = du_dx.abs()
    q80 = torch.quantile(abs_g.reshape(bs, -1), 0.80, dim=1, keepdim=True).reshape(bs, 1, 1)
    return (abs_g >= q80).to(u0_mean.dtype)


def compute_qois(
    u_wce: torch.Tensor,
    t_grid: torch.Tensor,
    loc_mask: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor]:
    """Compute (Q_st, Q_T, Q_loc) quadratic variance QoIs from stochastic modes u_wce[:, 1:]."""
    if loc_mask is None:
        loc_mask = compute_top20_grad_mask(u_wce[:, 0])
    var = (u_wce[:, 1:] ** 2).sum(dim=1)
    return {
        "Q_st": torch.trapezoid(var.mean(dim=1), t_grid, dim=1),
        "Q_T": var[:, :, -1].mean(dim=1),
        "Q_loc": torch.trapezoid((var * loc_mask).mean(dim=1), t_grid, dim=1),
    }


def _eval_shell_qois(
    e_shell: torch.Tensor, t_grid: torch.Tensor, loc_mask: torch.Tensor
) -> Dict[str, torch.Tensor]:
    var = (e_shell ** 2).sum(dim=1)
    return {
        "Q_st": torch.trapezoid(var.mean(dim=1), t_grid, dim=1),
        "Q_T": var[:, :, -1].mean(dim=1),
        "Q_loc": torch.trapezoid((var * loc_mask).mean(dim=1), t_grid, dim=1),
    }


def _interp_time(field: torch.Tensor, t_grid: torch.Tensor, t_val: float) -> torch.Tensor:
    nt = int(t_grid.numel())
    pos = max(0.0, min(float(t_val) * (nt - 1), float(nt - 1)))
    i0 = min(int(math.floor(pos)), nt - 1)
    i1 = min(i0 + 1, nt - 1)
    w = pos - i0
    if i0 == i1 or w == 0.0:
        return field[..., i0]
    return (1.0 - w) * field[..., i0] + w * field[..., i1]


def partition_truncation_shells(
    idx_ref: MultiIndexSet, kx: int, kt_act: int, p_act: int
) -> Dict[str, torch.Tensor]:
    """Partition J_ref \\ {0} into active, Kt_shell, P_shell, corner_shell, and total shell."""
    max_t = torch.tensor(
        [max((m // kx for m, v in enumerate(a) if v > 0), default=-1) for a in idx_ref.indices],
        dtype=torch.long,
    )
    orders = idx_ref.orders
    is_stoch = orders >= 1
    in_kt = max_t < kt_act
    in_p = orders <= p_act
    return {
        "act_all": (max_t < kt_act) & in_p,
        "act": is_stoch & in_kt & in_p,
        "Kt": is_stoch & (~in_kt) & in_p,
        "P": is_stoch & in_kt & (~in_p),
        "corner": is_stoch & (~in_kt) & (~in_p),
        "shell": is_stoch & (~(in_kt & in_p)),
    }


def embed_active_state_into_ref(
    u_act: torch.Tensor,
    idx_act: MultiIndexSet,
    idx_ref: MultiIndexSet,
    kx: int,
    kt_act: int,
    kt_ref: int,
) -> torch.Tensor:
    """Zero-extend active WCE state (B, J_act, Nx, Nt) into reference shape (B, J_ref, Nx, Nt)."""
    bs, _ja, nx, nt = u_act.shape
    out = torch.zeros((bs, idx_ref.num_indices, nx, nt), device=u_act.device, dtype=u_act.dtype)
    pad = (0,) * (kx * (kt_ref - kt_act))
    map_ids = torch.tensor(
        [idx_ref.index_to_id[a + pad] for a in idx_act.indices],
        device=u_act.device,
        dtype=torch.long,
    )
    out[:, map_ids] = u_act
    return out


def solve_active_adjoint_burgers(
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
    """Solve backward linearized adjoint z_act on J_act for QoI in {Q_st, Q_T, Q_loc}."""
    bs, j_act, nx, nt_rec = u_act.shape
    device = u_act.device
    n_steps = int(round(1.0 / dt))
    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_all = torch.linspace(0.0, 1.0, n_steps + 1, device=device)
    psi_all = eval_spacetime_basis(x_grid, t_all, kx, kt_act, t_max=1.0)

    freqs = torch.fft.rfftfreq(nx, d=1.0 / nx, device=device)
    omega = 2.0 * math.pi * freqs
    dealias_mask = (freqs.abs() <= (nx // 3)).to(torch.complex64)
    exp_full = torch.exp(-nu * (omega ** 2) * dt)

    tgt = idx_act.coupling_target.to(device)
    src = idx_act.coupling_source.to(device)
    mode = idx_act.coupling_mode.to(device)
    weight = idx_act.coupling_weight.to(device).view(1, -1, 1, 1)
    psi_w = sigma * weight * psi_all[mode].unsqueeze(0)

    z = torch.zeros((bs, j_act, nx), device=device, dtype=u_act.dtype)
    if qname == "Q_T":
        z[:, 1:] = 2.0 * u_act[:, 1:, :, -1]

    z_rec = torch.zeros((bs, j_act, nx, nt_rec), device=device, dtype=u_act.dtype)
    rec_map = {int(round(float(tv) / dt)): oi for oi, tv in enumerate(t_rec.tolist())}
    if n_steps in rec_map:
        z_rec[:, :, :, rec_map[n_steps]] = z

    def _adj_rhs(st_t_idx: int, t_val: float, z_cur: torch.Tensor) -> torch.Tensor:
        uc_t = _interp_time(u_act, t_rec, t_val)
        z_hat = torch.fft.rfft(z_cur, dim=-1) * dealias_mask
        zx = torch.fft.irfft(1j * omega * z_hat, n=nx, dim=-1)
        rhs = fast_wick_triple_product(uc_t, zx, triple_act)
        if tgt.numel() > 0:
            rhs.index_add_(1, src, z_cur[:, tgt] * psi_w[:, :, :, st_t_idx])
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


def solve_tangent_shell_burgers(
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
    """Solve decoupled lower-triangular tangent PDE on omitted shells (order 1 then order 2)."""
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
    dealias_mask = (freqs.abs() <= (nx // 3)).to(torch.complex64)
    exp_full = torch.exp(-nu * (omega ** 2) * dt)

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
        sr_hat = torch.fft.rfft(source_field_rec, dim=2) * dealias_mask.view(1, 1, -1, 1)
        sr_x = torch.fft.irfft(1j * omega.view(1, 1, -1, 1) * sr_hat, n=nx, dim=2)
        nl_rec = -fast_wick_triple_product(
            sf_flat,
            sr_x.permute(0, 3, 1, 2).reshape(bs * nt_rec, j_ref, nx),
            triple_ref,
        ).reshape(bs, nt_rec, j_ref, nx).permute(0, 2, 3, 1)[:, ids]

        in_ids_map = torch.full((j_ref,), -1, dtype=torch.long, device=device)
        in_ids_map[ids] = torch.arange(ids.numel(), device=device)
        e_mask = in_ids_map[tgt] >= 0
        e_tgt_local = in_ids_map[tgt[e_mask]]
        e_src = src[e_mask]
        e_psi = psi_weighted[:, e_mask]

        e_state = torch.zeros((bs, ids.numel(), nx), device=device, dtype=u_act_emb.dtype)
        for oi in rec_map.get(0, []):
            out_rec[:, :, :, oi] = e_state

        def _rhs(st_idx: int, tv: float, state: torch.Tensor) -> torch.Tensor:
            u0_t = _interp_time(u_base, t_rec, tv).unsqueeze(1)
            nl_t = _interp_time(nl_rec, t_rec, tv)
            prod_hat = torch.fft.rfft(u0_t * state, dim=-1) * dealias_mask
            rhs_val = -torch.fft.irfft(1j * omega * prod_hat, n=nx, dim=-1) + nl_t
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


def _compute_burgers_nl_act(
    u_state_rec: torch.Tensor,
    triple_ref: WickTripleProduct,
    act_all_ids: torch.Tensor,
) -> torch.Tensor:
    bs, j_ref, nx, nt_rec = u_state_rec.shape
    freqs = torch.fft.rfftfreq(nx, d=1.0 / nx, device=u_state_rec.device)
    omega = 2.0 * math.pi * freqs
    dealias_mask = (freqs.abs() <= (nx // 3)).to(torch.complex64)
    u_hat = torch.fft.rfft(u_state_rec, dim=2) * dealias_mask.view(1, 1, -1, 1)
    ux = torch.fft.irfft(1j * omega.view(1, 1, -1, 1) * u_hat, n=nx, dim=2)
    flat = u_state_rec.permute(0, 3, 1, 2).reshape(bs * nt_rec, j_ref, nx)
    ux_flat = ux.permute(0, 3, 1, 2).reshape(bs * nt_rec, j_ref, nx)
    nl = fast_wick_triple_product(flat, ux_flat, triple_ref)
    return nl.reshape(bs, nt_rec, j_ref, nx).permute(0, 2, 3, 1)[:, act_all_ids]


def solve_active_tangent_burgers(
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
    """Solve forward linearized active-subspace tangent PDE for neural error e_NN."""
    bs, j_act, nx, nt_rec = u_act.shape
    device = u_act.device
    n_steps = int(round(1.0 / dt))
    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_all = torch.linspace(0.0, 1.0, n_steps + 1, device=device)
    psi_all = eval_spacetime_basis(x_grid, t_all, kx, kt_act, t_max=1.0)

    freqs = torch.fft.rfftfreq(nx, d=1.0 / nx, device=device)
    omega = 2.0 * math.pi * freqs
    dealias_mask = (freqs.abs() <= (nx // 3)).to(torch.complex64)
    exp_full = torch.exp(-nu * (omega ** 2) * dt)

    tgt = idx_act.coupling_target.to(device)
    src = idx_act.coupling_source.to(device)
    mode = idx_act.coupling_mode.to(device)
    weight = idx_act.coupling_weight.to(device).view(1, -1, 1, 1)
    psi_w = sigma * weight * psi_all[mode].unsqueeze(0)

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
        prod = fast_wick_triple_product(uc_t, state, triple_act)
        prod_hat = torch.fft.rfft(prod, dim=-1) * dealias_mask
        rhs_val = -torch.fft.irfft(1j * omega * prod_hat, n=nx, dim=-1) - r_t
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


def recommend_refinement_axis(
    eta_nn: float, eta_kt: float, eta_p: float
) -> str:
    """Return dominant refinement axis among {'NN', 'Kt', 'P'} by largest |eta|."""
    scores = {"NN": abs(eta_nn), "Kt": abs(eta_kt), "P": abs(eta_p)}
    return max(scores.items(), key=lambda kv: kv[1])[0]


def estimate_3way_dwr_burgers(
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
    dt: float = 4.0e-3,
    triple_act: WickTripleProduct | None = None,
    triple_ref: WickTripleProduct | None = None,
) -> Dict[str, object]:
    """Compute (eta_NN_adj, eta_Kt_direct, eta_P_direct, eta_Kt_net, eta_P_net, eta_fb_total)."""
    device = u_act.device
    if triple_act is None:
        triple_act = WickTripleProduct(idx_act).to(device)
    if triple_ref is None:
        triple_ref = WickTripleProduct(idx_ref).to(device)
    if loc_mask is None:
        loc_mask = compute_top20_grad_mask(u_act[:, 0])

    parts = partition_truncation_shells(idx_ref, kx, kt_act, p_act)
    u_emb = embed_active_state_into_ref(u_act, idx_act, idx_ref, kx, kt_act, kt_ref)

    e_shell = solve_tangent_shell_burgers(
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

    z_act = solve_active_adjoint_burgers(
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

    # Neural error indicator eta_NN^(1) and second-order active tangent + PDE-Hessian correction eta_NN^(2)
    if res_act is not None:
        integrand_nn = -(res_act * z_act).sum(dim=1).mean(dim=1)
        eta_pde = torch.trapezoid(integrand_nn, t_rec, dim=1)
        eta_ic = ((u0_col - u_act[:, 0, :, 0]) * z_act[:, 0, :, 0]).mean(dim=1)
        if u_act.shape[1] > 1:
            eta_ic = eta_ic + ((-u_act[:, 1:, :, 0]) * z_act[:, 1:, :, 0]).sum(dim=1).mean(dim=1)
        eta_nn = eta_pde + eta_ic
        e_nn_tan = solve_active_tangent_burgers(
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
        # Free O(||e_NN||^2) PDE-Hessian contraction: 0.5 * D^2 N_act(u)[e_tan, e_tan] = 0.5 * d_x Pi_act(e_tan^2)
        bs, ja, nx, nt_rec = e_nn_tan.shape
        freqs = torch.fft.rfftfreq(nx, d=1.0 / nx, device=device)
        omega = 2.0 * math.pi * freqs
        dealias_mask = (freqs.abs() <= (nx // 3)).to(torch.complex64)
        e_flat = e_nn_tan.permute(0, 3, 1, 2).reshape(bs * nt_rec, ja, nx)
        e2_flat = fast_wick_triple_product(e_flat, e_flat, triple_act)
        e2 = e2_flat.reshape(bs, nt_rec, ja, nx).permute(0, 2, 3, 1)
        e2_hat = torch.fft.rfft(e2, dim=2) * dealias_mask.view(1, 1, -1, 1)
        nl_hess = 0.5 * torch.fft.irfft(1j * omega.view(1, 1, -1, 1) * e2_hat, n=nx, dim=2)
        eta_nn_hess = torch.trapezoid(-(nl_hess * z_act).sum(dim=1).mean(dim=1), t_rec, dim=1)
    else:
        eta_nn = torch.zeros(u_act.shape[0], device=device, dtype=u_act.dtype)
        eta_nn_quad = torch.zeros(u_act.shape[0], device=device, dtype=u_act.dtype)
        eta_nn_hess = torch.zeros(u_act.shape[0], device=device, dtype=u_act.dtype)

    # Active-mode nonlinear back-reaction from omitted shells
    pad = (0,) * (kx * (kt_ref - kt_act))
    act_all_ids = torch.tensor(
        [idx_ref.index_to_id[a + pad] for a in idx_act.indices],
        device=device,
        dtype=torch.long,
    )
    nl_base = _compute_burgers_nl_act(u_emb, triple_ref, act_all_ids)
    fb = {}
    for sname in ("Kt", "P", "corner", "shell"):
        smask = parts[sname].to(device)
        if smask.any():
            u_plus = u_emb.clone()
            u_plus[:, smask] = e_shell[:, smask]
            delta_nl = _compute_burgers_nl_act(u_plus, triple_ref, act_all_ids) - nl_base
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
    ekt_net = float((eta_kt + fb["Kt"]).mean().item())
    ep_net = float((eta_p + fb["P"]).mean().item())
    ecorn_net = float((eta_corner + fb["corner"]).mean().item())
    efb_tot = float(fb["shell"].mean().item())
    etot_dir = eta_nn_m + ekt_dir + ep_dir + ecorn_dir
    etot_net = eta_nn_m + ekt_dir + ep_dir + ecorn_dir + efb_tot
    etot_net_v2 = eta_nn_net_m + ekt_net + ep_net + ecorn_net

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
        "eta_Kt_net": ekt_net,
        "eta_P_net": ep_net,
        "eta_corner_net": ecorn_net,
        "eta_fb_total": efb_tot,
        "eta_total_direct": etot_dir,
        "eta_total_net": etot_net,
        "eta_total_net_v2": etot_net_v2,
        "recommended_axis_v1": recommend_refinement_axis(eta_nn_m, ekt_net, ep_net),
        "recommended_axis": recommend_refinement_axis(eta_nn_net_m, ekt_net, ep_net),
    }
