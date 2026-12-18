"""E12: Hybrid First+Second-Order 3-Way Goal-Oriented DWR Verification.

Verifies the unified error decomposition for quadratic variance QoIs
  Q(u) = sum_{|alpha| >= 1} M(u_alpha, u_alpha)
across:
  Part A: Decoupled lower-triangular 2nd-order shell DWR (eta_Kt, eta_P, eta_corner)
          PLUS nonlinear active-mode back-reaction feedback (eta_fb = -<Delta R_act, z_act>)
          on exact coarse WCE solvers for both Burgers (nu=0.04, sig=0.15) and
          Allen-Cahn (eps=0.08, sig=0.28, fast C_{2,2} closure) relative to
          reference (Kx=3, Kt=7, P=2, J=253).
  Part B: Full 3-way split on Paper A's real trained burgers_v3 seed-42 checkpoint
          (Kx=3, Kt=5, P=2, J=136) separating:
            - eta_NN (discrete backward linearized adjoint on active J=136 modes)
            - eta_Kt (2nd-order shell DWR on omitted Kt: 5 -> 7 shell + feedback)
          across ID (nu=0.04, sig=0.15) and OOD (nu=0.02, sig=0.20).

QoIs tested:
  1. Q_st:  space-time integrated variance
  2. Q_T:   terminal-time variance at t=1
  3. Q_loc: variance concentrated in top-20% base-flow gradient |d_x u_0| cells

Saves results to results/gap_audit/e12_dwr_3way_decomposition.json.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch

from experiments.gap_audit.adaptive_kt_p_dwr import _solve_ac_p1
from experiments.gap_audit.wce_modal_alignment_svd import (
    _fast_triple_product,
    solve_classical_wce_burgers_local,
)
from src.diagnostics import sample_periodic_initial_conditions
from src.wce import (
    MultiIndexSet,
    WickTripleProduct,
    eval_spacetime_basis,
)

ROOT = Path(__file__).resolve().parents[2]
PAPER_A_DIR = ROOT.parent / "gap_1_pi_wce_deeponet"
OUT_PATH = ROOT / "results" / "gap_audit" / "e12_dwr_3way_decomposition.json"


def solve_wce_allencahn_c22(
    u0_batch: torch.Tensor,
    eps: float,
    sigma: float,
    index_set: MultiIndexSet,
    triple_product: WickTripleProduct,
    kx: int = 3,
    kt: int = 5,
    dt: float = 4.0e-3,
    t_max: float = 1.0,
    t_record: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fast Heun + spectral diffusion Classical WCE Allen-Cahn solver with C_{2,2} closure."""
    bs, n_x = u0_batch.shape
    device = u0_batch.device
    j_modes = index_set.num_indices
    n_steps = int(round(t_max / dt))

    x_grid = torch.linspace(0.0, 1.0, n_x + 1, device=device)[:-1]
    t_all = torch.linspace(0.0, t_max, n_steps + 1, device=device)
    psi_all = eval_spacetime_basis(x_grid, t_all, kx, kt, t_max=t_max)

    freqs = torch.fft.rfftfreq(n_x, d=1.0 / n_x, device=device)
    omega = 2.0 * math.pi * freqs
    exp_full = torch.exp(-(eps ** 2) * (omega ** 2) * dt)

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
        u2_1 = _fast_triple_product(u, u, triple_product, chunk=16384)
        u3_1 = _fast_triple_product(u, u2_1, triple_product, chunk=16384)
        k1 = u - u3_1
        if tgt.numel() > 0:
            k1.index_add_(1, tgt, u[:, src] * psi_weighted[:, :, :, step])

        u_stage = torch.fft.irfft(torch.fft.rfft(u + dt * k1, dim=-1) * exp_full, n=n_x, dim=-1)
        u2_2 = _fast_triple_product(u_stage, u_stage, triple_product, chunk=16384)
        u3_2 = _fast_triple_product(u_stage, u2_2, triple_product, chunk=16384)
        k2 = u_stage - u3_2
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


def _compute_top20_grad_mask(u0_mean: torch.Tensor) -> torch.Tensor:
    bs, nx, _nt = u0_mean.shape
    dx = 1.0 / nx
    du_dx = (torch.roll(u0_mean, -1, dims=1) - torch.roll(u0_mean, 1, dims=1)) / (2.0 * dx)
    abs_g = du_dx.abs()
    q80 = torch.quantile(abs_g.reshape(bs, -1), 0.80, dim=1, keepdim=True).reshape(bs, 1, 1)
    return (abs_g >= q80).to(u0_mean.dtype)


def _eval_3qois(
    u_wce: torch.Tensor, t_grid: torch.Tensor, loc_mask: torch.Tensor
) -> Dict[str, torch.Tensor]:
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


def _embed_coarse_into_ref(
    u_coarse: torch.Tensor,
    idx_coarse: MultiIndexSet,
    idx_ref: MultiIndexSet,
    kx: int,
    kt_coarse: int,
    kt_ref: int,
) -> torch.Tensor:
    bs, _jc, nx, nt = u_coarse.shape
    out = torch.zeros(
        (bs, idx_ref.num_indices, nx, nt), device=u_coarse.device, dtype=u_coarse.dtype
    )
    pad = (0,) * (kx * (kt_ref - kt_coarse))
    map_ids = [idx_ref.index_to_id[a + pad] for a in idx_coarse.indices]
    out[:, torch.tensor(map_ids, device=u_coarse.device, dtype=torch.long)] = u_coarse
    return out


def _partition_shells(
    idx_ref: MultiIndexSet, kx: int, kt_coarse: int, p_coarse: int
) -> Dict[str, torch.Tensor]:
    max_t = torch.tensor(
        [max((m // kx for m, v in enumerate(a) if v > 0), default=-1) for a in idx_ref.indices],
        dtype=torch.long,
    )
    orders = idx_ref.orders
    is_stoch = orders >= 1
    in_kt = max_t < kt_coarse
    in_p = orders <= p_coarse
    return {
        "act_all": (max_t < kt_coarse) & in_p,
        "act": is_stoch & in_kt & in_p,
        "Kt": is_stoch & (~in_kt) & in_p,
        "P": is_stoch & in_kt & (~in_p),
        "corner": is_stoch & (~in_kt) & (~in_p),
        "shell": is_stoch & (~(in_kt & in_p)),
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


def _solve_linear_tangent_shells(
    pde: str,
    u_coarse_emb: torch.Tensor,
    idx_ref: MultiIndexSet,
    parts: Dict[str, torch.Tensor],
    kx: int,
    kt_ref: int,
    t_rec: torch.Tensor,
    diff_coeff: float,
    sigma: float,
    triple_ref: WickTripleProduct,
    dt: float = 4.0e-3,
) -> torch.Tensor:
    """Solve decoupled lower-triangular tangent PDE for omitted shell modes (order 1 then order 2)."""
    bs, j_ref, nx, nt_rec = u_coarse_emb.shape
    device = u_coarse_emb.device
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
    d_coef = diff_coeff if pde == "burgers" else (diff_coeff ** 2)
    exp_full = torch.exp(-d_coef * (omega ** 2) * dt)

    tgt = idx_ref.coupling_target.to(device)
    src = idx_ref.coupling_source.to(device)
    mode = idx_ref.coupling_mode.to(device)
    weight = idx_ref.coupling_weight.to(device).view(1, -1, 1, 1)
    psi_weighted = sigma * weight * psi_all[mode].unsqueeze(0)

    rec_map: Dict[int, List[int]] = {}
    for oi, tv in enumerate(t_rec.tolist()):
        rec_map.setdefault(int(round(float(tv) / dt)), []).append(oi)
    u_base = u_coarse_emb[:, 0]

    def _run_shell_pass(target_mask: torch.Tensor, source_field_rec: torch.Tensor) -> torch.Tensor:
        ids = torch.nonzero(target_mask, as_tuple=False).squeeze(-1)
        out_rec = torch.zeros((bs, ids.numel(), nx, nt_rec), device=device, dtype=u_coarse_emb.dtype)
        if ids.numel() == 0:
            return out_rec

        sf_flat = source_field_rec.permute(0, 3, 1, 2).reshape(bs * nt_rec, j_ref, nx)
        if pde == "burgers":
            sr_hat = torch.fft.rfft(source_field_rec, dim=2) * dealias_mask.view(1, 1, -1, 1)
            sr_x = torch.fft.irfft(1j * omega.view(1, 1, -1, 1) * sr_hat, n=nx, dim=2)
            nl_rec = -_fast_triple_product(
                sf_flat,
                sr_x.permute(0, 3, 1, 2).reshape(bs * nt_rec, j_ref, nx),
                triple_ref,
            ).reshape(bs, nt_rec, j_ref, nx).permute(0, 2, 3, 1)[:, ids]
        else:
            sf2 = _fast_triple_product(sf_flat, sf_flat, triple_ref)
            nl_rec = -_fast_triple_product(sf_flat, sf2, triple_ref).reshape(
                bs, nt_rec, j_ref, nx
            ).permute(0, 2, 3, 1)[:, ids]

        in_ids_map = torch.full((j_ref,), -1, dtype=torch.long, device=device)
        in_ids_map[ids] = torch.arange(ids.numel(), device=device)
        e_mask = in_ids_map[tgt] >= 0
        e_tgt_local = in_ids_map[tgt[e_mask]]
        e_src = src[e_mask]
        e_psi = psi_weighted[:, e_mask]

        ac_var1_rec = (source_field_rec[:, idx_ref.orders.to(device) == 1] ** 2).sum(dim=1)

        e_state = torch.zeros((bs, ids.numel(), nx), device=device, dtype=u_coarse_emb.dtype)
        for oi in rec_map.get(0, []):
            out_rec[:, :, :, oi] = e_state

        def _rhs(st_idx: int, tv: float, state: torch.Tensor) -> torch.Tensor:
            u0_t = _interp_time(u_base, t_rec, tv).unsqueeze(1)
            nl_t = _interp_time(nl_rec, t_rec, tv)
            if pde == "burgers":
                prod_hat = torch.fft.rfft(u0_t * state, dim=-1) * dealias_mask
                lin = -torch.fft.irfft(1j * omega * prod_hat, n=nx, dim=-1)
            else:
                v1_t = _interp_time(ac_var1_rec, t_rec, tv).unsqueeze(1)
                lin = (1.0 - 3.0 * (u0_t ** 2 + v1_t)) * state
            rhs_val = lin + nl_t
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

    e1_rec = _run_shell_pass(ord1_shell, u_coarse_emb)
    u_ext = u_coarse_emb.clone()
    if ord1_shell.any():
        u_ext[:, ord1_shell] = e1_rec
    e2_rec = _run_shell_pass(ord2_shell, u_ext)
    e_shell_all = torch.zeros_like(u_coarse_emb)
    if ord1_shell.any():
        e_shell_all[:, ord1_shell] = e1_rec
    if ord2_shell.any():
        e_shell_all[:, ord2_shell] = e2_rec
    return e_shell_all


def _solve_active_adjoint(
    pde: str,
    u_coarse: torch.Tensor,
    idx_c: MultiIndexSet,
    tri_c: WickTripleProduct,
    kx: int,
    kt_c: int,
    t_rec: torch.Tensor,
    loc_mask: torch.Tensor,
    diff_coeff: float,
    sigma: float,
    qname: str,
    dt: float = 4.0e-3,
) -> torch.Tensor:
    """Solve backward linearized adjoint z_act on J_act for QoI in {Q_st, Q_T, Q_loc}."""
    bs, j_act, nx, nt_rec = u_coarse.shape
    device = u_coarse.device
    n_steps = int(round(1.0 / dt))
    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_all = torch.linspace(0.0, 1.0, n_steps + 1, device=device)
    psi_all = eval_spacetime_basis(x_grid, t_all, kx, kt_c, t_max=1.0)

    freqs = torch.fft.rfftfreq(nx, d=1.0 / nx, device=device)
    omega = 2.0 * math.pi * freqs
    dealias_mask = (freqs.abs() <= (nx // 3)).to(torch.complex64)
    d_coef = diff_coeff if pde == "burgers" else (diff_coeff ** 2)
    exp_full = torch.exp(-d_coef * (omega ** 2) * dt)

    tgt = idx_c.coupling_target.to(device)
    src = idx_c.coupling_source.to(device)
    mode = idx_c.coupling_mode.to(device)
    weight = idx_c.coupling_weight.to(device).view(1, -1, 1, 1)
    psi_w = sigma * weight * psi_all[mode].unsqueeze(0)

    # Precompute u_c^2 on rec grid for Allen-Cahn adjoint
    uc2_rec = None
    if pde == "allen_cahn":
        uc_flat = u_coarse.permute(0, 3, 1, 2).reshape(bs * nt_rec, j_act, nx)
        uc2_rec = _fast_triple_product(uc_flat, uc_flat, tri_c).reshape(
            bs, nt_rec, j_act, nx
        ).permute(0, 2, 3, 1)

    z = torch.zeros((bs, j_act, nx), device=device, dtype=u_coarse.dtype)
    if qname == "Q_T":
        z[:, 1:] = 2.0 * u_coarse[:, 1:, :, -1]

    z_rec = torch.zeros((bs, j_act, nx, nt_rec), device=device, dtype=u_coarse.dtype)
    rec_map = {int(round(float(tv) / dt)): oi for oi, tv in enumerate(t_rec.tolist())}
    if n_steps in rec_map:
        z_rec[:, :, :, rec_map[n_steps]] = z

    def _adj_rhs(st_t_idx: int, t_val: float, z_cur: torch.Tensor) -> torch.Tensor:
        uc_t = _interp_time(u_coarse, t_rec, t_val)
        if pde == "burgers":
            z_hat = torch.fft.rfft(z_cur, dim=-1) * dealias_mask
            zx = torch.fft.irfft(1j * omega * z_hat, n=nx, dim=-1)
            rhs = _fast_triple_product(uc_t, zx, tri_c)
        else:
            assert uc2_rec is not None
            uc2_t = _interp_time(uc2_rec, t_rec, t_val)
            rhs = z_cur - 3.0 * _fast_triple_product(uc2_t, z_cur, tri_c)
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


def _compute_nl_act(
    pde: str,
    u_state_rec: torch.Tensor,
    triple_ref: WickTripleProduct,
    act_all_ids: torch.Tensor,
) -> torch.Tensor:
    """Evaluate active-mode nonlinear operator N_act(u_state) on (B, J_ref, Nx, Nt_rec)."""
    bs, j_ref, nx, nt_rec = u_state_rec.shape
    flat = u_state_rec.permute(0, 3, 1, 2).reshape(bs * nt_rec, j_ref, nx)
    if pde == "burgers":
        freqs = torch.fft.rfftfreq(nx, d=1.0 / nx, device=u_state_rec.device)
        omega = 2.0 * math.pi * freqs
        dealias_mask = (freqs.abs() <= (nx // 3)).to(torch.complex64)
        u_hat = torch.fft.rfft(u_state_rec, dim=2) * dealias_mask.view(1, 1, -1, 1)
        ux = torch.fft.irfft(1j * omega.view(1, 1, -1, 1) * u_hat, n=nx, dim=2)
        ux_flat = ux.permute(0, 3, 1, 2).reshape(bs * nt_rec, j_ref, nx)
        nl = _fast_triple_product(flat, ux_flat, triple_ref)
    else:
        u2 = _fast_triple_product(flat, flat, triple_ref)
        nl = _fast_triple_product(flat, u2, triple_ref)
    return nl.reshape(bs, nt_rec, j_ref, nx).permute(0, 2, 3, 1)[:, act_all_ids]


def run_part_a(device: torch.device) -> Dict[str, object]:
    nx, nt = 32, 21
    kx = 3
    kt_ref, p_ref = 7, 2
    dt = 4.0e-3
    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_rec = torch.linspace(0.0, 1.0, nt, device=device)
    gen = torch.Generator(device=device).manual_seed(2026)
    u0 = sample_periodic_initial_conditions(4, x_grid, generator=gen)

    idx_ref = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=p_ref)
    tri_ref = WickTripleProduct(idx_ref)

    coarse_configs = [(3, 2), (5, 1), (5, 2)]
    results_a: Dict[str, object] = {}

    for pde, param_val, sig_val in [("burgers", 0.04, 0.15), ("allen_cahn", 0.08, 0.28)]:
        if pde == "burgers":
            u_ref = solve_classical_wce_burgers_local(
                u0, nu=param_val, sigma=sig_val, index_set=idx_ref, triple_product=tri_ref,
                kx=kx, kt=kt_ref, dt=dt, t_record=t_rec,
            )
        else:
            u_ref = solve_wce_allencahn_c22(
                u0, eps=param_val, sigma=sig_val, index_set=idx_ref, triple_product=tri_ref,
                kx=kx, kt=kt_ref, dt=dt, t_record=t_rec,
            )

        loc_mask = _compute_top20_grad_mask(u_ref[:, 0])
        q_ref = _eval_3qois(u_ref, t_rec, loc_mask)

        pde_out: Dict[str, object] = {}
        for kt_c, p_c in coarse_configs:
            idx_c = MultiIndexSet(num_modes_k=kx * kt_c, max_order_p=p_c)
            tri_c = WickTripleProduct(idx_c)
            if pde == "burgers":
                u_c = solve_classical_wce_burgers_local(
                    u0, nu=param_val, sigma=sig_val, index_set=idx_c, triple_product=tri_c,
                    kx=kx, kt=kt_c, dt=dt, t_record=t_rec,
                )
            elif p_c == 2:
                u_c = solve_wce_allencahn_c22(
                    u0, eps=param_val, sigma=sig_val, index_set=idx_c, triple_product=tri_c,
                    kx=kx, kt=kt_c, dt=dt, t_record=t_rec,
                )
            else:
                u_c = _solve_ac_p1(
                    u0, eps=param_val, sigma=sig_val, idx=idx_c, kx=kx, kt=kt_c,
                    dt=dt, t_rec=t_rec,
                )

            u_c_emb = _embed_coarse_into_ref(u_c, idx_c, idx_ref, kx, kt_c, kt_ref)
            q_c = _eval_3qois(u_c_emb, t_rec, loc_mask)
            parts = _partition_shells(idx_ref, kx, kt_c, p_c)

            e_shell = _solve_linear_tangent_shells(
                pde=pde,
                u_coarse_emb=u_c_emb,
                idx_ref=idx_ref,
                parts=parts,
                kx=kx,
                kt_ref=kt_ref,
                t_rec=t_rec,
                diff_coeff=param_val,
                sigma=sig_val,
                triple_ref=tri_ref,
                dt=dt,
            )
            eta_kt = _eval_shell_qois(e_shell[:, parts["Kt"]], t_rec, loc_mask)
            eta_p = _eval_shell_qois(e_shell[:, parts["P"]], t_rec, loc_mask)
            eta_corner = _eval_shell_qois(e_shell[:, parts["corner"]], t_rec, loc_mask)

            # Active-mode nonlinear back-reaction perturbation Delta N_act(e_S)
            pad = (0,) * (kx * (kt_ref - kt_c))
            act_all_ids = torch.tensor(
                [idx_ref.index_to_id[a + pad] for a in idx_c.indices],
                device=device,
                dtype=torch.long,
            )
            nl_base = _compute_nl_act(pde, u_c_emb, tri_ref, act_all_ids)
            delta_nl: Dict[str, torch.Tensor] = {}
            for sname, smask in [("Kt", parts["Kt"]), ("P", parts["P"]), ("corner", parts["corner"]), ("all", parts["shell"])]:
                if smask.any():
                    u_plus = u_c_emb.clone()
                    u_plus[:, smask] = e_shell[:, smask]
                    delta_nl[sname] = _compute_nl_act(pde, u_plus, tri_ref, act_all_ids) - nl_base
                else:
                    delta_nl[sname] = torch.zeros_like(nl_base)

            cfg_key = f"Kt{kt_c}_P{p_c}_J{idx_c.num_indices}"
            cfg_out: Dict[str, object] = {}
            for qname in ("Q_st", "Q_T", "Q_loc"):
                z_act = _solve_active_adjoint(
                    pde=pde,
                    u_coarse=u_c,
                    idx_c=idx_c,
                    tri_c=tri_c,
                    kx=kx,
                    kt_c=kt_c,
                    t_rec=t_rec,
                    loc_mask=loc_mask,
                    diff_coeff=param_val,
                    sigma=sig_val,
                    qname=qname,
                    dt=dt,
                )
                fb_vals = {}
                for sname in ("Kt", "P", "corner", "all"):
                    integrand = -(delta_nl[sname] * z_act).sum(dim=1).mean(dim=1)  # (B, Nt)
                    fb_vals[sname] = float(torch.trapezoid(integrand, t_rec, dim=1).mean().item())

                err_true = (q_ref[qname] - q_c[qname]).mean().item()
                rel_err = abs(err_true) / (abs(q_ref[qname].mean().item()) + 1e-12)
                ekt = eta_kt[qname].mean().item()
                ep = eta_p[qname].mean().item()
                ecorn = eta_corner[qname].mean().item()
                etot_dir = ekt + ep + ecorn
                etot_fb = etot_dir + fb_vals["all"]
                cfg_out[qname] = {
                    "err_true": err_true,
                    "rel_err": rel_err,
                    "eta_Kt_direct": ekt,
                    "eta_P_direct": ep,
                    "eta_corner_direct": ecorn,
                    "eta_Kt_net": ekt + fb_vals["Kt"],
                    "eta_P_net": ep + fb_vals["P"],
                    "eta_corner_net": ecorn + fb_vals["corner"],
                    "eta_fb_total": fb_vals["all"],
                    "eta_total_direct": etot_dir,
                    "eta_total_with_fb": etot_fb,
                    "I_eff_direct": etot_dir / err_true if abs(err_true) > 1e-12 else float("nan"),
                    "I_eff_with_fb": etot_fb / err_true if abs(err_true) > 1e-12 else float("nan"),
                }
            pde_out[cfg_key] = cfg_out
            print(
                f"[PartA {pde:10s} {cfg_key:13s}] "
                f"Q_st(err={cfg_out['Q_st']['rel_err']:.2%}, I_dir={cfg_out['Q_st']['I_eff_direct']:.3f}, I_fb={cfg_out['Q_st']['I_eff_with_fb']:.3f}) | "
                f"Q_T(err={cfg_out['Q_T']['rel_err']:.2%}, I_dir={cfg_out['Q_T']['I_eff_direct']:.3f}, I_fb={cfg_out['Q_T']['I_eff_with_fb']:.3f}) | "
                f"Q_loc(err={cfg_out['Q_loc']['rel_err']:.2%}, I_dir={cfg_out['Q_loc']['I_eff_direct']:.3f}, I_fb={cfg_out['Q_loc']['I_eff_with_fb']:.3f})",
                flush=True,
            )
        results_a[pde] = pde_out
    return results_a


PART_B_SUBPROCESS = r"""
import json
import math
import torch
from experiments.revision_utils import (
    load_selected_v3_ensemble,
    normalize_burgers_theta,
    solve_classical_wce_burgers_vec,
)
from src.wce.multi_index import MultiIndexSet
from src.wce.spacetime_basis import eval_spacetime_basis
from src.wce.wick_hermite import WickTripleProduct

torch.set_num_threads(4)
torch.manual_seed(2026)
device = torch.device("cpu")

models, cfg, idx_act = load_selected_v3_ensemble("burgers", seeds=(42,), device=device)
_seed, model = models[0]
triple_act = WickTripleProduct(idx_act)
prob = cfg["problem"]
kx = cfg["wce"]["num_spatial_modes_Kx"]
kt_act = cfg["wce"]["num_temporal_modes_Kt"]
p_act = cfg["wce"]["chaos_order_P"]

kt_ref = 7
idx_ref = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=p_act)
triple_ref = WickTripleProduct(idx_ref)

nx_branch = 64
nx = 32
nt = 51
dt = 4.0e-3
n_steps = int(round(1.0 / dt))

x64 = torch.linspace(0.0, 1.0, nx_branch + 1, device=device)[:-1]
x32 = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
t_grid = torch.linspace(0.0, 1.0, nt, device=device)

n_ic = 4
gen = torch.Generator(device=device).manual_seed(2026)
c0 = torch.empty((n_ic, 1), device=device).uniform_(0.5, 1.5, generator=gen)
u0_64 = c0.expand(n_ic, nx_branch).clone()
for k in range(1, 4):
    ak = torch.empty((n_ic, 1), device=device).uniform_(-0.5, 0.5, generator=gen) / k
    bk = torch.empty((n_ic, 1), device=device).uniform_(-0.5, 0.5, generator=gen) / k
    ang = 2.0 * math.pi * k * x64.unsqueeze(0)
    u0_64 = u0_64 + ak * torch.cos(ang) + bk * torch.sin(ang)
u0_32 = u0_64[:, ::2].contiguous()

freqs = torch.fft.rfftfreq(nx, d=1.0 / nx, device=device)
omega = 2.0 * math.pi * freqs
dealias_mask = (freqs.abs() <= (nx // 3)).to(torch.complex64)

def fast_tp(u_s, v_s, tp, chunk=16384):
    out = torch.zeros_like(u_s)
    ia, ib, ic, vals = tp.idx_a, tp.idx_b, tp.idx_c, tp.values
    vs = (1, -1) + (1,) * (u_s.ndim - 2)
    for st in range(0, ia.numel(), chunk):
        en = min(st + chunk, ia.numel())
        out.index_add_(1, ic[st:en], u_s[:, ia[st:en]] * v_s[:, ib[st:en]] * vals[st:en].view(vs).to(u_s.dtype))
    return out

def interp_t(field, tv):
    pos = max(0.0, min(float(tv) * (nt - 1), float(nt - 1)))
    i0 = min(int(math.floor(pos)), nt - 1)
    i1 = min(i0 + 1, nt - 1)
    w = pos - i0
    if i0 == i1 or w == 0.0:
        return field[..., i0]
    return (1.0 - w) * field[..., i0] + w * field[..., i1]

def eval_3qois(u_state, loc_mask):
    var = (u_state[:, 1:] ** 2).sum(dim=1)
    return {
        "Q_st": torch.trapezoid(var.mean(dim=1), t_grid, dim=1),
        "Q_T": var[:, :, -1].mean(dim=1),
        "Q_loc": torch.trapezoid((var * loc_mask).mean(dim=1), t_grid, dim=1),
    }

def solve_backward_adjoint(u_hat, res_grid, loc_mask, nu_val, sig_val, qname):
    j_act = u_hat.shape[1]
    exp_full = torch.exp(-nu_val * (omega ** 2) * dt)
    t_all = torch.linspace(0.0, 1.0, n_steps + 1, device=device)
    psi_all = eval_spacetime_basis(x32, t_all, kx, kt_act, t_max=1.0)
    tgt = idx_act.coupling_target.to(device)
    src = idx_act.coupling_source.to(device)
    mode = idx_act.coupling_mode.to(device)
    weight = idx_act.coupling_weight.to(device).view(1, -1, 1, 1)
    psi_w = sig_val * weight * psi_all[mode].unsqueeze(0)

    z = torch.zeros((n_ic, j_act, nx), device=device, dtype=u_hat.dtype)
    if qname == "Q_T":
        z[:, 1:] = 2.0 * u_hat[:, 1:, :, -1]

    z_rec = torch.zeros((n_ic, j_act, nx, nt), device=device, dtype=u_hat.dtype)
    rec_map = {int(round(float(tv) / dt)): oi for oi, tv in enumerate(t_grid.tolist())}
    if n_steps in rec_map:
        z_rec[:, :, :, rec_map[n_steps]] = z

    def _adj_rhs(st_t_idx, t_val, z_cur):
        uh_t = interp_t(u_hat, t_val)
        z_hat = torch.fft.rfft(z_cur, dim=-1) * dealias_mask
        zx = torch.fft.irfft(1j * omega * z_hat, n=nx, dim=-1)
        rhs = fast_tp(uh_t, zx, triple_act)
        if tgt.numel() > 0:
            rhs.index_add_(1, src, z_cur[:, tgt] * psi_w[:, :, :, st_t_idx])
        if qname == "Q_st":
            rhs[:, 1:] += 2.0 * uh_t[:, 1:]
        elif qname == "Q_loc":
            lm_t = interp_t(loc_mask, t_val).unsqueeze(1)
            rhs[:, 1:] += 2.0 * lm_t * uh_t[:, 1:]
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

    integrand = -(res_grid * z_rec).sum(dim=1).mean(dim=1)
    eta_pde = torch.trapezoid(integrand, t_grid, dim=1)
    e0 = u0_32 - u_hat[:, 0, :, 0]
    eta_ic = (e0 * z_rec[:, 0, :, 0]).mean(dim=1)
    return eta_pde + eta_ic

def solve_kt_shell_from_uhat(u_hat, nu_val, sig_val):
    j_ref = idx_ref.num_indices
    pad = (0,) * (kx * (kt_ref - kt_act))
    map_ids = torch.tensor([idx_ref.index_to_id[a + pad] for a in idx_act.indices], device=device)
    u_emb = torch.zeros((n_ic, j_ref, nx, nt), device=device, dtype=u_hat.dtype)
    u_emb[:, map_ids] = u_hat

    max_t = torch.tensor(
        [max((m // kx for m, v in enumerate(a) if v > 0), default=-1) for a in idx_ref.indices],
        dtype=torch.long,
    )
    shell_mask = (idx_ref.orders >= 1) & (max_t >= kt_act)
    ord1_shell = shell_mask & (idx_ref.orders == 1)
    ord2_shell = shell_mask & (idx_ref.orders == 2)

    exp_full = torch.exp(-nu_val * (omega ** 2) * dt)
    t_all = torch.linspace(0.0, 1.0, n_steps + 1, device=device)
    psi_all = eval_spacetime_basis(x32, t_all, kx, kt_ref, t_max=1.0)
    tgt = idx_ref.coupling_target.to(device)
    src = idx_ref.coupling_source.to(device)
    mode = idx_ref.coupling_mode.to(device)
    weight = idx_ref.coupling_weight.to(device).view(1, -1, 1, 1)
    psi_w = sig_val * weight * psi_all[mode].unsqueeze(0)
    rec_map = {int(round(float(tv) / dt)): oi for oi, tv in enumerate(t_grid.tolist())}
    u_base = u_emb[:, 0]

    def _run_pass(tmask, sr_rec):
        ids = torch.nonzero(tmask, as_tuple=False).squeeze(-1)
        out_r = torch.zeros((n_ic, ids.numel(), nx, nt), device=device)
        if ids.numel() == 0:
            return out_r
        sr_hat = torch.fft.rfft(sr_rec, dim=2) * dealias_mask.view(1, 1, -1, 1)
        sr_x = torch.fft.irfft(1j * omega.view(1, 1, -1, 1) * sr_hat, n=nx, dim=2)
        nl_rec = -fast_tp(
            sr_rec.permute(0, 3, 1, 2).reshape(n_ic * nt, j_ref, nx),
            sr_x.permute(0, 3, 1, 2).reshape(n_ic * nt, j_ref, nx),
            triple_ref,
        ).reshape(n_ic, nt, j_ref, nx).permute(0, 2, 3, 1)[:, ids]

        id_map = torch.full((j_ref,), -1, dtype=torch.long, device=device)
        id_map[ids] = torch.arange(ids.numel(), device=device)
        em = id_map[tgt] >= 0
        etgt = id_map[tgt[em]]
        esrc = src[em]
        epsi = psi_w[:, em]

        state = torch.zeros((n_ic, ids.numel(), nx), device=device)
        for st in range(n_steps):
            t0, t1 = st * dt, (st + 1) * dt
            def _rhs(si, tv, s):
                u0t = interp_t(u_base, tv).unsqueeze(1)
                ph = torch.fft.rfft(u0t * s, dim=-1) * dealias_mask
                val = -torch.fft.irfft(1j * omega * ph, n=nx, dim=-1) + interp_t(nl_rec, tv)
                if etgt.numel() > 0:
                    srt = interp_t(sr_rec, tv)
                    val.index_add_(1, etgt, srt[:, esrc] * epsi[:, :, :, si])
                return val
            k1 = _rhs(st, t0, state)
            stg = torch.fft.irfft(torch.fft.rfft(state + dt * k1, dim=-1) * exp_full, n=nx, dim=-1)
            k2 = _rhs(st + 1, t1, stg)
            sd = torch.fft.irfft(torch.fft.rfft(state + 0.5 * dt * k1, dim=-1) * exp_full, n=nx, dim=-1)
            state = sd + 0.5 * dt * k2
            if (st + 1) in rec_map:
                out_r[:, :, :, rec_map[st + 1]] = state
        return out_r

    e1 = _run_pass(ord1_shell, u_emb)
    u_ext = u_emb.clone()
    u_ext[:, ord1_shell] = e1
    e2 = _run_pass(ord2_shell, u_ext)
    e_all = torch.zeros_like(u_emb)
    e_all[:, ord1_shell] = e1
    e_all[:, ord2_shell] = e2
    return e_all[:, shell_mask]

out = {}
feats = idx_act.features(device=device)
chaos_orders = idx_act.orders.to(device)
psi_act = eval_spacetime_basis(x32, t_grid, kx, kt_act, t_max=1.0)

for rname, nu_val, sig_val in [("ID_nu0.04_sig0.15", 0.04, 0.15), ("OOD_nu0.02_sig0.20", 0.02, 0.20)]:
    nu_t = torch.full((n_ic,), nu_val, device=device)
    sig_t = torch.full((n_ic,), sig_val, device=device)
    theta = normalize_burgers_theta(nu_t, sig_t, prob)

    with torch.no_grad():
        pred = model(u0_64, theta, x32, t_grid, feats, noise_amp=sig_t, chaos_orders=chaos_orders, return_derivs=True)
    u_hat = pred["u"]
    ut = pred["u_t"]
    ux = pred["u_x"]
    uxx = pred["u_xx"]

    conv = fast_tp(
        u_hat.permute(0, 3, 1, 2).reshape(n_ic * nt, idx_act.num_indices, nx),
        ux.permute(0, 3, 1, 2).reshape(n_ic * nt, idx_act.num_indices, nx),
        triple_act,
    ).reshape(n_ic, nt, idx_act.num_indices, nx).permute(0, 2, 3, 1)
    forcing = torch.zeros_like(u_hat)
    tgt = idx_act.coupling_target.to(device)
    src = idx_act.coupling_source.to(device)
    mode = idx_act.coupling_mode.to(device)
    w_c = idx_act.coupling_weight.to(device).view(1, -1, 1, 1)
    forcing.index_add_(1, tgt, u_hat[:, src] * (sig_val * w_c * psi_act[mode].unsqueeze(0)))
    res_grid = ut + conv - nu_val * uxx - forcing

    u_52 = solve_classical_wce_burgers_vec(
        u0_32, nu=nu_val, sigma=sig_val, index_set=idx_act, triple_product=triple_act,
        kx=kx, kt=kt_act, dt=dt, t_record=t_grid,
    )
    u_72 = solve_classical_wce_burgers_vec(
        u0_32, nu=nu_val, sigma=sig_val, index_set=idx_ref, triple_product=triple_ref,
        kx=kx, kt=kt_ref, dt=dt, t_record=t_grid,
    )

    dx = 1.0 / nx
    du_dx = (torch.roll(u_72[:, 0], -1, dims=1) - torch.roll(u_72[:, 0], 1, dims=1)) / (2.0 * dx)
    abs_g = du_dx.abs()
    q80 = torch.quantile(abs_g.reshape(n_ic, -1), 0.80, dim=1, keepdim=True).reshape(n_ic, 1, 1)
    loc_mask = (abs_g >= q80).to(u_hat.dtype)

    q_hat = eval_3qois(u_hat, loc_mask)
    q_52 = eval_3qois(u_52, loc_mask)
    q_72 = eval_3qois(u_72, loc_mask)

    e_shell = solve_kt_shell_from_uhat(u_hat, nu_val, sig_val)
    var_shell = (e_shell ** 2).sum(dim=1)
    eta_kt_dict = {
        "Q_st": torch.trapezoid(var_shell.mean(dim=1), t_grid, dim=1),
        "Q_T": var_shell[:, :, -1].mean(dim=1),
        "Q_loc": torch.trapezoid((var_shell * loc_mask).mean(dim=1), t_grid, dim=1),
    }

    reg_res = {}
    for qname in ("Q_st", "Q_T", "Q_loc"):
        eta_nn = solve_backward_adjoint(u_hat, res_grid, loc_mask, nu_val, sig_val, qname)
        err_nn_true = (q_52[qname] - q_hat[qname]).mean().item()
        err_trunc_true = (q_72[qname] - q_52[qname]).mean().item()
        err_tot_true = (q_72[qname] - q_hat[qname]).mean().item()
        e_nn_true = u_52[:, 1:] - u_hat[:, 1:]
        v_e = (e_nn_true ** 2).sum(dim=1)
        if qname == "Q_st":
            q_quad = torch.trapezoid(v_e.mean(dim=1), t_grid, dim=1).mean().item()
        elif qname == "Q_T":
            q_quad = v_e[:, :, -1].mean(dim=1).mean().item()
        else:
            q_quad = torch.trapezoid((v_e * loc_mask).mean(dim=1), t_grid, dim=1).mean().item()

        enn_val = eta_nn.mean().item()
        ekt_val = eta_kt_dict[qname].mean().item()
        etot_val = enn_val + ekt_val
        qref_val = q_72[qname].mean().item()
        reg_res[qname] = {
            "Q_ref": qref_val,
            "err_NN_true": err_nn_true,
            "err_trunc_true": err_trunc_true,
            "err_total_true": err_tot_true,
            "eta_NN_adj": enn_val,
            "Q_quad_eNN": q_quad,
            "eta_Kt_shell": ekt_val,
            "eta_total": etot_val,
            "I_eff_NN_vs_linear_err": enn_val / (err_nn_true - q_quad) if abs(err_nn_true - q_quad) > 1e-12 else float("nan"),
            "I_eff_NN": enn_val / err_nn_true if abs(err_nn_true) > 1e-12 else float("nan"),
            "I_eff_Kt": ekt_val / err_trunc_true if abs(err_trunc_true) > 1e-12 else float("nan"),
            "I_eff_total": etot_val / err_tot_true if abs(err_tot_true) > 1e-12 else float("nan"),
            "NN_share_of_total": abs(err_nn_true) / (abs(err_nn_true) + abs(err_trunc_true) + 1e-12),
        }
    out[rname] = reg_res

print("JSON_START")
print(json.dumps(out, indent=2))
"""


def run_part_b() -> Dict[str, object]:
    proc = subprocess.run(
        [sys.executable, "-c", PART_B_SUBPROCESS],
        cwd=str(PAPER_A_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        print("STDERR:", proc.stderr)
        raise RuntimeError(f"Part B subprocess failed with code {proc.returncode}")
    marker = "JSON_START"
    idx = proc.stdout.find(marker)
    if idx == -1:
        print("STDOUT:", proc.stdout)
        raise RuntimeError("Missing JSON_START marker in Part B")
    res = json.loads(proc.stdout[idx + len(marker) :].strip())
    for rname, d in res.items():
        for qname, v in d.items():
            print(
                f"[PartB {rname:18s} {qname:5s}] "
                f"err_NN={v['err_NN_true']:+.3e} (eta_NN={v['eta_NN_adj']:+.3e}, Q_e2={v['Q_quad_eNN']:.2e}, I_lin={v['I_eff_NN_vs_linear_err']:.3f}, I_NN={v['I_eff_NN']:.3f}) | "
                f"err_Kt={v['err_trunc_true']:+.3e} (eta_Kt={v['eta_Kt_shell']:+.3e}, I_Kt={v['I_eff_Kt']:.3f}) | "
                f"I_tot={v['I_eff_total']:.3f}",
                flush=True,
            )
    return res


def main() -> None:
    torch.set_num_threads(4)
    device = torch.device("cpu")
    t0 = time.perf_counter()
    part_a = run_part_a(device)
    part_b = run_part_b()
    elapsed = time.perf_counter() - t0
    out = {
        "part_a_truncation_shells": part_a,
        "part_b_3way_burgers_v3_seed42": part_b,
        "elapsed_s": elapsed,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PATH} in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
