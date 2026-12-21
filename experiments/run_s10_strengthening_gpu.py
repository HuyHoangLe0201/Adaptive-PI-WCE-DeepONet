"""Milestone S10 (v24): Peak-ROI JCP Strengthening Suite.

Three surgical, high-impact experiments (supports --smoke CPU mode and full GPU mode):
  - Part S10-A: Non-periodic 1D homogeneous Dirichlet Burgers (D=[0,1], Nx=65 central FD,
    zero FFTs, zero mass lifting delta_cons=0, 3 seeds: 42, 43, 44) comparing Uniform,
    Unsigned Grad (c=2), Signed Comp + Energy (c=2), and IC-Pe-Gated + Energy (c=2,
    lambda_1=pi^2) against Classical FD WCE (5,2) + 4000-MC sanity check + non-periodic
    3-way hybrid DWR audit (clean shells (3,1)->(5,2) and trained surrogate).
    Also includes a clean-shell P=2->3 DWR audit on 1D periodic Burgers (Kx=2, Kt=3,
    J=28 -> J_ref=84, 4 ICs) verifying Theorem 1 beyond P_ref=2.
  - Part S10-B: 2D physical-space field snapshots (fields_2d_fig7.npz) for Fig. 7:
      Row 1: 2D periodic Burgers Bnd (nu=0.02, sigma=0.20, t=T, seed 42).
      Row 2: 2D periodic Allen-Cahn Bnd (eps=0.08, sigma=0.50, t=T, C_{2,2}, C_{2,3}, C_{2,4}).
  - Part S10-C: Zero-retraining d_a=6 risk-averse OUU stress test on frozen Allen-Cahn
    (5,2) checkpoint ac_Kt5_P2_seed42.pt (fixed c0=0.90, 6D Fourier box strictly inside
    training distribution, 20 queries = 4 targets x 5 beta values) vs AD-WCE (5,2) and
    FD-WCE (5,2) (7 solves/gradient), plus quartic-variance OUU risk DWR audit.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import yaml
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.diagnostics import sample_periodic_initial_conditions
from src.diagnostics.dwr_allencahn import (
    estimate_ouu_risk_dwr_allencahn,
    solve_classical_wce_allencahn,
)
from src.diagnostics.dwr_wce import (
    _compute_burgers_nl_act,
    _eval_shell_qois,
    _interp_time,
    compute_qois,
    compute_top20_grad_mask,
    embed_active_state_into_ref,
    fast_wick_triple_product,
    partition_truncation_shells,
    solve_active_adjoint_burgers,
    solve_classical_wce_burgers,
)
from src.models.allencahn_2d_wce import (
    sample_2d_allencahn_ics,
    solve_classical_wce_allencahn_2d,
)
from src.models.burgers_2d_wce import (
    SeparableWCE2DDeepONet,
    compute_2d_burgers_loss,
    eval_2d_spacetime_basis,
    sample_2d_burgers_ics,
    solve_classical_wce_burgers_2d,
    spectral_derivatives_2d,
)
from src.models.burgers_dirichlet_wce import (
    DirichletPIWCEDeepONet,
    compute_dirichlet_burgers_loss,
    compute_qois_dirichlet,
    compute_top20_grad_mask_dirichlet,
    estimate_3way_dwr_burgers_dirichlet,
    sample_dirichlet_burgers_ics,
    solve_classical_wce_burgers_dirichlet,
    solve_mc_burgers_dirichlet,
)
from src.models.transport_aligned_deeponet import TransportAlignedPIWCEDeepONet
from src.training.allencahn_adaptive_loss import compute_allencahn_wce_loss
from src.training.burgers_energy_loss import compute_spectral_derivatives
from src.wce.enriched_cubic import EnrichedCubicContraction
from src.wce.multi_index import MultiIndexSet
from src.wce.spacetime_basis import eval_spacetime_basis
from src.wce.wick_hermite import WickTripleProduct


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.mul_(decay).add_(p, alpha=1.0 - decay)


def _agg(runs: List[Dict[str, float]], key: str) -> Dict[str, float]:
    vals = [float(r[key]) for r in runs if math.isfinite(float(r[key]))]
    if not vals:
        return {"mean": float("nan"), "std": float("nan")}
    return {
        "mean": float(statistics.mean(vals)),
        "std": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
    }


def _load_yaml(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _build_ac_model(cfg_ac: Dict[str, object], chaos_feat_dim: int, device: torch.device, smoke: bool) -> TransportAlignedPIWCEDeepONet:
    mcfg = cfg_ac["model"]  # type: ignore[index]
    nx = 32 if smoke else int(mcfg["branch_sensors"])  # type: ignore[index]
    hidden = (32, 32) if smoke else tuple(int(v) for v in mcfg["branch_hidden_dims"])  # type: ignore[index]
    trunk_h = (32, 32) if smoke else tuple(int(v) for v in mcfg["trunk_hidden_dims"])  # type: ignore[index]
    r = 32 if smoke else int(mcfg["latent_dim_r"])  # type: ignore[index]
    r1 = 16 if smoke else int(mcfg["order1_latent_dim_r"])  # type: ignore[index]
    r0 = 16 if smoke else int(mcfg["mean_latent_dim_r"])  # type: ignore[index]
    ce = (16, 16) if smoke else tuple(int(v) for v in mcfg["chaos_embed_dims"])  # type: ignore[index]
    return TransportAlignedPIWCEDeepONet(
        branch_sensors=nx,
        param_dim=2,
        chaos_feat_dim=chaos_feat_dim,
        branch_hidden_dims=hidden,
        trunk_hidden_dims=trunk_h,
        chaos_embed_dims=ce,
        latent_dim_r=r,
        mean_latent_dim_r=r0,
        order1_latent_dim_r=r1,
        exact_mass_conservation=False,
    ).to(device)


def _eval_dirichlet_metrics(
    u_pred: torch.Tensor,
    u_ref: torch.Tensor,
    t_grid: torch.Tensor,
    loc_mask: torch.Tensor,
) -> Dict[str, float]:
    # Interior nodes only (endpoints are identically 0)
    um_p = u_pred[:, 0, 1:-1, :]
    um_r = u_ref[:, 0, 1:-1, :]
    v_p = (u_pred[:, 1:, 1:-1, :] ** 2).sum(dim=1)
    v_r = (u_ref[:, 1:, 1:-1, :] ** 2).sum(dim=1)

    e_mean = float(((um_p - um_r).flatten(1).norm(dim=1) / um_r.flatten(1).norm(dim=1).clamp_min(1e-12)).mean().item())
    e_var = float(((v_p - v_r).flatten(1).norm(dim=1) / v_r.flatten(1).norm(dim=1).clamp_min(1e-12)).mean().item())
    n_p = u_pred[:, 1:, 1:-1, :].flatten(1).norm(dim=1)
    n_r = u_ref[:, 1:, 1:-1, :].flatten(1).norm(dim=1)
    b_norm = float(((n_p - n_r) / n_r.clamp_min(1e-12)).mean().item())

    q_p = compute_qois_dirichlet(u_pred, t_grid, loc_mask)
    q_r = compute_qois_dirichlet(u_ref, t_grid, loc_mask)
    err_qst = float(((q_p["Q_st"] - q_r["Q_st"]).abs() / q_r["Q_st"].abs().clamp_min(1e-12)).mean().item())
    err_qt = float(((q_p["Q_T"] - q_r["Q_T"]).abs() / q_r["Q_T"].abs().clamp_min(1e-12)).mean().item())
    err_qloc = float(((q_p["Q_loc"] - q_r["Q_loc"]).abs() / q_r["Q_loc"].abs().clamp_min(1e-12)).mean().item())
    return {
        "e_mean": e_mean,
        "e_var": e_var,
        "B_norm": b_norm,
        "err_Q_st": err_qst,
        "err_Q_T": err_qt,
        "err_Q_loc": err_qloc,
    }


def _solve_periodic_general_order_shell(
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
    """General-order (handles P_ref >= 3) decoupled lower-triangular periodic shell solver."""
    bs, j_ref, nx, nt_rec = u_act_emb.shape
    device = u_act_emb.device
    shell_mask = parts["shell"].to(device)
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

    def _run_pass(target_mask: torch.Tensor, source_field_rec: torch.Tensor) -> torch.Tensor:
        ids = torch.nonzero(target_mask, as_tuple=False).squeeze(-1)
        out_rec = torch.zeros((bs, ids.numel(), nx, nt_rec), device=device, dtype=u_act_emb.dtype)
        if ids.numel() == 0:
            return out_rec
        sf_flat = source_field_rec.permute(0, 3, 1, 2).reshape(bs * nt_rec, j_ref, nx)
        sr_hat = torch.fft.rfft(source_field_rec, dim=2) * dealias_mask.view(1, 1, -1, 1)
        sr_x = torch.fft.irfft(1j * omega.view(1, 1, -1, 1) * sr_hat, n=nx, dim=2)
        nl_rec = -fast_wick_triple_product(
            sf_flat, sr_x.permute(0, 3, 1, 2).reshape(bs * nt_rec, j_ref, nx), triple_ref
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
            e_diff = torch.fft.irfft(torch.fft.rfft(e_state + 0.5 * dt * k1, dim=-1) * exp_full, n=nx, dim=-1)
            e_state = e_diff + 0.5 * dt * k2
            for oi in rec_map.get(step + 1, []):
                out_rec[:, :, :, oi] = e_state
        return out_rec

    u_ext = u_act_emb.clone()
    e_shell_all = torch.zeros_like(u_act_emb)
    orders_d = idx_ref.orders.to(device)
    for ord_p in range(1, idx_ref.p + 1):
        om = shell_mask & (orders_d == ord_p)
        if om.any():
            e_p = _run_pass(om, u_ext)
            u_ext[:, om] = e_p
            e_shell_all[:, om] = e_p
    return e_shell_all


def run_periodic_p2_to_p3_dwr(device: torch.device, smoke: bool) -> Dict[str, object]:
    """Clean-shell P=2 -> P=3 DWR verification on 1D periodic Burgers (Theorem 1 beyond P_ref=2)."""
    if smoke:
        nx, nt, kx, kt, dt = 32, 11, 2, 2, 5.0e-3
        n_ic = 2
    else:
        nx, nt, kx, kt, dt = 64, 21, 2, 3, 2.0e-3
        n_ic = 4

    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_rec = torch.linspace(0.0, 1.0, nt, device=device)
    u0 = sample_periodic_initial_conditions(
        n_ic, torch.linspace(0.0, 1.0, nx + 1)[:-1], generator=torch.Generator(device="cpu").manual_seed(707)
    ).to(device)

    idx_act = MultiIndexSet(num_modes_k=kx * kt, max_order_p=2)
    idx_ref = MultiIndexSet(num_modes_k=kx * kt, max_order_p=3)
    tp_act = WickTripleProduct(idx_act).to(device)
    tp_ref = WickTripleProduct(idx_ref).to(device)
    parts = partition_truncation_shells(idx_ref, kx, kt, 2)
    act_ids = torch.nonzero(parts["act_all"].to(device), as_tuple=False).squeeze(-1)

    out: Dict[str, object] = {
        "kx": kx, "kt": kt, "p_act": 2, "p_ref": 3,
        "j_act": idx_act.num_indices, "j_ref": idx_ref.num_indices,
        "n_ic": n_ic, "regimes": {},
    }
    for rname, nu_v, sig_v in [("Int_nu0.05_sig0.15", 0.05, 0.15), ("Bnd_nu0.02_sig0.20", 0.02, 0.20)]:
        u_act = solve_classical_wce_burgers(u0, nu_v, sig_v, idx_act, tp_act, kx, kt, dt=dt, t_record=t_rec)
        u_ref = solve_classical_wce_burgers(u0, nu_v, sig_v, idx_ref, tp_ref, kx, kt, dt=dt, t_record=t_rec)
        lm = compute_top20_grad_mask(u_ref[:, 0])
        u_emb = embed_active_state_into_ref(u_act, idx_act, idx_ref, kx, kt, kt)
        e_shell = _solve_periodic_general_order_shell(u_emb, idx_ref, parts, kx, kt, t_rec, nu_v, sig_v, tp_ref, dt=dt)
        nl_base = _compute_burgers_nl_act(u_emb, tp_ref, act_ids)
        u_plus = u_emb.clone()
        mp = parts["P"].to(device)
        u_plus[:, mp] = e_shell[:, mp]
        delta_nl = _compute_burgers_nl_act(u_plus, tp_ref, act_ids) - nl_base
        q_p_dir = _eval_shell_qois(e_shell[:, mp], t_rec, lm)
        q_ref = compute_qois(u_ref, t_rec, lm)
        q_act = compute_qois(u_act, t_rec, lm)
        rel_mode_err = float(((e_shell[:, mp] - u_ref[:, mp]).norm() / u_ref[:, mp].norm().clamp_min(1e-12)).item())
        r_res: Dict[str, Dict[str, float]] = {}
        for qname in ("Q_st", "Q_T", "Q_loc"):
            z_act = solve_active_adjoint_burgers(
                u_act, idx_act, tp_act, kx, kt, t_rec, lm, nu_v, sig_v, qname, dt=dt
            )
            eta_fb = torch.trapezoid(-(delta_nl * z_act).sum(dim=1).mean(dim=1), t_rec, dim=1)
            eta_p_dir = q_p_dir[qname]
            eta_p_net = eta_p_dir + eta_fb
            dq_true = q_ref[qname] - q_act[qname]
            dq_sum = float(dq_true.sum().item())
            i_dir = float(eta_p_dir.sum().item()) / dq_sum if abs(dq_sum) > 1e-12 else float("nan")
            i_net = float(eta_p_net.sum().item()) / dq_sum if abs(dq_sum) > 1e-12 else float("nan")
            r_res[qname] = {
                "dQ_true": float(dq_true.mean().item()),
                "eta_P_direct": float(eta_p_dir.mean().item()),
                "eta_P_fb": float(eta_fb.mean().item()),
                "eta_P_net": float(eta_p_net.mean().item()),
                "I_P_direct": i_dir,
                "I_P_net": i_net,
                "Q_ref": float(q_ref[qname].mean().item()),
                "rel_shell_size": float((dq_true.abs().mean() / q_ref[qname].abs().mean().clamp_min(1e-12)).item()),
                "rel_mode_err_P3": rel_mode_err,
            }
            print(
                f"[S10 P2->3 {rname[:3]} {qname:5s}] dQ={r_res[qname]['dQ_true']:.3e} "
                f"eta_dir={r_res[qname]['eta_P_direct']:.3e} eta_net={r_res[qname]['eta_P_net']:.3e} "
                f"I_dir={i_dir:.3f} I_net={i_net:.3f} rel={r_res[qname]['rel_shell_size']:.4f}",
                flush=True,
            )
        out["regimes"][rname] = r_res  # type: ignore[index]
    return out


def run_part_s10a_dirichlet(device: torch.device, smoke: bool) -> Dict[str, object]:
    """Non-periodic 1D homogeneous Dirichlet Burgers (3 seeds) + 4000-MC + 3-way DWR."""
    if smoke:
        nx, nt, kx, kt, dt_wce, dt_adj = 33, 13, 2, 2, 1.0e-2, 1.0e-2
        epochs, bs, n_test, n_mc_check, n_mc = 4, 2, 2, 1, 64
        seeds = [42]
        latent_r, latent_lo, hdims, cdims = 16, 8, (32, 32), (16, 16)
    else:
        nx, nt, kx, kt, dt_wce, dt_adj = 65, 21, 3, 5, 2.0e-3, 4.0e-3
        epochs, bs, n_test, n_mc_check, n_mc = 2500, 16, 12, 4, 4000
        seeds = [42, 43, 44]
        latent_r, latent_lo, hdims, cdims = 96, 48, (128, 128), (64, 64)

    x_grid = torch.linspace(0.0, 1.0, nx, device=device)
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)
    idx_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=2)
    tri_set = WickTripleProduct(idx_set).to(device)
    c_feats = idx_set.features(device=device)
    c_orders = idx_set.orders.to(device)

    idx_low = MultiIndexSet(num_modes_k=kx * (2 if smoke else 3), max_order_p=1)
    tri_low = WickTripleProduct(idx_low).to(device)
    kt_low = 2 if smoke else 3

    nu_lo, nu_hi = 0.008, 0.030
    sig_lo, sig_hi = 0.05, 0.20

    def _norm_p(nu_t: torch.Tensor, sig_t: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [
                (nu_t - 0.5 * (nu_lo + nu_hi)) / (0.5 * (nu_hi - nu_lo)),
                (sig_t - 0.5 * (sig_lo + sig_hi)) / (0.5 * (sig_hi - sig_lo)),
            ],
            dim=-1,
        )

    def _norm_c(coeffs: torch.Tensor) -> torch.Tensor:
        a1 = (coeffs[:, 0:1] - 0.70) / 0.30
        a2 = coeffs[:, 1:2] / 0.45
        a3 = coeffs[:, 2:3] / 0.25
        return torch.cat([a1, a2, a3], dim=-1)

    u0_test, coeffs_test = sample_dirichlet_burgers_ics(
        n_test, x_grid, generator=torch.Generator(device="cpu").manual_seed(4041)
    )
    regimes = [("Int_nu0.018_sig0.12", 0.018, 0.12), ("Bnd_nu0.008_sig0.20", 0.008, 0.20)]

    refs: Dict[str, torch.Tensor] = {}
    masks: Dict[str, torch.Tensor] = {}
    mc_check: Dict[str, Dict[str, float]] = {}
    clean_dwr: Dict[str, Dict[str, Dict[str, float]]] = {}

    for rname, nu_v, sig_v in regimes:
        # Solve classical WCE in float64 for high precision reference
        u_ref = solve_classical_wce_burgers_dirichlet(
            u0_test.double(), nu=nu_v, sigma=sig_v, index_set=idx_set, triple_product=tri_set,
            kx=kx, kt=kt, dt=dt_wce, t_record=t_grid.double(),
        ).float()
        refs[rname] = u_ref
        masks[rname] = compute_top20_grad_mask_dirichlet(u_ref[:, 0])

        # Independent 4000-sample non-periodic FD Ito MC sanity check
        e_mean_mc, e_var_mc, err_qst_mc, err_qt_mc = [], [], [], []
        for ic_i in range(n_mc_check):
            mc_res = solve_mc_burgers_dirichlet(
                u0_test[ic_i], nu=nu_v, sigma=sig_v, n_mc=n_mc, kx=kx, dt=dt_wce,
                t_record=t_grid, seed=800 + ic_i, chunk_size=250 if smoke else 500,
            )
            rm = u_ref[ic_i, 0, 1:-1, :]
            rv = (u_ref[ic_i, 1:, 1:-1, :] ** 2).sum(dim=0)
            mm = mc_res["u_mean"][1:-1, :]
            mv = mc_res["u_var"][1:-1, :]
            e_mean_mc.append(float((rm - mm).norm() / mm.norm().clamp_min(1e-12)))
            e_var_mc.append(float((rv - mv).norm() / mv.norm().clamp_min(1e-12)))
            dx = 1.0 / (nx - 1)
            qst_r = float(torch.trapezoid(rv.sum(dim=0) * dx, t_grid).item())
            qst_m = float(torch.trapezoid(mv.sum(dim=0) * dx, t_grid).item())
            qt_r = float((rv[:, -1].sum() * dx).item())
            qt_m = float((mv[:, -1].sum() * dx).item())
            err_qst_mc.append(abs(qst_r - qst_m) / max(abs(qst_m), 1e-12))
            err_qt_mc.append(abs(qt_r - qt_m) / max(abs(qt_m), 1e-12))
        mc_check[rname] = {
            "n_mc": n_mc, "n_ic": n_mc_check,
            "e_mean_wce_vs_mc": float(statistics.mean(e_mean_mc)),
            "e_var_wce_vs_mc": float(statistics.mean(e_var_mc)),
            "err_Q_st_wce_vs_mc": float(statistics.mean(err_qst_mc)),
            "err_Q_T_wce_vs_mc": float(statistics.mean(err_qt_mc)),
        }
        print(
            f"[S10A Dirichlet WCE vs {n_mc}-MC | {rname[:3]}] e_mean={mc_check[rname]['e_mean_wce_vs_mc']:.4f} "
            f"e_var={mc_check[rname]['e_var_wce_vs_mc']:.4f} Qst={mc_check[rname]['err_Q_st_wce_vs_mc']:.4f} "
            f"QT={mc_check[rname]['err_Q_T_wce_vs_mc']:.4f}",
            flush=True,
        )

        # Clean-shell non-periodic DWR audit: (kt_low, 1) -> (kt, 2)
        n_dwr = min(4, n_test)
        u_low = solve_classical_wce_burgers_dirichlet(
            u0_test[:n_dwr].double(), nu=nu_v, sigma=sig_v, index_set=idx_low, triple_product=tri_low,
            kx=kx, kt=kt_low, dt=dt_wce, t_record=t_grid.double(),
        ).float()
        clean_dwr[rname] = estimate_3way_dwr_burgers_dirichlet(
            u_act=u_low, u_ref=u_ref[:n_dwr], u0_col=u0_test[:n_dwr],
            idx_act=idx_low, idx_ref=idx_set, triple_act=tri_low, triple_ref=tri_set,
            kx=kx, kt_act=kt_low, kt_ref=kt, t_rec=t_grid, loc_mask=masks[rname][:n_dwr],
            nu=nu_v, sigma=sig_v, dt_adj=dt_adj, compute_nn_second_order=False,
            zero_active_residual=True,
        )

    schemes = ["uniform", "unsigned_grad", "signed_comp_energy", "ic_peclet_gated_comp_energy"]
    scheme_results: Dict[str, object] = {}
    nn_dwr_audit: Dict[str, Dict[str, Dict[str, float]]] = {}
    mkeys = ("e_mean", "e_var", "B_norm", "err_Q_st", "err_Q_T", "err_Q_loc")

    for sc in schemes:
        per_reg: Dict[str, List[Dict[str, float]]] = {r[0]: [] for r in regimes}
        tr_times: List[float] = []
        for s in seeds:
            torch.manual_seed(s)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(s)
            mdl = DirichletPIWCEDeepONet(
                branch_in_dim=5,
                chaos_feat_dim=c_feats.shape[-1],
                latent_dim_r=latent_r,
                mean_latent_dim_r=latent_lo,
                order1_latent_dim_r=latent_lo,
                branch_hidden_dims=hdims,
                trunk_hidden_dims=hdims,
                chaos_embed_dims=cdims,
            ).to(device)
            ema_mdl = copy.deepcopy(mdl).eval()
            opt = torch.optim.Adam(mdl.parameters(), lr=1.5e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=5.0e-5)
            gen_ic = torch.Generator(device="cpu").manual_seed(s * 100 + 17)
            gen_p = torch.Generator(device=device).manual_seed(s * 100 + 29)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for ep in range(epochs):
                u0_b, c_b = sample_dirichlet_burgers_ics(bs, x_grid, generator=gen_ic)
                nu_b = torch.empty(bs, device=device).uniform_(nu_lo, nu_hi, generator=gen_p)
                sig_b = torch.empty(bs, device=device).uniform_(sig_lo, sig_hi, generator=gen_p)
                b_in = torch.cat([_norm_c(c_b), _norm_p(nu_b, sig_b)], dim=-1)
                u_pred = mdl(b_in, u0_b, x_grid, t_grid, c_feats, c_orders, sig_b)
                losses = compute_dirichlet_burgers_loss(
                    u_pred, nu_b, sig_b, x_grid, t_grid, idx_set, tri_set,
                    num_modes_kx=kx, num_modes_kt=kt, collocation_scheme=sc,
                    c_comp=2.0, lambda_eng=0.5,
                )
                opt.zero_grad()
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
                sched.step()
                update_ema(ema_mdl, mdl, decay=min(0.999, (1.0 + ep) / (10.0 + ep)))
            if device.type == "cuda":
                torch.cuda.synchronize()
            tr_times.append(time.perf_counter() - t0)

            ema_mdl.eval()
            for rname, nu_v, sig_v in regimes:
                nu_t = torch.full((n_test,), nu_v, device=device)
                sig_t = torch.full((n_test,), sig_v, device=device)
                b_in_t = torch.cat([_norm_c(coeffs_test), _norm_p(nu_t, sig_t)], dim=-1)
                with torch.no_grad():
                    u_hat = ema_mdl(b_in_t, u0_test, x_grid, t_grid, c_feats, c_orders, sig_t)
                metrics = _eval_dirichlet_metrics(u_hat, refs[rname], t_grid, masks[rname])
                per_reg[rname].append({"seed": s, **metrics})

                # Seed-42 surrogate 3-way hybrid DWR audit (Uniform & IC-Pe+Eng)
                if s == seeds[0] and sc in ("uniform", "ic_peclet_gated_comp_energy"):
                    n_dwr = min(4, n_test)
                    key_d = f"{sc}__{rname}"
                    nn_dwr_audit[key_d] = estimate_3way_dwr_burgers_dirichlet(
                        u_act=u_hat[:n_dwr], u_ref=refs[rname][:n_dwr], u0_col=u0_test[:n_dwr],
                        idx_act=idx_set, idx_ref=idx_set, triple_act=tri_set, triple_ref=tri_set,
                        kx=kx, kt_act=kt, kt_ref=kt, t_rec=t_grid, loc_mask=masks[rname][:n_dwr],
                        nu=nu_v, sigma=sig_v, dt_adj=dt_adj, compute_nn_second_order=True,
                    )

        sc_entry: Dict[str, object] = {"train_s_mean": float(statistics.mean(tr_times)), "regimes": {}}
        for rname, _, _ in regimes:
            agg = {k: _agg(per_reg[rname], k) for k in mkeys}
            sc_entry["regimes"][rname] = {"summary": agg, "runs": per_reg[rname]}  # type: ignore[index]
            print(
                f"[S10A Dir {sc:28s} | {rname[:3]}] e_mean={agg['e_mean']['mean']:.4f} "
                f"e_var={agg['e_var']['mean']:.4f}+/-{agg['e_var']['std']:.4f} "
                f"B={agg['B_norm']['mean']:+.4f} Qst={agg['err_Q_st']['mean']:.4f} "
                f"QT={agg['err_Q_T']['mean']:.4f} tr={sc_entry['train_s_mean']:.1f}s",
                flush=True,
            )
        scheme_results[sc] = sc_entry

    p23_res = run_periodic_p2_to_p3_dwr(device=device, smoke=smoke)
    return {
        "domain": "[0, 1] homogeneous Dirichlet (central FD, zero FFTs)",
        "nx": nx, "nt": nt, "kx": kx, "kt": kt, "p": 2, "j_modes": idx_set.num_indices,
        "epochs": epochs, "seeds": seeds, "n_test": n_test,
        "nu_range": [nu_lo, nu_hi], "sig_range": [sig_lo, sig_hi],
        "mc_check": mc_check,
        "schemes": scheme_results,
        "clean_dwr_kt_p": clean_dwr,
        "nn_dwr_seed42": nn_dwr_audit,
        "periodic_p2_to_p3_clean_dwr": p23_res,
    }


def run_part_s10b_fields_2d(device: torch.device, smoke: bool, out_dir: Path) -> Dict[str, object]:
    """Generate 2D physical-space field snapshots for Fig. 7 (Burgers 2D + Allen-Cahn 2D)."""
    # --- Row 1: 2D Periodic Burgers Bnd (nu=0.02, sigma=0.20, seed=42) ---
    if smoke:
        nx, ny, nt, kx, kt = 12, 12, 9, 3, 2
        epochs, bs, n_test, dt_b = 4, 2, 2, 1.0e-2
        latent_dim, hdims = 16, (32, 32)
    else:
        nx, ny, nt, kx, kt = 24, 24, 21, 3, 3
        epochs, bs, n_test, dt_b = 1500, 8, 8, 5.0e-3
        latent_dim, hdims = 48, (96, 96)

    x_b = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    y_b = torch.linspace(0.0, 1.0, ny + 1, device=device)[:-1]
    t_b = torch.linspace(0.0, 1.0, nt, device=device)
    psi_b = eval_2d_spacetime_basis(x_b, y_b, t_b, kx=kx, kt=kt)
    c_feats = torch.tensor(
        [[ix / float(max(kx, 1)), it / float(max(kt, 1))] for ix in range(kx) for it in range(kt)],
        device=device, dtype=torch.float32,
    )
    u0_test, coeffs_test = sample_2d_burgers_ics(
        n_test, x_b, y_b, generator=torch.Generator(device="cpu").manual_seed(3031)
    )
    nu_v, sig_v = 0.02, 0.20
    u_ref_b = solve_classical_wce_burgers_2d(
        u0_test, nu=nu_v, sigma=sig_v, kx=kx, kt=kt, dt=dt_b, t_record=t_b
    )
    d_ref = spectral_derivatives_2d(u_ref_b[:, :1], t_b)
    div_ref = (d_ref["u_x"] + d_ref["u_y"])[:, 0]  # (n_test, Nx, Ny, Nt)
    comp_div_all = torch.clamp(-div_ref, min=0.0)
    # Deterministic unbiased choice: IC with largest peak initial compressive divergence
    ic_idx = int(comp_div_all[..., 0].amax(dim=(1, 2)).argmax().item())

    nu_lo, nu_hi, sig_lo, sig_hi = 0.02, 0.05, 0.10, 0.25

    def _norm_p2(nu_t: torch.Tensor, sig_t: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [
                (nu_t - 0.5 * (nu_lo + nu_hi)) / (0.5 * (nu_hi - nu_lo)),
                (sig_t - 0.5 * (sig_lo + sig_hi)) / (0.5 * (sig_hi - sig_lo)),
            ],
            dim=-1,
        )

    var_preds: Dict[str, np.ndarray] = {}
    for sc in ("uniform", "ic_peclet_gated_comp_energy"):
        torch.manual_seed(42)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(42)
        mdl = SeparableWCE2DDeepONet(
            branch_in_dim=8, chaos_feat_dim=2, latent_dim=latent_dim, hidden_dims=hdims
        ).to(device)
        ema_mdl = copy.deepcopy(mdl).eval()
        opt = torch.optim.Adam(mdl.parameters(), lr=1.0e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=5.0e-5)
        gen_ic = torch.Generator(device="cpu").manual_seed(42 * 100 + 3)
        gen_p = torch.Generator(device=device).manual_seed(42 * 100 + 9)
        for ep in range(epochs):
            u0_tr, c_tr = sample_2d_burgers_ics(bs, x_b, y_b, generator=gen_ic)
            nu_tr = torch.empty(bs, device=device).uniform_(nu_lo, nu_hi, generator=gen_p)
            sig_tr = torch.empty(bs, device=device).uniform_(sig_lo, sig_hi, generator=gen_p)
            b_in = torch.cat([c_tr, _norm_p2(nu_tr, sig_tr)], dim=-1)
            u_p = mdl(b_in, u0_tr, c_feats, x_b, y_b, t_b, sig_tr)
            losses = compute_2d_burgers_loss(u_p, nu_tr, sig_tr, psi_b, t_b, scheme=sc, comp_strength=2.0, w_eng=0.05)
            opt.zero_grad()
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
            sched.step()
            update_ema(ema_mdl, mdl, decay=min(0.999, (1.0 + ep) / (10.0 + ep)))
        ema_mdl.eval()
        with torch.no_grad():
            nu_t = torch.full((n_test,), nu_v, device=device)
            sig_t = torch.full((n_test,), sig_v, device=device)
            b_in_t = torch.cat([coeffs_test, _norm_p2(nu_t, sig_t)], dim=-1)
            u_hat = ema_mdl(b_in_t, u0_test, c_feats, x_b, y_b, t_b, sig_t)
            var_preds[sc] = (u_hat[ic_idx, 1:, :, :, -1] ** 2).sum(dim=0).cpu().numpy()

    u_mean_ref_xy = u_ref_b[ic_idx, 0, :, :, -1].cpu().numpy()
    comp_div_xy = comp_div_all[ic_idx, :, :, -1].cpu().numpy()
    var_ref_xy = (u_ref_b[ic_idx, 1:, :, :, -1] ** 2).sum(dim=0).cpu().numpy()

    # --- Row 2: 2D Periodic Allen-Cahn Bnd (eps=0.08, sigma=0.50, classical C_{2,Q}) ---
    if smoke:
        nx_a = ny_a = 8
        nt_a, kx_a, kt_a, dt_a, chunk_a, n_test_a = 5, 2, 2, 2.0e-2, 64, 2
    else:
        nx_a = ny_a = 24
        nt_a, kx_a, kt_a, dt_a, chunk_a, n_test_a = 21, 3, 3, 5.0e-3, 256, 8

    x_a = torch.linspace(0.0, 1.0, nx_a + 1, device=device)[:-1]
    y_a = torch.linspace(0.0, 1.0, ny_a + 1, device=device)[:-1]
    t_a = torch.linspace(0.0, 1.0, nt_a, device=device)
    u0_a, _ = sample_2d_allencahn_ics(
        n_test_a, x_a, y_a, generator=torch.Generator(device="cpu").manual_seed(9091)
    )
    eps_a, sig_a = 0.08, 0.50
    idx_a = MultiIndexSet(num_modes_k=kx_a * kt_a, max_order_p=2)
    ec_a = EnrichedCubicContraction(idx_a).to(device)
    u_c22 = solve_classical_wce_allencahn_2d(u0_a, eps_a, sig_a, kx_a, kt_a, 2, 2, dt_a, 1.0, t_a, chunk_size=chunk_a)
    u_c23 = solve_classical_wce_allencahn_2d(u0_a, eps_a, sig_a, kx_a, kt_a, 2, 3, dt_a, 1.0, t_a, chunk_size=chunk_a)
    u_c24 = solve_classical_wce_allencahn_2d(u0_a, eps_a, sig_a, kx_a, kt_a, 2, 4, dt_a, 1.0, t_a, chunk_size=chunk_a)
    d22_all = ec_a.closure_indicator_dp(u_c24[..., -1], q_order=2, chunk_size=chunk_a)  # (B, Nx, Ny)
    ac_idx = int(d22_all.mean(dim=(1, 2)).argmax().item())

    npz_path = out_dir / "fields_2d_fig7.npz"
    np.savez_compressed(
        npz_path,
        b_x=x_b.cpu().numpy(),
        b_y=y_b.cpu().numpy(),
        b_ic_idx=np.array(ic_idx),
        b_u_mean_ref=u_mean_ref_xy,
        b_comp_div=comp_div_xy,
        b_var_ref=var_ref_xy,
        b_var_uniform=var_preds["uniform"],
        b_var_ic_pe_eng=var_preds["ic_peclet_gated_comp_energy"],
        a_x=x_a.cpu().numpy(),
        a_y=y_a.cpu().numpy(),
        a_ic_idx=np.array(ac_idx),
        a_u0_ref=u_c24[ac_idx, 0, :, :, -1].cpu().numpy(),
        a_d22_xy=d22_all[ac_idx].cpu().numpy(),
        a_var_c22=(u_c22[ac_idx, 1:, :, :, -1] ** 2).sum(dim=0).cpu().numpy(),
        a_var_c23=(u_c23[ac_idx, 1:, :, :, -1] ** 2).sum(dim=0).cpu().numpy(),
        a_var_c24=(u_c24[ac_idx, 1:, :, :, -1] ** 2).sum(dim=0).cpu().numpy(),
    )
    print(f"[S10B] Saved {npz_path} (burgers_ic={ic_idx}, ac_ic={ac_idx})", flush=True)
    return {
        "npz_path": str(npz_path.name),
        "burgers_ic_idx": ic_idx,
        "burgers_var_uniform_l2_err": float(np.linalg.norm(var_preds["uniform"] - var_ref_xy) / max(np.linalg.norm(var_ref_xy), 1e-12)),
        "burgers_var_icpe_l2_err": float(np.linalg.norm(var_preds["ic_peclet_gated_comp_energy"] - var_ref_xy) / max(np.linalg.norm(var_ref_xy), 1e-12)),
        "ac_ic_idx": ac_idx,
        "ac_d22_mean_slice": float(d22_all[ac_idx].mean().item()),
        "ac_d22_max_slice": float(d22_all[ac_idx].max().item()),
    }


def run_part_s10c_ouu_6d(cfg_ac: Dict[str, object], ckpt_dir: Path, device: torch.device, smoke: bool) -> Dict[str, object]:
    """Zero-retraining d_a=6 risk-averse OUU stress test on frozen AC (5,2) checkpoint."""
    wcfg = cfg_ac["wce"]  # type: ignore[index]
    tcfg = cfg_ac["training"]  # type: ignore[index]
    dcfg = cfg_ac["dwr_refinement"]  # type: ignore[index]
    if smoke:
        nx, nt, kx, kt_p2, kt_r, dt_wce, max_it = 32, 11, 2, 2, 3, 8.0e-3, 3
        betas, n_targets = [0.0, 1.0], 2
    else:
        nx = int(tcfg["collocation_x"])  # type: ignore[index]
        nt = int(tcfg["collocation_t"])  # type: ignore[index]
        kx = int(wcfg["num_spatial_modes_Kx"])  # type: ignore[index]
        kt_p2, kt_r, dt_wce, max_it = 5, int(dcfg["reference_Kt"]), 4.0e-3, 25  # type: ignore[index]
        betas, n_targets = [0.0, 0.5, 1.0, 2.0, 4.0], 4

    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)
    t_last = t_grid[-1:]
    idx_p2 = MultiIndexSet(num_modes_k=kx * kt_p2, max_order_p=2)
    tri_p2 = WickTripleProduct(idx_p2).to(device)
    idx_ref = MultiIndexSet(num_modes_k=kx * kt_r, max_order_p=2)
    tri_ref = WickTripleProduct(idx_ref).to(device)
    feats_p2, orders_p2 = idx_p2.features(device=device), idx_p2.orders.to(device)

    m_p2 = _build_ac_model(cfg_ac, feats_p2.shape[-1], device, smoke=smoke)
    ckpt_path = ckpt_dir / "ac_Kt5_P2_seed42.pt"
    if not smoke:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing frozen checkpoint: {ckpt_path}")
        m_p2.load_state_dict(torch.load(ckpt_path, map_location=device))
    m_p2.eval()

    c0_base, eps_ouu, sig_ouu = 0.90, 0.08, 0.22
    # 6D Fourier box strictly inside sample_periodic_initial_conditions training bounds:
    # a1,b1 in [-0.5, 0.5], a2,b2 in [-0.25, 0.25], a3,b3 in [-0.1667, 0.1667]
    bounds = [
        (-0.48, 0.48), (-0.48, 0.48),
        (-0.24, 0.24), (-0.24, 0.24),
        (-0.15, 0.15), (-0.15, 0.15),
    ]
    a0_np = np.array([-0.08, 0.06, -0.04, 0.03, -0.02, 0.02], dtype=np.float64)
    eps_t = torch.tensor([eps_ouu], device=device)
    sig_t = torch.tensor([sig_ouu], device=device)
    th_t = torch.stack([(eps_t - 0.08) / 0.04, (sig_t - 0.15) / 0.10], dim=-1)
    eps_sd = 1.0e-12
    fd_eps = 1.0e-3

    gen_tar = torch.Generator(device="cpu").manual_seed(6061)
    a_targets: List[List[float]] = []
    for _ in range(n_targets):
        a_targets.append([
            float(torch.empty(1).uniform_(-0.34, 0.34, generator=gen_tar).item()),
            float(torch.empty(1).uniform_(-0.34, 0.34, generator=gen_tar).item()),
            float(torch.empty(1).uniform_(-0.16, 0.16, generator=gen_tar).item()),
            float(torch.empty(1).uniform_(-0.16, 0.16, generator=gen_tar).item()),
            float(torch.empty(1).uniform_(-0.10, 0.10, generator=gen_tar).item()),
            float(torch.empty(1).uniform_(-0.10, 0.10, generator=gen_tar).item()),
        ])

    def _u0_from_a(a_vec: torch.Tensor) -> torch.Tensor:
        return (
            c0_base
            + a_vec[0] * torch.cos(2.0 * math.pi * x_grid)
            + a_vec[1] * torch.sin(2.0 * math.pi * x_grid)
            + a_vec[2] * torch.cos(4.0 * math.pi * x_grid)
            + a_vec[3] * torch.sin(4.0 * math.pi * x_grid)
            + a_vec[4] * torch.cos(6.0 * math.pi * x_grid)
            + a_vec[5] * torch.sin(6.0 * math.pi * x_grid)
        ).unsqueeze(0)

    def _risk(u_T_modes: torch.Tensor, tp: WickTripleProduct, beta: float, a_vec: torch.Tensor, u_tar: torch.Tensor) -> torch.Tensor:
        e_q1 = ((u_T_modes[0] - u_tar) ** 2).mean() + (u_T_modes[1:] ** 2).sum(dim=0).mean()
        y_modes = fast_wick_triple_product(u_T_modes.unsqueeze(0), u_T_modes.unsqueeze(0), tp)[0].mean(dim=-1)
        var_q2 = y_modes[1:].pow(2).sum()
        return e_q1 + beta * torch.sqrt(var_q2 + eps_sd) + 0.02 * (a_vec ** 2).sum()

    def _is_interior(a_np: np.ndarray, tol: float = 1.0e-2) -> bool:
        return all((lo + tol) < float(val) < (hi - tol) for val, (lo, hi) in zip(a_np, bounds))

    # Warmup CUDA kernels
    with torch.no_grad():
        _ = m_p2(_u0_from_a(torch.tensor(a0_np, dtype=torch.float32, device=device)), th_t, x_grid, t_last, feats_p2, orders_p2, sig_t, shift_t=None)
        _ = solve_classical_wce_allencahn(
            _u0_from_a(torch.tensor(a0_np, dtype=torch.float32, device=device)), eps=eps_ouu, sigma=sig_ouu,
            index_set=idx_p2, triple_product=tri_p2, kx=kx, kt=kt_p2, dt=dt_wce, t_record=t_last,
        )
    if device.type == "cuda":
        torch.cuda.synchronize()

    rows: List[Dict[str, object]] = []
    for t_idx, a_tar_l in enumerate(a_targets):
        with torch.no_grad():
            u_tar = solve_classical_wce_allencahn(
                _u0_from_a(torch.tensor(a_tar_l, dtype=torch.float32, device=device)),
                eps=eps_ouu, sigma=sig_ouu, index_set=idx_ref, triple_product=tri_ref,
                kx=kx, kt=kt_r, dt=dt_wce, t_record=t_last,
            )[0, 0, :, 0].detach()

        for beta in betas:
            # 1. Frozen Surrogate L-BFGS-B
            s_ev = {"n": 0}
            def _s_vg(a_np: np.ndarray) -> tuple[float, np.ndarray]:
                s_ev["n"] += 1
                at = torch.tensor(a_np, dtype=torch.float32, device=device, requires_grad=True)
                up = m_p2(_u0_from_a(at), th_t, x_grid, t_last, feats_p2, orders_p2, sig_t, shift_t=None)["u"][0, :, :, 0]
                ro = _risk(up, tri_p2, beta, at, u_tar)
                ro.backward()
                return float(ro.item()), at.grad.detach().cpu().numpy().astype(np.float64)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            res_s = minimize(_s_vg, a0_np, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": max_it})
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_sur = time.perf_counter() - t0

            # 2. AD-WCE (5,2) L-BFGS-B
            ad_ev = {"n": 0}
            def _ad_vg(a_np: np.ndarray) -> tuple[float, np.ndarray]:
                ad_ev["n"] += 1
                at = torch.tensor(a_np, dtype=torch.float32, device=device, requires_grad=True)
                uw = solve_classical_wce_allencahn(
                    _u0_from_a(at), eps=eps_ouu, sigma=sig_ouu, index_set=idx_p2,
                    triple_product=tri_p2, kx=kx, kt=kt_p2, dt=dt_wce, t_record=t_last,
                )[0, :, :, 0]
                ro = _risk(uw, tri_p2, beta, at, u_tar)
                ro.backward()
                return float(ro.item()), at.grad.detach().cpu().numpy().astype(np.float64)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            res_ad = minimize(_ad_vg, a0_np, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": max_it})
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_ad = time.perf_counter() - t0

            # 3. FD-WCE (5,2) L-BFGS-B (7 solves per gradient for d_a = 6)
            fd_solves = {"n": 0}
            def _fd_vg(a_np: np.ndarray) -> tuple[float, np.ndarray]:
                with torch.no_grad():
                    def _ev(vec: np.ndarray) -> float:
                        fd_solves["n"] += 1
                        at = torch.tensor(vec, dtype=torch.float32, device=device)
                        uw = solve_classical_wce_allencahn(
                            _u0_from_a(at), eps=eps_ouu, sigma=sig_ouu, index_set=idx_p2,
                            triple_product=tri_p2, kx=kx, kt=kt_p2, dt=dt_wce, t_record=t_last,
                        )[0, :, :, 0]
                        return float(_risk(uw, tri_p2, beta, at, u_tar).item())
                    f0 = _ev(a_np)
                    grad = np.zeros_like(a_np)
                    for k in range(a_np.size):
                        ap = a_np.copy()
                        step = fd_eps if (ap[k] + fd_eps <= bounds[k][1]) else -fd_eps
                        ap[k] += step
                        grad[k] = (_ev(ap) - f0) / step
                return f0, grad

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            res_fd = minimize(_fd_vg, a0_np, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": max_it})
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_fd = time.perf_counter() - t0

            # Truth evaluation + online 1-solve certificate + quartic risk DWR
            a_sur_t = torch.tensor(res_s.x, dtype=torch.float32, device=device)
            a_ad_t = torch.tensor(res_ad.x, dtype=torch.float32, device=device)
            u0_sur = _u0_from_a(a_sur_t)
            with torch.no_grad():
                u_sur_full = m_p2(u0_sur, th_t, x_grid, t_grid, feats_p2, orders_p2, sig_t, shift_t=None)["u"]
                u_w52_sur = solve_classical_wce_allencahn(
                    u0_sur, eps=eps_ouu, sigma=sig_ouu, index_set=idx_p2, triple_product=tri_p2,
                    kx=kx, kt=kt_p2, dt=dt_wce, t_record=t_last,
                )[0, :, :, 0]
                u_ref_sur = solve_classical_wce_allencahn(
                    u0_sur, eps=eps_ouu, sigma=sig_ouu, index_set=idx_ref, triple_product=tri_ref,
                    kx=kx, kt=kt_r, dt=dt_wce, t_record=t_last,
                )[0, :, :, 0]
                u_ref_ad = solve_classical_wce_allencahn(
                    _u0_from_a(a_ad_t), eps=eps_ouu, sigma=sig_ouu, index_set=idx_ref, triple_product=tri_ref,
                    kx=kx, kt=kt_r, dt=dt_wce, t_record=t_last,
                )[0, :, :, 0]
                r_sur_pred = float(_risk(u_sur_full[0, :, :, -1], tri_p2, beta, a_sur_t, u_tar).item())
                r_w52_sur = float(_risk(u_w52_sur, tri_p2, beta, a_sur_t, u_tar).item())
                r_ref_sur = float(_risk(u_ref_sur, tri_ref, beta, a_sur_t, u_tar).item())
                r_ref_ad = float(_risk(u_ref_ad, tri_ref, beta, a_ad_t, u_tar).item())

            d_sur = compute_spectral_derivatives(u_sur_full, t_grid)
            res_sur = compute_allencahn_wce_loss(
                u=u_sur_full, u_t=d_sur["u_t"], u_xx=d_sur["u_xx"], u0_col=u0_sur,
                eps=eps_t, sigma=sig_t, x_grid=x_grid, t_grid=t_grid, index_set=idx_p2,
                triple_product=tri_p2, num_modes_kx=kx, num_modes_kt=kt_p2, active_order=2,
                use_triangular_stopgrad=False,
            )["residual"]
            dwr_r = estimate_ouu_risk_dwr_allencahn(
                u_act=u_sur_full, res_act=res_sur, u0_col=u0_sur, u_tar=u_tar,
                idx_act=idx_p2, kx=kx, kt_act=kt_p2, t_rec=t_grid,
                eps=eps_ouu, sigma=sig_ouu, beta_risk=beta, triple_act=tri_p2, dt=dt_wce,
            )
            eta_r = float(dwr_r["eta_risk_NN"].item())
            gap_w52 = r_w52_sur - r_sur_pred
            rows.append({
                "target_idx": t_idx, "beta": beta,
                "sur_interior": _is_interior(res_s.x),
                "ad_interior": _is_interior(res_ad.x),
                "t_sur": t_sur, "t_ad": t_ad, "t_fd": t_fd,
                "evals_sur": s_ev["n"], "evals_ad": ad_ev["n"], "solves_fd": fd_solves["n"],
                "r_sur_pred": r_sur_pred, "r_w52_sur": r_w52_sur,
                "r_ref_sur": r_ref_sur, "r_ref_ad": r_ref_ad,
                "subopt_gap": max(r_ref_sur - r_ref_ad, 0.0),
                "abs_gap_ref": abs(r_ref_sur - r_ref_ad),
                "rel_sur_err": abs(r_sur_pred - r_ref_sur) / max(abs(r_ref_sur), 1e-12),
                "cert_1solve_ok": abs(r_ref_sur - r_ref_ad) <= 2.0 * abs(r_sur_pred - r_ref_sur) + 1e-6,
                "gap_w52": gap_w52,
                "eta_risk_NN": eta_r,
                "eff_I_R": eta_r / gap_w52 if abs(gap_w52) > 1e-8 else float("nan"),
                "r_fd_ref_diff": abs(float(res_fd.fun) - float(res_ad.fun)),
            })

    t_sur_m = float(np.mean([r["t_sur"] for r in rows]))
    t_ad_m = float(np.mean([r["t_ad"] for r in rows]))
    t_fd_m = float(np.mean([r["t_fd"] for r in rows]))
    gaps = np.array([r["gap_w52"] for r in rows])
    etas = np.array([r["eta_risk_NN"] for r in rows])
    effs = np.array([r["eff_I_R"] for r in rows if math.isfinite(float(r["eff_I_R"]))])
    corr = float(np.corrcoef(etas, gaps)[0, 1]) if len(gaps) > 2 else float("nan")
    summary = {
        "d_a": 6, "c0": c0_base, "eps": eps_ouu, "sigma": sig_ouu,
        "n_queries": len(rows), "n_targets": n_targets, "betas": betas,
        "sur_interior_count": sum(1 for r in rows if r["sur_interior"]),
        "ad_interior_count": sum(1 for r in rows if r["ad_interior"]),
        "cert_1solve_hold_count": sum(1 for r in rows if r["cert_1solve_ok"]),
        "t_sur_mean_s": t_sur_m, "t_ad_mean_s": t_ad_m, "t_fd_mean_s": t_fd_m,
        "speedup_vs_ad": t_ad_m / max(t_sur_m, 1e-9),
        "speedup_vs_fd": t_fd_m / max(t_sur_m, 1e-9),
        "subopt_gap_mean": float(np.mean([r["subopt_gap"] for r in rows])),
        "subopt_gap_max": float(np.max([r["subopt_gap"] for r in rows])),
        "rel_sur_err_mean": float(np.mean([r["rel_sur_err"] for r in rows])),
        "rel_sur_err_max": float(np.max([r["rel_sur_err"] for r in rows])),
        "quartic_dwr_pearson_r": corr,
        "quartic_dwr_eff_mean": float(np.mean(effs)) if effs.size else float("nan"),
        "quartic_dwr_eff_median": float(np.median(effs)) if effs.size else float("nan"),
        "quartic_dwr_sign_rate": float(np.mean([1.0 if (float(r["eta_risk_NN"]) * float(r["gap_w52"]) >= 0.0) else 0.0 for r in rows])),
        "breakeven_queries_vs_ad_from_260s": 260.4 / max(t_ad_m - t_sur_m, 1e-9),
        "breakeven_queries_vs_fd_from_260s": 260.4 / max(t_fd_m - t_sur_m, 1e-9),
    }
    print(
        f"[S10C OUU d_a=6 ({len(rows)}q)] int={summary['sur_interior_count']}/{len(rows)} "
        f"subopt_mean={summary['subopt_gap_mean']:.3e} rel_err={summary['rel_sur_err_mean']*100:.2f}% "
        f"vs_AD={summary['speedup_vs_ad']:.2f}x vs_FD={summary['speedup_vs_fd']:.2f}x "
        f"DWR_r={corr:.3f} eff_med={summary['quartic_dwr_eff_median']:.3f} "
        f"BE_AD={summary['breakeven_queries_vs_ad_from_260s']:.1f}q",
        flush=True,
    )
    return {"summary": summary, "queries": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run S10 strengthening GPU suite.")
    parser.add_argument("--smoke", action="store_true", help="Tiny CPU smoke test.")
    parser.add_argument("--ckpt-dir", type=str, default="results/kaggle_m4_download/results/kaggle_m4")
    parser.add_argument("--out-dir", type=str, default="results/s10_strengthening")
    args = parser.parse_args()

    device = torch.device("cpu" if args.smoke else ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg_ac = _load_yaml(ROOT / "configs/allencahn_enriched.yaml")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir)

    t0 = time.perf_counter()
    print(f"=== S10 Strengthening Suite | device={device} | smoke={args.smoke} ===", flush=True)
    res_a = run_part_s10a_dirichlet(device=device, smoke=args.smoke)
    res_b = run_part_s10b_fields_2d(device=device, smoke=args.smoke, out_dir=out_dir)
    res_c = run_part_s10c_ouu_6d(cfg_ac=cfg_ac, ckpt_dir=ckpt_dir, device=device, smoke=args.smoke)

    summary = {
        "device": str(device),
        "smoke": args.smoke,
        "total_wall_s": time.perf_counter() - t0,
        "part_s10a_dirichlet": res_a,
        "part_s10b_fields_2d": res_b,
        "part_s10c_ouu_6d": res_c,
    }
    out_path = out_dir / "summary_s10_strengthening.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"=== Saved {out_path} ({summary['total_wall_s']:.1f} s) ===", flush=True)


if __name__ == "__main__":
    main()
