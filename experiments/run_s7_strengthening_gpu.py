"""Milestone S7 (v19): Peak-Strength Scope-Closure GPU Suite.

Closes the two remaining scope boundaries explicitly noted in Section 6 of the paper:
  - Part S7-A: 2D Periodic Stochastic Burgers Three-Way Hybrid DWR verification
    (Proposition 1 + Theorem 1 in d = 2).
      * Sub-audit A1: Clean truncation shells (Kt_act=2, P=1)->(4,2) and (3,1)->(4,2)
        across Q_st, Q_T, Q_loc on 8 test ICs in Int and Bnd regimes.
      * Sub-audit A2: Trained 2D SeparableWCE2DDeepONet (uniform vs signed_comp_energy,
        seed=42) full 3-way DWR audit against Classical WCE (3, 4, 2) (J_ref=91).
  - Part S7-B: Longer-horizon T = 2.0 stress test on 1D Periodic Stochastic Burgers.
      * Sub-audit B1: Secular chaos growth comparing WCE (3,5,2) and (3,8,2) against
        4000-sample Itô MC on t in [0, 1.0] vs full t in [0, 2.0].
      * Sub-audit B2: 3-seed (42, 43, 44) persistence of signed compressive weighting
        and energy balance (uniform vs signed_comp_energy) at T = 2.0 against both
        Classical WCE (3, 5, 2) and 4000-sample Itô MC.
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.diagnostics import sample_periodic_initial_conditions
from src.diagnostics.dwr_burgers_2d import (
    compute_2d_burgers_wce_residual,
    compute_2d_qois,
    compute_2d_top20_grad_mask,
    estimate_3way_dwr_burgers_2d,
    permute_2d_p1_x_outer_to_t_outer,
    solve_classical_wce_burgers_2d_general,
)
from src.diagnostics.dwr_wce import (
    compute_qois,
    compute_top20_grad_mask,
    solve_classical_wce_burgers,
    solve_mc_burgers,
)
from src.models.burgers_2d_wce import (
    SeparableWCE2DDeepONet,
    compute_2d_burgers_loss,
    eval_2d_spacetime_basis,
    sample_2d_burgers_ics,
)
from src.models.transport_aligned_deeponet import TransportAlignedPIWCEDeepONet
from src.training.burgers_energy_loss import (
    compute_burgers_wce_energy_loss,
    compute_spectral_derivatives,
)
from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import WickTripleProduct


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.mul_(decay).add_(p, alpha=1.0 - decay)


def _load_yaml(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _norm_burgers_theta(
    nu: torch.Tensor,
    sigma: torch.Tensor,
    nu_range: tuple[float, float] = (0.02, 0.08),
    sig_range: tuple[float, float] = (0.05, 0.20),
) -> torch.Tensor:
    nu_mid = 0.5 * (nu_range[0] + nu_range[1])
    nu_half = 0.5 * (nu_range[1] - nu_range[0])
    sig_mid = 0.5 * (sig_range[0] + sig_range[1])
    sig_half = 0.5 * (sig_range[1] - sig_range[0])
    return torch.stack([(nu - nu_mid) / nu_half, (sigma - sig_mid) / sig_half], dim=-1)


def _agg(runs: List[Dict[str, float]], key: str) -> Dict[str, float]:
    vals = [r[key] for r in runs]
    return {
        "mean": float(statistics.mean(vals)),
        "std": 0.0 if len(vals) <= 1 else float(statistics.stdev(vals)),
    }


def _median_safe(vals: List[float]) -> float:
    finite = [v for v in vals if math.isfinite(v)]
    return float(np.median(finite)) if finite else float("nan")


def _dominant_shell_axis(eta_kt_net: float, eta_p_net: float) -> str:
    return "Kt" if abs(eta_kt_net) >= abs(eta_p_net) else "P"


def _eff_list(num_ic: List[float], den_ic: List[float], eps: float = 1.0e-10) -> List[float]:
    return [n / d if abs(d) > eps else float("nan") for n, d in zip(num_ic, den_ic)]


def _build_1d_model(cfg: Dict[str, object], chaos_feat_dim: int, device: torch.device, smoke: bool) -> TransportAlignedPIWCEDeepONet:
    mcfg = cfg["model"]  # type: ignore[index]
    nx = 32 if smoke else int(mcfg["branch_sensors"])  # type: ignore[index]
    hidden = (32, 32) if smoke else tuple(int(v) for v in mcfg["branch_hidden_dims"])  # type: ignore[index]
    trunk_hidden = (32, 32) if smoke else tuple(int(v) for v in mcfg["trunk_hidden_dims"])  # type: ignore[index]
    latent_r = 32 if smoke else int(mcfg["latent_dim_r"])  # type: ignore[index]
    latent_low = 16 if smoke else int(mcfg["order1_latent_dim_r"])  # type: ignore[index]
    mean_low = 16 if smoke else int(mcfg["mean_latent_dim_r"])  # type: ignore[index]
    chaos_emb = (16, 16) if smoke else tuple(int(v) for v in mcfg["chaos_embed_dims"])  # type: ignore[index]
    return TransportAlignedPIWCEDeepONet(
        branch_sensors=nx,
        param_dim=2,
        chaos_feat_dim=chaos_feat_dim,
        branch_hidden_dims=hidden,
        trunk_hidden_dims=trunk_hidden,
        chaos_embed_dims=chaos_emb,
        latent_dim_r=latent_r,
        mean_latent_dim_r=mean_low,
        order1_latent_dim_r=latent_low,
        exact_mass_conservation=True,
    ).to(device)


def run_part_s7a_burgers_2d_dwr(device: torch.device, smoke: bool) -> Dict[str, object]:
    """2D periodic stochastic Burgers Three-Way Hybrid DWR verification."""
    if smoke:
        nx, ny, nt, kx, kt_ref = 12, 12, 9, 2, 3
        act_configs = [(2, 1)]
        kt_sur = 2
        dt = 1.0e-2
        n_test = 2
        epochs, bs = 4, 2
        latent_dim, hdims = 16, (32, 32)
    else:
        nx, ny, nt, kx, kt_ref = 24, 24, 21, 3, 4
        act_configs = [(2, 1), (3, 1)]
        kt_sur = 3
        dt = 5.0e-3
        n_test = 8
        epochs, bs = 1500, 8
        latent_dim, hdims = 48, (96, 96)

    p_ref = 2
    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    y_grid = torch.linspace(0.0, 1.0, ny + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)
    u0_test, coeffs_test = sample_2d_burgers_ics(
        n_test, x_grid, y_grid, generator=torch.Generator(device="cpu").manual_seed(3031)
    )
    regimes = [("Int_nu0.04_sig0.15", 0.04, 0.15), ("Bnd_nu0.02_sig0.20", 0.02, 0.20)]
    qnames = ("Q_st", "Q_T", "Q_loc")

    idx_ref = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=p_ref)
    tri_ref = WickTripleProduct(idx_ref).to(device)
    print(f"[S7A] Reference (kx={kx}, kt={kt_ref}, p={p_ref}) J_ref={idx_ref.num_indices}", flush=True)

    refs: Dict[str, torch.Tensor] = {}
    loc_masks: Dict[str, torch.Tensor] = {}
    q_refs: Dict[str, Dict[str, torch.Tensor]] = {}
    for rname, nu_v, sig_v in regimes:
        t0 = time.perf_counter()
        u_ref = solve_classical_wce_burgers_2d_general(
            u0_test, nu=nu_v, sigma=sig_v, index_set=idx_ref, triple_product=tri_ref,
            kx=kx, kt=kt_ref, dt=dt, t_record=t_grid,
        )
        if not torch.isfinite(u_ref).all():
            raise RuntimeError(f"Non-finite 2D reference solution for {rname} at dt={dt}")
        refs[rname] = u_ref
        loc_masks[rname] = compute_2d_top20_grad_mask(u_ref[:, 0])
        q_refs[rname] = compute_2d_qois(u_ref, t_grid, loc_masks[rname])
        print(f"[S7A] Solved 2D ref {rname[:3]} in {time.perf_counter() - t0:.1f}s", flush=True)

    # Sub-audit A1: Clean truncation shells
    clean_shells: Dict[str, object] = {}
    exact_act_cache: Dict[tuple[str, int, int], torch.Tensor] = {}
    q_act_cache: Dict[tuple[str, int, int], Dict[str, torch.Tensor]] = {}
    idx_cache: Dict[tuple[int, int], tuple[MultiIndexSet, WickTripleProduct]] = {}

    for kt_act, p_act in act_configs:
        idx_act = MultiIndexSet(num_modes_k=kx * kt_act, max_order_p=p_act)
        tri_act = WickTripleProduct(idx_act).to(device)
        idx_cache[(kt_act, p_act)] = (idx_act, tri_act)
        cfg_key = f"kt{kt_act}_p{p_act}_J{idx_act.num_indices}"
        clean_shells[cfg_key] = {}

        for rname, nu_v, sig_v in regimes:
            u_act = solve_classical_wce_burgers_2d_general(
                u0_test, nu=nu_v, sigma=sig_v, index_set=idx_act, triple_product=tri_act,
                kx=kx, kt=kt_act, dt=dt, t_record=t_grid,
            )
            exact_act_cache[(rname, kt_act, p_act)] = u_act
            q_act = compute_2d_qois(u_act, t_grid, loc_masks[rname])
            q_act_cache[(rname, kt_act, p_act)] = q_act
            reg_out: Dict[str, object] = {}

            for qname in qnames:
                est = estimate_3way_dwr_burgers_2d(
                    u_act=u_act, res_act=None, u0_col=u0_test,
                    idx_act=idx_act, idx_ref=idx_ref,
                    kx=kx, kt_act=kt_act, kt_ref=kt_ref, p_act=p_act,
                    t_rec=t_grid, nu=nu_v, sigma=sig_v, qname=qname,
                    loc_mask=loc_masks[rname], dt=dt,
                    triple_act=tri_act, triple_ref=tri_ref,
                )
                dq_ic = [float(v) for v in (q_refs[rname][qname] - q_act[qname]).detach().cpu().tolist()]
                dq_m = float(np.mean(dq_ic))
                eff_mean = float(est["eta_total_net"]) / dq_m if abs(dq_m) > 1e-12 else float("nan")
                eff_ic = _eff_list(est["eta_total_net_ic"], dq_ic)  # type: ignore[arg-type]

                # True dominant shell axis via Kt-only vs P-only exact WCE solves?
                # Report predicted axis and share of |eta_Kt_net| vs |eta_P_net|
                pred_axis = _dominant_shell_axis(float(est["eta_Kt_net"]), float(est["eta_P_net"]))
                kt_dom_count = sum(
                    1 for ek, ep in zip(est["eta_Kt_net_ic"], est["eta_P_net_ic"])  # type: ignore[arg-type]
                    if abs(ek) >= abs(ep)
                )
                reg_out[qname] = {
                    "dq_true_mean": dq_m,
                    "eta_Kt_direct": float(est["eta_Kt_direct"]),
                    "eta_P_direct": float(est["eta_P_direct"]),
                    "eta_corner_direct": float(est["eta_corner_direct"]),
                    "eta_Kt_net": float(est["eta_Kt_net"]),
                    "eta_P_net": float(est["eta_P_net"]),
                    "eta_corner_net": float(est["eta_corner_net"]),
                    "eta_fb_total": float(est["eta_fb_total"]),
                    "eta_total_direct": float(est["eta_total_direct"]),
                    "eta_total_net": float(est["eta_total_net"]),
                    "I_total_direct": float(est["eta_total_direct"]) / dq_m if abs(dq_m) > 1e-12 else float("nan"),
                    "I_total_net": eff_mean,
                    "I_total_net_ic_median": _median_safe(eff_ic),
                    "I_total_net_ic_min": float(np.nanmin(eff_ic)),
                    "I_total_net_ic_max": float(np.nanmax(eff_ic)),
                    "dominant_shell_axis": pred_axis,
                    "kt_dominant_ic_frac": float(kt_dom_count) / float(n_test),
                }
                print(
                    f"[S7A Clean {cfg_key} | {rname[:3]} | {qname:5s}] "
                    f"dQ={dq_m:.3e} I_dir={reg_out[qname]['I_total_direct']:.3f} "
                    f"I_net={eff_mean:.3f} (med={reg_out[qname]['I_total_net_ic_median']:.3f}) "
                    f"Kt={est['eta_Kt_net']:.2e} P={est['eta_P_net']:.2e} dom={pred_axis}",
                    flush=True,
                )
            clean_shells[cfg_key][rname] = reg_out  # type: ignore[index]

    # Sub-audit A2: Trained 2D surrogate DWR (seed=42, kt=kt_sur, p=1)
    idx_sur, tri_sur = idx_cache[(kt_sur, 1)]
    psi_x_outer = eval_2d_spacetime_basis(x_grid, y_grid, t_grid, kx=kx, kt=kt_sur)
    c_feats = torch.tensor(
        [[ix / float(max(kx, 1)), it / float(max(kt_sur, 1))] for ix in range(kx) for it in range(kt_sur)],
        device=device, dtype=torch.float32,
    )
    nu_lo, nu_hi = 0.02, 0.05
    sig_lo, sig_hi = 0.10, 0.25

    def _norm_2d(nu_t: torch.Tensor, sig_t: torch.Tensor) -> torch.Tensor:
        return torch.stack([
            (nu_t - 0.5 * (nu_lo + nu_hi)) / (0.5 * (nu_hi - nu_lo)),
            (sig_t - 0.5 * (sig_lo + sig_hi)) / (0.5 * (sig_hi - sig_lo)),
        ], dim=-1)

    surrogate_dwr: Dict[str, object] = {}
    for sc in ("uniform", "signed_comp_energy"):
        torch.manual_seed(42)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(42)
        mdl = SeparableWCE2DDeepONet(
            branch_in_dim=8, chaos_feat_dim=2, latent_dim=latent_dim, hidden_dims=hdims
        ).to(device)
        ema_mdl = copy.deepcopy(mdl).eval()
        opt = torch.optim.Adam(mdl.parameters(), lr=1.0e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=5.0e-5)
        gen_ic = torch.Generator(device="cpu").manual_seed(4203)
        gen_p = torch.Generator(device=device).manual_seed(4209)

        t0 = time.perf_counter()
        for ep in range(epochs):
            u0_b, c_b = sample_2d_burgers_ics(bs, x_grid, y_grid, generator=gen_ic)
            nu_b = torch.empty(bs, device=device).uniform_(nu_lo, nu_hi, generator=gen_p)
            sig_b = torch.empty(bs, device=device).uniform_(sig_lo, sig_hi, generator=gen_p)
            b_in = torch.cat([c_b, _norm_2d(nu_b, sig_b)], dim=-1)
            u_pred = mdl(b_in, u0_b, c_feats, x_grid, y_grid, t_grid, sig_b)
            losses = compute_2d_burgers_loss(
                u_pred, nu_b, sig_b, psi_x_outer, t_grid,
                scheme=sc, comp_strength=2.0, w_eng=0.05,
            )
            opt.zero_grad()
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
            sched.step()
            update_ema(ema_mdl, mdl, decay=min(0.999, (1.0 + ep) / (10.0 + ep)))
        tr_s = time.perf_counter() - t0
        ema_mdl.eval()

        sc_out: Dict[str, object] = {"train_s": float(tr_s), "regimes": {}}
        for rname, nu_v, sig_v in regimes:
            nu_t = torch.full((n_test,), nu_v, device=device)
            sig_t = torch.full((n_test,), sig_v, device=device)
            b_in_t = torch.cat([coeffs_test, _norm_2d(nu_t, sig_t)], dim=-1)
            with torch.no_grad():
                u_hat_xo = ema_mdl(b_in_t, u0_test, c_feats, x_grid, y_grid, t_grid, sig_t)
                u_hat = permute_2d_p1_x_outer_to_t_outer(u_hat_xo, kx=kx, kt=kt_sur)
                res_hat = compute_2d_burgers_wce_residual(
                    u_hat, nu=nu_v, sigma=sig_v, idx_act=idx_sur, triple_act=tri_sur,
                    kx=kx, kt=kt_sur, t_grid=t_grid,
                )
            u_ex = exact_act_cache[(rname, kt_sur, 1)]
            q_hat = compute_2d_qois(u_hat, t_grid, loc_masks[rname])
            q_ex = q_act_cache[(rname, kt_sur, 1)]

            # Base surrogate error metrics vs exact P=1 and ref P=2
            e_mean = float((u_hat[:, 0] - u_ex[:, 0]).norm() / (u_ex[:, 0].norm() + 1e-12))
            v_hat = (u_hat[:, 1:] ** 2).sum(dim=1)
            v_ex = (u_ex[:, 1:] ** 2).sum(dim=1)
            e_var = float((v_hat - v_ex).norm() / (v_ex.norm() + 1e-12))

            reg_dwr: Dict[str, object] = {"e_mean_vs_p1": e_mean, "e_var_vs_p1": e_var, "qois": {}}
            for qname in qnames:
                est = estimate_3way_dwr_burgers_2d(
                    u_act=u_hat, res_act=res_hat, u0_col=u0_test,
                    idx_act=idx_sur, idx_ref=idx_ref,
                    kx=kx, kt_act=kt_sur, kt_ref=kt_ref, p_act=1,
                    t_rec=t_grid, nu=nu_v, sigma=sig_v, qname=qname,
                    loc_mask=loc_masks[rname], dt=dt,
                    triple_act=tri_sur, triple_ref=tri_ref,
                )
                dq_nn_ic = [float(v) for v in (q_ex[qname] - q_hat[qname]).detach().cpu().tolist()]
                dq_tot_ic = [float(v) for v in (q_refs[rname][qname] - q_hat[qname]).detach().cpu().tolist()]
                dq_nn_m = float(np.mean(dq_nn_ic))
                dq_tot_m = float(np.mean(dq_tot_ic))
                i_nn_v1 = float(est["eta_NN_adj"]) / dq_nn_m if abs(dq_nn_m) > 1e-12 else float("nan")
                i_nn_v2 = float(est["eta_NN_net"]) / dq_nn_m if abs(dq_nn_m) > 1e-12 else float("nan")
                i_tot_v1 = float(est["eta_total_net"]) / dq_tot_m if abs(dq_tot_m) > 1e-12 else float("nan")
                i_tot_v2 = float(est["eta_total_net_v2"]) / dq_tot_m if abs(dq_tot_m) > 1e-12 else float("nan")
                # Check true dominant axis among {NN, Kt, P}
                dq_shell_m = float((q_refs[rname][qname] - q_ex[qname]).mean().item())
                true_nn_dom = abs(dq_nn_m) >= abs(dq_shell_m)
                pred_nn_dom = est["recommended_axis"] == "NN"
                reg_dwr["qois"][qname] = {  # type: ignore[index]
                    "dQ_NN_true": dq_nn_m,
                    "dQ_shell_true": dq_shell_m,
                    "dQ_total_true": dq_tot_m,
                    "eta_NN_adj": float(est["eta_NN_adj"]),
                    "eta_NN_quad": float(est["eta_NN_quad"]),
                    "eta_NN_hess": float(est["eta_NN_hess"]),
                    "eta_NN_net": float(est["eta_NN_net"]),
                    "I_NN_v1": i_nn_v1,
                    "I_NN_v2": i_nn_v2,
                    "I_NN_v2_ic_median": _median_safe(_eff_list(est["eta_NN_net_ic"], dq_nn_ic)),  # type: ignore[arg-type]
                    "rho_lin": float(est["rho_lin"]),
                    "rho_lin_ic_mean": float(est["rho_lin_ic_mean"]),
                    "eta_Kt_net": float(est["eta_Kt_net"]),
                    "eta_P_net": float(est["eta_P_net"]),
                    "eta_corner_net": float(est["eta_corner_net"]),
                    "eta_total_net": float(est["eta_total_net"]),
                    "eta_total_net_v2": float(est["eta_total_net_v2"]),
                    "I_total_v1": i_tot_v1,
                    "I_total_v2": i_tot_v2,
                    "I_total_v2_ic_median": _median_safe(_eff_list(est["eta_total_net_v2_ic"], dq_tot_ic)),  # type: ignore[arg-type]
                    "recommended_axis_v1": str(est["recommended_axis_v1"]),
                    "recommended_axis": str(est["recommended_axis"]),
                    "nn_vs_shell_match": bool(true_nn_dom == pred_nn_dom),
                }
                print(
                    f"[S7A Sur {sc:18s} | {rname[:3]} | {qname:5s}] "
                    f"dQ_NN={dq_nn_m:+.2e} I_NN(v1/v2)={i_nn_v1:.2f}/{i_nn_v2:.2f} "
                    f"rho={est['rho_lin']:.2f} I_tot_v2={i_tot_v2:.2f} "
                    f"axis={est['recommended_axis']} match={true_nn_dom == pred_nn_dom}",
                    flush=True,
                )
            sc_out["regimes"][rname] = reg_dwr  # type: ignore[index]
        surrogate_dwr[sc] = sc_out

    return {
        "nx": nx, "ny": ny, "nt": nt, "kx": kx, "kt_ref": kt_ref, "p_ref": p_ref,
        "j_ref": idx_ref.num_indices, "dt": dt, "n_test": n_test,
        "clean_shells": clean_shells,
        "surrogate_dwr": surrogate_dwr,
    }


def _eval_1d_slice_vs_mc(
    u_mean_pred: torch.Tensor,
    u_var_pred: torch.Tensor,
    mc_mean: torch.Tensor,
    mc_var: torch.Tensor,
    t_slice: torch.Tensor,
) -> Dict[str, float]:
    e_mean = float(
        ((u_mean_pred - mc_mean).pow(2).sum(dim=(1, 2)).sqrt()
         / (mc_mean.pow(2).sum(dim=(1, 2)).sqrt() + 1e-12)).mean().item()
    )
    e_var = float(
        ((u_var_pred - mc_var).pow(2).sum(dim=(1, 2)).sqrt()
         / (mc_var.pow(2).sum(dim=(1, 2)).sqrt() + 1e-12)).mean().item()
    )
    q_st_p = torch.trapezoid(u_var_pred.mean(dim=1), t_slice, dim=-1)
    q_st_m = torch.trapezoid(mc_var.mean(dim=1), t_slice, dim=-1)
    q_t_p = u_var_pred[..., -1].mean(dim=1)
    q_t_m = mc_var[..., -1].mean(dim=1)
    err_qst = float(((q_st_p - q_st_m).abs() / (q_st_m.abs() + 1e-12)).mean().item())
    err_qt = float(((q_t_p - q_t_m).abs() / (q_t_m.abs() + 1e-12)).mean().item())
    b_norm = float(((u_var_pred.pow(2).sum(dim=(1, 2)).sqrt() - mc_var.pow(2).sum(dim=(1, 2)).sqrt())
                    / (mc_var.pow(2).sum(dim=(1, 2)).sqrt() + 1e-12)).mean().item())
    return {
        "e_mean": e_mean,
        "e_var": e_var,
        "err_Q_st": err_qst,
        "err_Q_T": err_qt,
        "B_var_norm": b_norm,
    }


def _eval_1d_model_metrics(
    u_nn: torch.Tensor,
    u_ref: torch.Tensor,
    mc_mean: torch.Tensor,
    mc_var: torch.Tensor,
    t_grid: torch.Tensor,
    loc_mask: torch.Tensor,
) -> Dict[str, float]:
    var_nn = (u_nn[:, 1:] ** 2).sum(dim=1)
    var_ref = (u_ref[:, 1:] ** 2).sum(dim=1)

    e_mean = float(
        ((u_nn[:, 0] - u_ref[:, 0]).pow(2).sum(dim=(1, 2)).sqrt()
         / (u_ref[:, 0].pow(2).sum(dim=(1, 2)).sqrt() + 1e-12)).mean().item()
    )
    e_var = float(
        ((var_nn - var_ref).pow(2).sum(dim=(1, 2)).sqrt()
         / (var_ref.pow(2).sum(dim=(1, 2)).sqrt() + 1e-12)).mean().item()
    )
    norm_p = u_nn[:, 1:].pow(2).sum(dim=(1, 2, 3)).sqrt()
    norm_r = u_ref[:, 1:].pow(2).sum(dim=(1, 2, 3)).sqrt()
    b_norm = float(((norm_p - norm_r) / (norm_r + 1e-12)).mean().item())

    q_nn = compute_qois(u_nn, t_grid, loc_mask)
    q_ref = compute_qois(u_ref, t_grid, loc_mask)
    err_qst = float(((q_nn["Q_st"] - q_ref["Q_st"]).abs() / (q_ref["Q_st"].abs() + 1e-12)).mean().item())
    err_qt = float(((q_nn["Q_T"] - q_ref["Q_T"]).abs() / (q_ref["Q_T"].abs() + 1e-12)).mean().item())
    err_qloc = float(((q_nn["Q_loc"] - q_ref["Q_loc"]).abs() / (q_ref["Q_loc"].abs() + 1e-12)).mean().item())

    mc_m = _eval_1d_slice_vs_mc(u_nn[:, 0], var_nn, mc_mean, mc_var, t_grid)
    return {
        "e_mean_vs_wce": e_mean,
        "e_var_vs_wce": e_var,
        "B_norm_vs_wce": b_norm,
        "err_Q_st_vs_wce": err_qst,
        "err_Q_T_vs_wce": err_qt,
        "err_Q_loc_vs_wce": err_qloc,
        "e_mean_vs_mc": mc_m["e_mean"],
        "e_var_vs_mc": mc_m["e_var"],
        "err_Q_st_vs_mc": mc_m["err_Q_st"],
        "err_Q_T_vs_mc": mc_m["err_Q_T"],
    }


def run_part_s7b_burgers_t2(cfg_b: Dict[str, object], device: torch.device, smoke: bool) -> Dict[str, object]:
    """Longer-horizon T = 2.0 stress test on 1D periodic stochastic Burgers."""
    t_max = 2.0
    if smoke:
        nx, nt, kx = 32, 33, 2
        kt_low, kt_hi = 3, 4
        dt = 1.0e-2
        n_test, n_mc = 2, 64
        epochs, bs, col_t = 4, 2, 16
        seeds = [42]
    else:
        nx, nt, kx = 64, 64, 3
        kt_low, kt_hi = 5, 8
        dt = 2.0e-3
        n_test, n_mc = 4, 4000
        epochs, bs, col_t = 2000, 16, 48
        seeds = [42, 43, 44]

    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, t_max, nt, device=device)
    t_norm = t_grid / t_max
    t_col = torch.linspace(0.0, t_max, col_t, device=device)
    t_col_norm = t_col / t_max
    mask_t1 = t_grid <= 1.0 + 1.0e-6
    t_t1 = t_grid[mask_t1]

    gen_cpu = torch.Generator(device="cpu").manual_seed(2026)
    u0_test = sample_periodic_initial_conditions(n_test, torch.linspace(0.0, 1.0, nx + 1)[:-1], num_harmonics=3, generator=gen_cpu).to(device)
    regimes = [("Int_nu0.05_sig0.10", 0.05, 0.10), ("Bnd_nu0.02_sig0.20", 0.02, 0.20)]

    idx_low = MultiIndexSet(num_modes_k=kx * kt_low, max_order_p=2)
    tri_low = WickTripleProduct(idx_low).to(device)
    idx_hi = MultiIndexSet(num_modes_k=kx * kt_hi, max_order_p=2)
    tri_hi = WickTripleProduct(idx_hi).to(device)

    mc_refs: Dict[str, Dict[str, torch.Tensor]] = {}
    wce_low_refs: Dict[str, torch.Tensor] = {}
    wce_hi_refs: Dict[str, torch.Tensor] = {}
    loc_masks: Dict[str, torch.Tensor] = {}
    secular_growth: Dict[str, object] = {}

    for rname, nu_v, sig_v in regimes:
        t0 = time.perf_counter()
        mc_means, mc_vars = [], []
        for ic_i in range(n_test):
            mc = solve_mc_burgers(
                u0_test[ic_i], nu=nu_v, sigma=sig_v, n_mc=n_mc, kx=kx,
                dt=dt, t_max=t_max, seed=8100 + ic_i * 17, t_record=t_grid,
                batch_chunk=min(1000, n_mc),
            )
            mc_means.append(mc["u_mean"])
            mc_vars.append(mc["u_var"])
        mc_mean_all = torch.stack(mc_means, dim=0)
        mc_var_all = torch.stack(mc_vars, dim=0)
        mc_refs[rname] = {"mean": mc_mean_all, "var": mc_var_all}
        t_mc = time.perf_counter() - t0

        t0 = time.perf_counter()
        u_low = solve_classical_wce_burgers(
            u0_test, nu=nu_v, sigma=sig_v, index_set=idx_low, triple_product=tri_low,
            kx=kx, kt=kt_low, dt=dt, t_max=t_max, t_record=t_grid,
        )
        t_wlow = time.perf_counter() - t0

        t0 = time.perf_counter()
        u_hi = solve_classical_wce_burgers(
            u0_test, nu=nu_v, sigma=sig_v, index_set=idx_hi, triple_product=tri_hi,
            kx=kx, kt=kt_hi, dt=dt, t_max=t_max, t_record=t_grid,
        )
        t_whi = time.perf_counter() - t0

        if not (torch.isfinite(u_low).all() and torch.isfinite(u_hi).all()):
            raise RuntimeError(f"Non-finite T=2.0 WCE solution in {rname}")

        wce_low_refs[rname] = u_low
        wce_hi_refs[rname] = u_hi
        loc_masks[rname] = compute_top20_grad_mask(u_low[:, 0])

        v_low = (u_low[:, 1:] ** 2).sum(dim=1)
        v_hi = (u_hi[:, 1:] ** 2).sum(dim=1)
        sec_r = {
            "mc_s": float(t_mc),
            "wce_low_s": float(t_wlow),
            "wce_hi_s": float(t_whi),
            f"kt{kt_low}_T1": _eval_1d_slice_vs_mc(
                u_low[:, 0, :, mask_t1], v_low[:, :, mask_t1],
                mc_mean_all[:, :, mask_t1], mc_var_all[:, :, mask_t1], t_t1,
            ),
            f"kt{kt_low}_T2": _eval_1d_slice_vs_mc(
                u_low[:, 0], v_low, mc_mean_all, mc_var_all, t_grid,
            ),
            f"kt{kt_hi}_T1": _eval_1d_slice_vs_mc(
                u_hi[:, 0, :, mask_t1], v_hi[:, :, mask_t1],
                mc_mean_all[:, :, mask_t1], mc_var_all[:, :, mask_t1], t_t1,
            ),
            f"kt{kt_hi}_T2": _eval_1d_slice_vs_mc(
                u_hi[:, 0], v_hi, mc_mean_all, mc_var_all, t_grid,
            ),
        }
        secular_growth[rname] = sec_r
        print(
            f"[S7B Sec {rname[:3]}] kt{kt_low} e_var(T1->T2)={sec_r[f'kt{kt_low}_T1']['e_var']:.4f}->{sec_r[f'kt{kt_low}_T2']['e_var']:.4f} "
            f"| kt{kt_hi} e_var(T1->T2)={sec_r[f'kt{kt_hi}_T1']['e_var']:.4f}->{sec_r[f'kt{kt_hi}_T2']['e_var']:.4f} "
            f"(mc={t_mc:.1f}s wL={t_wlow:.1f}s wH={t_whi:.1f}s)",
            flush=True,
        )

    # Sub-audit B2: 3-seed compressive-layer calibration persistence at T = 2.0
    feats = idx_low.features(device=device)
    orders = idx_low.orders.to(device)
    tcfg = cfg_b["training"]  # type: ignore[index]
    nu_lo, nu_hi = 0.02, 0.08
    sig_lo, sig_hi = 0.05, 0.20

    schemes_out: Dict[str, object] = {}
    for sc in ("uniform", "signed_comp_energy"):
        per_reg: Dict[str, List[Dict[str, float]]] = {r[0]: [] for r in regimes}
        tr_times: List[float] = []
        lambda_eng = 0.5 if sc == "signed_comp_energy" else 0.0

        for s in seeds:
            torch.manual_seed(s)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(s)
            mdl = _build_1d_model(cfg_b, chaos_feat_dim=feats.shape[-1], device=device, smoke=smoke)
            ema_mdl = copy.deepcopy(mdl).eval()
            opt = torch.optim.Adam(mdl.parameters(), lr=float(tcfg["learning_rate"]))  # type: ignore[index]
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=5.0e-5)
            gen_ic = torch.Generator(device=device).manual_seed(s * 100 + 1)
            gen_p = torch.Generator(device=device).manual_seed(s * 100 + 2)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for ep in range(epochs):
                u0_b = sample_periodic_initial_conditions(bs, x_grid, num_harmonics=3, generator=gen_ic)
                nu_b = torch.empty(bs, device=device).uniform_(nu_lo, nu_hi, generator=gen_p)
                sig_b = torch.empty(bs, device=device).uniform_(sig_lo, sig_hi, generator=gen_p)
                theta_b = _norm_burgers_theta(nu_b, sig_b)

                out = mdl(u0_b, theta_b, x_grid, t_col_norm, feats, orders, sig_b, shift_t=None)
                u_p = out["u"]
                derivs = compute_spectral_derivatives(u_p, t_col)
                losses = compute_burgers_wce_energy_loss(
                    u=u_p, u_t=derivs["u_t"], u_x=derivs["u_x"], u_xx=derivs["u_xx"],
                    u0_col=u0_b, nu=nu_b, sigma=sig_b, x_grid=x_grid, t_grid=t_col,
                    index_set=idx_low, triple_product=tri_low,
                    num_modes_kx=kx, num_modes_kt=kt_low, active_order=2,
                    collocation_scheme=sc, c_comp=2.0, lambda_eng=lambda_eng,
                    lambda_ic=float(tcfg["lambda_ic"]), t_max=t_max,  # type: ignore[index]
                    parseval_loss=bool(tcfg["parseval_loss"]),  # type: ignore[index]
                    causal_eps=float(tcfg["causal_eps"]),  # type: ignore[index]
                    order0_weight=float(tcfg["order0_weight"]),  # type: ignore[index]
                    order1_weight=float(tcfg["order1_weight"]),  # type: ignore[index]
                    order2_weight=float(tcfg["order2_weight"]),  # type: ignore[index]
                    weight_mode0=False,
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
                theta_t = _norm_burgers_theta(nu_t, sig_t)
                with torch.no_grad():
                    u_hat = ema_mdl(u0_test, theta_t, x_grid, t_norm, feats, orders, sig_t, shift_t=None)["u"]
                metrics = _eval_1d_model_metrics(
                    u_hat, wce_low_refs[rname],
                    mc_refs[rname]["mean"], mc_refs[rname]["var"],
                    t_grid, loc_masks[rname],
                )
                per_reg[rname].append({"seed": s, **metrics})

        mkeys = (
            "e_mean_vs_wce", "e_var_vs_wce", "B_norm_vs_wce",
            "err_Q_st_vs_wce", "err_Q_T_vs_wce", "err_Q_loc_vs_wce",
            "e_mean_vs_mc", "e_var_vs_mc", "err_Q_st_vs_mc", "err_Q_T_vs_mc",
        )
        sc_out: Dict[str, object] = {"train_s_mean": float(statistics.mean(tr_times)), "regimes": {}}
        for rname, _, _ in regimes:
            agg = {k: _agg(per_reg[rname], k) for k in mkeys}
            sc_out["regimes"][rname] = {"summary": agg, "runs": per_reg[rname]}  # type: ignore[index]
            print(
                f"[S7B {sc:18s} | {rname[:3]}] e_var(WCE/MC)={agg['e_var_vs_wce']['mean']:.4f}/{agg['e_var_vs_mc']['mean']:.4f} "
                f"B={agg['B_norm_vs_wce']['mean']:+.4f} Qst={agg['err_Q_st_vs_wce']['mean']:.4f} "
                f"tr={sc_out['train_s_mean']:.1f}s",
                flush=True,
            )
        schemes_out[sc] = sc_out

    return {
        "t_max": t_max, "nx": nx, "nt": nt, "kx": kx, "kt_low": kt_low, "kt_hi": kt_hi,
        "j_low": idx_low.num_indices, "j_hi": idx_hi.num_indices,
        "dt": dt, "n_test": n_test, "n_mc": n_mc, "epochs": epochs, "seeds": seeds,
        "secular_growth": secular_growth,
        "schemes": schemes_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run S7 scope-closure GPU suite (2D DWR + T=2.0 Burgers).")
    parser.add_argument("--smoke", action="store_true", help="Run tiny CPU smoke verification.")
    parser.add_argument("--out-dir", type=str, default="results/s7_strengthening")
    args = parser.parse_args()

    device = torch.device("cpu" if args.smoke else ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg_b = _load_yaml(ROOT / "configs/burgers_adaptive.yaml")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"=== S7 Scope-Closure Suite | device={device} | smoke={args.smoke} ===", flush=True)
    res_a = run_part_s7a_burgers_2d_dwr(device=device, smoke=args.smoke)
    res_b = run_part_s7b_burgers_t2(cfg_b=cfg_b, device=device, smoke=args.smoke)

    summary = {
        "device": str(device),
        "smoke": args.smoke,
        "total_wall_s": time.perf_counter() - t0,
        "part_s7a_burgers_2d_dwr": res_a,
        "part_s7b_burgers_t2": res_b,
    }
    out_path = out_dir / "summary_s7_strengthening.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"=== Saved {out_path} ({summary['total_wall_s']:.1f} s) ===", flush=True)


if __name__ == "__main__":
    main()
