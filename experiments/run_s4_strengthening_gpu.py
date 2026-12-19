"""Milestone S4: Zero-Retraining DWR, Matched-IC Table 4, and Fair OUU Verification Suite.

Loads the already-trained seed-42 checkpoints from Milestone 4, reads default hyperparameters
from configs/*.yaml, and executes three targeted verification parts:
  - Part S4-A: Burgers Panel B (12 ICs, Nx=64) upgraded second-order DWR (with exact free
    PDE-Hessian contraction and per-IC aggregation) plus integrated QoI errors Err(Q_st),
    Err(Q_T), Err(Q_loc).
  - Part S4-B: Allen-Cahn Table 4 matched-IC DWR audit (single CPU-seeded 4-IC batch moved to
    target device) eliminating CUDA-vs-CPU RNG mismatch for I_Kt and I_P, with unified P=1
    exact Frechet adjoint and second-order PDE-Hessian.
  - Part S4-C: Fair nonlinear interior-optimum OUU benchmark comparing L-BFGS-B with autodiff
    through frozen PI-WCE surrogates (and Adam-150 for parity), AD-WCE (5,2), calibrated
    FD-WCE (5,2) (eps=1e-3), and calibrated FD-WCE (7,2) (eps=1e-3).
"""

from __future__ import annotations

import argparse
import json
import math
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

from src.diagnostics.dwr_allencahn import (
    estimate_3way_dwr_allencahn,
    solve_classical_wce_allencahn,
    solve_mc_allencahn,
)
from src.diagnostics import sample_periodic_initial_conditions
from src.diagnostics.dwr_wce import (
    compute_qois,
    compute_top20_grad_mask,
    estimate_3way_dwr_burgers,
    fast_wick_triple_product,
    solve_classical_wce_burgers,
)
from src.models.transport_aligned_deeponet import TransportAlignedPIWCEDeepONet
from src.training.allencahn_adaptive_loss import compute_allencahn_wce_loss
from src.training.burgers_energy_loss import (
    compute_burgers_wce_energy_loss,
    compute_spectral_derivatives,
)
from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import WickTripleProduct


def _load_yaml(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _normalize_ac_theta(
    eps: torch.Tensor,
    sigma: torch.Tensor,
    eps_range: tuple[float, float] = (0.04, 0.12),
    sig_range: tuple[float, float] = (0.05, 0.25),
) -> torch.Tensor:
    em = 0.5 * (eps_range[0] + eps_range[1])
    eh = 0.5 * (eps_range[1] - eps_range[0])
    sm = 0.5 * (sig_range[0] + sig_range[1])
    sh = 0.5 * (sig_range[1] - sig_range[0])
    return torch.stack([(eps - em) / eh, (sigma - sm) / sh], dim=-1)


def _build_model_from_cfg(
    cfg: Dict[str, object],
    chaos_feat_dim: int,
    device: torch.device,
    exact_mass_conservation: bool,
    smoke: bool = False,
) -> TransportAlignedPIWCEDeepONet:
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
        exact_mass_conservation=exact_mass_conservation,
    ).to(device)


def _make_fixed_cpu_ics(n_ic: int, nx: int, device: torch.device, seed: int = 2026) -> torch.Tensor:
    """Deterministic CPU-generated IC batch moved to device for exact CPU/GPU parity."""
    x_cpu = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    gen_cpu = torch.Generator(device="cpu").manual_seed(seed)
    return sample_periodic_initial_conditions(n_ic, x_cpu, generator=gen_cpu).to(device)


def run_part_s4a_burgers(
    cfg_b: Dict[str, object],
    ckpt_dir: Path,
    device: torch.device,
    smoke: bool,
) -> Dict[str, object]:
    wcfg = cfg_b["wce"]  # type: ignore[index]
    dcfg = cfg_b["dwr_refinement"]  # type: ignore[index]
    tcfg = cfg_b["training"]  # type: ignore[index]

    if smoke:
        nx, nt, kx, kt, kt_ref, p_ord = 32, 11, 2, 2, 3, 2
        n_dwr, dt_wce, dt_dwr = 2, 5.0e-3, 5.0e-3
    else:
        nx = int(tcfg["collocation_x"])  # type: ignore[index]
        nt = int(tcfg["collocation_t"])  # type: ignore[index]
        kx = int(wcfg["num_spatial_modes_Kx"])  # type: ignore[index]
        kt = int(wcfg["num_temporal_modes_Kt"])  # type: ignore[index]
        kt_ref = int(dcfg["reference_Kt"])  # type: ignore[index]
        p_ord = int(wcfg["chaos_order_P"])  # type: ignore[index]
        n_dwr, dt_wce, dt_dwr = 12, 2.0e-3, 4.0e-3

    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)
    idx_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=p_ord)
    idx_ref = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=p_ord)
    tp = WickTripleProduct(idx_set).to(device)
    tp_ref = WickTripleProduct(idx_ref).to(device)
    feats = idx_set.features(device=device)
    orders = idx_set.orders.to(device)

    u0_dwr = _make_fixed_cpu_ics(n_dwr, nx, device, seed=2026)
    regimes = [("ID_nu0.04_sig0.15", 0.04, 0.15), ("OOD_nu0.02_sig0.20", 0.02, 0.20)]

    models: Dict[str, torch.nn.Module] = {}
    for sc in ("uniform", "signed_comp_energy"):
        mdl = _build_model_from_cfg(cfg_b, feats.shape[-1], device, exact_mass_conservation=True, smoke=smoke)
        ckpt_path = ckpt_dir / f"burgers_panelB_{sc}_seed42.pt"
        if not smoke:
            mdl.load_state_dict(torch.load(ckpt_path, map_location=device))
        mdl.eval()
        models[sc] = mdl

    out: Dict[str, object] = {
        "n_ic": n_dwr,
        "nx": nx,
        "nt": nt,
        "ic_generator": "cpu_mt19937_seed_2026",
        "regimes": {},
    }

    for rname, nu_v, sig_v in regimes:
        u_act_ex = solve_classical_wce_burgers(
            u0_dwr, nu=nu_v, sigma=sig_v, index_set=idx_set, triple_product=tp,
            kx=kx, kt=kt, dt=dt_wce, t_record=t_grid,
        )
        u_ref_ex = solve_classical_wce_burgers(
            u0_dwr, nu=nu_v, sigma=sig_v, index_set=idx_ref, triple_product=tp_ref,
            kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_grid,
        )
        lm = compute_top20_grad_mask(u_ref_ex[:, 0])
        q_act_ex = compute_qois(u_act_ex, t_grid, loc_mask=lm)
        q_ref_ex = compute_qois(u_ref_ex, t_grid, loc_mask=lm)
        nu_t = torch.full((n_dwr,), nu_v, device=device)
        sig_t = torch.full((n_dwr,), sig_v, device=device)
        theta = torch.stack([(nu_t - 0.05) / 0.03, (sig_t - 0.125) / 0.075], dim=-1)

        out["regimes"][rname] = {}  # type: ignore[index]
        for sc_name, mdl in models.items():
            with torch.no_grad():
                u_hat = mdl(u0_dwr, theta, x_grid, t_grid, feats, orders, sig_t, shift_t=None)["u"]
            derivs = compute_spectral_derivatives(u_hat, t_grid)
            res_act = compute_burgers_wce_energy_loss(
                u=u_hat, u_t=derivs["u_t"], u_x=derivs["u_x"], u_xx=derivs["u_xx"],
                u0_col=u0_dwr, nu=nu_t, sigma=sig_t, x_grid=x_grid, t_grid=t_grid,
                index_set=idx_set, triple_product=tp, num_modes_kx=kx, num_modes_kt=kt,
                active_order=p_ord, lambda_eng=0.0, use_triangular_stopgrad=False,
            )["residual"]
            q_hat = compute_qois(u_hat, t_grid, loc_mask=lm)

            # Integrated QoI relative errors against matched (5,2) Classical WCE
            e_mean = float(
                (u_hat[:, 0] - u_act_ex[:, 0]).norm() / (u_act_ex[:, 0].norm() + 1.0e-12)
            )
            v_hat = (u_hat[:, 1:] ** 2).sum(dim=1)
            v_ex = (u_act_ex[:, 1:] ** 2).sum(dim=1)
            e_var = float((v_hat - v_ex).norm() / (v_ex.norm() + 1.0e-12))
            qoi_errs = {}
            for qk in ("Q_st", "Q_T", "Q_loc"):
                qoi_errs[f"rel_err_{qk}"] = float(
                    (q_hat[qk] - q_act_ex[qk]).abs().mean() / (q_act_ex[qk].abs().mean() + 1.0e-12)
                )
                qoi_errs[f"rel_err_{qk}_vs_ref"] = float(
                    (q_hat[qk] - q_ref_ex[qk]).abs().mean() / (q_ref_ex[qk].abs().mean() + 1.0e-12)
                )

            dwr_res = {}
            for qname in ("Q_st", "Q_T", "Q_loc"):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                td0 = time.perf_counter()
                dwr = estimate_3way_dwr_burgers(
                    u_act=u_hat, res_act=res_act, u0_col=u0_dwr, idx_act=idx_set, idx_ref=idx_ref,
                    kx=kx, kt_act=kt, kt_ref=kt_ref, p_act=p_ord, t_rec=t_grid,
                    nu=nu_v, sigma=sig_v, qname=qname, loc_mask=lm, dt=dt_dwr,
                    triple_act=tp, triple_ref=tp_ref,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                dwr_s = time.perf_counter() - td0
                err_nn = float((q_act_ex[qname] - q_hat[qname]).mean().item())
                err_kt = float((q_ref_ex[qname] - q_act_ex[qname]).mean().item())
                tax = "NN" if abs(err_nn) >= abs(err_kt) else "Kt"
                i1 = dwr["eta_NN_adj"] / err_nn if abs(err_nn) > 1e-12 else float("nan")  # type: ignore[operator]
                i2_noh = (dwr["eta_NN_adj"] + dwr["eta_NN_quad"]) / err_nn if abs(err_nn) > 1e-12 else float("nan")  # type: ignore[operator]
                i2 = dwr["eta_NN_net"] / err_nn if abs(err_nn) > 1e-12 else float("nan")  # type: ignore[operator]
                ifb = dwr["eta_Kt_net"] / err_kt if abs(err_kt) > 1e-12 else float("nan")  # type: ignore[operator]
                dwr_res[qname] = {
                    **dwr,
                    "dwr_wall_s": dwr_s,
                    "err_NN_true": err_nn,
                    "err_Kt_true": err_kt,
                    "true_axis": tax,
                    "I_eff_NN_v1": i1,
                    "I_eff_NN_v2_no_hess": i2_noh,
                    "I_eff_NN_v2": i2,
                    "I_eff_Kt_net": ifb,
                }
                print(
                    f"[S4A {sc_name:18s} {rname[:3]} {qname:5s}] true={tax} v1={dwr['recommended_axis_v1']} "
                    f"v2={dwr['recommended_axis']} I1={i1:.3f} I2_noH={i2_noh:.3f} I2={i2:.3f} "
                    f"Ifb={ifb:.3f} rho={dwr['rho_lin']:.3f} rho_ic={dwr['rho_lin_ic_mean']:.3f}",
                    flush=True,
                )

            print(
                f"[S4A QoI {sc_name:18s} {rname[:3]}] e_mean={e_mean:.4f} e_var={e_var:.4f} "
                f"Err(Q_st)={qoi_errs['rel_err_Q_st']:.4f} Err(Q_T)={qoi_errs['rel_err_Q_T']:.4f} "
                f"Err(Q_loc)={qoi_errs['rel_err_Q_loc']:.4f}",
                flush=True,
            )
            out["regimes"][rname][sc_name] = {  # type: ignore[index]
                "e_mean": e_mean,
                "e_var": e_var,
                "qoi_errors": qoi_errs,
                "dwr": dwr_res,
            }
    return out


def run_part_s4b_allencahn_matched_ic(
    cfg_ac: Dict[str, object],
    ckpt_dir: Path,
    device: torch.device,
    smoke: bool,
) -> Dict[str, object]:
    wcfg = cfg_ac["wce"]  # type: ignore[index]
    dcfg = cfg_ac["dwr_refinement"]  # type: ignore[index]
    tcfg = cfg_ac["training"]  # type: ignore[index]

    if smoke:
        nx, nt, kx, kt_ref, p_ref = 32, 11, 2, 3, 2
        n_dwr, nx_dwr, dt_wce = 2, 32, 5.0e-3
        configs = [(2, 1), (2, 2)]
    else:
        nx = int(tcfg["collocation_x"])  # type: ignore[index]
        nt = int(tcfg["collocation_t"])  # type: ignore[index]
        kx = int(wcfg["num_spatial_modes_Kx"])  # type: ignore[index]
        kt_ref = int(dcfg["reference_Kt"])  # type: ignore[index]
        p_ref = int(dcfg["reference_P"])  # type: ignore[index]
        n_dwr, nx_dwr, dt_wce = 4, 32, 4.0e-3
        configs = [(5, 1), (3, 2), (5, 2)]

    stride = max(1, nx // nx_dwr)
    x_dwr = torch.linspace(0.0, 1.0, nx_dwr + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)
    # SINGLE CPU-seeded IC batch moved to device — zero CUDA vs CPU RNG mismatch!
    u0_full = _make_fixed_cpu_ics(n_dwr, nx, device, seed=2026)
    u0_dwr = u0_full[:, ::stride].contiguous()

    idx_ref = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=p_ref)
    tri_ref = WickTripleProduct(idx_ref).to(device)
    idx_kt7_p1 = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=1)
    tri_kt7_p1 = WickTripleProduct(idx_kt7_p1).to(device)
    idx_kt5_p2 = MultiIndexSet(num_modes_k=kx * (2 if smoke else 5), max_order_p=2)
    tri_kt5_p2 = WickTripleProduct(idx_kt5_p2).to(device)

    regimes = [("ID_eps0.08_sig0.12", 0.08, 0.12), ("OOD_eps0.08_sig0.25", 0.08, 0.25)]
    out: Dict[str, object] = {
        "n_ic": n_dwr,
        "nx_dwr": nx_dwr,
        "ic_generator": "cpu_mt19937_seed_2026",
        "configs": {},
    }

    # Precompute exact classical WCE solutions on the exact same u0_dwr batch
    wce_cache: Dict[str, Dict[str, torch.Tensor]] = {}
    lms: Dict[str, torch.Tensor] = {}
    for rname, ev, sv in regimes:
        wce_cache[rname] = {}
        u_ref = solve_classical_wce_allencahn(
            u0_dwr, eps=ev, sigma=sv, index_set=idx_ref, triple_product=tri_ref,
            kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_grid,
        )
        lms[rname] = compute_top20_grad_mask(u_ref[:, 0])
        wce_cache[rname]["ref"] = u_ref
        wce_cache[rname]["Kt7_P1"] = solve_classical_wce_allencahn(
            u0_dwr, eps=ev, sigma=sv, index_set=idx_kt7_p1, triple_product=tri_kt7_p1,
            kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_grid,
        )
        wce_cache[rname]["Kt5_P2"] = solve_classical_wce_allencahn(
            u0_dwr, eps=ev, sigma=sv, index_set=idx_kt5_p2, triple_product=tri_kt5_p2,
            kx=kx, kt=(2 if smoke else 5), dt=dt_wce, t_record=t_grid,
        )

    for kt_c, p_c in configs:
        cname = f"Kt{kt_c}_P{p_c}"
        idx_c = MultiIndexSet(num_modes_k=kx * kt_c, max_order_p=p_c)
        tri_c = WickTripleProduct(idx_c).to(device)
        feats_c = idx_c.features(device=device)
        orders_c = idx_c.orders.to(device)

        mdl = _build_model_from_cfg(cfg_ac, feats_c.shape[-1], device, exact_mass_conservation=False, smoke=smoke)
        ckpt_path = ckpt_dir / f"ac_{cname}_seed42.pt"
        if not smoke:
            mdl.load_state_dict(torch.load(ckpt_path, map_location=device))
        mdl.eval()

        out["configs"][cname] = {}  # type: ignore[index]
        for rname, ev, sv in regimes:
            eps_d = torch.full((n_dwr,), ev, device=device)
            sig_d = torch.full((n_dwr,), sv, device=device)
            th_d = _normalize_ac_theta(eps_d, sig_d)
            with torch.no_grad():
                u_hat = mdl(u0_full, th_d, x_dwr, t_grid, feats_c, orders_c, sig_d, shift_t=None)["u"]
            derivs = compute_spectral_derivatives(u_hat, t_grid)
            res_act = compute_allencahn_wce_loss(
                u=u_hat, u_t=derivs["u_t"], u_xx=derivs["u_xx"], u0_col=u0_dwr,
                eps=eps_d, sigma=sig_d, x_grid=x_dwr, t_grid=t_grid,
                index_set=idx_c, triple_product=tri_c, num_modes_kx=kx, num_modes_kt=kt_c,
                active_order=p_c, use_triangular_stopgrad=False,
            )["residual"]
            u_act_ex = solve_classical_wce_allencahn(
                u0_dwr, eps=ev, sigma=sv, index_set=idx_c, triple_product=tri_c,
                kx=kx, kt=kt_c, dt=dt_wce, t_record=t_grid,
            )
            lm_d = lms[rname]
            q_hat = compute_qois(u_hat, t_grid, loc_mask=lm_d)
            q_act_ex = compute_qois(u_act_ex, t_grid, loc_mask=lm_d)
            q_ref = compute_qois(wce_cache[rname]["ref"], t_grid, loc_mask=lm_d)
            q_kt7_p1 = compute_qois(wce_cache[rname]["Kt7_P1"], t_grid, loc_mask=lm_d)
            q_kt5_p2 = compute_qois(wce_cache[rname]["Kt5_P2"], t_grid, loc_mask=lm_d)

            out["configs"][cname][rname] = {}  # type: ignore[index]
            for qname in ("Q_st", "Q_T"):
                dwr = estimate_3way_dwr_allencahn(
                    u_act=u_hat, res_act=res_act, u0_col=u0_dwr, idx_act=idx_c, idx_ref=idx_ref,
                    kx=kx, kt_act=kt_c, kt_ref=kt_ref, p_act=p_c, t_rec=t_grid,
                    eps=ev, sigma=sv, qname=qname, loc_mask=lm_d, dt=dt_wce,
                    triple_act=tri_c, triple_ref=tri_ref,
                )
                dQ_nn_true = float((q_act_ex[qname] - q_hat[qname]).mean().item())
                dQ_joint = float((q_ref[qname] - q_act_ex[qname]).mean().item())
                if p_c == 1:
                    dQ_kt_pure = float((q_kt7_p1[qname] - q_act_ex[qname]).mean().item())
                    dQ_p_pure = float((q_kt5_p2[qname] - q_act_ex[qname]).mean().item()) if kt_c == (2 if smoke else 5) else float("nan")
                else:
                    dQ_kt_pure = dQ_joint
                    dQ_p_pure = 0.0

                i_nn_v1 = dwr["eta_NN_adj"] / dQ_nn_true if abs(dQ_nn_true) > 1e-12 else float("nan")  # type: ignore[operator]
                i_nn_v2 = dwr["eta_NN_net"] / dQ_nn_true if abs(dQ_nn_true) > 1e-12 else float("nan")  # type: ignore[operator]
                i_kt_pure = dwr["eta_Kt_net"] / dQ_kt_pure if abs(dQ_kt_pure) > 1e-12 else float("nan")  # type: ignore[operator]
                i_kt_dir = dwr["eta_Kt_direct"] / dQ_kt_pure if abs(dQ_kt_pure) > 1e-12 else float("nan")  # type: ignore[operator]
                i_p_pure = (
                    dwr["eta_P_net"] / dQ_p_pure
                    if (not math.isnan(dQ_p_pure) and abs(dQ_p_pure) > 1e-12)
                    else float("nan")
                )
                out["configs"][cname][rname][qname] = {  # type: ignore[index]
                    **dwr,
                    "dQ_NN_true": dQ_nn_true,
                    "dQ_Kt_pure": dQ_kt_pure,
                    "dQ_P_pure": None if math.isnan(dQ_p_pure) else dQ_p_pure,
                    "dQ_joint_true": dQ_joint,
                    "I_NN_v1": i_nn_v1,
                    "I_NN_v2": i_nn_v2,
                    "I_Kt_direct": i_kt_dir,
                    "I_Kt_net": i_kt_pure,
                    "I_P_net": None if math.isnan(i_p_pure) else i_p_pure,
                }
                print(
                    f"[S4B AC {cname} {rname[:3]} {qname:4s}] I_NN1={i_nn_v1:.3f} I_NN2={i_nn_v2:.3f} "
                    f"I_Kt_dir={i_kt_dir:.3f} I_Kt_net={i_kt_pure:.3f} rho={dwr['rho_lin']:.3f} "
                    f"I_P={('nan' if math.isnan(i_p_pure) else f'{i_p_pure:.3f}')}",
                    flush=True,
                )
    return out


def run_part_s4c_fair_ouu(
    cfg_ac: Dict[str, object],
    ckpt_dir: Path,
    device: torch.device,
    smoke: bool,
) -> Dict[str, object]:
    wcfg = cfg_ac["wce"]  # type: ignore[index]
    dcfg = cfg_ac["dwr_refinement"]  # type: ignore[index]
    tcfg = cfg_ac["training"]  # type: ignore[index]

    if smoke:
        nx, nt, kx, kt_ref, kt_p1, kt_p2 = 32, 11, 2, 3, 2, 2
        dt_wce, n_mc, max_iter_lbfgs, ouu_steps = 5.0e-3, 16, 4, 8
        betas = [0.0, 0.20]
    else:
        nx = int(tcfg["collocation_x"])  # type: ignore[index]
        nt = int(tcfg["collocation_t"])  # type: ignore[index]
        kx = int(wcfg["num_spatial_modes_Kx"])  # type: ignore[index]
        kt_ref = int(dcfg["reference_Kt"])  # type: ignore[index]
        kt_p1, kt_p2 = 5, 5
        dt_wce, n_mc, max_iter_lbfgs, ouu_steps = 4.0e-3, 500, 25, 150
        betas = [0.0, 0.05, 0.10, 0.20, 0.40]

    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)
    t_last = t_grid[-1:]

    idx_ref = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=2)
    tri_ref = WickTripleProduct(idx_ref).to(device)
    idx_p1 = MultiIndexSet(num_modes_k=kx * kt_p1, max_order_p=1)
    idx_p2 = MultiIndexSet(num_modes_k=kx * kt_p2, max_order_p=2)
    tri_p2 = WickTripleProduct(idx_p2).to(device)

    feats_p1, orders_p1 = idx_p1.features(device=device), idx_p1.orders.to(device)
    feats_p2, orders_p2 = idx_p2.features(device=device), idx_p2.orders.to(device)

    m_p1 = _build_model_from_cfg(cfg_ac, feats_p1.shape[-1], device, exact_mass_conservation=False, smoke=smoke)
    m_p2 = _build_model_from_cfg(cfg_ac, feats_p2.shape[-1], device, exact_mass_conservation=False, smoke=smoke)
    if not smoke:
        m_p1.load_state_dict(torch.load(ckpt_dir / "ac_Kt5_P1_seed42.pt", map_location=device))
        m_p2.load_state_dict(torch.load(ckpt_dir / "ac_Kt5_P2_seed42.pt", map_location=device))
    m_p1.eval()
    m_p2.eval()

    c0_base = 0.90
    bounds = [(-0.5, 0.5), (-0.5, 0.5), (-0.25, 0.25)]
    a_tar = torch.tensor([0.28, -0.18, 0.08], device=device)
    a_init = torch.tensor([-0.15, 0.12, -0.05], device=device)
    a0_np = a_init.detach().cpu().numpy().astype(np.float64)
    lb_t = torch.tensor([b[0] for b in bounds], device=device)
    ub_t = torch.tensor([b[1] for b in bounds], device=device)
    eps_ouu, sig_ouu = 0.08, 0.22
    eps_t = torch.tensor([eps_ouu], device=device)
    sig_t = torch.tensor([sig_ouu], device=device)
    th_t = _normalize_ac_theta(eps_t, sig_t)

    def _u0_from_a(a_vec: torch.Tensor) -> torch.Tensor:
        return (
            c0_base
            + a_vec[0] * torch.cos(2.0 * math.pi * x_grid)
            + a_vec[1] * torch.sin(2.0 * math.pi * x_grid)
            + a_vec[2] * torch.cos(4.0 * math.pi * x_grid)
        ).unsqueeze(0)

    with torch.no_grad():
        u_tar = solve_classical_wce_allencahn(
            _u0_from_a(a_tar), eps=eps_ouu, sigma=sig_ouu, index_set=idx_ref,
            triple_product=tri_ref, kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_last,
        )[0, 0, :, 0].detach()

    def _wce_risk_tensor(
        u_T_modes: torch.Tensor, tp: WickTripleProduct | None, beta: float, a_vec: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean_err = ((u_T_modes[0] - u_tar) ** 2).mean()
        var_sum = (u_T_modes[1:] ** 2).sum(dim=0).mean()
        exp_track = mean_err + var_sum
        if tp is not None:
            u2_modes = fast_wick_triple_product(u_T_modes.unsqueeze(0), u_T_modes.unsqueeze(0), tp)[0]
            y_modes = u2_modes.mean(dim=-1)
            sd_energy = torch.sqrt(y_modes[1:].pow(2).sum() + 1.0e-12)
        else:
            y1 = 2.0 * (u_T_modes[0:1] * u_T_modes[1:]).mean(dim=-1)
            sd_energy = torch.sqrt(y1.pow(2).sum() + 1.0e-12)
        reg = 0.02 * (a_vec ** 2).sum()
        return exp_track + beta * sd_energy + reg, exp_track, sd_energy

    def _eval_truth(a_np: np.ndarray, beta: float) -> Dict[str, float]:
        a_t = torch.tensor(a_np, dtype=torch.float32, device=device)
        u0_a = _u0_from_a(a_t)
        with torch.no_grad():
            uw = solve_classical_wce_allencahn(
                u0_a, eps=eps_ouu, sigma=sig_ouu, index_set=idx_ref, triple_product=tri_ref,
                kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_last,
            )[0, :, :, 0]
            rw, ew, sw = _wce_risk_tensor(uw, tri_ref, beta, a_t)
            umc = solve_mc_allencahn(
                u0_a[0], eps=eps_ouu, sigma=sig_ouu, n_mc=n_mc, kx=kx, dt=dt_wce, t_max=1.0, seed=777
            )
            e_mc = ((umc - u_tar.unsqueeze(0)) ** 2).mean(dim=-1).mean()
            en_mc = (umc ** 2).mean(dim=-1)
            sd_mc = en_mc.std(unbiased=False)
            reg_mc = 0.02 * (a_t ** 2).sum()
        return {
            "wce_risk": float(rw.item()),
            "wce_exp_track": float(ew.item()),
            "wce_sd_energy": float(sw.item()),
            "mc_risk": float((e_mc + beta * sd_mc + reg_mc).item()),
        }

    def _is_interior(a_np: np.ndarray, tol: float = 1.0e-2) -> bool:
        return all((lo + tol) < float(val) < (hi - tol) for val, (lo, hi) in zip(a_np, bounds))

    # Warmup GPU kernels so first query timing isn't skewed by CUDA JIT/cublas init
    with torch.no_grad():
        _ = m_p1(_u0_from_a(a_init), th_t, x_grid, t_last, feats_p1, orders_p1, sig_t, shift_t=None)
        _ = m_p2(_u0_from_a(a_init), th_t, x_grid, t_last, feats_p2, orders_p2, sig_t, shift_t=None)
        _ = solve_classical_wce_allencahn(
            _u0_from_a(a_init), eps=eps_ouu, sigma=sig_ouu, index_set=idx_p2,
            triple_product=tri_p2, kx=kx, kt=kt_p2, dt=dt_wce, t_record=t_last,
        )
    if device.type == "cuda":
        torch.cuda.synchronize()

    methods: Dict[str, List[Dict[str, object]]] = {
        "surr_P1_lbfgs": [],
        "surr_P2_lbfgs": [],
        "surr_P1_adam": [],
        "surr_P2_adam": [],
        "wce_ad_52": [],
        "wce_fd_52_eps1e3": [],
        "wce_fd_72_eps1e3": [],
    }

    for beta in betas:
        # 1-2. Frozen surrogate L-BFGS-B (exact PyTorch autodiff)
        for key, mdl, feats_c, orders_c, tp_c in (
            ("surr_P1_lbfgs", m_p1, feats_p1, orders_p1, None),
            ("surr_P2_lbfgs", m_p2, feats_p2, orders_p2, tri_p2),
        ):
            ev_n = {"n": 0}
            def _s_val_grad(a_np: np.ndarray, _mdl=mdl, _f=feats_c, _o=orders_c, _tp=tp_c, _ev=ev_n) -> tuple[float, np.ndarray]:
                _ev["n"] += 1
                a_t = torch.tensor(a_np, dtype=torch.float32, device=device, requires_grad=True)
                u_p = _mdl(_u0_from_a(a_t), th_t, x_grid, t_last, _f, _o, sig_t, shift_t=None)["u"][0, :, :, 0]
                r_obj, _, _ = _wce_risk_tensor(u_p, _tp, beta, a_t)
                r_obj.backward()
                return float(r_obj.item()), a_t.grad.detach().cpu().numpy().astype(np.float64)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            res_s = minimize(_s_val_grad, a0_np, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": max_iter_lbfgs})
            if device.type == "cuda":
                torch.cuda.synchronize()
            ws = time.perf_counter() - t0
            tr = _eval_truth(res_s.x, beta)
            methods[key].append({
                "beta": beta, "a_opt": res_s.x.tolist(), "is_interior": _is_interior(res_s.x),
                "evals": ev_n["n"], "wall_s": ws, "surrogate_risk": float(res_s.fun),
                "rel_surr_err": abs(float(res_s.fun) - tr["wce_risk"]) / max(abs(tr["wce_risk"]), 1e-8),
                **tr,
            })

        # 3-4. Frozen surrogate Adam-150 (parity with M4)
        for key, mdl, feats_c, orders_c, tp_c in (
            ("surr_P1_adam", m_p1, feats_p1, orders_p1, None),
            ("surr_P2_adam", m_p2, feats_p2, orders_p2, tri_p2),
        ):
            a_norm0 = ((a_init - lb_t) / (ub_t - lb_t)).clamp(0.01, 0.99)
            z = torch.logit(a_norm0).detach().clone().requires_grad_(True)
            opt_a = torch.optim.Adam([z], lr=0.05)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            surr_r = 0.0
            for _ in range(ouu_steps):
                a_cur = lb_t + (ub_t - lb_t) * torch.sigmoid(z)
                u_p = mdl(_u0_from_a(a_cur), th_t, x_grid, t_last, feats_c, orders_c, sig_t, shift_t=None)["u"][0, :, :, 0]
                r_obj, _, _ = _wce_risk_tensor(u_p, tp_c, beta, a_cur)
                opt_a.zero_grad()
                r_obj.backward()
                opt_a.step()
                surr_r = float(r_obj.item())
            if device.type == "cuda":
                torch.cuda.synchronize()
            ws = time.perf_counter() - t0
            a_opt = (lb_t + (ub_t - lb_t) * torch.sigmoid(z)).detach().cpu().numpy()
            tr = _eval_truth(a_opt, beta)
            methods[key].append({
                "beta": beta, "a_opt": a_opt.tolist(), "is_interior": _is_interior(a_opt),
                "evals": ouu_steps, "wall_s": ws, "surrogate_risk": surr_r,
                "rel_surr_err": abs(surr_r - tr["wce_risk"]) / max(abs(tr["wce_risk"]), 1e-8),
                **tr,
            })

        # 5. AD-WCE (5,2) L-BFGS-B
        ad_ev = {"n": 0}
        def _ad_vg(a_np: np.ndarray) -> tuple[float, np.ndarray]:
            ad_ev["n"] += 1
            a_t = torch.tensor(a_np, dtype=torch.float32, device=device, requires_grad=True)
            uw = solve_classical_wce_allencahn(
                _u0_from_a(a_t), eps=eps_ouu, sigma=sig_ouu, index_set=idx_p2,
                triple_product=tri_p2, kx=kx, kt=kt_p2, dt=dt_wce, t_record=t_last,
            )[0, :, :, 0]
            rw, _, _ = _wce_risk_tensor(uw, tri_p2, beta, a_t)
            rw.backward()
            return float(rw.item()), a_t.grad.detach().cpu().numpy().astype(np.float64)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res_ad = minimize(_ad_vg, a0_np, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": max_iter_lbfgs})
        if device.type == "cuda":
            torch.cuda.synchronize()
        ws = time.perf_counter() - t0
        tr_ad = _eval_truth(res_ad.x, beta)
        methods["wce_ad_52"].append({
            "beta": beta, "a_opt": res_ad.x.tolist(), "is_interior": _is_interior(res_ad.x),
            "evals": ad_ev["n"], "wall_s": ws, "opt_risk": float(res_ad.fun), **tr_ad,
        })

        # 6-7. Calibrated FD-WCE (5,2) and (7,2) with eps=1e-3 (above float32 noise floor)
        for key, idx_c, tri_c, kt_c in (
            ("wce_fd_52_eps1e3", idx_p2, tri_p2, kt_p2),
            ("wce_fd_72_eps1e3", idx_ref, tri_ref, kt_ref),
        ):
            fd_ev = {"n": 0}
            def _fd_v(a_np: np.ndarray, _idx=idx_c, _tri=tri_c, _kt=kt_c, _ev=fd_ev) -> float:
                _ev["n"] += 1
                with torch.no_grad():
                    a_t = torch.tensor(a_np, dtype=torch.float32, device=device)
                    uw = solve_classical_wce_allencahn(
                        _u0_from_a(a_t), eps=eps_ouu, sigma=sig_ouu, index_set=_idx,
                        triple_product=_tri, kx=kx, kt=_kt, dt=dt_wce, t_record=t_last,
                    )[0, :, :, 0]
                    rw, _, _ = _wce_risk_tensor(uw, _tri, beta, a_t)
                return float(rw.item())

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            res_fd = minimize(
                _fd_v, a0_np, method="L-BFGS-B", jac=False, bounds=bounds,
                options={"maxiter": max_iter_lbfgs, "eps": 1.0e-3},
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            ws = time.perf_counter() - t0
            tr_fd = _eval_truth(res_fd.x, beta)
            methods[key].append({
                "beta": beta, "a_opt": res_fd.x.tolist(), "is_interior": _is_interior(res_fd.x),
                "evals": fd_ev["n"], "wall_s": ws, "opt_risk": float(res_fd.fun), **tr_fd,
            })

        print(
            f"[S4C OUU b={beta:.2f}] P1-L={methods['surr_P1_lbfgs'][-1]['wall_s']:.2f}s({methods['surr_P1_lbfgs'][-1]['evals']}ev) "
            f"P2-L={methods['surr_P2_lbfgs'][-1]['wall_s']:.2f}s({methods['surr_P2_lbfgs'][-1]['evals']}ev) "
            f"AD52={methods['wce_ad_52'][-1]['wall_s']:.2f}s({methods['wce_ad_52'][-1]['evals']}ev,r={methods['wce_ad_52'][-1]['wce_risk']:.5f}) "
            f"FD52={methods['wce_fd_52_eps1e3'][-1]['wall_s']:.2f}s({methods['wce_fd_52_eps1e3'][-1]['evals']}ev,r={methods['wce_fd_52_eps1e3'][-1]['wce_risk']:.5f}) "
            f"FD72={methods['wce_fd_72_eps1e3'][-1]['wall_s']:.2f}s({methods['wce_fd_72_eps1e3'][-1]['evals']}ev,r={methods['wce_fd_72_eps1e3'][-1]['wce_risk']:.5f})",
            flush=True,
        )

    totals = {k: sum(float(r["wall_s"]) for r in v) for k, v in methods.items()}
    interior_counts = {k: sum(1 for r in v if r["is_interior"]) for k, v in methods.items()}
    max_fd52_ad_diff = max(
        abs(float(fd["wce_risk"]) - float(ad["wce_risk"]))
        for fd, ad in zip(methods["wce_fd_52_eps1e3"], methods["wce_ad_52"])
    )
    return {
        "c0_base": c0_base,
        "bounds": bounds,
        "a_tar": a_tar.tolist(),
        "a_init": a_init.tolist(),
        "eps": eps_ouu,
        "sigma": sig_ouu,
        "betas": betas,
        "methods": methods,
        "totals_5query_s": totals,
        "interior_counts": interior_counts,
        "max_fd52_minus_ad52_risk": max_fd52_ad_diff,
        "speedups": {
            "P2_lbfgs_vs_ad52": totals["wce_ad_52"] / max(totals["surr_P2_lbfgs"], 1e-6),
            "P2_lbfgs_vs_fd52": totals["wce_fd_52_eps1e3"] / max(totals["surr_P2_lbfgs"], 1e-6),
            "P2_lbfgs_vs_fd72": totals["wce_fd_72_eps1e3"] / max(totals["surr_P2_lbfgs"], 1e-6),
            "P1_lbfgs_vs_ad52": totals["wce_ad_52"] / max(totals["surr_P1_lbfgs"], 1e-6),
            "P1_lbfgs_vs_fd52": totals["wce_fd_52_eps1e3"] / max(totals["surr_P1_lbfgs"], 1e-6),
            "P1_lbfgs_vs_fd72": totals["wce_fd_72_eps1e3"] / max(totals["surr_P1_lbfgs"], 1e-6),
            "P2_adam_vs_ad52": totals["wce_ad_52"] / max(totals["surr_P2_adam"], 1e-6),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--ckpt-dir", type=str, default="results/kaggle_m4_download/results/kaggle_m4")
    parser.add_argument("--output-dir", type=str, default="results/s4_strengthening")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(4)

    cfg_b = _load_yaml(ROOT / "configs" / "burgers_adaptive.yaml")
    cfg_ac = _load_yaml(ROOT / "configs" / "allencahn_enriched.yaml")
    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"=== S4 Strengthening Suite | device={device} | smoke={args.smoke} ===", flush=True)
    res_a = run_part_s4a_burgers(cfg_b, ckpt_dir, device, args.smoke)
    res_b = run_part_s4b_allencahn_matched_ic(cfg_ac, ckpt_dir, device, args.smoke)
    res_c = run_part_s4c_fair_ouu(cfg_ac, ckpt_dir, device, args.smoke)

    summary = {
        "device": str(device),
        "smoke": bool(args.smoke),
        "total_wall_s": time.perf_counter() - t0,
        "configs_loaded": ["configs/burgers_adaptive.yaml", "configs/allencahn_enriched.yaml"],
        "part_s4a_burgers_panelb_dwr_qoi": res_a,
        "part_s4b_allencahn_matched_ic_dwr": res_b,
        "part_s4c_fair_ouu": res_c,
    }
    out_path = out_dir / "summary_s4_strengthening.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== S4 DONE in {summary['total_wall_s']:.1f}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
