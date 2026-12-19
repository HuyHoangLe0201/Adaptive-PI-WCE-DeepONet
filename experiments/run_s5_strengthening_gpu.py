"""Milestone S5: Zero-Retraining Peak-Strength GPU Verification Suite.

Loads the already-trained seed-42 checkpoints from Milestone 4, reads default hyperparameters
from configs/*.yaml, and executes four targeted verification parts:
  - Part S5-A: Burgers Ito Monte Carlo truth (N=4000, Nx=64, 12 ICs) validating Classical
    WCE (5,2)/(7,2) and frozen Panel B surrogates (uniform, signed_comp_energy).
  - Part S5-B: Allen-Cahn full-resolution DWR (Nx=64, 12 ICs, Int (0.08,0.15) & Bnd (0.04,0.25))
    with exact P=1 order-2 model-discrepancy feedback (I_P ~ 1.0) plus programmatic while-loop
    execution of Algorithm 1 over cached nodes {(3,1), (5,1), (3,2), (5,2)}.
  - Part S5-C: 60-query multi-target OUU campaign (12 interior targets x 5 risk weights beta)
    comparing Surr (5,1), Surr (5,2), and AD-WCE (5,2) (plus 1-step AD-WCE warm-start polish,
    N_MC=4000 validation on target 0, realized end-to-end wall-clock break-even including 241.6s
    offline training time, and OUU Suboptimality Proposition verification).
  - Part S5-D: Zero-retraining OOD IC generalization on K_IC=4, K_IC=5, and periodic Gaussian
    bumps for both Burgers Panel B and Allen-Cahn (5,2).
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

from src.diagnostics import sample_periodic_initial_conditions
from src.diagnostics.dwr_allencahn import (
    estimate_3way_dwr_allencahn,
    run_algorithm1_loop,
    solve_classical_wce_allencahn,
    solve_mc_allencahn,
)
from src.diagnostics.dwr_wce import (
    compute_qois,
    compute_top20_grad_mask,
    fast_wick_triple_product,
    solve_classical_wce_burgers,
    solve_mc_burgers,
)
from src.models.transport_aligned_deeponet import TransportAlignedPIWCEDeepONet
from src.training.allencahn_adaptive_loss import compute_allencahn_wce_loss
from src.training.burgers_energy_loss import compute_spectral_derivatives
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


def _make_fixed_cpu_ics(
    n_ic: int,
    nx: int,
    device: torch.device,
    num_harmonics: int = 3,
    seed: int = 2026,
) -> torch.Tensor:
    x_cpu = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    gen_cpu = torch.Generator(device="cpu").manual_seed(seed)
    return sample_periodic_initial_conditions(
        n_ic, x_cpu, num_harmonics=num_harmonics, generator=gen_cpu
    ).to(device)


def _make_gaussian_bump_ics(
    n_ic: int,
    nx: int,
    device: torch.device,
    seed: int = 2027,
) -> torch.Tensor:
    x_cpu = torch.linspace(0.0, 1.0, nx + 1)[:-1].unsqueeze(0)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    c0 = torch.empty((n_ic, 1)).uniform_(0.6, 1.3, generator=gen)
    c1 = torch.empty((n_ic, 1)).uniform_(-0.5, 0.5, generator=gen)
    x0 = torch.empty((n_ic, 1)).uniform_(0.0, 1.0, generator=gen)
    w = torch.empty((n_ic, 1)).uniform_(0.10, 0.22, generator=gen)
    d2 = torch.sin(math.pi * (x_cpu - x0)) ** 2
    u0 = c0 + c1 * torch.exp(-d2 / (2.0 * (w ** 2)))
    return u0.to(device)


def _solve_wce_ac_batched(
    u0_all: torch.Tensor,
    eps: float,
    sigma: float,
    idx_set: MultiIndexSet,
    tri: WickTripleProduct,
    kx: int,
    kt: int,
    dt: float,
    t_rec: torch.Tensor,
    batch_size: int = 4,
) -> torch.Tensor:
    chunks: List[torch.Tensor] = []
    for s in range(0, u0_all.shape[0], batch_size):
        chunks.append(
            solve_classical_wce_allencahn(
                u0_all[s : s + batch_size],
                eps=eps,
                sigma=sigma,
                index_set=idx_set,
                triple_product=tri,
                kx=kx,
                kt=kt,
                dt=dt,
                t_record=t_rec,
            )
        )
    return torch.cat(chunks, dim=0)


def _eval_pred_vs_ref(
    u_pred: torch.Tensor,
    u_ref: torch.Tensor,
    t_grid: torch.Tensor,
    loc_mask: torch.Tensor,
) -> Dict[str, float]:
    e_mean = float((u_pred[:, 0] - u_ref[:, 0]).norm() / (u_ref[:, 0].norm() + 1.0e-12))
    v_pred = (u_pred[:, 1:] ** 2).sum(dim=1)
    v_ref = (u_ref[:, 1:] ** 2).sum(dim=1)
    e_var = float((v_pred - v_ref).norm() / (v_ref.norm() + 1.0e-12))
    q_pred = compute_qois(u_pred, t_grid, loc_mask=loc_mask)
    q_ref = compute_qois(u_ref, t_grid, loc_mask=loc_mask)
    out = {"e_mean": e_mean, "e_var": e_var}
    for qk in ("Q_st", "Q_T", "Q_loc"):
        out[f"rel_err_{qk}"] = float(
            (q_pred[qk] - q_ref[qk]).abs().mean() / (q_ref[qk].abs().mean() + 1.0e-12)
        )
    return out


def run_part_s5a_burgers_mc(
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
        n_ic, n_mc, dt_wce, chunk = 2, 64, 5.0e-3, 32
    else:
        nx = int(tcfg["collocation_x"])  # type: ignore[index]
        nt = int(tcfg["collocation_t"])  # type: ignore[index]
        kx = int(wcfg["num_spatial_modes_Kx"])  # type: ignore[index]
        kt = int(wcfg["num_temporal_modes_Kt"])  # type: ignore[index]
        kt_ref = int(dcfg["reference_Kt"])  # type: ignore[index]
        p_ord = int(wcfg["chaos_order_P"])  # type: ignore[index]
        n_ic, n_mc, dt_wce, chunk = 12, 4000, 2.0e-3, 1000

    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)
    idx_52 = MultiIndexSet(num_modes_k=kx * kt, max_order_p=p_ord)
    idx_72 = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=p_ord)
    tp_52 = WickTripleProduct(idx_52).to(device)
    tp_72 = WickTripleProduct(idx_72).to(device)
    feats = idx_52.features(device=device)
    orders = idx_52.orders.to(device)

    u0_all = _make_fixed_cpu_ics(n_ic, nx, device, num_harmonics=3, seed=2026)
    regimes = [("ID_nu0.04_sig0.15", 0.04, 0.15), ("OOD_nu0.02_sig0.20", 0.02, 0.20)]

    models: Dict[str, torch.nn.Module] = {}
    for sc in ("uniform", "signed_comp_energy"):
        mdl = _build_model_from_cfg(cfg_b, feats.shape[-1], device, exact_mass_conservation=True, smoke=smoke)
        if not smoke:
            mdl.load_state_dict(torch.load(ckpt_dir / f"burgers_panelB_{sc}_seed42.pt", map_location=device))
        mdl.eval()
        models[sc] = mdl

    out: Dict[str, object] = {
        "n_ic": n_ic,
        "n_mc": n_mc,
        "nx": nx,
        "nt": nt,
        "dt": dt_wce,
        "regimes": {},
    }

    for rname, nu_v, sig_v in regimes:
        t0 = time.perf_counter()
        u_w52 = solve_classical_wce_burgers(
            u0_all, nu=nu_v, sigma=sig_v, index_set=idx_52, triple_product=tp_52,
            kx=kx, kt=kt, dt=dt_wce, t_record=t_grid,
        )
        u_w72 = solve_classical_wce_burgers(
            u0_all, nu=nu_v, sigma=sig_v, index_set=idx_72, triple_product=tp_72,
            kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_grid,
        )
        nu_t = torch.full((n_ic,), nu_v, device=device)
        sig_t = torch.full((n_ic,), sig_v, device=device)
        theta = torch.stack([(nu_t - 0.05) / 0.03, (sig_t - 0.125) / 0.075], dim=-1)

        preds: Dict[str, torch.Tensor] = {"wce_52": u_w52, "wce_72": u_w72}
        for sc, mdl in models.items():
            with torch.no_grad():
                preds[f"surr_{sc}"] = mdl(u0_all, theta, x_grid, t_grid, feats, orders, sig_t, shift_t=None)["u"]

        # Run vectorized GPU Itô MC truth per IC using shared top-20% gradient mask of WCE (7,2) mean
        lm_all = compute_top20_grad_mask(u_w72[:, 0])
        mc_means: List[torch.Tensor] = []
        mc_vars: List[torch.Tensor] = []
        mc_q: Dict[str, List[float]] = {k: [] for k in ("Q_st", "Q_T", "Q_loc")}
        mc_se: Dict[str, List[float]] = {k: [] for k in ("Q_st", "Q_T", "Q_loc")}

        for i in range(n_ic):
            mc_i = solve_mc_burgers(
                u0_all[i],
                nu=nu_v,
                sigma=sig_v,
                n_mc=n_mc,
                kx=kx,
                dt=dt_wce,
                t_max=1.0,
                seed=9000 + i * 17,
                t_record=t_grid,
                batch_chunk=chunk,
                loc_mask=lm_all[i],
            )
            mc_means.append(mc_i["u_mean"])
            mc_vars.append(mc_i["u_var"])
            for qk in ("Q_st", "Q_T", "Q_loc"):
                mc_q[qk].append(float(mc_i[qk].item()))
                mc_se[qk].append(float(mc_i[f"{qk}_se"].item()))

        mc_mean_t = torch.stack(mc_means, dim=0)
        mc_var_t = torch.stack(mc_vars, dim=0)
        mc_q_t = {qk: torch.tensor(mc_q[qk], device=device) for qk in ("Q_st", "Q_T", "Q_loc")}
        mc_se_mean = {qk: float(np.mean(mc_se[qk])) for qk in ("Q_st", "Q_T", "Q_loc")}
        mc_q_mean = {qk: float(np.mean(mc_q[qk])) for qk in ("Q_st", "Q_T", "Q_loc")}

        reg_out: Dict[str, object] = {
            "wall_s": time.perf_counter() - t0,
            "mc_q_mean": mc_q_mean,
            "mc_q_se_mean": mc_se_mean,
            "mc_rel_se": {qk: mc_se_mean[qk] / max(abs(mc_q_mean[qk]), 1.0e-12) for qk in ("Q_st", "Q_T", "Q_loc")},
            "methods": {},
        }
        for mname, u_m in preds.items():
            e_mean = float((u_m[:, 0] - mc_mean_t).norm() / (mc_mean_t.norm() + 1.0e-12))
            v_m = (u_m[:, 1:] ** 2).sum(dim=1)
            e_var = float((v_m - mc_var_t).norm() / (mc_var_t.norm() + 1.0e-12))
            qm = compute_qois(u_m, t_grid, loc_mask=lm_all)
            entry: Dict[str, float] = {"mean_rel_l2_vs_mc": e_mean, "var_rel_l2_vs_mc": e_var}
            for qk in ("Q_st", "Q_T", "Q_loc"):
                err_abs = float((qm[qk] - mc_q_t[qk]).abs().mean().item())
                entry[f"rel_err_{qk}_vs_mc"] = err_abs / max(abs(mc_q_mean[qk]), 1.0e-12)
                entry[f"signed_diff_{qk}_vs_mc"] = float((qm[qk] - mc_q_t[qk]).mean().item())
                entry[f"z_abs_{qk}"] = err_abs / max(mc_se_mean[qk], 1.0e-12)
            reg_out["methods"][mname] = entry  # type: ignore[index]
            print(
                f"[S5A {rname[:3]} {mname:24s}] mean={e_mean:.4f} var={e_var:.4f} "
                f"Q_st={entry['rel_err_Q_st_vs_mc']:.4f} Q_T={entry['rel_err_Q_T_vs_mc']:.4f} "
                f"Q_loc={entry['rel_err_Q_loc_vs_mc']:.4f}",
                flush=True,
            )
        out["regimes"][rname] = reg_out  # type: ignore[index]
    return out


def run_part_s5b_allencahn_dwr_alg1(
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
        n_ic, dt_wce, bs_wce = 2, 8.0e-3, 2
        kt_ladder, p_ladder = (2, 3), (1, 2)
        configs = [(2, 1), (3, 1), (2, 2), (3, 2)]
        tau_map = {
            ("Int_eps0.08_sig0.15", "Q_st"): 5.0e-4,
            ("Int_eps0.08_sig0.15", "Q_T"): 1.0e-3,
            ("Bnd_eps0.04_sig0.25", "Q_st"): 5.0e-4,
            ("Bnd_eps0.04_sig0.25", "Q_T"): 1.0e-3,
        }
    else:
        nx = int(tcfg["collocation_x"])  # type: ignore[index]
        nt = int(tcfg["collocation_t"])  # type: ignore[index]
        kx = int(wcfg["num_spatial_modes_Kx"])  # type: ignore[index]
        kt_ref = int(dcfg["reference_Kt"])  # type: ignore[index]
        p_ref = 2
        n_ic, dt_wce, bs_wce = 12, 4.0e-3, 4
        kt_ladder, p_ladder = (3, 5), (1, 2)
        configs = [(3, 1), (5, 1), (3, 2), (5, 2)]
        tau_map = {
            ("Int_eps0.08_sig0.15", "Q_st"): 1.0e-3,
            ("Int_eps0.08_sig0.15", "Q_T"): 1.5e-3,
            ("Bnd_eps0.04_sig0.25", "Q_st"): 1.0e-3,
            ("Bnd_eps0.04_sig0.25", "Q_T"): 1.5e-3,
        }

    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)
    u0_all = _make_fixed_cpu_ics(n_ic, nx, device, num_harmonics=3, seed=2026)

    idx_ref = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=p_ref)
    tri_ref = WickTripleProduct(idx_ref).to(device)
    idx_kt7_p1 = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=1)
    tri_kt7_p1 = WickTripleProduct(idx_kt7_p1).to(device)

    idx_map = {c: MultiIndexSet(num_modes_k=kx * c[0], max_order_p=c[1]) for c in configs}
    tri_map = {c: WickTripleProduct(idx_map[c]).to(device) for c in configs}

    models: Dict[tuple[int, int], torch.nn.Module] = {}
    feats_map = {c: idx_map[c].features(device=device) for c in configs}
    orders_map = {c: idx_map[c].orders.to(device) for c in configs}
    for c in configs:
        mdl = _build_model_from_cfg(cfg_ac, feats_map[c].shape[-1], device, exact_mass_conservation=False, smoke=smoke)
        if not smoke:
            mdl.load_state_dict(torch.load(ckpt_dir / f"ac_Kt{c[0]}_P{c[1]}_seed42.pt", map_location=device))
        mdl.eval()
        models[c] = mdl

    regimes = [("Int_eps0.08_sig0.15", 0.08, 0.15), ("Bnd_eps0.04_sig0.25", 0.04, 0.25)]
    out: Dict[str, object] = {
        "n_ic": n_ic,
        "nx": nx,
        "nt": nt,
        "dt": dt_wce,
        "configs": {},
        "algorithm1_classical": {},
        "algorithm1_surrogate": {},
    }

    # Precompute Classical WCE cache for all nodes + (7,1) + (7,2)
    wce_cache: Dict[str, Dict[tuple[int, int] | str, torch.Tensor]] = {}
    lms: Dict[str, torch.Tensor] = {}
    for rname, ev, sv in regimes:
        wce_cache[rname] = {}
        u_ref = _solve_wce_ac_batched(u0_all, ev, sv, idx_ref, tri_ref, kx, kt_ref, dt_wce, t_grid, bs_wce)
        wce_cache[rname]["ref"] = u_ref
        lms[rname] = compute_top20_grad_mask(u_ref[:, 0])
        wce_cache[rname]["Kt7_P1"] = _solve_wce_ac_batched(u0_all, ev, sv, idx_kt7_p1, tri_kt7_p1, kx, kt_ref, dt_wce, t_grid, bs_wce)
        for c in configs:
            wce_cache[rname][c] = _solve_wce_ac_batched(
                u0_all, ev, sv, idx_map[c], tri_map[c], kx, c[0], dt_wce, t_grid, bs_wce
            )

    surr_cache: Dict[str, Dict[tuple[int, int], torch.Tensor]] = {r[0]: {} for r in regimes}
    res_cache: Dict[str, Dict[tuple[int, int], torch.Tensor]] = {r[0]: {} for r in regimes}

    # Full 3-way DWR evaluation across all configs & regimes & QoIs
    for c in configs:
        cname = f"Kt{c[0]}_P{c[1]}"
        out["configs"][cname] = {}  # type: ignore[index]
        idx_c, tri_c = idx_map[c], tri_map[c]
        mdl = models[c]
        for rname, ev, sv in regimes:
            eps_d = torch.full((n_ic,), ev, device=device)
            sig_d = torch.full((n_ic,), sv, device=device)
            th_d = _normalize_ac_theta(eps_d, sig_d)
            with torch.no_grad():
                u_hat = mdl(u0_all, th_d, x_grid, t_grid, feats_map[c], orders_map[c], sig_d, shift_t=None)["u"]
            derivs = compute_spectral_derivatives(u_hat, t_grid)
            res_act = compute_allencahn_wce_loss(
                u=u_hat, u_t=derivs["u_t"], u_xx=derivs["u_xx"], u0_col=u0_all,
                eps=eps_d, sigma=sig_d, x_grid=x_grid, t_grid=t_grid,
                index_set=idx_c, triple_product=tri_c, num_modes_kx=kx, num_modes_kt=c[0],
                active_order=c[1], use_triangular_stopgrad=False,
            )["residual"]
            surr_cache[rname][c] = u_hat
            res_cache[rname][c] = res_act

            u_act_ex = wce_cache[rname][c]
            u_ref = wce_cache[rname]["ref"]
            lm_d = lms[rname]
            q_hat = compute_qois(u_hat, t_grid, loc_mask=lm_d)
            q_act_ex = compute_qois(u_act_ex, t_grid, loc_mask=lm_d)
            q_ref = compute_qois(u_ref, t_grid, loc_mask=lm_d)
            q_kt7_p1 = compute_qois(wce_cache[rname]["Kt7_P1"], t_grid, loc_mask=lm_d)
            hi_kt = kt_ladder[-1]
            q_hi_kt_p2 = compute_qois(wce_cache[rname][(hi_kt, 2)], t_grid, loc_mask=lm_d)

            out["configs"][cname][rname] = {}  # type: ignore[index]
            for qname in ("Q_st", "Q_T", "Q_loc"):
                # Batch DWR in chunks of 4 ICs to stay comfortably within T4 VRAM
                dwr_chunks: List[Dict[str, object]] = []
                for s in range(0, n_ic, bs_wce):
                    sl = slice(s, s + bs_wce)
                    dwr_chunks.append(
                        estimate_3way_dwr_allencahn(
                            u_act=u_hat[sl], res_act=res_act[sl], u0_col=u0_all[sl],
                            idx_act=idx_c, idx_ref=idx_ref, kx=kx, kt_act=c[0], kt_ref=kt_ref,
                            p_act=c[1], t_rec=t_grid, eps=ev, sigma=sv, qname=qname,
                            loc_mask=lm_d[sl], dt=dt_wce, triple_act=tri_c, triple_ref=tri_ref,
                        )
                    )
                num_keys = [k for k, v in dwr_chunks[0].items() if isinstance(v, (int, float))]
                dwr_avg: Dict[str, object] = {
                    k: float(np.average([float(dc[k]) for dc in dwr_chunks], weights=[
                        min(bs_wce, n_ic - s) for s in range(0, n_ic, bs_wce)
                    ]))
                    for k in num_keys
                }
                dQ_nn = float((q_act_ex[qname] - q_hat[qname]).mean().item())
                dQ_joint = float((q_ref[qname] - q_act_ex[qname]).mean().item())
                if c[1] == 1:
                    dQ_kt_pure = float((q_kt7_p1[qname] - q_act_ex[qname]).mean().item())
                    dQ_p_pure = (
                        float((q_hi_kt_p2[qname] - q_act_ex[qname]).mean().item())
                        if c[0] == hi_kt
                        else float("nan")
                    )
                else:
                    dQ_kt_pure = dQ_joint
                    dQ_p_pure = 0.0

                i_nn_v1 = float(dwr_avg["eta_NN_adj"]) / dQ_nn if abs(dQ_nn) > 1e-12 else float("nan")
                i_nn_v2 = float(dwr_avg["eta_NN_net"]) / dQ_nn if abs(dQ_nn) > 1e-12 else float("nan")
                i_kt_net = float(dwr_avg["eta_Kt_net"]) / dQ_kt_pure if abs(dQ_kt_pure) > 1e-12 else float("nan")
                i_p_net = (
                    float(dwr_avg["eta_P_net"]) / dQ_p_pure
                    if (not math.isnan(dQ_p_pure) and abs(dQ_p_pure) > 1e-12)
                    else float("nan")
                )
                dQ_tot = float((q_ref[qname] - q_hat[qname]).mean().item())
                i_tot = float(dwr_avg["eta_total_net_v2"]) / dQ_tot if abs(dQ_tot) > 1e-12 else float("nan")

                # Also compute pure classical P=1->P=2 effectivity for the exact (hi_kt, 1) -> (hi_kt, 2) pair
                p_classical_info: Dict[str, float | None] = {}
                if c == (hi_kt, 1):
                    idx_h2 = MultiIndexSet(num_modes_k=kx * hi_kt, max_order_p=2)
                    tri_h2 = WickTripleProduct(idx_h2).to(device)
                    dc_p: List[float] = []
                    ws_p: List[int] = []
                    for s in range(0, n_ic, bs_wce):
                        sl = slice(s, s + bs_wce)
                        d_p = estimate_3way_dwr_allencahn(
                            u_act=u_act_ex[sl], res_act=None, u0_col=u0_all[sl],
                            idx_act=idx_c, idx_ref=idx_h2, kx=kx, kt_act=hi_kt, kt_ref=hi_kt,
                            p_act=1, t_rec=t_grid, eps=ev, sigma=sv, qname=qname,
                            loc_mask=lm_d[sl], dt=dt_wce, triple_act=tri_c, triple_ref=tri_h2,
                        )
                        dc_p.append(float(d_p["eta_P_net"]))  # type: ignore[arg-type]
                        ws_p.append(min(bs_wce, n_ic - s))
                    eta_p_cls = float(np.average(dc_p, weights=ws_p))
                    i_p_cls = eta_p_cls / dQ_p_pure if abs(dQ_p_pure) > 1e-12 else float("nan")
                    p_classical_info = {
                        "eta_P_net_classical": eta_p_cls,
                        "I_P_net_classical": None if math.isnan(i_p_cls) else i_p_cls,
                    }

                out["configs"][cname][rname][qname] = {  # type: ignore[index]
                    **dwr_avg,
                    "dQ_NN_true": dQ_nn,
                    "dQ_Kt_pure": dQ_kt_pure,
                    "dQ_P_pure": None if math.isnan(dQ_p_pure) else dQ_p_pure,
                    "dQ_joint_true": dQ_joint,
                    "dQ_total_true": dQ_tot,
                    "I_NN_v1": i_nn_v1,
                    "I_NN_v2": i_nn_v2,
                    "I_Kt_net": i_kt_net,
                    "I_P_net": None if math.isnan(i_p_net) else i_p_net,
                    "I_total": i_tot,
                    **p_classical_info,
                }
                ip_cls_val = p_classical_info.get("I_P_net_classical")
                ip_cls_str = "nan" if ip_cls_val is None else f"{ip_cls_val:.3f}"
                print(
                    f"[S5B AC {cname} {rname[:3]} {qname:5s}] I_NN2={i_nn_v2:.3f} I_Kt={i_kt_net:.3f} "
                    f"I_P={('nan' if math.isnan(i_p_net) else f'{i_p_net:.3f}')} "
                    f"I_P_cls={ip_cls_str} "
                    f"I_tot={i_tot:.3f}",
                    flush=True,
                )

    # Programmatic Algorithm 1 while-loop trajectories (using first min(4, n_ic) ICs for crisp VRAM safety)
    n_alg = min(4, n_ic)
    for rname, ev, sv in regimes:
        out["algorithm1_classical"][rname] = {}  # type: ignore[index]
        out["algorithm1_surrogate"][rname] = {}  # type: ignore[index]
        cls_states = {c: wce_cache[rname][c][:n_alg] for c in configs}
        sur_states = {c: surr_cache[rname][c][:n_alg] for c in configs}
        sur_res = {c: res_cache[rname][c][:n_alg] for c in configs}
        u_ref_sub = wce_cache[rname]["ref"][:n_alg]
        lm_sub = lms[rname][:n_alg]
        u0_sub = u0_all[:n_alg]
        for qname in ("Q_st", "Q_T"):
            tau = tau_map[(rname, qname)]
            tr_cls = run_algorithm1_loop(
                states_by_node=cls_states, u_ref=u_ref_sub, idx_ref=idx_ref, u0_col=u0_sub,
                eps=ev, sigma=sv, kx=kx, kt_ref=kt_ref, t_rec=t_grid, qname=qname, tau_qoi=tau,
                loc_mask=lm_sub, res_by_node=None, start_node=configs[0],
                kt_ladder=kt_ladder, p_ladder=p_ladder, max_iters=4, dt=dt_wce, triple_ref=tri_ref,
            )
            tr_sur = run_algorithm1_loop(
                states_by_node=sur_states, u_ref=u_ref_sub, idx_ref=idx_ref, u0_col=u0_sub,
                eps=ev, sigma=sv, kx=kx, kt_ref=kt_ref, t_rec=t_grid, qname=qname, tau_qoi=tau,
                loc_mask=lm_sub, res_by_node=sur_res, start_node=configs[0],
                kt_ladder=kt_ladder, p_ladder=p_ladder, max_iters=4, dt=dt_wce, triple_ref=tri_ref,
            )
            out["algorithm1_classical"][rname][qname] = tr_cls  # type: ignore[index]
            out["algorithm1_surrogate"][rname][qname] = tr_sur  # type: ignore[index]
            path_cls = " -> ".join(f"({s['node'][0]},{s['node'][1]}):{s['action']}" for s in tr_cls["trace"])  # type: ignore[index]
            path_sur = " -> ".join(f"({s['node'][0]},{s['node'][1]}):{s['action']}" for s in tr_sur["trace"])  # type: ignore[index]
            print(f"[S5B Alg1-CLS {rname[:3]} {qname:4s} tau={tau:.1e}] {path_cls}", flush=True)
            print(f"[S5B Alg1-SUR {rname[:3]} {qname:4s} tau={tau:.1e}] {path_sur}", flush=True)

    return out


def run_part_s5c_60query_ouu(
    cfg_ac: Dict[str, object],
    ckpt_dir: Path,
    device: torch.device,
    smoke: bool,
) -> Dict[str, object]:
    wcfg = cfg_ac["wce"]  # type: ignore[index]
    dcfg = cfg_ac["dwr_refinement"]  # type: ignore[index]
    tcfg = cfg_ac["training"]  # type: ignore[index]
    eps_sd = 1.0e-12
    offline_train_s_p2 = 241.6

    if smoke:
        nx, nt, kx, kt_ref, kt_p1, kt_p2 = 32, 11, 2, 3, 2, 2
        dt_wce, n_mc, max_iter_lbfgs = 8.0e-3, 64, 4
        betas = [0.0, 0.5]
        n_targets = 2
    else:
        nx = int(tcfg["collocation_x"])  # type: ignore[index]
        nt = int(tcfg["collocation_t"])  # type: ignore[index]
        kx = int(wcfg["num_spatial_modes_Kx"])  # type: ignore[index]
        kt_ref = int(dcfg["reference_Kt"])  # type: ignore[index]
        kt_p1, kt_p2 = 5, 5
        dt_wce, n_mc, max_iter_lbfgs = 4.0e-3, 4000, 25
        betas = [0.0, 0.25, 0.5, 1.0, 2.0]
        n_targets = 12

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
    a_init = torch.tensor([-0.15, 0.12, -0.05], device=device)
    a0_np = a_init.detach().cpu().numpy().astype(np.float64)
    eps_ouu, sig_ouu = 0.08, 0.22
    eps_t = torch.tensor([eps_ouu], device=device)
    sig_t = torch.tensor([sig_ouu], device=device)
    th_t = _normalize_ac_theta(eps_t, sig_t)

    # 12 diverse interior target profiles (target 0 matches S4C anchor target)
    gen_tar = torch.Generator(device="cpu").manual_seed(2028)
    a_targets: List[List[float]] = [[0.28, -0.18, 0.08]]
    while len(a_targets) < n_targets:
        cand = [
            float(torch.empty(1).uniform_(-0.36, 0.36, generator=gen_tar).item()),
            float(torch.empty(1).uniform_(-0.36, 0.36, generator=gen_tar).item()),
            float(torch.empty(1).uniform_(-0.16, 0.16, generator=gen_tar).item()),
        ]
        if math.sqrt(sum(v * v for v in cand)) >= 0.12:
            a_targets.append(cand)

    def _u0_from_a(a_vec: torch.Tensor) -> torch.Tensor:
        return (
            c0_base
            + a_vec[0] * torch.cos(2.0 * math.pi * x_grid)
            + a_vec[1] * torch.sin(2.0 * math.pi * x_grid)
            + a_vec[2] * torch.cos(4.0 * math.pi * x_grid)
        ).unsqueeze(0)

    def _wce_risk_parts(
        u_T_modes: torch.Tensor, tp: WickTripleProduct | None, beta: float, a_vec: torch.Tensor, u_tar: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean_err = ((u_T_modes[0] - u_tar) ** 2).mean()
        var_sum = (u_T_modes[1:] ** 2).sum(dim=0).mean()
        exp_q1 = mean_err + var_sum
        if tp is not None:
            u2_modes = fast_wick_triple_product(u_T_modes.unsqueeze(0), u_T_modes.unsqueeze(0), tp)[0]
            y_modes = u2_modes.mean(dim=-1)
            var_q2 = y_modes[1:].pow(2).sum()
        else:
            y1 = 2.0 * (u_T_modes[0:1] * u_T_modes[1:]).mean(dim=-1)
            var_q2 = y1.pow(2).sum()
        sd_q2 = torch.sqrt(var_q2 + eps_sd)
        reg = 0.02 * (a_vec ** 2).sum()
        return exp_q1 + beta * sd_q2 + reg, exp_q1, var_q2, sd_q2

    def _eval_ref_and_surr(
        a_np: np.ndarray, beta: float, u_tar: torch.Tensor
    ) -> Dict[str, float]:
        a_t = torch.tensor(a_np, dtype=torch.float32, device=device)
        u0_a = _u0_from_a(a_t)
        with torch.no_grad():
            uw = solve_classical_wce_allencahn(
                u0_a, eps=eps_ouu, sigma=sig_ouu, index_set=idx_ref, triple_product=tri_ref,
                kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_last,
            )[0, :, :, 0]
            r_ref, e1_ref, v2_ref, s2_ref = _wce_risk_parts(uw, tri_ref, beta, a_t, u_tar)
            up = m_p2(u0_a, th_t, x_grid, t_last, feats_p2, orders_p2, sig_t, shift_t=None)["u"][0, :, :, 0]
            r_sur, e1_sur, v2_sur, s2_sur = _wce_risk_parts(up, tri_p2, beta, a_t, u_tar)
        return {
            "ref_risk": float(r_ref.item()),
            "ref_E_Q1": float(e1_ref.item()),
            "ref_Var_Q2": float(v2_ref.item()),
            "ref_SD_Q2": float(s2_ref.item()),
            "surr_P2_risk": float(r_sur.item()),
            "surr_P2_E_Q1": float(e1_sur.item()),
            "surr_P2_Var_Q2": float(v2_sur.item()),
            "surr_P2_SD_Q2": float(s2_sur.item()),
        }

    # Warmup CUDA kernels
    with torch.no_grad():
        u_tar0 = solve_classical_wce_allencahn(
            _u0_from_a(torch.tensor(a_targets[0], device=device)), eps=eps_ouu, sigma=sig_ouu,
            index_set=idx_ref, triple_product=tri_ref, kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_last,
        )[0, 0, :, 0].detach()
        _ = m_p1(_u0_from_a(a_init), th_t, x_grid, t_last, feats_p1, orders_p1, sig_t, shift_t=None)
        _ = m_p2(_u0_from_a(a_init), th_t, x_grid, t_last, feats_p2, orders_p2, sig_t, shift_t=None)
        _ = _eval_ref_and_surr(a0_np, 0.5, u_tar0)
    if device.type == "cuda":
        torch.cuda.synchronize()

    queries: List[Dict[str, object]] = []
    tot_wall = {"surr_P1": 0.0, "surr_P2": 0.0, "wce_ad_52": 0.0, "warm_start_1step": 0.0}
    mc_validation_target0: List[Dict[str, object]] = []

    for t_idx, a_tar_list in enumerate(a_targets):
        a_tar_t = torch.tensor(a_tar_list, device=device)
        with torch.no_grad():
            u_tar = solve_classical_wce_allencahn(
                _u0_from_a(a_tar_t), eps=eps_ouu, sigma=sig_ouu, index_set=idx_ref,
                triple_product=tri_ref, kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_last,
            )[0, 0, :, 0].detach()

        for beta in betas:
            q_rec: Dict[str, object] = {"target_idx": t_idx, "a_tar": a_tar_list, "beta": beta}

            # Surr (5,1) and Surr (5,2)
            a_opt_map: Dict[str, np.ndarray] = {}
            for key, mdl, fc, oc, tpc in (
                ("surr_P1", m_p1, feats_p1, orders_p1, None),
                ("surr_P2", m_p2, feats_p2, orders_p2, tri_p2),
            ):
                ev_n = {"n": 0}
                def _s_vg(a_np: np.ndarray, _mdl=mdl, _f=fc, _o=oc, _tp=tpc, _ev=ev_n, _ut=u_tar, _b=beta) -> tuple[float, np.ndarray]:
                    _ev["n"] += 1
                    a_t = torch.tensor(a_np, dtype=torch.float32, device=device, requires_grad=True)
                    up = _mdl(_u0_from_a(a_t), th_t, x_grid, t_last, _f, _o, sig_t, shift_t=None)["u"][0, :, :, 0]
                    ro, _, _, _ = _wce_risk_parts(up, _tp, _b, a_t, _ut)
                    ro.backward()
                    return float(ro.item()), a_t.grad.detach().cpu().numpy().astype(np.float64)

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                res_s = minimize(_s_vg, a0_np, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": max_iter_lbfgs})
                if device.type == "cuda":
                    torch.cuda.synchronize()
                ws = time.perf_counter() - t0
                tot_wall[key] += ws
                a_opt_map[key] = res_s.x
                ev_s = _eval_ref_and_surr(res_s.x, beta, u_tar)
                q_rec[key] = {
                    "a_opt": res_s.x.tolist(),
                    "evals": ev_n["n"],
                    "wall_s": ws,
                    "surrogate_risk": float(res_s.fun),
                    "ref_risk": ev_s["ref_risk"],
                    "eval_detail": ev_s,
                }

            # AD-WCE (5,2)
            ad_ev = {"n": 0}
            def _ad_vg(a_np: np.ndarray, _ut=u_tar, _b=beta, _ev=ad_ev) -> tuple[float, np.ndarray]:
                _ev["n"] += 1
                a_t = torch.tensor(a_np, dtype=torch.float32, device=device, requires_grad=True)
                uw = solve_classical_wce_allencahn(
                    _u0_from_a(a_t), eps=eps_ouu, sigma=sig_ouu, index_set=idx_p2,
                    triple_product=tri_p2, kx=kx, kt=kt_p2, dt=dt_wce, t_record=t_last,
                )[0, :, :, 0]
                rw, _, _, _ = _wce_risk_parts(uw, tri_p2, _b, a_t, _ut)
                rw.backward()
                return float(rw.item()), a_t.grad.detach().cpu().numpy().astype(np.float64)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            res_ad = minimize(_ad_vg, a0_np, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": max_iter_lbfgs})
            if device.type == "cuda":
                torch.cuda.synchronize()
            ws_ad = time.perf_counter() - t0
            tot_wall["wce_ad_52"] += ws_ad
            ev_ad = _eval_ref_and_surr(res_ad.x, beta, u_tar)
            q_rec["wce_ad_52"] = {
                "a_opt": res_ad.x.tolist(),
                "evals": ad_ev["n"],
                "wall_s": ws_ad,
                "opt_risk": float(res_ad.fun),
                "ref_risk": ev_ad["ref_risk"],
                "eval_detail": ev_ad,
            }

            # 1-step AD-WCE warm-start polish initialized at a_surr_P2^*
            ws1_ev = {"n": 0}
            def _ws1_vg(a_np: np.ndarray, _ut=u_tar, _b=beta, _ev=ws1_ev) -> tuple[float, np.ndarray]:
                _ev["n"] += 1
                a_t = torch.tensor(a_np, dtype=torch.float32, device=device, requires_grad=True)
                uw = solve_classical_wce_allencahn(
                    _u0_from_a(a_t), eps=eps_ouu, sigma=sig_ouu, index_set=idx_p2,
                    triple_product=tri_p2, kx=kx, kt=kt_p2, dt=dt_wce, t_record=t_last,
                )[0, :, :, 0]
                rw, _, _, _ = _wce_risk_parts(uw, tri_p2, _b, a_t, _ut)
                rw.backward()
                return float(rw.item()), a_t.grad.detach().cpu().numpy().astype(np.float64)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            res_ws = minimize(
                _ws1_vg, a_opt_map["surr_P2"], method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 1}
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            ws_polish = time.perf_counter() - t0
            tot_wall["warm_start_1step"] += ws_polish
            ev_ws = _eval_ref_and_surr(res_ws.x, beta, u_tar)
            q_rec["warm_start_1step"] = {
                "a_opt": res_ws.x.tolist(),
                "evals": ws1_ev["n"],
                "wall_s": ws_polish,
                "ref_risk": ev_ws["ref_risk"],
            }

            # Suboptimality & Proposition certificate quantities (for Surr (5,2) vs AD-WCE (5,2))
            ev_s2 = q_rec["surr_P2"]["eval_detail"]  # type: ignore[index]
            d_at_s2 = abs(float(ev_s2["ref_risk"]) - float(ev_s2["surr_P2_risk"]))
            d_at_ad = abs(float(ev_ad["ref_risk"]) - float(ev_ad["surr_P2_risk"]))
            delta_bar = max(d_at_s2, d_at_ad)
            subopt_p2 = float(ev_s2["ref_risk"]) - float(ev_ad["ref_risk"])
            subopt_p1 = float(q_rec["surr_P1"]["ref_risk"]) - float(ev_ad["ref_risk"])  # type: ignore[index]
            subopt_ws = float(ev_ws["ref_risk"]) - float(ev_ad["ref_risk"])
            v_min = min(float(ev_s2["ref_Var_Q2"]), float(ev_s2["surr_P2_Var_Q2"]))
            mom_bound_s2 = abs(float(ev_s2["ref_E_Q1"]) - float(ev_s2["surr_P2_E_Q1"])) + (
                beta / (2.0 * math.sqrt(v_min + eps_sd))
            ) * abs(float(ev_s2["ref_Var_Q2"]) - float(ev_s2["surr_P2_Var_Q2"]))
            cert_1solve = (float(ev_s2["ref_risk"]) - float(ev_s2["surr_P2_risk"])) + delta_bar
            q_rec["certificate"] = {
                "subopt_P2": subopt_p2,
                "subopt_P1": subopt_p1,
                "subopt_warm_start_1step": subopt_ws,
                "delta_at_surr": d_at_s2,
                "delta_at_ad": d_at_ad,
                "delta_bar_2pt": delta_bar,
                "two_delta_bar_bound": 2.0 * delta_bar,
                "moment_stability_bound_at_surr": mom_bound_s2,
                "hybrid_1solve_cert": cert_1solve,
            }
            queries.append(q_rec)

            # High-precision N_MC=4000 validation on target_idx == 0
            if t_idx == 0:
                mc_entry: Dict[str, object] = {"beta": beta}
                for mkey, a_arr in (
                    ("surr_P1", a_opt_map["surr_P1"]),
                    ("surr_P2", a_opt_map["surr_P2"]),
                    ("wce_ad_52", res_ad.x),
                    ("warm_start_1step", res_ws.x),
                ):
                    a_t = torch.tensor(a_arr, dtype=torch.float32, device=device)
                    with torch.no_grad():
                        umc = solve_mc_allencahn(
                            _u0_from_a(a_t)[0], eps=eps_ouu, sigma=sig_ouu, n_mc=n_mc, kx=kx, dt=dt_wce, t_max=1.0, seed=777
                        )
                        e_mc = ((umc - u_tar.unsqueeze(0)) ** 2).mean(dim=-1)
                        en_mc = (umc ** 2).mean(dim=-1)
                        reg_mc = float((0.02 * (a_t ** 2).sum()).item())
                        mc_risk = float(e_mc.mean().item() + beta * en_mc.std(unbiased=False).item() + reg_mc)
                        # Replicate SE across 8 independent sub-blocks of the n_mc samples
                        n_rep = min(8, max(2, n_mc // 8))
                        blk = n_mc // n_rep
                        r_reps = []
                        for r_i in range(n_rep):
                            sl = slice(r_i * blk, (r_i + 1) * blk)
                            r_reps.append(float(e_mc[sl].mean().item() + beta * en_mc[sl].std(unbiased=False).item() + reg_mc))
                        mc_se = float(np.std(r_reps, ddof=1) / math.sqrt(n_rep))
                    mc_entry[mkey] = {"mc_risk": mc_risk, "mc_se": mc_se}
                mc_validation_target0.append(mc_entry)

        print(
            f"[S5C target {t_idx + 1:2d}/{n_targets}] cum_s: P1={tot_wall['surr_P1']:.1f}s "
            f"P2={tot_wall['surr_P2']:.1f}s WS={tot_wall['warm_start_1step']:.1f}s AD52={tot_wall['wce_ad_52']:.1f}s",
            flush=True,
        )

    sub_p2 = [float(q["certificate"]["subopt_P2"]) for q in queries]  # type: ignore[index]
    sub_p1 = [float(q["certificate"]["subopt_P1"]) for q in queries]  # type: ignore[index]
    sub_ws = [float(q["certificate"]["subopt_warm_start_1step"]) for q in queries]  # type: ignore[index]
    bounds_2d = [float(q["certificate"]["two_delta_bar_bound"]) for q in queries]  # type: ignore[index]
    mom_gaps = [
        float(q["certificate"]["moment_stability_bound_at_surr"]) - float(q["certificate"]["delta_at_surr"])  # type: ignore[index]
        for q in queries
    ]
    certs_1s = [float(q["certificate"]["hybrid_1solve_cert"]) for q in queries]  # type: ignore[index]
    cert_holds = sum(1 for sp, cb in zip(sub_p2, bounds_2d) if sp <= cb + 1.0e-6)
    mom_holds = sum(1 for mg in mom_gaps if mg >= -1.0e-6)
    cert1s_holds = sum(1 for sp, c1 in zip(sub_p2, certs_1s) if sp <= c1 + 1.0e-6)

    # Projected FD-WCE (5,2) wall time from S4C T4 ratio (69.43 / 23.26 = 2.9848)
    fd52_proj_s = tot_wall["wce_ad_52"] * (69.428240873 / 23.260900393)
    e2e_p2_s = offline_train_s_p2 + tot_wall["surr_P2"]
    e2e_ws_s = offline_train_s_p2 + tot_wall["surr_P2"] + tot_wall["warm_start_1step"]

    return {
        "n_targets": n_targets,
        "betas": betas,
        "n_queries": len(queries),
        "n_mc_target0": n_mc,
        "eps_sd": eps_sd,
        "offline_train_s_p2": offline_train_s_p2,
        "totals_s": tot_wall,
        "projected_fd52_s": fd52_proj_s,
        "end_to_end_surr_p2_s": e2e_p2_s,
        "end_to_end_surr_p2_ws1_s": e2e_ws_s,
        "online_speedup_p2_vs_ad52": tot_wall["wce_ad_52"] / max(tot_wall["surr_P2"], 1.0e-6),
        "online_speedup_p2_ws1_vs_ad52": tot_wall["wce_ad_52"] / max(tot_wall["surr_P2"] + tot_wall["warm_start_1step"], 1.0e-6),
        "break_even_queries_vs_ad52": offline_train_s_p2 / max(
            (tot_wall["wce_ad_52"] - tot_wall["surr_P2"]) / len(queries), 1.0e-6
        ),
        "suboptimality_stats": {
            "P2_mean": float(np.mean(sub_p2)),
            "P2_median": float(np.median(sub_p2)),
            "P2_max": float(np.max(sub_p2)),
            "P1_mean": float(np.mean(sub_p1)),
            "P1_max": float(np.max(sub_p1)),
            "warm_start_1step_mean": float(np.mean(sub_ws)),
            "warm_start_1step_max": float(np.max(sub_ws)),
            "two_delta_bar_bound_mean": float(np.mean(bounds_2d)),
            "prop_2delta_holds_count": cert_holds,
            "prop_moment_holds_count": mom_holds,
            "prop_1solve_cert_holds_count": cert1s_holds,
        },
        "mc_validation_target0": mc_validation_target0,
        "queries": queries,
    }


def run_part_s5d_ood_ic(
    cfg_b: Dict[str, object],
    cfg_ac: Dict[str, object],
    ckpt_dir: Path,
    device: torch.device,
    smoke: bool,
) -> Dict[str, object]:
    if smoke:
        nx, nt, kx, kt, p_ord = 32, 11, 2, 2, 2
        n_ic, dt_b, dt_ac, bs_ac = 2, 5.0e-3, 8.0e-3, 2
    else:
        nx = 64
        nt = 32
        kx = 3
        kt = 5
        p_ord = 2
        n_ic, dt_b, dt_ac, bs_ac = 12, 2.0e-3, 4.0e-3, 4

    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)
    idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=p_ord)
    tri = WickTripleProduct(idx).to(device)
    feats = idx.features(device=device)
    orders = idx.orders.to(device)

    families = {
        "K_IC_4": _make_fixed_cpu_ics(n_ic, nx, device, num_harmonics=4, seed=2027),
        "K_IC_5": _make_fixed_cpu_ics(n_ic, nx, device, num_harmonics=5, seed=2028),
        "Gaussian_Bump": _make_gaussian_bump_ics(n_ic, nx, device, seed=2029),
    }

    b_models = {}
    for sc in ("uniform", "signed_comp_energy"):
        mdl = _build_model_from_cfg(cfg_b, feats.shape[-1], device, exact_mass_conservation=True, smoke=smoke)
        if not smoke:
            mdl.load_state_dict(torch.load(ckpt_dir / f"burgers_panelB_{sc}_seed42.pt", map_location=device))
        mdl.eval()
        b_models[sc] = mdl

    ac_model = _build_model_from_cfg(cfg_ac, feats.shape[-1], device, exact_mass_conservation=False, smoke=smoke)
    if not smoke:
        ac_model.load_state_dict(torch.load(ckpt_dir / "ac_Kt5_P2_seed42.pt", map_location=device))
    ac_model.eval()

    out: Dict[str, object] = {"n_ic": n_ic, "nx": nx, "nt": nt, "burgers": {}, "allencahn": {}}

    for fname, u0_f in families.items():
        # Burgers
        out["burgers"][fname] = {}  # type: ignore[index]
        for rname, nu_v, sig_v in (("ID_nu0.04_sig0.15", 0.04, 0.15), ("OOD_nu0.02_sig0.20", 0.02, 0.20)):
            u_ref = solve_classical_wce_burgers(
                u0_f, nu=nu_v, sigma=sig_v, index_set=idx, triple_product=tri,
                kx=kx, kt=kt, dt=dt_b, t_record=t_grid,
            )
            lm = compute_top20_grad_mask(u_ref[:, 0])
            nu_t = torch.full((n_ic,), nu_v, device=device)
            sig_t = torch.full((n_ic,), sig_v, device=device)
            th_b = torch.stack([(nu_t - 0.05) / 0.03, (sig_t - 0.125) / 0.075], dim=-1)
            out["burgers"][fname][rname] = {}  # type: ignore[index]
            for sc, mdl in b_models.items():
                with torch.no_grad():
                    u_hat = mdl(u0_f, th_b, x_grid, t_grid, feats, orders, sig_t, shift_t=None)["u"]
                metrics = _eval_pred_vs_ref(u_hat, u_ref, t_grid, lm)
                out["burgers"][fname][rname][sc] = metrics  # type: ignore[index]
                print(
                    f"[S5D B {fname:13s} {rname[:3]} {sc:18s}] mean={metrics['e_mean']:.4f} "
                    f"var={metrics['e_var']:.4f} Q_st={metrics['rel_err_Q_st']:.4f} Q_T={metrics['rel_err_Q_T']:.4f}",
                    flush=True,
                )

        # Allen-Cahn
        out["allencahn"][fname] = {}  # type: ignore[index]
        for rname, ev, sv in (("Int_eps0.08_sig0.15", 0.08, 0.15), ("Bnd_eps0.04_sig0.25", 0.04, 0.25)):
            u_ref = _solve_wce_ac_batched(u0_f, ev, sv, idx, tri, kx, kt, dt_ac, t_grid, bs_ac)
            lm = compute_top20_grad_mask(u_ref[:, 0])
            eps_t = torch.full((n_ic,), ev, device=device)
            sig_t = torch.full((n_ic,), sv, device=device)
            th_ac = _normalize_ac_theta(eps_t, sig_t)
            with torch.no_grad():
                u_hat = ac_model(u0_f, th_ac, x_grid, t_grid, feats, orders, sig_t, shift_t=None)["u"]
            metrics = _eval_pred_vs_ref(u_hat, u_ref, t_grid, lm)
            out["allencahn"][fname][rname] = metrics  # type: ignore[index]
            print(
                f"[S5D AC {fname:13s} {rname[:3]}] mean={metrics['e_mean']:.4f} "
                f"var={metrics['e_var']:.4f} Q_st={metrics['rel_err_Q_st']:.4f} Q_T={metrics['rel_err_Q_T']:.4f}",
                flush=True,
            )

    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--ckpt-dir", type=str, default="results/kaggle_m4_download/results/kaggle_m4")
    parser.add_argument("--output-dir", type=str, default="results/s5_strengthening")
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
    print(f"=== S5 Strengthening Suite | device={device} | smoke={args.smoke} ===", flush=True)
    res_a = run_part_s5a_burgers_mc(cfg_b, ckpt_dir, device, args.smoke)
    res_b = run_part_s5b_allencahn_dwr_alg1(cfg_ac, ckpt_dir, device, args.smoke)
    res_c = run_part_s5c_60query_ouu(cfg_ac, ckpt_dir, device, args.smoke)
    res_d = run_part_s5d_ood_ic(cfg_b, cfg_ac, ckpt_dir, device, args.smoke)

    summary = {
        "device": str(device),
        "smoke": bool(args.smoke),
        "total_wall_s": time.perf_counter() - t0,
        "configs_loaded": ["configs/burgers_adaptive.yaml", "configs/allencahn_enriched.yaml"],
        "part_s5a_burgers_mc_truth": res_a,
        "part_s5b_allencahn_dwr_alg1": res_b,
        "part_s5c_60query_ouu": res_c,
        "part_s5d_ood_ic_gen": res_d,
    }
    out_path = out_dir / "summary_s5_strengthening.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== S5 DONE in {summary['total_wall_s']:.1f}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
