"""Milestone S6 (v15): Peak-Strength JCP Strengthening GPU Suite.

Executes three targeted GPU experiments (plus fast CPU --smoke test):
  - Part S6-A: 2D Periodic Stochastic Burgers proof-of-concept (Proposition 1 in d=2),
    3 seeds (42, 43, 44), comparing uniform, unsigned_grad, signed_comp, and
    signed_comp_energy against 2D Classical WCE (3, 1) + 500-MC sanity check.
  - Part S6-B: Full-resolution 12-IC Allen-Cahn DWR audit at Nt=64 across BOTH
    Table 4A and Table 4B parameter tuples (reporting per-IC median |I_NN| and
    cancellation ratio), programmatic Algorithm 1 with exact sum |eta_k| <= tau_qoi
    on all 12 ICs, AND one genuine live online NN-refinement closed-loop trajectory
    on Bnd Q_T ((3,1) -> (3,2) -> live fine-tune -> re-audit).
  - Part S6-C: Full Table 3 Part B Burgers transparency (dQ_NN_true, I_NN_v1, I_NN_v2,
    normalized residual error) + 60-query Allen-Cahn quartic-variance OUU risk DWR
    audit directly linking Pillar 2 (DWR) to Pillar 3 (OUU).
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
    estimate_3way_dwr_allencahn,
    estimate_ouu_risk_dwr_allencahn,
    run_algorithm1_loop,
    solve_classical_wce_allencahn,
)
from src.diagnostics.dwr_wce import (
    compute_qois,
    compute_top20_grad_mask,
    estimate_3way_dwr_burgers,
    fast_wick_triple_product,
    solve_classical_wce_burgers,
)
from src.models.burgers_2d_wce import (
    SeparableWCE2DDeepONet,
    compute_2d_burgers_loss,
    eval_2d_spacetime_basis,
    sample_2d_burgers_ics,
    solve_classical_wce_burgers_2d,
    solve_mc_burgers_2d,
    spectral_derivatives_2d,
)
from src.models.transport_aligned_deeponet import TransportAlignedPIWCEDeepONet
from src.training.allencahn_adaptive_loss import compute_allencahn_wce_loss
from src.training.burgers_energy_loss import compute_burgers_wce_energy_loss, compute_spectral_derivatives
from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import WickTripleProduct


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.mul_(decay).add_(p, alpha=1.0 - decay)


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
    x_cpu = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    gen_cpu = torch.Generator(device="cpu").manual_seed(seed)
    return sample_periodic_initial_conditions(n_ic, x_cpu, num_harmonics=3, generator=gen_cpu).to(device)


def _solve_wce_ac_batched(
    u0_all: torch.Tensor,
    eps: float,
    sigma: float,
    idx_set: MultiIndexSet,
    tp: WickTripleProduct,
    kx: int,
    kt: int,
    dt: float,
    t_rec: torch.Tensor,
    chunk: int = 4,
) -> torch.Tensor:
    chunks = []
    for s in range(0, u0_all.shape[0], chunk):
        chunks.append(
            solve_classical_wce_allencahn(
                u0_all[s : s + chunk], eps=eps, sigma=sigma, index_set=idx_set,
                triple_product=tp, kx=kx, kt=kt, dt=dt, t_record=t_rec,
            )
        )
    return torch.cat(chunks, dim=0)


def _agg(runs: List[Dict[str, float]], key: str) -> Dict[str, float]:
    vals = [r[key] for r in runs]
    return {
        "mean": float(statistics.mean(vals)),
        "std": 0.0 if len(vals) <= 1 else float(statistics.stdev(vals)),
    }


def _eval_2d_metrics(
    u_pred: torch.Tensor,
    u_ref: torch.Tensor,
    t_grid: torch.Tensor,
) -> Dict[str, float]:
    # Shapes: (B, J, Nx, Ny, Nt)
    e_mean = float((u_pred[:, 0] - u_ref[:, 0]).norm() / (u_ref[:, 0].norm() + 1.0e-12))
    v_pred = (u_pred[:, 1:] ** 2).sum(dim=1)  # (B, Nx, Ny, Nt)
    v_ref = (u_ref[:, 1:] ** 2).sum(dim=1)
    e_var = float((v_pred - v_ref).norm() / (v_ref.norm() + 1.0e-12))
    # Normalized total variance energy bias B_norm = (E[||v_pred||_1] - E[||v_ref||_1]) / E[||v_ref||_1]
    vp_int = torch.trapezoid(v_pred.mean(dim=(1, 2)), t_grid, dim=-1)
    vr_int = torch.trapezoid(v_ref.mean(dim=(1, 2)), t_grid, dim=-1)
    b_norm = float(((vp_int - vr_int).mean() / (vr_int.mean() + 1.0e-12)).item())
    err_qst = float(((vp_int - vr_int).abs().mean() / (vr_int.abs().mean() + 1.0e-12)).item())
    vt_p = v_pred[..., -1].mean(dim=(1, 2))
    vt_r = v_ref[..., -1].mean(dim=(1, 2))
    err_qt = float(((vt_p - vt_r).abs().mean() / (vt_r.abs().mean() + 1.0e-12)).item())
    return {
        "e_mean": e_mean,
        "e_var": e_var,
        "B_norm": b_norm,
        "rel_err_Q_st": err_qst,
        "rel_err_Q_T": err_qt,
    }


def run_part_s6a_burgers_2d(device: torch.device, smoke: bool) -> Dict[str, object]:
    if smoke:
        nx, ny, nt, kx, kt = 12, 12, 9, 3, 2
        epochs, bs, n_test, n_mc, dt_wce = 4, 2, 2, 32, 1.0e-2
        seeds = [42]
        latent_dim, hdims = 16, (32, 32)
    else:
        nx, ny, nt, kx, kt = 24, 24, 21, 3, 3
        epochs, bs, n_test, n_mc, dt_wce = 1500, 8, 8, 512, 5.0e-3
        seeds = [42, 43, 44]
        latent_dim, hdims = 48, (96, 96)

    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    y_grid = torch.linspace(0.0, 1.0, ny + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)
    psi_all = eval_2d_spacetime_basis(x_grid, y_grid, t_grid, kx=kx, kt=kt)
    c_feats = torch.tensor(
        [[ix / float(max(kx, 1)), it / float(max(kt, 1))] for ix in range(kx) for it in range(kt)],
        device=device, dtype=torch.float32,
    )

    u0_test, coeffs_test = sample_2d_burgers_ics(
        n_test, x_grid, y_grid, generator=torch.Generator(device="cpu").manual_seed(3031)
    )
    regimes = [("Int_nu0.04_sig0.15", 0.04, 0.15), ("Bnd_nu0.02_sig0.20", 0.02, 0.20)]

    refs: Dict[str, torch.Tensor] = {}
    mc_sanity: Dict[str, Dict[str, float]] = {}
    for rname, nu_v, sig_v in regimes:
        u_ref = solve_classical_wce_burgers_2d(
            u0_test, nu=nu_v, sigma=sig_v, kx=kx, kt=kt, dt=dt_wce, t_record=t_grid
        )
        refs[rname] = u_ref
        # 512-sample 2D Ito MC sanity check on test IC 0
        mc0 = solve_mc_burgers_2d(
            u0_test[0], nu=nu_v, sigma=sig_v, n_mc=n_mc, kx=kx, dt=dt_wce,
            seed=7100, t_record=t_grid, batch_chunk=min(128, n_mc),
        )
        wce_m0 = u_ref[0, 0]
        wce_v0 = (u_ref[0, 1:] ** 2).sum(dim=0)
        mc_sanity[rname] = {
            "n_mc": n_mc,
            "wce_vs_mc_mean_rel_l2": float(((wce_m0 - mc0["u_mean"]).norm() / (mc0["u_mean"].norm() + 1e-12)).item()),
            "wce_vs_mc_var_rel_l2": float(((wce_v0 - mc0["u_var"]).norm() / (mc0["u_var"].norm() + 1e-12)).item()),
        }
        print(
            f"[S6A 2D-WCE vs MC {rname[:3]}] mean_err={mc_sanity[rname]['wce_vs_mc_mean_rel_l2']:.4f} "
            f"var_err={mc_sanity[rname]['wce_vs_mc_var_rel_l2']:.4f}",
            flush=True,
        )

    nu_lo, nu_hi = 0.02, 0.05
    sig_lo, sig_hi = 0.10, 0.25

    def _norm_p(nu_t: torch.Tensor, sig_t: torch.Tensor) -> torch.Tensor:
        return torch.stack([
            (nu_t - 0.5 * (nu_lo + nu_hi)) / (0.5 * (nu_hi - nu_lo)),
            (sig_t - 0.5 * (sig_lo + sig_hi)) / (0.5 * (sig_hi - sig_lo)),
        ], dim=-1)

    schemes = ("uniform", "unsigned_grad", "signed_comp", "signed_comp_energy")
    results: Dict[str, object] = {
        "nx": nx, "ny": ny, "nt": nt, "kx": kx, "kt": kt, "p": 1,
        "j_modes": 1 + kx * kt, "epochs": epochs, "seeds": seeds,
        "n_test": n_test, "mc_sanity": mc_sanity, "schemes": {},
    }

    for sc in schemes:
        per_reg: Dict[str, List[Dict[str, float]]] = {r[0]: [] for r in regimes}
        tr_times: List[float] = []
        for s in seeds:
            torch.manual_seed(s)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(s)
            mdl = SeparableWCE2DDeepONet(
                branch_in_dim=8, chaos_feat_dim=2, latent_dim=latent_dim, hidden_dims=hdims
            ).to(device)
            ema_mdl = copy.deepcopy(mdl).eval()
            opt = torch.optim.Adam(mdl.parameters(), lr=1.0e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=5.0e-5)
            gen_ic = torch.Generator(device="cpu").manual_seed(s * 100 + 3)
            gen_p = torch.Generator(device=device).manual_seed(s * 100 + 9)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for ep in range(epochs):
                u0_b, c_b = sample_2d_burgers_ics(bs, x_grid, y_grid, generator=gen_ic)
                nu_b = torch.empty(bs, device=device).uniform_(nu_lo, nu_hi, generator=gen_p)
                sig_b = torch.empty(bs, device=device).uniform_(sig_lo, sig_hi, generator=gen_p)
                b_in = torch.cat([c_b, _norm_p(nu_b, sig_b)], dim=-1)
                u_pred = mdl(b_in, u0_b, c_feats, x_grid, y_grid, t_grid, sig_b)
                losses = compute_2d_burgers_loss(
                    u_pred, nu_b, sig_b, psi_all, t_grid,
                    scheme=sc, comp_strength=2.0, w_eng=0.05,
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
                b_in_t = torch.cat([coeffs_test, _norm_p(nu_t, sig_t)], dim=-1)
                with torch.no_grad():
                    u_hat = ema_mdl(b_in_t, u0_test, c_feats, x_grid, y_grid, t_grid, sig_t)
                metrics = _eval_2d_metrics(u_hat, refs[rname], t_grid)
                per_reg[rname].append({"seed": s, **metrics})

        mkeys = ("e_mean", "e_var", "B_norm", "rel_err_Q_st", "rel_err_Q_T")
        sc_out: Dict[str, object] = {"train_s_mean": float(statistics.mean(tr_times)), "regimes": {}}
        for rname, _, _ in regimes:
            agg = {k: _agg(per_reg[rname], k) for k in mkeys}
            sc_out["regimes"][rname] = {"summary": agg, "runs": per_reg[rname]}  # type: ignore[index]
            print(
                f"[S6A 2D {sc:18s} | {rname[:3]}] e_mean={agg['e_mean']['mean']:.4f} "
                f"e_var={agg['e_var']['mean']:.4f}+/-{agg['e_var']['std']:.4f} "
                f"B={agg['B_norm']['mean']:+.4f} Qst={agg['rel_err_Q_st']['mean']:.4f} "
                f"tr={sc_out['train_s_mean']:.1f}s",
                flush=True,
            )
        results["schemes"][sc] = sc_out  # type: ignore[index]

    return results


def _compute_per_ic_ac_nn_stats(
    u_hat: torch.Tensor,
    res_act: torch.Tensor,
    u_act_ex: torch.Tensor,
    u0_all: torch.Tensor,
    idx_c: MultiIndexSet,
    idx_ref: MultiIndexSet,
    tri_c: WickTripleProduct,
    tri_ref: WickTripleProduct,
    kx: int,
    kt_c: int,
    kt_ref: int,
    p_c: int,
    t_grid: torch.Tensor,
    ev: float,
    sv: float,
    qname: str,
    lm_d: torch.Tensor,
    dt_wce: float,
) -> Dict[str, float]:
    """Compute per-IC absolute neural effectivity median and cancellation ratio."""
    eta_ics: List[float] = []
    dq_ics: List[float] = []
    q_hat_ic = compute_qois(u_hat, t_grid, loc_mask=lm_d)[qname]
    q_ex_ic = compute_qois(u_act_ex, t_grid, loc_mask=lm_d)[qname]
    for i in range(u_hat.shape[0]):
        d_i = estimate_3way_dwr_allencahn(
            u_act=u_hat[i : i + 1], res_act=res_act[i : i + 1], u0_col=u0_all[i : i + 1],
            idx_act=idx_c, idx_ref=idx_ref, kx=kx, kt_act=kt_c, kt_ref=kt_ref,
            p_act=p_c, t_rec=t_grid, eps=ev, sigma=sv, qname=qname,
            loc_mask=lm_d[i : i + 1], dt=dt_wce, triple_act=tri_c, triple_ref=tri_ref,
        )
        eta_ics.append(float(d_i["eta_NN_net"]))  # type: ignore[arg-type]
        dq_ics.append(float((q_ex_ic[i] - q_hat_ic[i]).item()))
    eta_arr = np.asarray(eta_ics, dtype=np.float64)
    dq_arr = np.asarray(dq_ics, dtype=np.float64)
    valid = np.abs(dq_arr) > 1.0e-10
    med_abs_eff = float(np.median(np.abs(eta_arr[valid]) / np.abs(dq_arr[valid]))) if valid.any() else float("nan")
    signed_mean_eff = float(eta_arr.mean() / dq_arr.mean()) if abs(dq_arr.mean()) > 1.0e-12 else float("nan")
    cancel_ratio_dq = float(abs(dq_arr.mean()) / (np.abs(dq_arr).mean() + 1.0e-12))
    cancel_ratio_eta = float(abs(eta_arr.mean()) / (np.abs(eta_arr).mean() + 1.0e-12))
    sign_agree = float(np.mean(np.sign(eta_arr[valid]) == np.sign(dq_arr[valid]))) if valid.any() else float("nan")
    return {
        "eta_NN_net_mean": float(eta_arr.mean()),
        "dQ_NN_mean": float(dq_arr.mean()),
        "I_NN_v2_signed_mean": signed_mean_eff,
        "I_NN_v2_per_ic_median_abs": med_abs_eff,
        "dQ_NN_abs_mean": float(np.abs(dq_arr).mean()),
        "eta_NN_abs_mean": float(np.abs(eta_arr).mean()),
        "cancel_ratio_dQ": cancel_ratio_dq,
        "cancel_ratio_eta": cancel_ratio_eta,
        "per_ic_sign_agree": sign_agree,
    }


def run_part_s6b_allencahn_nt64_and_live_alg1(
    cfg_ac: Dict[str, object],
    ckpt_dir: Path,
    device: torch.device,
    smoke: bool,
) -> Dict[str, object]:
    wcfg = cfg_ac["wce"]  # type: ignore[index]
    dcfg = cfg_ac["dwr_refinement"]  # type: ignore[index]
    tcfg = cfg_ac["training"]  # type: ignore[index]

    if smoke:
        nx, nt, kx, kt_ref = 32, 17, 2, 3
        n_ic, dt_wce, bs_wce, ft_epochs, bs_ft = 2, 1.0e-2, 2, 4, 2
        kt_ladder, p_ladder = (2, 3), (1, 2)
        regimes_4b = [("Int_eps0.08_sig0.15", 0.08, 0.15), ("Bnd_eps0.04_sig0.25", 0.04, 0.25)]
        regimes_4a = [("Int_eps0.08_sig0.12", 0.08, 0.12)]
        tau_map = {
            ("Int_eps0.08_sig0.15", "Q_st"): 1.0e-3,
            ("Int_eps0.08_sig0.15", "Q_T"): 1.5e-3,
            ("Bnd_eps0.04_sig0.25", "Q_st"): 1.0e-3,
            ("Bnd_eps0.04_sig0.25", "Q_T"): 1.5e-3,
        }
        tau_live_bnd_qt = 1.5e-3
    else:
        nx = int(tcfg["collocation_x"])  # type: ignore[index]
        nt = 64
        kx = int(wcfg["num_spatial_modes_Kx"])  # type: ignore[index]
        kt_ref = int(dcfg["reference_Kt"])  # type: ignore[index]
        n_ic, dt_wce, bs_wce, ft_epochs, bs_ft = 12, 4.0e-3, 4, 1500, 16
        kt_ladder, p_ladder = (3, 5), (1, 2)
        regimes_4b = [("Int_eps0.08_sig0.15", 0.08, 0.15), ("Bnd_eps0.04_sig0.25", 0.04, 0.25)]
        regimes_4a = [("Int_eps0.08_sig0.12", 0.08, 0.12), ("Bnd_eps0.08_sig0.25", 0.08, 0.25)]
        tau_map = {
            ("Int_eps0.08_sig0.15", "Q_st"): 1.0e-3,
            ("Int_eps0.08_sig0.15", "Q_T"): 1.5e-3,
            ("Bnd_eps0.04_sig0.25", "Q_st"): 1.0e-3,
            ("Bnd_eps0.04_sig0.25", "Q_T"): 1.5e-3,
        }
        tau_live_bnd_qt = 1.5e-3

    configs = [(kt_ladder[0], p_ladder[0]), (kt_ladder[1], p_ladder[0]),
               (kt_ladder[0], p_ladder[1]), (kt_ladder[1], p_ladder[1])]
    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)
    u0_all = _make_fixed_cpu_ics(n_ic, nx, device, seed=2027)

    idx_ref = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=2)
    tri_ref = WickTripleProduct(idx_ref).to(device)
    idx_kt7_p1 = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=1)
    tri_kt7_p1 = WickTripleProduct(idx_kt7_p1).to(device)
    idx_map = {c: MultiIndexSet(num_modes_k=kx * c[0], max_order_p=c[1]) for c in configs}
    tri_map = {c: WickTripleProduct(idx_map[c]).to(device) for c in configs}
    feats_map = {c: idx_map[c].features(device=device) for c in configs}
    orders_map = {c: idx_map[c].orders.to(device) for c in configs}

    models: Dict[tuple[int, int], torch.nn.Module] = {}
    for c in configs:
        mdl = _build_model_from_cfg(cfg_ac, feats_map[c].shape[-1], device, exact_mass_conservation=False, smoke=smoke)
        if not smoke:
            mdl.load_state_dict(torch.load(ckpt_dir / f"ac_Kt{c[0]}_P{c[1]}_seed42.pt", map_location=device))
        mdl.eval()
        models[c] = mdl

    out: Dict[str, object] = {
        "n_ic": n_ic, "nx": nx, "nt": nt, "dt": dt_wce,
        "audit_4b": {}, "audit_4a": {},
        "algorithm1_12ic_classical": {}, "algorithm1_12ic_surrogate": {},
        "live_online_algorithm1_bnd_qt": {},
    }

    hi_kt = kt_ladder[-1]
    all_regimes = [("audit_4b", regimes_4b), ("audit_4a", regimes_4a)]
    cache_4b_wce: Dict[str, Dict[tuple[int, int] | str, torch.Tensor]] = {}
    cache_4b_sur: Dict[str, Dict[tuple[int, int], torch.Tensor]] = {}
    cache_4b_res: Dict[str, Dict[tuple[int, int], torch.Tensor]] = {}
    cache_4b_lm: Dict[str, torch.Tensor] = {}

    for group_key, reg_list in all_regimes:
        for rname, ev, sv in reg_list:
            u_ref = _solve_wce_ac_batched(u0_all, ev, sv, idx_ref, tri_ref, kx, kt_ref, dt_wce, t_grid, bs_wce)
            lm_d = compute_top20_grad_mask(u_ref[:, 0])
            u_kt7_p1 = _solve_wce_ac_batched(u0_all, ev, sv, idx_kt7_p1, tri_kt7_p1, kx, kt_ref, dt_wce, t_grid, bs_wce)
            wce_nodes = {
                c: _solve_wce_ac_batched(u0_all, ev, sv, idx_map[c], tri_map[c], kx, c[0], dt_wce, t_grid, bs_wce)
                for c in configs
            }
            if group_key == "audit_4b":
                cache_4b_wce[rname] = {"ref": u_ref, "Kt7_P1": u_kt7_p1, **wce_nodes}
                cache_4b_lm[rname] = lm_d
                cache_4b_sur[rname] = {}
                cache_4b_res[rname] = {}

            q_ref = compute_qois(u_ref, t_grid, loc_mask=lm_d)
            q_kt7_p1 = compute_qois(u_kt7_p1, t_grid, loc_mask=lm_d)
            q_hi_kt_p2 = compute_qois(wce_nodes[(hi_kt, 2)], t_grid, loc_mask=lm_d)

            out[group_key][rname] = {}  # type: ignore[index]
            eval_cfgs = configs if group_key == "audit_4b" else [(hi_kt, 1), (kt_ladder[0], 2), (hi_kt, 2)]
            for c in eval_cfgs:
                cname = f"Kt{c[0]}_P{c[1]}"
                idx_c, tri_c = idx_map[c], tri_map[c]
                eps_d = torch.full((n_ic,), ev, device=device)
                sig_d = torch.full((n_ic,), sv, device=device)
                th_d = _normalize_ac_theta(eps_d, sig_d)
                with torch.no_grad():
                    u_hat = models[c](u0_all, th_d, x_grid, t_grid, feats_map[c], orders_map[c], sig_d, shift_t=None)["u"]
                derivs = compute_spectral_derivatives(u_hat, t_grid)
                res_act = compute_allencahn_wce_loss(
                    u=u_hat, u_t=derivs["u_t"], u_xx=derivs["u_xx"], u0_col=u0_all,
                    eps=eps_d, sigma=sig_d, x_grid=x_grid, t_grid=t_grid,
                    index_set=idx_c, triple_product=tri_c, num_modes_kx=kx, num_modes_kt=c[0],
                    active_order=c[1], use_triangular_stopgrad=False,
                )["residual"]
                if group_key == "audit_4b":
                    cache_4b_sur[rname][c] = u_hat
                    cache_4b_res[rname][c] = res_act

                u_act_ex = wce_nodes[c]
                q_hat = compute_qois(u_hat, t_grid, loc_mask=lm_d)
                q_ex = compute_qois(u_act_ex, t_grid, loc_mask=lm_d)
                out[group_key][rname][cname] = {}  # type: ignore[index]

                for qname in ("Q_st", "Q_T", "Q_loc"):
                    # Batch DWR in chunks of 4
                    dwr_chunks: List[Dict[str, object]] = []
                    ws_c: List[int] = []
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
                        ws_c.append(min(bs_wce, n_ic - s))
                    num_keys = [k for k, v in dwr_chunks[0].items() if isinstance(v, (int, float))]
                    dwr_avg = {k: float(np.average([float(dc[k]) for dc in dwr_chunks], weights=ws_c)) for k in num_keys}

                    dQ_nn = float((q_ex[qname] - q_hat[qname]).mean().item())
                    dQ_joint = float((q_ref[qname] - q_ex[qname]).mean().item())
                    if c[1] == 1:
                        dQ_kt_pure = float((q_kt7_p1[qname] - q_ex[qname]).mean().item())
                        dQ_p_pure = float((q_hi_kt_p2[qname] - q_ex[qname]).mean().item()) if c[0] == hi_kt else float("nan")
                    else:
                        dQ_kt_pure = dQ_joint
                        dQ_p_pure = 0.0
                    dQ_tot = float((q_ref[qname] - q_hat[qname]).mean().item())

                    i_kt = dwr_avg["eta_Kt_net"] / dQ_kt_pure if abs(dQ_kt_pure) > 1e-12 else float("nan")
                    i_p = (
                        dwr_avg["eta_P_net"] / dQ_p_pure
                        if (not math.isnan(dQ_p_pure) and abs(dQ_p_pure) > 1e-12)
                        else float("nan")
                    )
                    i_tot = dwr_avg["eta_total_net_v2"] / dQ_tot if abs(dQ_tot) > 1e-12 else float("nan")

                    # Per-IC neural effectivity diagnostics (eliminates cancellation mystery)
                    nn_stats = (
                        _compute_per_ic_ac_nn_stats(
                            u_hat, res_act, u_act_ex, u0_all, idx_c, idx_ref, tri_c, tri_ref,
                            kx, c[0], kt_ref, c[1], t_grid, ev, sv, qname, lm_d, dt_wce,
                        )
                        if (group_key == "audit_4b" and c in ((hi_kt, 1), (kt_ladder[0], 2), (hi_kt, 2)))
                        else {}
                    )

                    ip_cls = None
                    if c == (hi_kt, 1):
                        idx_h2 = MultiIndexSet(num_modes_k=kx * hi_kt, max_order_p=2)
                        tri_h2 = WickTripleProduct(idx_h2).to(device)
                        dc_p, ws_p = [], []
                        for s in range(0, n_ic, bs_wce):
                            sl = slice(s, s + bs_wce)
                            dp_i = estimate_3way_dwr_allencahn(
                                u_act=u_act_ex[sl], res_act=None, u0_col=u0_all[sl],
                                idx_act=idx_c, idx_ref=idx_h2, kx=kx, kt_act=hi_kt, kt_ref=hi_kt,
                                p_act=1, t_rec=t_grid, eps=ev, sigma=sv, qname=qname,
                                loc_mask=lm_d[sl], dt=dt_wce, triple_act=tri_c, triple_ref=tri_h2,
                            )
                            dc_p.append(float(dp_i["eta_P_net"]))  # type: ignore[arg-type]
                            ws_p.append(min(bs_wce, n_ic - s))
                        ip_cls = float(np.average(dc_p, weights=ws_p)) / dQ_p_pure if abs(dQ_p_pure) > 1e-12 else None

                    out[group_key][rname][cname][qname] = {  # type: ignore[index]
                        **dwr_avg,
                        "dQ_NN_true": dQ_nn,
                        "dQ_Kt_pure": dQ_kt_pure,
                        "dQ_P_pure": None if math.isnan(dQ_p_pure) else dQ_p_pure,
                        "dQ_total_true": dQ_tot,
                        "I_Kt_net": i_kt,
                        "I_P_net": None if math.isnan(i_p) else i_p,
                        "I_P_net_classical": ip_cls,
                        "I_total": i_tot,
                        "nn_per_ic": nn_stats,
                    }
                    if group_key == "audit_4b":
                        med_str = f"{nn_stats['I_NN_v2_per_ic_median_abs']:.3f}" if nn_stats else "-"
                        ip_str = "-" if math.isnan(i_p) else f"{i_p:.3f}"
                        ipc_str = "-" if ip_cls is None else f"{ip_cls:.3f}"
                        print(
                            f"[S6B {rname[:3]} {cname} {qname:5s} Nt={nt}] I_Kt={i_kt:.3f} "
                            f"I_P={ip_str}/{ipc_str} I_tot={i_tot:.3f} med|I_NN|={med_str}",
                            flush=True,
                        )

    # Programmatic Algorithm 1 with exact sum |eta_k| <= tau_qoi on ALL 12 ICs
    for rname, ev, sv in regimes_4b:
        out["algorithm1_12ic_classical"][rname] = {}  # type: ignore[index]
        out["algorithm1_12ic_surrogate"][rname] = {}  # type: ignore[index]
        cls_states = {c: cache_4b_wce[rname][c] for c in configs}
        sur_states = {c: cache_4b_sur[rname][c] for c in configs}
        sur_res = {c: cache_4b_res[rname][c] for c in configs}
        for qname in ("Q_st", "Q_T"):
            tau = tau_map[(rname, qname)]
            tr_cls = run_algorithm1_loop(
                states_by_node=dict(cls_states), u_ref=cache_4b_wce[rname]["ref"], idx_ref=idx_ref,
                u0_col=u0_all, eps=ev, sigma=sv, kx=kx, kt_ref=kt_ref, t_rec=t_grid,
                qname=qname, tau_qoi=tau, loc_mask=cache_4b_lm[rname], res_by_node=None,
                start_node=configs[0], kt_ladder=kt_ladder, p_ladder=p_ladder,
                max_iters=4, dt=dt_wce, triple_ref=tri_ref,
            )
            tr_sur = run_algorithm1_loop(
                states_by_node=dict(sur_states), u_ref=cache_4b_wce[rname]["ref"], idx_ref=idx_ref,
                u0_col=u0_all, eps=ev, sigma=sv, kx=kx, kt_ref=kt_ref, t_rec=t_grid,
                qname=qname, tau_qoi=tau, loc_mask=cache_4b_lm[rname], res_by_node=dict(sur_res),
                start_node=configs[0], kt_ladder=kt_ladder, p_ladder=p_ladder,
                max_iters=4, dt=dt_wce, triple_ref=tri_ref,
            )
            out["algorithm1_12ic_classical"][rname][qname] = tr_cls  # type: ignore[index]
            out["algorithm1_12ic_surrogate"][rname][qname] = tr_sur  # type: ignore[index]
            p_cls = " -> ".join(f"({s['node'][0]},{s['node'][1]}):{s['action']}" for s in tr_cls["trace"])  # type: ignore[index]
            p_sur = " -> ".join(f"({s['node'][0]},{s['node'][1]}):{s['action']}" for s in tr_sur["trace"])  # type: ignore[index]
            print(f"[S6B Alg1-12IC CLS {rname[:3]} {qname:4s}] {p_cls} conv={tr_cls['converged']}", flush=True)
            print(f"[S6B Alg1-12IC SUR {rname[:3]} {qname:4s}] {p_sur} conv={tr_sur['converged']}", flush=True)

    # Genuine LIVE online closed-loop Algorithm 1 trajectory on Bnd Q_T with neural fine-tuning
    r_bnd, ev_bnd, sv_bnd = regimes_4b[1]
    live_models = {c: copy.deepcopy(models[c]) for c in configs}
    live_states = dict(cache_4b_sur[r_bnd])
    live_res = dict(cache_4b_res[r_bnd])
    live_ft_logs: List[Dict[str, object]] = []
    ft_rounds = {"count": 0}
    max_ft_rounds = 2 if not smoke else 1

    # Training grid for live fine-tuning matches original Allen-Cahn training (Nt=32, Nx=64)
    nt_tr = 11 if smoke else int(tcfg["collocation_t"])  # type: ignore[index]
    t_tr = torch.linspace(0.0, 1.0, nt_tr, device=device)
    eps_bnd_d = torch.full((n_ic,), ev_bnd, device=device)
    sig_bnd_d = torch.full((n_ic,), sv_bnd, device=device)
    th_bnd_d = _normalize_ac_theta(eps_bnd_d, sig_bnd_d)

    def _on_refine_nn(node: tuple[int, int], step: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        if ft_rounds["count"] >= max_ft_rounds:
            return None
        ft_rounds["count"] += 1
        rnd = ft_rounds["count"]
        mdl = live_models[node]
        mdl.train()
        ema_ft = copy.deepcopy(mdl).eval()
        lr0 = 3.0e-4 / float(rnd)
        opt = torch.optim.Adam(mdl.parameters(), lr=lr0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(ft_epochs, 1), eta_min=lr0 * 0.1)
        gen = torch.Generator(device=device).manual_seed(9400 + rnd * 13)
        idx_c, tri_c = idx_map[node], tri_map[node]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0_ft = time.perf_counter()
        loss_last = float("nan")
        for ep in range(ft_epochs):
            # Pure in-distribution training sampler (zero test IC leakage)
            u0_b = sample_periodic_initial_conditions(bs_ft, x_grid, generator=gen)
            eps_b = torch.empty(bs_ft, device=device).uniform_(0.04, 0.12, generator=gen)
            sig_b = torch.empty(bs_ft, device=device).uniform_(0.05, 0.25, generator=gen)
            th_b = _normalize_ac_theta(eps_b, sig_b)
            u_b = mdl(u0_b, th_b, x_grid, t_tr, feats_map[node], orders_map[node], sig_b, shift_t=None)["u"]
            d_b = compute_spectral_derivatives(u_b, t_tr)
            losses = compute_allencahn_wce_loss(
                u=u_b, u_t=d_b["u_t"], u_xx=d_b["u_xx"], u0_col=u0_b,
                eps=eps_b, sigma=sig_b, x_grid=x_grid, t_grid=t_tr,
                index_set=idx_c, triple_product=tri_c, num_modes_kx=kx, num_modes_kt=node[0],
                active_order=node[1], lambda_ic=10.0, parseval_loss=True, causal_eps=1.0,
                order0_weight=10.0, order1_weight=2.0, order2_weight=1.0,
                use_triangular_stopgrad=True,
            )
            opt.zero_grad()
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
            sched.step()
            update_ema(ema_ft, mdl, decay=min(0.995, (1.0 + ep) / (10.0 + ep)))
            loss_last = float(losses["total"].item())
        if device.type == "cuda":
            torch.cuda.synchronize()
        ft_s = time.perf_counter() - t0_ft
        live_models[node] = ema_ft
        ema_ft.eval()
        with torch.no_grad():
            u_new = ema_ft(u0_all, th_bnd_d, x_grid, t_grid, feats_map[node], orders_map[node], sig_bnd_d, shift_t=None)["u"]
        d_new = compute_spectral_derivatives(u_new, t_grid)
        res_new = compute_allencahn_wce_loss(
            u=u_new, u_t=d_new["u_t"], u_xx=d_new["u_xx"], u0_col=u0_all,
            eps=eps_bnd_d, sigma=sig_bnd_d, x_grid=x_grid, t_grid=t_grid,
            index_set=idx_c, triple_product=tri_c, num_modes_kx=kx, num_modes_kt=node[0],
            active_order=node[1], use_triangular_stopgrad=False,
        )["residual"]
        live_ft_logs.append({"round": rnd, "node": list(node), "step": step, "epochs": ft_epochs, "lr0": lr0, "wall_s": ft_s, "last_loss": loss_last})
        print(f"[S6B LIVE-FT r{rnd} {node}] ep={ft_epochs} lr={lr0:.1e} loss={loss_last:.4e} wall={ft_s:.1f}s", flush=True)
        return u_new, res_new

    tr_live = run_algorithm1_loop(
        states_by_node=live_states, u_ref=cache_4b_wce[r_bnd]["ref"], idx_ref=idx_ref,
        u0_col=u0_all, eps=ev_bnd, sigma=sv_bnd, kx=kx, kt_ref=kt_ref, t_rec=t_grid,
        qname="Q_T", tau_qoi=tau_live_bnd_qt, loc_mask=cache_4b_lm[r_bnd], res_by_node=live_res,
        start_node=configs[0], kt_ladder=kt_ladder, p_ladder=p_ladder,
        max_iters=6, dt=dt_wce, triple_ref=tri_ref, on_refine_nn=_on_refine_nn,
    )
    out["live_online_algorithm1_bnd_qt"] = {"trajectory": tr_live, "fine_tune_logs": live_ft_logs}
    p_live = " -> ".join(f"({s['node'][0]},{s['node'][1]}):{s['action']}" for s in tr_live["trace"])  # type: ignore[index]
    print(f"[S6B LIVE-ALG1 Bnd Q_T] {p_live} conv={tr_live['converged']}", flush=True)
    return out


def run_part_s6c_table3b_and_quartic_dwr(
    cfg_b: Dict[str, object],
    cfg_ac: Dict[str, object],
    ckpt_dir: Path,
    device: torch.device,
    smoke: bool,
) -> Dict[str, object]:
    out: Dict[str, object] = {"burgers_table3b_full": {}, "ouu_quartic_dwr_60q": {}}

    # 1. Burgers Table 3 Part B full transparency (all 6 rows)
    wcfg_b = cfg_b["wce"]  # type: ignore[index]
    dcfg_b = cfg_b["dwr_refinement"]  # type: ignore[index]
    tcfg_b = cfg_b["training"]  # type: ignore[index]
    if smoke:
        nx, nt, kx, kt, kt_ref, p_ord, n_ic, dt_b = 32, 11, 2, 2, 3, 2, 2, 5.0e-3
    else:
        nx = int(tcfg_b["collocation_x"])  # type: ignore[index]
        nt = int(tcfg_b["collocation_t"])  # type: ignore[index]
        kx = int(wcfg_b["num_spatial_modes_Kx"])  # type: ignore[index]
        kt = int(wcfg_b["num_temporal_modes_Kt"])  # type: ignore[index]
        kt_ref = int(dcfg_b["reference_Kt"])  # type: ignore[index]
        p_ord = int(wcfg_b["chaos_order_P"])  # type: ignore[index]
        n_ic, dt_b = 12, 4.0e-3

    x_b = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_b = torch.linspace(0.0, 1.0, nt, device=device)
    # Match M4 Table 3 Part B generator device identically (exact reproducibility of Table 3B rows)
    u0_b = sample_periodic_initial_conditions(
        n_ic, x_b, num_harmonics=3, generator=torch.Generator(device=device).manual_seed(2026)
    )
    idx_b = MultiIndexSet(num_modes_k=kx * kt, max_order_p=p_ord)
    idx_b_ref = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=p_ord)
    tp_b = WickTripleProduct(idx_b).to(device)
    tp_b_ref = WickTripleProduct(idx_b_ref).to(device)
    f_b, o_b = idx_b.features(device=device), idx_b.orders.to(device)

    mdls_b = {}
    for sc in ("uniform", "signed_comp_energy"):
        m = _build_model_from_cfg(cfg_b, f_b.shape[-1], device, exact_mass_conservation=True, smoke=smoke)
        if not smoke:
            m.load_state_dict(torch.load(ckpt_dir / f"burgers_panelB_{sc}_seed42.pt", map_location=device))
        m.eval()
        mdls_b[sc] = m

    # Use same test seed as M4 so numbers match Table 3B identically (seed 42*... check M4 uses seed 9000+...; log exact seed)
    reg_b = [("Int_nu0.04_sig0.15", 0.04, 0.15), ("Bnd_nu0.02_sig0.20", 0.02, 0.20)]
    for rname, nu_v, sig_v in reg_b:
        u_ex = solve_classical_wce_burgers(u0_b, nu_v, sig_v, idx_b, tp_b, kx=kx, kt=kt, dt=dt_b, t_record=t_b)
        u_rf = solve_classical_wce_burgers(u0_b, nu_v, sig_v, idx_b_ref, tp_b_ref, kx=kx, kt=kt_ref, dt=dt_b, t_record=t_b)
        lm_b = compute_top20_grad_mask(u_rf[:, 0])
        q_ex = compute_qois(u_ex, t_b, loc_mask=lm_b)
        q_rf = compute_qois(u_rf, t_b, loc_mask=lm_b)
        nu_t = torch.full((n_ic,), nu_v, device=device)
        sig_t = torch.full((n_ic,), sig_v, device=device)
        th_b = torch.stack([(nu_t - 0.05) / 0.03, (sig_t - 0.125) / 0.075], dim=-1)
        out["burgers_table3b_full"][rname] = {}  # type: ignore[index]
        for sc, mdl in mdls_b.items():
            with torch.no_grad():
                u_hat = mdl(u0_b, th_b, x_b, t_b, f_b, o_b, sig_t, shift_t=None)["u"]
            d = compute_spectral_derivatives(u_hat, t_b)
            res = compute_burgers_wce_energy_loss(
                u=u_hat, u_t=d["u_t"], u_x=d["u_x"], u_xx=d["u_xx"], u0_col=u0_b,
                nu=nu_t, sigma=sig_t, x_grid=x_b, t_grid=t_b, index_set=idx_b,
                triple_product=tp_b, num_modes_kx=kx, num_modes_kt=kt, active_order=p_ord,
                lambda_eng=0.0, use_triangular_stopgrad=False,
            )["residual"]
            q_hat = compute_qois(u_hat, t_b, loc_mask=lm_b)
            out["burgers_table3b_full"][rname][sc] = {}  # type: ignore[index]
            for qname in ("Q_st", "Q_T", "Q_loc"):
                dwr = estimate_3way_dwr_burgers(
                    u_act=u_hat, res_act=res, u0_col=u0_b, idx_act=idx_b, idx_ref=idx_b_ref,
                    kx=kx, kt_act=kt, kt_ref=kt_ref, p_act=p_ord, t_rec=t_b,
                    nu=nu_v, sigma=sig_v, qname=qname, loc_mask=lm_b, dt=dt_b,
                    triple_act=tp_b, triple_ref=tp_b_ref,
                )
                dq_nn = float((q_ex[qname] - q_hat[qname]).mean().item())
                dq_kt = float((q_rf[qname] - q_ex[qname]).mean().item())
                dq_tot = float((q_rf[qname] - q_hat[qname]).mean().item())
                eta1 = float(dwr["eta_NN_adj"])  # type: ignore[arg-type]
                eta2 = float(dwr["eta_NN_net"])  # type: ignore[arg-type]
                i1 = eta1 / dq_nn if abs(dq_nn) > 1e-12 else float("nan")
                i2 = eta2 / dq_nn if abs(dq_nn) > 1e-12 else float("nan")
                rel_tot = abs(eta2 - dq_nn) / (abs(dq_tot) + 1e-12)
                out["burgers_table3b_full"][rname][sc][qname] = {  # type: ignore[index]
                    "eta_NN_v1": eta1, "eta_NN_v2": eta2, "eta_NN_hess": float(dwr["eta_NN_hess"]),  # type: ignore[arg-type]
                    "dQ_NN_true": dq_nn, "dQ_Kt_true": dq_kt, "dQ_tot_true": dq_tot,
                    "I_NN_v1": i1, "I_NN_v2": i2, "norm_err_over_tot": rel_tot,
                    "eta_Kt_net": float(dwr["eta_Kt_net"]),  # type: ignore[arg-type]
                    "rho_lin": float(dwr["rho_lin"]),  # type: ignore[arg-type]
                    "axis_v2": str(dwr["recommended_axis"]),
                }
                print(
                    f"[S6C T3B {rname[:3]} {sc[:6]} {qname:5s}] dQ_NN={dq_nn:+.3e} "
                    f"eta2={eta2:+.3e} I1={i1:.3f} I2={i2:.3f} |e|/tot={rel_tot:.3f}",
                    flush=True,
                )

    # 2. 60-query Allen-Cahn quartic-variance OUU risk DWR audit (linking Pillar 2 -> Pillar 3)
    wcfg_a = cfg_ac["wce"]  # type: ignore[index]
    tcfg_a = cfg_ac["training"]  # type: ignore[index]
    dcfg_a = cfg_ac["dwr_refinement"]  # type: ignore[index]
    eps_sd = 1.0e-12
    if smoke:
        nx_a, nt_a, kx_a, kt_p2, kt_r, dt_a, max_it = 32, 11, 2, 2, 3, 8.0e-3, 3
        betas, n_targets = [0.0, 0.5], 2
    else:
        nx_a = int(tcfg_a["collocation_x"])  # type: ignore[index]
        nt_a = int(tcfg_a["collocation_t"])  # type: ignore[index]
        kx_a = int(wcfg_a["num_spatial_modes_Kx"])  # type: ignore[index]
        kt_p2, kt_r, dt_a, max_it = 5, int(dcfg_a["reference_Kt"]), 4.0e-3, 25  # type: ignore[index]
        betas, n_targets = [0.0, 0.25, 0.5, 1.0, 2.0], 12

    x_a = torch.linspace(0.0, 1.0, nx_a + 1, device=device)[:-1]
    t_a = torch.linspace(0.0, 1.0, nt_a, device=device)
    t_last = t_a[-1:]
    idx_p2 = MultiIndexSet(num_modes_k=kx_a * kt_p2, max_order_p=2)
    tri_p2 = WickTripleProduct(idx_p2).to(device)
    idx_ar = MultiIndexSet(num_modes_k=kx_a * kt_r, max_order_p=2)
    tri_ar = WickTripleProduct(idx_ar).to(device)
    f_p2, o_p2 = idx_p2.features(device=device), idx_p2.orders.to(device)

    m_p2 = _build_model_from_cfg(cfg_ac, f_p2.shape[-1], device, exact_mass_conservation=False, smoke=smoke)
    if not smoke:
        m_p2.load_state_dict(torch.load(ckpt_dir / "ac_Kt5_P2_seed42.pt", map_location=device))
    m_p2.eval()

    c0_base, eps_ouu, sig_ouu = 0.90, 0.08, 0.22
    bounds = [(-0.5, 0.5), (-0.5, 0.5), (-0.25, 0.25)]
    a0_np = np.array([-0.15, 0.12, -0.05], dtype=np.float64)
    eps_t = torch.tensor([eps_ouu], device=device)
    sig_t = torch.tensor([sig_ouu], device=device)
    th_t = _normalize_ac_theta(eps_t, sig_t)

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

    def _u0_a(a_vec: torch.Tensor) -> torch.Tensor:
        return (
            c0_base
            + a_vec[0] * torch.cos(2.0 * math.pi * x_a)
            + a_vec[1] * torch.sin(2.0 * math.pi * x_a)
            + a_vec[2] * torch.cos(4.0 * math.pi * x_a)
        ).unsqueeze(0)

    def _risk_val(u_T_modes: torch.Tensor, tp: WickTripleProduct, beta: float, a_vec: torch.Tensor, u_tar: torch.Tensor) -> torch.Tensor:
        e_q1 = ((u_T_modes[0] - u_tar) ** 2).mean() + (u_T_modes[1:] ** 2).sum(dim=0).mean()
        y_modes = fast_wick_triple_product(u_T_modes.unsqueeze(0), u_T_modes.unsqueeze(0), tp)[0].mean(dim=-1)
        var_q2 = y_modes[1:].pow(2).sum()
        return e_q1 + beta * torch.sqrt(var_q2 + eps_sd) + 0.02 * (a_vec ** 2).sum()

    rows_dwr: List[Dict[str, float]] = []
    for t_idx, a_tar_l in enumerate(a_targets):
        with torch.no_grad():
            u_tar = solve_classical_wce_allencahn(
                _u0_a(torch.tensor(a_tar_l, device=device)), eps=eps_ouu, sigma=sig_ouu,
                index_set=idx_ar, triple_product=tri_ar, kx=kx_a, kt=kt_r, dt=dt_a, t_record=t_last,
            )[0, 0, :, 0].detach()
        for beta in betas:
            def _s_vg(a_np: np.ndarray, _ut=u_tar, _b=beta) -> tuple[float, np.ndarray]:
                a_t = torch.tensor(a_np, dtype=torch.float32, device=device, requires_grad=True)
                up = m_p2(_u0_a(a_t), th_t, x_a, t_last, f_p2, o_p2, sig_t, shift_t=None)["u"][0, :, :, 0]
                ro = _risk_val(up, tri_p2, _b, a_t, _ut)
                ro.backward()
                return float(ro.item()), a_t.grad.detach().cpu().numpy().astype(np.float64)

            res_s = minimize(_s_vg, a0_np, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": max_it})
            a_opt_t = torch.tensor(res_s.x, dtype=torch.float32, device=device)
            u0_opt = _u0_a(a_opt_t)
            with torch.no_grad():
                u_sur_full = m_p2(u0_opt, th_t, x_a, t_a, f_p2, o_p2, sig_t, shift_t=None)["u"]
                u_w52_T = solve_classical_wce_allencahn(
                    u0_opt, eps=eps_ouu, sigma=sig_ouu, index_set=idx_p2, triple_product=tri_p2,
                    kx=kx_a, kt=kt_p2, dt=dt_a, t_record=t_last,
                )[0, :, :, 0]
                r_sur = float(_risk_val(u_sur_full[0, :, :, -1], tri_p2, beta, a_opt_t, u_tar).item())
                r_w52 = float(_risk_val(u_w52_T, tri_p2, beta, a_opt_t, u_tar).item())
            d_sur = compute_spectral_derivatives(u_sur_full, t_a)
            res_sur = compute_allencahn_wce_loss(
                u=u_sur_full, u_t=d_sur["u_t"], u_xx=d_sur["u_xx"], u0_col=u0_opt,
                eps=eps_t, sigma=sig_t, x_grid=x_a, t_grid=t_a, index_set=idx_p2,
                triple_product=tri_p2, num_modes_kx=kx_a, num_modes_kt=kt_p2, active_order=2,
                use_triangular_stopgrad=False,
            )["residual"]
            dwr_r = estimate_ouu_risk_dwr_allencahn(
                u_act=u_sur_full, res_act=res_sur, u0_col=u0_opt, u_tar=u_tar,
                idx_act=idx_p2, kx=kx_a, kt_act=kt_p2, t_rec=t_a,
                eps=eps_ouu, sigma=sig_ouu, beta_risk=beta, triple_act=tri_p2, dt=dt_a,
            )
            eta_r = float(dwr_r["eta_risk_NN"].item())
            gap_true = r_w52 - r_sur
            eff = eta_r / gap_true if abs(gap_true) > 1e-8 else float("nan")
            rows_dwr.append({
                "target_idx": t_idx, "beta": beta, "r_sur": r_sur, "r_w52": r_w52,
                "gap_true": gap_true, "eta_risk_NN": eta_r, "eff_I_R": eff,
                "sign_match": 1.0 if (eta_r * gap_true >= 0.0) else 0.0,
            })

    gaps = np.array([r["gap_true"] for r in rows_dwr])
    etas = np.array([r["eta_risk_NN"] for r in rows_dwr])
    effs = np.array([r["eff_I_R"] for r in rows_dwr if math.isfinite(r["eff_I_R"])])
    sign_rate = float(np.mean([r["sign_match"] for r in rows_dwr]))
    rel_err = float(np.mean(np.abs(etas - gaps)) / (np.mean(np.abs(gaps)) + 1e-12))
    corr = float(np.corrcoef(etas, gaps)[0, 1]) if len(gaps) > 2 else float("nan")
    summary_r = {
        "n_queries": len(rows_dwr),
        "sign_agreement": sign_rate,
        "pearson_corr": corr,
        "mean_abs_gap": float(np.mean(np.abs(gaps))),
        "mean_abs_eta": float(np.mean(np.abs(etas))),
        "rel_error_mean_abs": rel_err,
        "eff_median": float(np.median(effs)) if effs.size else float("nan"),
        "eff_q25": float(np.quantile(effs, 0.25)) if effs.size else float("nan"),
        "eff_q75": float(np.quantile(effs, 0.75)) if effs.size else float("nan"),
        "eff_mean": float(np.mean(effs)) if effs.size else float("nan"),
    }
    print(
        f"[S6C Quartic-DWR {len(rows_dwr)}q] sign={sign_rate:.3f} corr={corr:.3f} "
        f"eff_med={summary_r['eff_median']:.3f} IQR=[{summary_r['eff_q25']:.3f}, {summary_r['eff_q75']:.3f}] "
        f"rel_err={rel_err:.3f}",
        flush=True,
    )
    out["ouu_quartic_dwr_60q"] = {"summary": summary_r, "queries": rows_dwr}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run S6 strengthening GPU suite.")
    parser.add_argument("--smoke", action="store_true", help="Run tiny CPU smoke verification.")
    parser.add_argument("--ckpt-dir", type=str, default="results/kaggle_m4_download/results/kaggle_m4")
    parser.add_argument("--out-dir", type=str, default="results/s6_strengthening")
    args = parser.parse_args()

    device = torch.device("cpu" if args.smoke else ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg_b = _load_yaml(ROOT / "configs/burgers_adaptive.yaml")
    cfg_ac = _load_yaml(ROOT / "configs/allencahn_enriched.yaml")
    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"=== S6 Strengthening Suite | device={device} | smoke={args.smoke} ===", flush=True)
    res_a = run_part_s6a_burgers_2d(device=device, smoke=args.smoke)
    res_b = run_part_s6b_allencahn_nt64_and_live_alg1(cfg_ac=cfg_ac, ckpt_dir=ckpt_dir, device=device, smoke=args.smoke)
    res_c = run_part_s6c_table3b_and_quartic_dwr(cfg_b=cfg_b, cfg_ac=cfg_ac, ckpt_dir=ckpt_dir, device=device, smoke=args.smoke)

    summary = {
        "device": str(device),
        "smoke": args.smoke,
        "total_wall_s": time.perf_counter() - t0,
        "part_s6a_burgers_2d": res_a,
        "part_s6b_allencahn_nt64_and_live_alg1": res_b,
        "part_s6c_table3b_and_quartic_dwr": res_c,
    }
    out_path = out_dir / "summary_s6_strengthening.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"=== Saved {out_path} ({summary['total_wall_s']:.1f} s) ===", flush=True)


if __name__ == "__main__":
    main()
