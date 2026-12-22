"""Milestone S14 (v31): De-Confounded Cubic-Flux Modified Burgers Ablation & DWR.

Eliminates the 3-way confound in v30 Table 5 (IC-Peclet gate + lambda_eng + signed vs unsigned)
by running the exact apples-to-apples matched pairs across 3 seeds (42, 43, 44) in ONE session:
  1. ``prop1_sat``: fixed c_comp=2.0, lambda_eng=0.0, Eq. (14) rational saturation
     (exact partner to ``unsigned_flux_sat``).
  2. ``unsigned_flux_sat``: fixed c_comp=2.0, lambda_eng=0.0, Eq. (14) rational saturation
     (re-run in same session to obtain 3-seed DWR checkpoints + cross-check S12).
  3. ``unsigned_flux_ic_pe_sat_energy``: IC-anchored Peclet gate + lambda_eng=0.5 + Eq. (14)
     (exact partner to S12 ``prop1_sat_energy``).

Also reports separate classical WCE solve times for (3,2), (3,1), and (5,2), plus 3-seed DWR
on all three schemes (filling the missing ``unsigned_flux_sat`` DWR row from S12).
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

from experiments.run_s12_cubic_flux_gpu import (
    _agg,
    _build_model,
    _eval_fields_and_lobes,
    _eval_vs_mc,
    _normalize_theta,
    _set_seed,
    _solve_batched_wce,
    _update_ema,
)
from src.diagnostics.dwr_cubic_flux import (
    compute_top20_grad_mask,
    estimate_3way_dwr_cubic_flux,
    solve_mc_cubic_flux,
)
from src.diagnostics.dwr_wce import compute_qois
from src.training.burgers_energy_loss import compute_spectral_derivatives
from src.training.cubic_flux_loss import (
    compute_cubic_flux_wce_loss,
    sample_sign_changing_periodic_ics,
)
from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import WickTripleProduct


def main() -> None:
    parser = argparse.ArgumentParser(description="S14 De-Confounded Cubic-Flux GPU Suite")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", type=str, default="results/s14_cubic_deconfound")
    parser.add_argument("--config", type=str, default="configs/burgers_adaptive.yaml")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with Path(args.config).open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    device = torch.device("cpu" if args.smoke else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[S14] device={device}, smoke={args.smoke}, out_dir={out_dir}", flush=True)

    if args.smoke:
        nx, nt, kx, kt_act, kt_ref = 32, 17, 2, 2, 3
        epochs, bs_train, bs_wce, n_ic = 4, 2, 2, 2
        dt_wce, n_mc, mc_chunk = 5.0e-3, 128, 64
        seeds = [42]
        schemes = ["prop1_sat", "unsigned_flux_sat", "unsigned_flux_ic_pe_sat_energy"]
    else:
        nx, nt, kx, kt_act, kt_ref = 64, 32, 3, 3, 5
        epochs, bs_train, bs_wce, n_ic = 3000, 16, 4, 12
        dt_wce, n_mc, mc_chunk = 1.0e-3, 4000, 1000
        seeds = [42, 43, 44]
        schemes = ["prop1_sat", "unsigned_flux_sat", "unsigned_flux_ic_pe_sat_energy"]

    nu_range = (0.015, 0.05)
    sig_range = (0.05, 0.20)
    regimes = [
        ("Int_nu0.030_sig0.15", 0.030, 0.15),
        ("Bnd_nu0.015_sig0.20", 0.015, 0.20),
    ]

    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)
    x_cpu = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    u0_test = sample_sign_changing_periodic_ics(
        n_ic, x_cpu, generator=torch.Generator().manual_seed(3031)
    ).to(device)

    idx_act = MultiIndexSet(num_modes_k=kx * kt_act, max_order_p=2)
    tri_act = WickTripleProduct(idx_act).to(device)
    idx_p1 = MultiIndexSet(num_modes_k=kx * kt_act, max_order_p=1)
    tri_p1 = WickTripleProduct(idx_p1).to(device)
    idx_ref = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=2)
    tri_ref = WickTripleProduct(idx_ref).to(device)
    feats_act = idx_act.features(device=device)
    orders_act = idx_act.orders.to(device)

    wce_act: Dict[str, torch.Tensor] = {}
    wce_ref: Dict[str, torch.Tensor] = {}
    mc_truth: Dict[str, List[Dict[str, torch.Tensor]]] = {}
    loc_masks: Dict[str, torch.Tensor] = {}
    wce_times: Dict[str, Dict[str, float]] = {}

    for rname, nu_v, sig_v in regimes:
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        ua = _solve_batched_wce(u0_test, nu_v, sig_v, idx_act, tri_act, None, 2, kx, kt_act, dt_wce, t_grid, bs_wce)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_act = time.perf_counter() - t0

        t0 = time.perf_counter()
        _up1 = _solve_batched_wce(u0_test, nu_v, sig_v, idx_p1, tri_p1, None, 2, kx, kt_act, dt_wce, t_grid, bs_wce)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_p1 = time.perf_counter() - t0

        t0 = time.perf_counter()
        ur = _solve_batched_wce(u0_test, nu_v, sig_v, idx_ref, tri_ref, None, 2, kx, kt_ref, dt_wce, t_grid, bs_wce)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_ref = time.perf_counter() - t0

        lm = compute_top20_grad_mask(ur[:, 0])
        wce_act[rname], wce_ref[rname], loc_masks[rname] = ua, ur, lm
        wce_times[rname] = {
            "wce_3_2_s": float(t_act),
            "wce_3_1_s": float(t_p1),
            "wce_5_2_s": float(t_ref),
            "wce_3_2_per_ic_s": float(t_act / n_ic),
            "wce_5_2_per_ic_s": float(t_ref / n_ic),
        }
        mc_truth[rname] = [
            solve_mc_cubic_flux(
                u0_test[i], nu=nu_v, sigma=sig_v, n_mc=n_mc, kx=kx,
                dt=dt_wce, seed=5000 + i, t_record=t_grid, batch_chunk=mc_chunk,
                loc_mask=lm[i],
            )
            for i in range(n_ic)
        ]
        print(
            f"[S14 Truth {rname}] WCE(3,2)={t_act:.2f}s WCE(3,1)={t_p1:.2f}s WCE(5,2)={t_ref:.2f}s",
            flush=True,
        )

    results_a: Dict[str, object] = {"seeds": seeds, "schemes": {}}
    saved_models: Dict[tuple[str, int], torch.nn.Module] = {}

    agg_keys = [
        "e_mean", "e_var", "e_var_pos_lobe", "e_var_neg_lobe", "B_norm", "f_rad",
        "err_Q_st", "err_Q_T", "err_Q_loc", "e_var_vs_ref", "err_Q_st_vs_ref",
        "err_Q_T_vs_ref", "e_mean_mc", "e_var_mc", "err_Q_st_mc", "err_Q_T_mc", "err_Q_loc_mc",
    ]

    for scheme in schemes:
        per_seed: Dict[str, List[Dict[str, float]]] = {rname: [] for rname, _, _ in regimes}
        train_times: List[float] = []
        lambda_eng = 0.5 if scheme == "unsigned_flux_ic_pe_sat_energy" else 0.0

        for seed in seeds:
            _set_seed(seed)
            gen_tr = torch.Generator(device=device).manual_seed(seed * 100 + 1)
            model = _build_model(cfg, feats_act.shape[-1], device, smoke=args.smoke)
            ema_model = copy.deepcopy(model)
            opt = torch.optim.Adam(model.parameters(), lr=1.0e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=5.0e-5)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for ep in range(epochs):
                model.train()
                opt.zero_grad(set_to_none=True)
                u0_b = sample_sign_changing_periodic_ics(bs_train, x_grid, generator=gen_tr)
                nu_b = nu_range[0] + (nu_range[1] - nu_range[0]) * torch.rand(bs_train, device=device, generator=gen_tr)
                sig_b = sig_range[0] + (sig_range[1] - sig_range[0]) * torch.rand(bs_train, device=device, generator=gen_tr)
                th_b = _normalize_theta(nu_b, sig_b, nu_range, sig_range)

                u_p = model(u0_b, th_b, x_grid, t_grid, feats_act, orders_act, sig_b, shift_t=None)["u"]
                derivs = compute_spectral_derivatives(u_p, t_grid)
                loss_d = compute_cubic_flux_wce_loss(
                    u=u_p, u_t=derivs["u_t"], u_x=derivs["u_x"], u_xx=derivs["u_xx"],
                    u0_col=u0_b, nu=nu_b, sigma=sig_b, x_grid=x_grid, t_grid=t_grid,
                    index_set=idx_act, triple_product=tri_act,
                    num_modes_kx=kx, num_modes_kt=kt_act, active_order=2,
                    collocation_scheme=scheme, c_comp=2.0, lambda_eng=lambda_eng,
                    lambda_ic=10.0, parseval_loss=True, causal_eps=1.0,
                    order0_weight=10.0, order1_weight=2.0, order2_weight=1.0,
                    use_triangular_stopgrad=True, weight_mode0=False, dealias_half=True,
                )
                loss_d["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                ema_decay = min(0.999, (1.0 + ep) / (10.0 + ep))
                _update_ema(ema_model, model, ema_decay)

            if device.type == "cuda":
                torch.cuda.synchronize()
            tr_s = time.perf_counter() - t0
            train_times.append(tr_s)
            ema_model.eval()
            saved_models[(scheme, seed)] = ema_model

            for rname, nu_v, sig_v in regimes:
                nu_t = torch.full((n_ic,), nu_v, device=device)
                sig_t = torch.full((n_ic,), sig_v, device=device)
                th_t = _normalize_theta(nu_t, sig_t, nu_range, sig_range)
                with torch.no_grad():
                    u_hat = ema_model(u0_test, th_t, x_grid, t_grid, feats_act, orders_act, sig_t, shift_t=None)["u"]
                m_act = _eval_fields_and_lobes(u_hat, wce_act[rname], t_grid, loc_masks[rname])
                m_ref = _eval_fields_and_lobes(u_hat, wce_ref[rname], t_grid, loc_masks[rname])
                m_mc = _eval_vs_mc(u_hat, mc_truth[rname], t_grid, loc_masks[rname])
                row = {
                    "seed": float(seed),
                    "train_s": float(tr_s),
                    **m_act,
                    "e_var_vs_ref": m_ref["e_var"],
                    "err_Q_st_vs_ref": m_ref["err_Q_st"],
                    "err_Q_T_vs_ref": m_ref["err_Q_T"],
                    **m_mc,
                }
                per_seed[rname].append(row)
                print(
                    f"[S14-A {scheme:30s} s{seed} {rname[:3]}] t={tr_s:.1f}s "
                    f"em={row['e_mean']:.4f} ev={row['e_var']:.4f} "
                    f"(pos={row['e_var_pos_lobe']:.4f} neg={row['e_var_neg_lobe']:.4f}) "
                    f"B={row['B_norm']:+.4f} QT_mc={row['err_Q_T_mc']:.4f}",
                    flush=True,
                )

        results_a["schemes"][scheme] = {  # type: ignore[index]
            "lambda_eng": lambda_eng,
            "ic_peclet_gated": scheme == "unsigned_flux_ic_pe_sat_energy",
            "train_s_mean": float(statistics.mean(train_times)),
            "train_s_std": 0.0 if len(train_times) <= 1 else float(statistics.stdev(train_times)),
            "regimes": {
                rname: {
                    "per_seed": per_seed[rname],
                    "summary": {k: _agg(per_seed[rname], k) for k in agg_keys},
                }
                for rname, _, _ in regimes
            },
        }

    # Trained-surrogate 3-seed DWR audit on all 3 de-confounded schemes
    results_b: Dict[str, object] = {"trained_surrogates": {}}
    for scheme in schemes:
        results_b["trained_surrogates"][scheme] = {}  # type: ignore[index]
        for rname, nu_v, sig_v in regimes:
            lm = loc_masks[rname]
            nu_t = torch.full((n_ic,), nu_v, device=device)
            sig_t = torch.full((n_ic,), sig_v, device=device)
            th_t = _normalize_theta(nu_t, sig_t, nu_range, sig_range)
            q_ex = compute_qois(wce_act[rname], t_grid, lm)
            q_ref = compute_qois(wce_ref[rname], t_grid, lm)
            rows_q: Dict[str, List[Dict[str, float]]] = {q: [] for q in ("Q_st", "Q_T", "Q_loc")}
            for seed in seeds:
                mdl = saved_models[(scheme, seed)]
                with torch.no_grad():
                    u_hat = mdl(u0_test, th_t, x_grid, t_grid, feats_act, orders_act, sig_t, shift_t=None)["u"]
                derivs = compute_spectral_derivatives(u_hat, t_grid)
                res_act = compute_cubic_flux_wce_loss(
                    u=u_hat, u_t=derivs["u_t"], u_x=derivs["u_x"], u_xx=derivs["u_xx"],
                    u0_col=u0_test, nu=nu_t, sigma=sig_t, x_grid=x_grid, t_grid=t_grid,
                    index_set=idx_act, triple_product=tri_act,
                    num_modes_kx=kx, num_modes_kt=kt_act, active_order=2,
                    collocation_scheme="uniform", lambda_eng=0.0, use_triangular_stopgrad=False,
                    dealias_half=True,
                )["residual"]
                q_hat = compute_qois(u_hat, t_grid, lm)
                for qname in ("Q_st", "Q_T", "Q_loc"):
                    dq_nn_ic = q_ex[qname] - q_hat[qname]
                    dq_kt_true = float((q_ref[qname] - q_ex[qname]).mean().item())
                    dwr_c = []
                    eta_nn2_ic_l = []
                    ws = []
                    for s in range(0, n_ic, bs_wce):
                        sl = slice(s, s + bs_wce)
                        dc = estimate_3way_dwr_cubic_flux(
                            u_act=u_hat[sl], res_act=res_act[sl], u0_col=u0_test[sl],
                            idx_act=idx_act, idx_ref=idx_ref, kx=kx, kt_act=kt_act, kt_ref=kt_ref, p_act=2,
                            t_rec=t_grid, nu=nu_v, sigma=sig_v, qname=qname, loc_mask=lm[sl],
                            dt=dt_wce, triple_act=tri_act, triple_ref=tri_ref,
                        )
                        dwr_c.append(dc)
                        eta_nn2_ic_l.append(dc["eta_NN_net_ic"])
                        ws.append(min(bs_wce, n_ic - s))
                    eta_nn1 = float(np.average([float(d["eta_NN_adj"]) for d in dwr_c], weights=ws))
                    eta_nn2 = float(np.average([float(d["eta_NN_net"]) for d in dwr_c], weights=ws))
                    eta_kt = float(np.average([float(d["eta_Kt_net"]) for d in dwr_c], weights=ws))
                    dq_nn_m = float(dq_nn_ic.mean().item())
                    e2_arr = torch.cat(eta_nn2_ic_l).cpu().numpy()
                    dq_arr = dq_nn_ic.cpu().numpy()
                    valid = np.abs(dq_arr) > 1e-10
                    med_abs_i2 = float(np.median(np.abs(e2_arr[valid]) / np.abs(dq_arr[valid]))) if valid.any() else float("nan")
                    sign_ag = float(np.mean(np.sign(e2_arr[valid]) == np.sign(dq_arr[valid]))) if valid.any() else float("nan")
                    true_axis = "NN" if abs(dq_nn_m) >= abs(dq_kt_true) else "Kt"
                    pred2 = "NN" if abs(eta_nn2) >= abs(eta_kt) else "Kt"
                    rows_q[qname].append({
                        "seed": float(seed),
                        "I_NN_1": eta_nn1 / dq_nn_m if abs(dq_nn_m) > 1e-12 else float("nan"),
                        "I_NN_2": eta_nn2 / dq_nn_m if abs(dq_nn_m) > 1e-12 else float("nan"),
                        "I_Kt": eta_kt / dq_kt_true if abs(dq_kt_true) > 1e-12 else float("nan"),
                        "med_abs_I_NN_2": med_abs_i2,
                        "sign_agree_ic": sign_ag,
                        "axis_ok_2": 1.0 if pred2 == true_axis else 0.0,
                    })
            results_b["trained_surrogates"][scheme][rname] = {  # type: ignore[index]
                q: {
                    "per_seed": rows_q[q],
                    "summary": {
                        k: _agg(rows_q[q], k)
                        for k in ("I_NN_1", "I_NN_2", "med_abs_I_NN_2", "I_Kt", "sign_agree_ic", "axis_ok_2")
                    },
                }
                for q in ("Q_st", "Q_T", "Q_loc")
            }

    summary = {
        "experiment": "S14 de-confounded cubic-flux modified Burgers (v31)",
        "device": str(device),
        "smoke": args.smoke,
        "nx": nx, "nt": nt, "kx": kx, "kt_act": kt_act, "kt_ref": kt_ref,
        "epochs": epochs, "seeds": seeds, "n_ic": n_ic, "n_mc": n_mc,
        "wce_solve_times": wce_times,
        "part_s14a_ablation": results_a,
        "part_s14b_dwr": results_b,
    }
    out_json = out_dir / "summary_s14_cubic_deconfound.json"
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[S14] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
