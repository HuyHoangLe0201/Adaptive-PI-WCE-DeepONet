"""Milestone S16 (v31): Eliminate Remaining Single-Seed Leaks & Run Genuine Live Algorithm 1.

Parts:
  - S16-A: 3-seed (42, 43, 44) 1D Burgers Panel B DWR (Table 6 Part B upgrade from seed 42),
           plus 3-seed 4000-MC surrogate validation and 3-seed OOD IC generalization check
           (K_IC_4, K_IC_5, Gaussian_Bump).
  - S16-B: 3-seed (42, 43, 44) 1D Allen-Cahn (3,2) surrogate DWR (Table 7 Part B upgrade from seed 42,
           matching S13 Nx=Nt=64, Int (0.08, 0.15), Bnd (0.04, 0.25)).
  - S16-C: Genuine LIVE closed-loop Algorithm 1 on 1D Allen-Cahn Bnd Q_T with tight tau_qoi=3.0e-4
           so `_on_refine_nn` genuinely triggers live neural fine-tuning (non-empty `fine_tune_logs`!)
           with cumulative wall-clock time tracking.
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

from experiments.run_milestone2_burgers_gpu import (
    evaluate_model_regime,
    normalize_burgers_theta,
    train_single_run as train_burgers_run,
    update_ema,
)
from experiments.run_s13_multiseed_ouu_dwr_gpu import (
    _eval_per_ic_nn_eff,
    _normalize_ac_theta,
    _solve_wce_ac_batched,
    _train_ac_model,
)
from experiments.run_s5_strengthening_gpu import (
    _eval_pred_vs_ref,
    _make_fixed_cpu_ics,
    _make_gaussian_bump_ics,
    solve_mc_burgers,
)
from src.diagnostics import (
    compute_qois,
    compute_top20_grad_mask,
    estimate_3way_dwr_allencahn,
    estimate_3way_dwr_burgers,
    sample_periodic_initial_conditions,
    solve_classical_wce_burgers,
)
from src.diagnostics.dwr_allencahn import run_algorithm1_loop
from src.training.allencahn_adaptive_loss import compute_allencahn_wce_loss
from src.training.burgers_energy_loss import compute_burgers_wce_energy_loss, compute_spectral_derivatives
from src.wce import MultiIndexSet, WickTripleProduct


def _agg(vals: List[float]) -> Dict[str, float]:
    clean = [float(v) for v in vals if math.isfinite(float(v))]
    if not clean:
        return {"mean": float("nan"), "std": float("nan")}
    return {
        "mean": float(statistics.mean(clean)),
        "std": 0.0 if len(clean) <= 1 else float(statistics.stdev(clean)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="S16 3-Seed Burgers DWR, AC (3,2) DWR, and Live Alg 1")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", type=str, default="results/s16_multiseed_dwr_alg1")
    parser.add_argument("--config-ac", type=str, default="configs/allencahn_enriched.yaml")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with Path(args.config_ac).open("r", encoding="utf-8") as fh:
        cfg_ac = yaml.safe_load(fh)

    device = torch.device("cpu" if args.smoke else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[S16] device={device}, smoke={args.smoke}", flush=True)

    if args.smoke:
        seeds = [42]
        nx_b, nt_b, kx_b, kt_b, kt_b_ref = 32, 11, 2, 2, 3
        ep_b, bs_b, n_ic_b, dt_b, n_mc_b, mc_chunk = 4, 4, 2, 5.0e-3, 128, 64
        hidden_b, r_b, rl_b = (32, 32), 32, 16
        nx_ac, nt_ac, kx_ac, kt_ac_3, kt_ac_5, kt_ac_ref = 32, 17, 2, 2, 2, 3
        n_ic_ac, bs_wce_ac, dt_ac, ft_epochs, bs_ft = 2, 2, 1.0e-2, 4, 2
    else:
        seeds = [42, 43, 44]
        nx_b, nt_b, kx_b, kt_b, kt_b_ref = 64, 32, 3, 5, 7
        ep_b, bs_b, n_ic_b, dt_b, n_mc_b, mc_chunk = 2000, 16, 12, 2.0e-3, 4000, 1000
        hidden_b, r_b, rl_b = (256, 256, 256), 256, 128
        nx_ac, nt_ac, kx_ac, kt_ac_3, kt_ac_5, kt_ac_ref = 64, 64, 3, 3, 5, 7
        n_ic_ac, bs_wce_ac, dt_ac, ft_epochs, bs_ft = 12, 4, 4.0e-3, 600, 16

    # ===== Part S16-A: 3-Seed 1D Burgers Panel B DWR + 4000-MC + OOD IC =====
    x_b = torch.linspace(0.0, 1.0, nx_b + 1, device=device)[:-1]
    t_b = torch.linspace(0.0, 1.0, nt_b, device=device)
    idx_b = MultiIndexSet(num_modes_k=kx_b * kt_b, max_order_p=2)
    tp_b = WickTripleProduct(idx_b).to(device)
    idx_b_ref = MultiIndexSet(num_modes_k=kx_b * kt_b_ref, max_order_p=2)
    tp_b_ref = WickTripleProduct(idx_b_ref).to(device)
    feats_b, orders_b = idx_b.features(device=device), idx_b.orders.to(device)
    u0_b_test = sample_periodic_initial_conditions(
        n_ic_b, x_b, generator=torch.Generator(device=device).manual_seed(2026)
    )
    regimes_b = [("ID_nu0.04_sig0.15", 0.04, 0.15), ("OOD_nu0.02_sig0.20", 0.02, 0.20)]

    # Precompute Burgers classical WCE and MC truth
    wce_b_act, wce_b_ref, lm_b, mc_b = {}, {}, {}, {}
    for rname, nu_v, sig_v in regimes_b:
        wce_b_act[rname] = solve_classical_wce_burgers(
            u0_b_test, nu=nu_v, sigma=sig_v, index_set=idx_b, triple_product=tp_b,
            kx=kx_b, kt=kt_b, dt=dt_b, t_record=t_b,
        )
        wce_b_ref[rname] = solve_classical_wce_burgers(
            u0_b_test, nu=nu_v, sigma=sig_v, index_set=idx_b_ref, triple_product=tp_b_ref,
            kx=kx_b, kt=kt_b_ref, dt=dt_b, t_record=t_b,
        )
        lm_b[rname] = compute_top20_grad_mask(wce_b_ref[rname][:, 0])
        m_list, v_list, q_lists = [], [], {k: [] for k in ("Q_st", "Q_T", "Q_loc")}
        for i in range(n_ic_b):
            mc_i = solve_mc_burgers(
                u0_b_test[i], nu=nu_v, sigma=sig_v, n_mc=n_mc_b, kx=kx_b,
                dt=dt_b, t_max=1.0, seed=9000 + i * 17, t_record=t_b,
                batch_chunk=mc_chunk, loc_mask=lm_b[rname][i],
            )
            m_list.append(mc_i["u_mean"])
            v_list.append(mc_i["u_var"])
            for qk in ("Q_st", "Q_T", "Q_loc"):
                q_lists[qk].append(float(mc_i[qk].item()))
        mc_b[rname] = {
            "mean": torch.stack(m_list, dim=0),
            "var": torch.stack(v_list, dim=0),
            "q": {qk: torch.tensor(q_lists[qk], device=device) for qk in ("Q_st", "Q_T", "Q_loc")},
        }

    b_models: Dict[tuple[str, int], torch.nn.Module] = {}
    b_train_s: Dict[str, List[float]] = {"uniform": [], "signed_comp_energy": []}
    for sc in ("uniform", "signed_comp_energy"):
        for s in seeds:
            mdl, tr_s = train_burgers_run(
                scheme=sc, seed=s, device=device, nx=nx_b, nt=nt_b, kx=kx_b, kt=kt_b, p_ord=2,
                epochs=ep_b, batch_size=bs_b, lr=1.0e-3, c_comp=2.0, lambda_eng=0.5,
                hidden=hidden_b, latent_r=r_b, latent_low=rl_b,
                idx_set=idx_b, triple_product=tp_b, x_grid=x_b, t_grid=t_b,
                weight_mode0=False,
            )
            b_models[(sc, s)] = mdl
            b_train_s[sc].append(tr_s)
            print(f"[S16-A Train {sc:18s} s{s}] {tr_s:.1f}s", flush=True)

    # 3-seed Burgers DWR audit (Table 6B upgrade) + 4000-MC validation
    dt_dwr_b = 4.0e-3 if not args.smoke else 5.0e-3
    part_a_dwr: Dict[str, object] = {}
    part_a_mc: Dict[str, object] = {}
    for rname, nu_v, sig_v in regimes_b:
        lm = lm_b[rname]
        q_act_ex = compute_qois(wce_b_act[rname], t_b, loc_mask=lm)
        q_ref_ex = compute_qois(wce_b_ref[rname], t_b, loc_mask=lm)
        nu_t = torch.full((n_ic_b,), nu_v, device=device)
        sig_t = torch.full((n_ic_b,), sig_v, device=device)
        th_t = normalize_burgers_theta(nu_t, sig_t)
        part_a_dwr[rname] = {}
        part_a_mc[rname] = {}

        for sc in ("uniform", "signed_comp_energy"):
            rows_q: Dict[str, List[Dict[str, float]]] = {q: [] for q in ("Q_st", "Q_T", "Q_loc")}
            rows_mc: List[Dict[str, float]] = []
            for s in seeds:
                mdl = b_models[(sc, s)]
                with torch.no_grad():
                    u_hat = mdl(u0_b_test, th_t, x_b, t_b, feats_b, orders_b, sig_t, shift_t=None)["u"]
                v_hat = (u_hat[:, 1:] ** 2).sum(dim=1)
                qh = compute_qois(u_hat, t_b, loc_mask=lm)
                mc_ref = mc_b[rname]
                rows_mc.append({
                    "e_mean_mc": float((u_hat[:, 0] - mc_ref["mean"]).norm() / mc_ref["mean"].norm().clamp_min(1e-12)),
                    "e_var_mc": float((v_hat - mc_ref["var"]).norm() / mc_ref["var"].norm().clamp_min(1e-12)),
                    **{
                        f"err_{qk}_mc": float(
                            ((qh[qk] - mc_ref["q"][qk]).abs().mean()
                             / mc_ref["q"][qk].abs().mean().clamp_min(1e-12)).item()
                        )
                        for qk in ("Q_st", "Q_T", "Q_loc")
                    },
                })
                dv = compute_spectral_derivatives(u_hat, t_b)
                res_act = compute_burgers_wce_energy_loss(
                    u=u_hat, u_t=dv["u_t"], u_x=dv["u_x"], u_xx=dv["u_xx"],
                    u0_col=u0_b_test, nu=nu_t, sigma=sig_t, x_grid=x_b, t_grid=t_b,
                    index_set=idx_b, triple_product=tp_b, num_modes_kx=kx_b, num_modes_kt=kt_b,
                    active_order=2, lambda_eng=0.0, use_triangular_stopgrad=False,
                )["residual"]
                for qname in ("Q_st", "Q_T", "Q_loc"):
                    dwr = estimate_3way_dwr_burgers(
                        u_act=u_hat, res_act=res_act, u0_col=u0_b_test, idx_act=idx_b, idx_ref=idx_b_ref,
                        kx=kx_b, kt_act=kt_b, kt_ref=kt_b_ref, p_act=2, t_rec=t_b,
                        nu=nu_v, sigma=sig_v, qname=qname, loc_mask=lm, dt=dt_dwr_b,
                        triple_act=tp_b, triple_ref=tp_b_ref,
                    )
                    err_nn = float((q_act_ex[qname] - qh[qname]).mean().item())
                    err_kt = float((q_ref_ex[qname] - q_act_ex[qname]).mean().item())
                    eta_nn1 = float(dwr["eta_NN_adj"])
                    eta_nn2 = float(dwr["eta_NN_net"])
                    eta_kt = float(dwr["eta_Kt_net"])
                    tax = "NN" if abs(err_nn) >= abs(err_kt) else "Kt"
                    pax2 = "NN" if abs(eta_nn2) >= abs(eta_kt) else "Kt"
                    rows_q[qname].append({
                        "seed": float(s),
                        "I_NN_1": eta_nn1 / err_nn if abs(err_nn) > 1e-12 else float("nan"),
                        "I_NN_2": eta_nn2 / err_nn if abs(err_nn) > 1e-12 else float("nan"),
                        "I_Kt": eta_kt / err_kt if abs(err_kt) > 1e-12 else float("nan"),
                        "axis_ok_2": 1.0 if pax2 == tax else 0.0,
                        "rho_lin": float(dwr.get("rho_lin", float("nan"))),
                    })
            part_a_dwr[rname][sc] = {  # type: ignore[index]
                q: {
                    "per_seed": rows_q[q],
                    "summary": {k: _agg([r[k] for r in rows_q[q]]) for k in ("I_NN_1", "I_NN_2", "I_Kt", "axis_ok_2", "rho_lin")},
                }
                for q in ("Q_st", "Q_T", "Q_loc")
            }
            part_a_mc[rname][sc] = {  # type: ignore[index]
                "per_seed": rows_mc,
                "summary": {k: _agg([r[k] for r in rows_mc]) for k in rows_mc[0].keys()},
            }

    # 3-seed Burgers OOD IC generalization
    ood_fams = {
        "K_IC_4": _make_fixed_cpu_ics(n_ic_b, nx_b, device, num_harmonics=4, seed=2027),
        "K_IC_5": _make_fixed_cpu_ics(n_ic_b, nx_b, device, num_harmonics=5, seed=2028),
        "Gaussian_Bump": _make_gaussian_bump_ics(n_ic_b, nx_b, device, seed=2029),
    }
    part_a_ood: Dict[str, object] = {}
    for fname, u0_f in ood_fams.items():
        part_a_ood[fname] = {}
        for rname, nu_v, sig_v in regimes_b:
            u_ref = solve_classical_wce_burgers(
                u0_f, nu=nu_v, sigma=sig_v, index_set=idx_b, triple_product=tp_b,
                kx=kx_b, kt=kt_b, dt=dt_b, t_record=t_b,
            )
            lm = compute_top20_grad_mask(u_ref[:, 0])
            nu_t = torch.full((n_ic_b,), nu_v, device=device)
            sig_t = torch.full((n_ic_b,), sig_v, device=device)
            th_t = normalize_burgers_theta(nu_t, sig_t)
            part_a_ood[fname][rname] = {}  # type: ignore[index]
            for sc in ("uniform", "signed_comp_energy"):
                runs_ood = []
                for s in seeds:
                    with torch.no_grad():
                        u_hat = b_models[(sc, s)](u0_f, th_t, x_b, t_b, feats_b, orders_b, sig_t, shift_t=None)["u"]
                    runs_ood.append(_eval_pred_vs_ref(u_hat, u_ref, t_b, lm))
                part_a_ood[fname][rname][sc] = {  # type: ignore[index]
                    k: _agg([r[k] for r in runs_ood])
                    for k in ("e_mean", "e_var", "rel_err_Q_st", "rel_err_Q_T")
                }

    # ===== Part S16-B: 3-Seed Allen-Cahn (3,2) DWR (Table 7B upgrade) =====
    x_ac = torch.linspace(0.0, 1.0, nx_ac + 1, device=device)[:-1]
    t_ac = torch.linspace(0.0, 1.0, nt_ac, device=device)
    u0_ac = sample_periodic_initial_conditions(
        n_ic_ac, torch.linspace(0.0, 1.0, nx_ac + 1)[:-1], num_harmonics=3,
        generator=torch.Generator().manual_seed(2027),
    ).to(device)
    idx_ac_32 = MultiIndexSet(num_modes_k=kx_ac * kt_ac_3, max_order_p=2)
    tri_ac_32 = WickTripleProduct(idx_ac_32).to(device)
    idx_ac_31 = MultiIndexSet(num_modes_k=kx_ac * kt_ac_3, max_order_p=1)
    tri_ac_31 = WickTripleProduct(idx_ac_31).to(device)
    idx_ac_52 = MultiIndexSet(num_modes_k=kx_ac * kt_ac_5, max_order_p=2)
    tri_ac_52 = WickTripleProduct(idx_ac_52).to(device)
    idx_ac_ref = MultiIndexSet(num_modes_k=kx_ac * kt_ac_ref, max_order_p=2)
    tri_ac_ref = WickTripleProduct(idx_ac_ref).to(device)
    idx_ac_kt7p1 = MultiIndexSet(num_modes_k=kx_ac * kt_ac_ref, max_order_p=1)
    tri_ac_kt7p1 = WickTripleProduct(idx_ac_kt7p1).to(device)
    feats_32, orders_32 = idx_ac_32.features(device=device), idx_ac_32.orders.to(device)
    feats_31, orders_31 = idx_ac_31.features(device=device), idx_ac_31.orders.to(device)
    feats_52, orders_52 = idx_ac_52.features(device=device), idx_ac_52.orders.to(device)

    models_ac_32, train_s_ac_32 = {}, {}
    for s in seeds:
        m32, ts32 = _train_ac_model(cfg_ac, kt_ac_3, 2, s, device, smoke=args.smoke)
        models_ac_32[s], train_s_ac_32[s] = m32, ts32
        print(f"[S16-B Train AC(3,2) s{s}] {ts32:.1f}s", flush=True)

    regimes_ac = [("Int_eps0.08_sig0.15", 0.08, 0.15), ("Bnd_eps0.04_sig0.25", 0.04, 0.25)]
    part_b_ac: Dict[str, object] = {}
    for rname, ev, sv in regimes_ac:
        u_ref = _solve_wce_ac_batched(u0_ac, ev, sv, idx_ac_ref, tri_ac_ref, kx_ac, kt_ac_ref, dt_ac, t_ac, bs_wce_ac)
        lm_d = compute_top20_grad_mask(u_ref[:, 0])
        u_w32 = _solve_wce_ac_batched(u0_ac, ev, sv, idx_ac_32, tri_ac_32, kx_ac, kt_ac_3, dt_ac, t_ac, bs_wce_ac)
        q_ref = compute_qois(u_ref, t_ac, lm_d)
        q_w32 = compute_qois(u_w32, t_ac, lm_d)
        eps_t = torch.full((n_ic_ac,), ev, device=device)
        sig_t = torch.full((n_ic_ac,), sv, device=device)
        th_t = _normalize_ac_theta(eps_t, sig_t)

        per_seed_q: Dict[str, List[Dict[str, float]]] = {q: [] for q in ("Q_st", "Q_T", "Q_loc")}
        for s in seeds:
            with torch.no_grad():
                u_hat = models_ac_32[s](u0_ac, th_t, x_ac, t_ac, feats_32, orders_32, sig_t, shift_t=None)["u"]
            dv = compute_spectral_derivatives(u_hat, t_ac)
            res_act = compute_allencahn_wce_loss(
                u=u_hat, u_t=dv["u_t"], u_xx=dv["u_xx"], u0_col=u0_ac,
                eps=eps_t, sigma=sig_t, x_grid=x_ac, t_grid=t_ac,
                index_set=idx_ac_32, triple_product=tri_ac_32, num_modes_kx=kx_ac, num_modes_kt=kt_ac_3,
                active_order=2, use_triangular_stopgrad=False,
            )["residual"]
            q_hat = compute_qois(u_hat, t_ac, lm_d)
            for qname in ("Q_st", "Q_T", "Q_loc"):
                dc_l, ws = [], []
                for i in range(0, n_ic_ac, bs_wce_ac):
                    sl = slice(i, i + bs_wce_ac)
                    dc_l.append(estimate_3way_dwr_allencahn(
                        u_act=u_hat[sl], res_act=res_act[sl], u0_col=u0_ac[sl],
                        idx_act=idx_ac_32, idx_ref=idx_ac_ref, kx=kx_ac, kt_act=kt_ac_3, kt_ref=kt_ac_ref,
                        p_act=2, t_rec=t_ac, eps=ev, sigma=sv, qname=qname,
                        loc_mask=lm_d[sl], dt=dt_ac, triple_act=tri_ac_32, triple_ref=tri_ac_ref,
                    ))
                    ws.append(min(bs_wce_ac, n_ic_ac - i))
                eta_kt = float(np.average([float(d["eta_Kt_net"]) for d in dc_l], weights=ws))
                eta_tot = float(np.average([float(d["eta_total_net_v2"]) for d in dc_l], weights=ws))
                dq_kt = float((q_ref[qname] - q_w32[qname]).mean().item())
                dq_tot = float((q_ref[qname] - q_hat[qname]).mean().item())
                ic_eff = _eval_per_ic_nn_eff(
                    u_hat, res_act, u_w32, u0_ac, idx_ac_32, tri_ac_32, idx_ac_ref, tri_ac_ref,
                    kx_ac, kt_ac_3, kt_ac_ref, 2, t_ac, ev, sv, qname, lm_d, dt_ac,
                )
                per_seed_q[qname].append({
                    "seed": float(s),
                    "I_Kt": eta_kt / dq_kt if abs(dq_kt) > 1e-12 else float("nan"),
                    "I_tot": eta_tot / dq_tot if abs(dq_tot) > 1e-12 else float("nan"),
                    **ic_eff,
                })
        part_b_ac[rname] = {
            q: {
                "per_seed": per_seed_q[q],
                "summary": {
                    k: _agg([r[k] for r in per_seed_q[q]])
                    for k in ("I_Kt", "I_tot", "I_NN_v2_per_ic_median_abs", "per_ic_sign_agree")
                },
            }
            for q in ("Q_st", "Q_T", "Q_loc")
        }

    # ===== Part S16-C: Genuine LIVE Closed-Loop Algorithm 1 (non-empty fine_tune_logs!) =====
    ev_bnd, sv_bnd = 0.04, 0.25
    m_31, ts_31 = _train_ac_model(cfg_ac, kt_ac_3, 1, 42, device, smoke=args.smoke)
    m_52, ts_52 = _train_ac_model(cfg_ac, kt_ac_5, 2, 42, device, smoke=args.smoke)
    live_models = {(kt_ac_3, 1): m_31, (kt_ac_3, 2): copy.deepcopy(models_ac_32[42]), (kt_ac_5, 2): m_52}
    idx_map = {(kt_ac_3, 1): idx_ac_31, (kt_ac_3, 2): idx_ac_32, (kt_ac_5, 2): idx_ac_52}
    tri_map = {(kt_ac_3, 1): tri_ac_31, (kt_ac_3, 2): tri_ac_32, (kt_ac_5, 2): tri_ac_52}
    feats_map = {(kt_ac_3, 1): feats_31, (kt_ac_3, 2): feats_32, (kt_ac_5, 2): feats_52}
    orders_map = {(kt_ac_3, 1): orders_31, (kt_ac_3, 2): orders_32, (kt_ac_5, 2): orders_52}

    eps_bnd_d = torch.full((n_ic_ac,), ev_bnd, device=device)
    sig_bnd_d = torch.full((n_ic_ac,), sv_bnd, device=device)
    th_bnd_d = _normalize_ac_theta(eps_bnd_d, sig_bnd_d)
    u_ref_bnd = _solve_wce_ac_batched(u0_ac, ev_bnd, sv_bnd, idx_ac_ref, tri_ac_ref, kx_ac, kt_ac_ref, dt_ac, t_ac, bs_wce_ac)
    lm_bnd = compute_top20_grad_mask(u_ref_bnd[:, 0])

    live_states, live_res = {}, {}
    for node, mdl in live_models.items():
        with torch.no_grad():
            u_n = mdl(u0_ac, th_bnd_d, x_ac, t_ac, feats_map[node], orders_map[node], sig_bnd_d, shift_t=None)["u"]
        dv = compute_spectral_derivatives(u_n, t_ac)
        r_n = compute_allencahn_wce_loss(
            u=u_n, u_t=dv["u_t"], u_xx=dv["u_xx"], u0_col=u0_ac,
            eps=eps_bnd_d, sigma=sig_bnd_d, x_grid=x_ac, t_grid=t_ac,
            index_set=idx_map[node], triple_product=tri_map[node], num_modes_kx=kx_ac, num_modes_kt=node[0],
            active_order=node[1], use_triangular_stopgrad=False,
        )["residual"]
        live_states[node], live_res[node] = u_n, r_n

    t_tr_ac = torch.linspace(0.0, 1.0, 11 if args.smoke else 32, device=device)
    live_ft_logs: List[Dict[str, object]] = []
    ft_rounds = {"count": 0}
    max_ft = 2 if not args.smoke else 1

    def _on_refine_nn(node: tuple[int, int], step: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        if ft_rounds["count"] >= max_ft:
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
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0_ft = time.perf_counter()
        last_loss = float("nan")
        for ep in range(ft_epochs):
            u0_b = sample_periodic_initial_conditions(bs_ft, x_ac, generator=gen)
            eps_b = torch.empty(bs_ft, device=device).uniform_(0.04, 0.12, generator=gen)
            sig_b = torch.empty(bs_ft, device=device).uniform_(0.05, 0.25, generator=gen)
            th_b = _normalize_ac_theta(eps_b, sig_b)
            u_b = mdl(u0_b, th_b, x_ac, t_tr_ac, feats_map[node], orders_map[node], sig_b, shift_t=None)["u"]
            d_b = compute_spectral_derivatives(u_b, t_tr_ac)
            losses = compute_allencahn_wce_loss(
                u=u_b, u_t=d_b["u_t"], u_xx=d_b["u_xx"], u0_col=u0_b,
                eps=eps_b, sigma=sig_b, x_grid=x_ac, t_grid=t_tr_ac,
                index_set=idx_map[node], triple_product=tri_map[node],
                num_modes_kx=kx_ac, num_modes_kt=node[0], active_order=node[1],
                lambda_ic=10.0, parseval_loss=True, causal_eps=1.0,
                order0_weight=10.0, order1_weight=2.0, order2_weight=1.0,
                use_triangular_stopgrad=True,
            )
            opt.zero_grad()
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
            sched.step()
            update_ema(ema_ft, mdl, decay=min(0.999, (1.0 + ep) / (10.0 + ep)))
            last_loss = float(losses["total"].item())
        if device.type == "cuda":
            torch.cuda.synchronize()
        ft_s = time.perf_counter() - t0_ft
        live_models[node] = ema_ft
        ema_ft.eval()
        with torch.no_grad():
            u_new = ema_ft(u0_ac, th_bnd_d, x_ac, t_ac, feats_map[node], orders_map[node], sig_bnd_d, shift_t=None)["u"]
        d_new = compute_spectral_derivatives(u_new, t_ac)
        res_new = compute_allencahn_wce_loss(
            u=u_new, u_t=d_new["u_t"], u_xx=d_new["u_xx"], u0_col=u0_ac,
            eps=eps_bnd_d, sigma=sig_bnd_d, x_grid=x_ac, t_grid=t_ac,
            index_set=idx_map[node], triple_product=tri_map[node],
            num_modes_kx=kx_ac, num_modes_kt=node[0], active_order=node[1],
            use_triangular_stopgrad=False,
        )["residual"]
        live_ft_logs.append({"round": rnd, "node": list(node), "step": step, "epochs": ft_epochs, "lr0": lr0, "wall_s": ft_s, "last_loss": last_loss})
        print(f"[S16-C LIVE-FT r{rnd} {node}] ep={ft_epochs} loss={last_loss:.4e} wall={ft_s:.1f}s", flush=True)
        return u_new, res_new

    tau_live = 3.0e-4 if not args.smoke else 1.0e-5
    t0_loop = time.perf_counter()
    tr_live = run_algorithm1_loop(
        states_by_node=live_states, u_ref=u_ref_bnd, idx_ref=idx_ac_ref,
        u0_col=u0_ac, eps=ev_bnd, sigma=sv_bnd, kx=kx_ac, kt_ref=kt_ac_ref, t_rec=t_ac,
        qname="Q_T", tau_qoi=tau_live, loc_mask=lm_bnd, res_by_node=live_res,
        start_node=(kt_ac_3, 1), kt_ladder=(kt_ac_3, kt_ac_5), p_ladder=(1, 2),
        max_iters=6, dt=dt_ac, triple_ref=tri_ac_ref, on_refine_nn=_on_refine_nn,
    )
    loop_wall_s = time.perf_counter() - t0_loop
    summary = {
        "experiment": "S16 3-seed Burgers DWR/MC/OOD + AC(3,2) DWR + Genuine Live Alg 1 (v31)",
        "device": str(device),
        "smoke": args.smoke,
        "seeds": seeds,
        "part_s16a_burgers_train_s": {k: _agg(v) for k, v in b_train_s.items()},
        "part_s16a_burgers_dwr_3seed": part_a_dwr,
        "part_s16a_burgers_mc_3seed": part_a_mc,
        "part_s16a_burgers_ood_3seed": part_a_ood,
        "part_s16b_ac_32_train_s": _agg(list(train_s_ac_32.values())),
        "part_s16b_ac_32_dwr_3seed": part_b_ac,
        "part_s16c_live_alg1": {
            "tau_qoi": tau_live,
            "initial_train_s": {"3_1": ts_31, "3_2": train_s_ac_32[42], "5_2": ts_52},
            "loop_wall_s": loop_wall_s,
            "trajectory": tr_live,
            "fine_tune_logs": live_ft_logs,
        },
    }
    out_json = out_dir / "summary_s16_multiseed_dwr_alg1.json"
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[S16] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
