"""Milestone 4 (Goi S2): Complete JCP Strengthening GPU Suite.

Runs three integrated GPU parts (plus fast CPU --smoke verification):
  Part 4A (Burgers Panel B De-Confounding, Overshoot Control & Panel B DWR Audit):
    - Train `unsigned_grad` and `rba` at 3000 epochs, weight_mode0=False, seeds [42, 43, 44].
    - Train `signed_comp` vs `signed_comp_energy` at c_comp=4.0, weight_mode0=False,
      2000 epochs, seed 42 (GPU validation of L_eng overshoot suppression).
    - Train & save Panel B seed-42 checkpoints (`uniform`, `signed_comp_energy`,
      3000 epochs, weight_mode0=False) and run 12-IC, Nx=64 second-order DWR audit.
  Part 4B (Closed-Loop Algorithm 1 Trajectory + Live High-Noise D_{2,2}-Gated C_{2,3}):
    - Start Allen-Cahn at (Kt=3, P=1), audit DWR on Q_st and Q_T, follow recommended
      branches (5,1) and (3,2), logging the full closed-loop trace.
    - High-noise Allen-Cahn (sigma in [0.25, 0.55], Kt=3, P=2, 1000 ep, seed 42):
      compare fixed P_int=2 vs live D_{2,2} > tau_cl-gated C_{2,3} against MC truth.
  Part 4C (In-Distribution Nonlinear Interior-Optimum OUU + Executed L-BFGS-B Baselines):
    - Strictly in-distribution box a_k in [-0.5/k, 0.5/k] with c_0=0.90.
    - Nonlinear risk-averse objective:
        R(a; beta) = E[||u(.,T;a) - u_tar||_{L2}^2] + beta * SD[||u(.,T;a)||_{L2}^2] + 0.02 * ||a||_2^2
      across 5 queries beta in {0.0, 0.05, 0.10, 0.20, 0.40}.
    - Actual executed SciPy L-BFGS-B with PyTorch autodiff/adjoint Classical WCE
      and executed FD-WCE (no extrapolated timings!).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from scipy.optimize import minimize

from experiments.run_milestone2_burgers_gpu import (
    evaluate_model_regime,
    train_single_run as train_burgers_run,
)
from experiments.run_milestone3_adaptive_ouu_gpu import (
    normalize_ac_theta,
    train_allencahn_run,
)
from src.diagnostics import (
    compute_qois,
    compute_top20_grad_mask,
    estimate_3way_dwr_allencahn,
    estimate_3way_dwr_burgers,
    fast_wick_triple_product,
    sample_periodic_initial_conditions,
    solve_classical_wce_allencahn,
    solve_classical_wce_burgers,
    solve_mc_allencahn,
)
from src.models import TransportAlignedPIWCEDeepONet
from src.training import (
    compute_allencahn_wce_loss,
    compute_burgers_wce_energy_loss,
    compute_spectral_derivatives,
)
from src.training.burgers_energy_loss import _causal_time_weights
from src.wce import EnrichedCubicContraction, MultiIndexSet, WickTripleProduct


def _agg(runs: List[Dict[str, float]], key: str) -> Dict[str, float]:
    vals = [r[key] for r in runs]
    return {
        "mean": statistics.mean(vals),
        "std": 0.0 if len(vals) <= 1 else statistics.stdev(vals),
    }


def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.data.copy_(b.data)


def run_part_4a_burgers(
    device: torch.device,
    smoke: bool,
    out_dir: Path,
) -> Dict[str, object]:
    if smoke:
        nx, nt = 32, 11
        kx, kt, kt_ref, p_ord = 2, 2, 3, 2
        ep_main, ep_c4 = 3, 3
        batch_size, n_test, dt_wce = 4, 2, 5.0e-3
        seeds = [42]
        hidden, latent_r, latent_low = (32, 32), 32, 16
        n_dwr, nx_dwr = 2, 32
    else:
        nx, nt = 64, 32
        kx, kt, kt_ref, p_ord = 3, 5, 7, 2
        ep_main, ep_c4 = 3000, 2000
        batch_size, n_test, dt_wce = 16, 12, 2.0e-3
        seeds = [42, 43, 44]
        hidden, latent_r, latent_low = (256, 256, 256), 256, 128
        n_dwr, nx_dwr = 12, 64

    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)
    idx_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=p_ord)
    idx_ref = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=p_ord)
    tp = WickTripleProduct(idx_set).to(device)
    tp_ref = WickTripleProduct(idx_ref).to(device)

    u0_test = sample_periodic_initial_conditions(
        n_test, x_grid, generator=torch.Generator(device=device).manual_seed(2026)
    )
    regimes = [("ID_nu0.04_sig0.15", 0.04, 0.15), ("OOD_nu0.02_sig0.20", 0.02, 0.20)]
    refs = {
        r: solve_classical_wce_burgers(
            u0_test, nu=nu_v, sigma=sig_v, index_set=idx_set, triple_product=tp,
            kx=kx, kt=kt, dt=dt_wce, t_record=t_grid,
        )
        for r, nu_v, sig_v in regimes
    }

    mkeys = [
        "e_mean", "e_var", "e_ord1", "e_ord2",
        "B_norm", "B_proj", "rad_frac", "top20_comp_var_err_share",
    ]
    out: Dict[str, object] = {
        "weight_mode0": False,
        "epochs_main": ep_main,
        "epochs_c4": ep_c4,
        "panel_b_added_schemes": {},
        "c_comp_4_gpu_ablation": {},
        "panel_b_dwr_audit_12ic_nx64": {},
    }

    # 1. De-confound Panel B: unsigned_grad and rba (3 seeds, 3000 ep, weight_mode0=False)
    for sc in ("unsigned_grad", "rba"):
        per_reg: Dict[str, List[Dict[str, float]]] = {r: [] for r, _, _ in regimes}
        tr_times = []
        for s in seeds:
            model, tr_s = train_burgers_run(
                scheme=sc, seed=s, device=device, nx=nx, nt=nt, kx=kx, kt=kt, p_ord=p_ord,
                epochs=ep_main, batch_size=batch_size, lr=1.0e-3, c_comp=2.0, lambda_eng=0.5,
                hidden=hidden, latent_r=latent_r, latent_low=latent_low,
                idx_set=idx_set, triple_product=tp, x_grid=x_grid, t_grid=t_grid,
                weight_mode0=False,
            )
            tr_times.append(tr_s)
            for rname, nu_v, sig_v in regimes:
                per_reg[rname].append(
                    {"seed": s, **evaluate_model_regime(model, u0_test, refs[rname], nu_v, sig_v, x_grid, t_grid, idx_set)}
                )
        sc_res = {"train_s_mean": statistics.mean(tr_times), "regimes": {}}
        for rname, _, _ in regimes:
            runs = per_reg[rname]
            agg = {k: _agg(runs, k) for k in mkeys}
            sc_res["regimes"][rname] = {"summary": agg, "runs": runs}
            print(
                f"[4A PanelB {sc:14s} | {rname:18s}] e_mean={agg['e_mean']['mean']:.4f} "
                f"e_var={agg['e_var']['mean']:.4f}+/-{agg['e_var']['std']:.4f} "
                f"rad={agg['rad_frac']['mean']:.3f} tr={sc_res['train_s_mean']:.1f}s",
                flush=True,
            )
        out["panel_b_added_schemes"][sc] = sc_res

    # 2. GPU c_comp=4.0 overshoot ablation (seed 42, 2000 ep, weight_mode0=False)
    for sc in ("signed_comp", "signed_comp_energy"):
        model, tr_s = train_burgers_run(
            scheme=sc, seed=42, device=device, nx=nx, nt=nt, kx=kx, kt=kt, p_ord=p_ord,
            epochs=ep_c4, batch_size=batch_size, lr=1.0e-3, c_comp=4.0, lambda_eng=0.5,
            hidden=hidden, latent_r=latent_r, latent_low=latent_low,
            idx_set=idx_set, triple_product=tp, x_grid=x_grid, t_grid=t_grid,
            weight_mode0=False,
        )
        sc_res = {"train_s": tr_s, "c_comp": 4.0, "regimes": {}}
        for rname, nu_v, sig_v in regimes:
            m = evaluate_model_regime(model, u0_test, refs[rname], nu_v, sig_v, x_grid, t_grid, idx_set)
            sc_res["regimes"][rname] = m
            print(
                f"[4A c=4.0 {sc:18s} | {rname:18s}] e_mean={m['e_mean']:.4f} "
                f"e_var={m['e_var']:.4f} B_norm={m['B_norm']:+.4f} rad={m['rad_frac']:.3f}",
                flush=True,
            )
        out["c_comp_4_gpu_ablation"][sc] = sc_res

    # 3. Train & save Panel B seed-42 checkpoints and run 12-IC Nx=64 second-order DWR audit
    panel_b_models: Dict[str, torch.nn.Module] = {}
    for sc in ("uniform", "signed_comp_energy"):
        mdl, tr_s = train_burgers_run(
            scheme=sc, seed=42, device=device, nx=nx, nt=nt, kx=kx, kt=kt, p_ord=p_ord,
            epochs=ep_main, batch_size=batch_size, lr=1.0e-3, c_comp=2.0, lambda_eng=0.5,
            hidden=hidden, latent_r=latent_r, latent_low=latent_low,
            idx_set=idx_set, triple_product=tp, x_grid=x_grid, t_grid=t_grid,
            weight_mode0=False,
        )
        torch.save(mdl.state_dict(), out_dir / f"burgers_panelB_{sc}_seed42.pt")
        panel_b_models[sc] = mdl
        print(f"[4A PanelB DWR ckpt] saved {sc} ({tr_s:.1f}s)", flush=True)

    stride = max(1, nx // nx_dwr)
    x_dwr = torch.linspace(0.0, 1.0, nx_dwr + 1, device=device)[:-1]
    u0_b_dwr = u0_test[:n_dwr]
    u0_dwr = u0_b_dwr[:, ::stride].contiguous()
    feats = idx_set.features(device=device)
    orders = idx_set.orders.to(device)
    dt_dwr = 4.0e-3 if not smoke else 5.0e-3

    for rname, nu_v, sig_v in regimes:
        u_act_ex = solve_classical_wce_burgers(
            u0_dwr, nu=nu_v, sigma=sig_v, index_set=idx_set, triple_product=tp,
            kx=kx, kt=kt, dt=dt_dwr, t_record=t_grid,
        )
        u_ref_ex = solve_classical_wce_burgers(
            u0_dwr, nu=nu_v, sigma=sig_v, index_set=idx_ref, triple_product=tp_ref,
            kx=kx, kt=kt_ref, dt=dt_dwr, t_record=t_grid,
        )
        lm = compute_top20_grad_mask(u_ref_ex[:, 0])
        q_act_ex = compute_qois(u_act_ex, t_grid, loc_mask=lm)
        q_ref_ex = compute_qois(u_ref_ex, t_grid, loc_mask=lm)
        nu_t = torch.full((n_dwr,), nu_v, device=device)
        sig_t = torch.full((n_dwr,), sig_v, device=device)
        theta = torch.stack([(nu_t - 0.05) / 0.03, (sig_t - 0.125) / 0.075], dim=-1)

        out["panel_b_dwr_audit_12ic_nx64"][rname] = {}
        for sc_name, mdl in panel_b_models.items():
            with torch.no_grad():
                u_hat = mdl(u0_b_dwr, theta, x_dwr, t_grid, feats, orders, sig_t, shift_t=None)["u"]
            derivs = compute_spectral_derivatives(u_hat, t_grid)
            res_act = compute_burgers_wce_energy_loss(
                u=u_hat, u_t=derivs["u_t"], u_x=derivs["u_x"], u_xx=derivs["u_xx"],
                u0_col=u0_dwr, nu=nu_t, sigma=sig_t, x_grid=x_dwr, t_grid=t_grid,
                index_set=idx_set, triple_product=tp, num_modes_kx=kx, num_modes_kt=kt,
                active_order=p_ord, lambda_eng=0.0, use_triangular_stopgrad=False,
            )["residual"]
            q_hat = compute_qois(u_hat, t_grid, loc_mask=lm)
            reg_dwr = {}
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
                reg_dwr[qname] = {
                    **dwr,
                    "dwr_wall_s": dwr_s,
                    "err_NN_true": err_nn,
                    "err_Kt_true": err_kt,
                    "true_axis": tax,
                    "I_eff_NN_v1": dwr["eta_NN_adj"] / err_nn if abs(err_nn) > 1e-12 else float("nan"),
                    "I_eff_NN_v2": dwr["eta_NN_net"] / err_nn if abs(err_nn) > 1e-12 else float("nan"),
                    "I_eff_Kt_net": dwr["eta_Kt_net"] / err_kt if abs(err_kt) > 1e-12 else float("nan"),
                }
                print(
                    f"[4A DWR-B {sc_name:18s} {rname[:3]} {qname:5s}] true={tax} "
                    f"v1={dwr['recommended_axis_v1']} v2={dwr['recommended_axis']} "
                    f"I1={reg_dwr[qname]['I_eff_NN_v1']:.3f} I2={reg_dwr[qname]['I_eff_NN_v2']:.3f} "
                    f"rho={dwr['rho_lin']:.3f} I_fb={reg_dwr[qname]['I_eff_Kt_net']:.3f}",
                    flush=True,
                )
            out["panel_b_dwr_audit_12ic_nx64"][rname][sc_name] = reg_dwr

    return out


def _train_high_noise_allencahn(
    device: torch.device,
    nx: int,
    nt: int,
    kx: int,
    kt: int,
    epochs: int,
    batch_size: int,
    hidden: tuple[int, ...],
    latent_r: int,
    latent_low: int,
    idx_set: MultiIndexSet,
    tp: WickTripleProduct,
    ec: EnrichedCubicContraction,
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    use_dp_gate: bool,
    tau_cl: float = 1.0e-4,
    sig_range: tuple[float, float] = (0.25, 0.55),
    seed: int = 42,
) -> tuple[torch.nn.Module, Dict[str, object]]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    feats = idx_set.features(device=device)
    orders = idx_set.orders.to(device)
    model = TransportAlignedPIWCEDeepONet(
        branch_sensors=nx,
        param_dim=2,
        chaos_feat_dim=feats.shape[-1],
        branch_hidden_dims=hidden,
        trunk_hidden_dims=hidden,
        chaos_embed_dims=(latent_low, latent_low),
        latent_dim_r=latent_r,
        mean_latent_dim_r=latent_low,
        order1_latent_dim_r=latent_low,
        exact_mass_conservation=False,
    ).to(device)
    ema_model = copy.deepcopy(model).eval()
    opt = torch.optim.Adam(model.parameters(), lr=1.0e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=5.0e-5)
    gen = torch.Generator(device=device).manual_seed(seed * 300 + 19)

    dp_history: List[float] = []
    q_history: List[int] = []
    gate_triggers = 0
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for ep in range(epochs):
        u0_b = sample_periodic_initial_conditions(batch_size, x_grid, generator=gen)
        eps_b = torch.empty(batch_size, device=device).uniform_(0.04, 0.12, generator=gen)
        sig_b = torch.empty(batch_size, device=device).uniform_(sig_range[0], sig_range[1], generator=gen)
        theta_b = normalize_ac_theta(eps_b, sig_b, sig_range=sig_range)
        u = model(u0_b, theta_b, x_grid, t_grid, feats, orders, sig_b, shift_t=None)["u"]
        derivs = compute_spectral_derivatives(u, t_grid)

        q_cur = 2
        if use_dp_gate:
            with torch.no_grad():
                d2_val = float(ec.closure_indicator_dp(u.detach(), q_order=2).mean().item())
            dp_history.append(d2_val)
            if d2_val > tau_cl:
                q_cur = 3
                gate_triggers += 1
        elif ep % 100 == 0 or ep == epochs - 1:
            with torch.no_grad():
                dp_history.append(float(ec.closure_indicator_dp(u.detach(), q_order=2).mean().item()))
        q_history.append(q_cur)

        losses = compute_allencahn_wce_loss(
            u=u, u_t=derivs["u_t"], u_xx=derivs["u_xx"], u0_col=u0_b,
            eps=eps_b, sigma=sig_b, x_grid=x_grid, t_grid=t_grid,
            index_set=idx_set, triple_product=tp, num_modes_kx=kx, num_modes_kt=kt,
            active_order=2, lambda_ic=10.0, parseval_loss=True, causal_eps=1.0,
            order0_weight=10.0, order1_weight=2.0, order2_weight=1.0,
            use_triangular_stopgrad=True, enriched_cubic=ec if q_cur >= 3 else None,
            closure_q_order=q_cur,
        )
        opt.zero_grad()
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        _update_ema(ema_model, model, decay=min(0.999, (1.0 + ep) / (10.0 + ep)))

    if device.type == "cuda":
        torch.cuda.synchronize()
    tr_s = time.perf_counter() - t0
    stats = {
        "train_s": tr_s,
        "use_dp_gate": use_dp_gate,
        "tau_cl": tau_cl,
        "gate_trigger_rate": gate_triggers / max(epochs, 1),
        "gate_triggers": gate_triggers,
        "epochs": epochs,
        "d22_mean_final": dp_history[-1] if dp_history else 0.0,
        "d22_mean_max": max(dp_history) if dp_history else 0.0,
        "d22_trace": dp_history[:: max(1, len(dp_history) // 10)] if dp_history else [],
        "q_order_final": q_history[-1] if q_history else 2,
    }
    return ema_model, stats


def run_part_4b_closed_loop_and_gate(
    device: torch.device,
    smoke: bool,
    out_dir: Path,
) -> tuple[Dict[str, object], Dict[str, torch.nn.Module]]:
    if smoke:
        nx, nt = 32, 11
        kx, kt_ref = 2, 3
        ep_ac, ep_hn = 3, 4
        batch_size, n_test, dt_wce, n_mc = 4, 2, 5.0e-3, 32
        hidden, latent_r, latent_low = (32, 32), 32, 16
        start_cfg = (2, 1)
        kt_branch, p_branch = (3, 1), (2, 2)
        hn_kt = 2
    else:
        nx, nt = 64, 32
        kx, kt_ref = 3, 7
        ep_ac, ep_hn = 1500, 1000
        batch_size, n_test, dt_wce, n_mc = 16, 12, 4.0e-3, 2000
        hidden, latent_r, latent_low = (256, 256, 256), 256, 128
        start_cfg = (3, 1)
        kt_branch, p_branch = (5, 1), (3, 2)
        hn_kt = 3

    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)
    idx_ref = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=2)
    tri_ref = WickTripleProduct(idx_ref).to(device)
    u0_test = sample_periodic_initial_conditions(
        n_test, x_grid, generator=torch.Generator(device=device).manual_seed(2026)
    )
    regimes = [("ID_eps0.08_sig0.12", 0.08, 0.12), ("OOD_eps0.08_sig0.25", 0.08, 0.25)]
    refs = {
        r: solve_classical_wce_allencahn(
            u0_test, eps=ev, sigma=sv, index_set=idx_ref, triple_product=tri_ref,
            kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_grid,
        )
        for r, ev, sv in regimes
    }
    lms = {r: compute_top20_grad_mask(refs[r][:, 0]) for r, _, _ in regimes}
    q_refs = {r: compute_qois(refs[r], t_grid, loc_mask=lms[r]) for r, _, _ in regimes}

    # 1. Closed-loop Algorithm 1 trace starting from (Kt=3, P=1)
    saved_models: Dict[str, torch.nn.Module] = {}
    cl_trace: Dict[str, object] = {"start_config": list(start_cfg), "steps": {}}

    def _eval_and_audit(cfg: tuple[int, int]) -> Dict[str, object]:
        kt_c, p_c = cfg
        idx_c = MultiIndexSet(num_modes_k=kx * kt_c, max_order_p=p_c)
        tri_c = WickTripleProduct(idx_c).to(device)
        mdl, tr_s = train_allencahn_run(
            seed=42, device=device, nx=nx, nt=nt, kx=kx, kt=kt_c, p_ord=p_c,
            epochs=ep_ac, batch_size=batch_size, lr=1.0e-3,
            hidden=hidden, latent_r=latent_r, latent_low=latent_low,
            idx_set=idx_c, triple_product=tri_c, x_grid=x_grid, t_grid=t_grid,
        )
        cname = f"Kt{kt_c}_P{p_c}"
        saved_models[cname] = mdl
        torch.save(mdl.state_dict(), out_dir / f"ac_{cname}_seed42.pt")
        feats_c = idx_c.features(device=device)
        orders_c = idx_c.orders.to(device)

        rec: Dict[str, object] = {"J": idx_c.num_indices, "train_s": tr_s, "metrics": {}, "dwr": {}}
        n_dwr = min(4, n_test)
        nx_dwr = min(nx, 32)
        stride = max(1, nx // nx_dwr)
        x_dwr = torch.linspace(0.0, 1.0, nx_dwr + 1, device=device)[:-1]
        u0_b_dwr = u0_test[:n_dwr]
        u0_dwr = u0_b_dwr[:, ::stride].contiguous()

        for rname, ev, sv in regimes:
            eps_t = torch.full((n_test,), ev, device=device)
            sig_t = torch.full((n_test,), sv, device=device)
            theta = normalize_ac_theta(eps_t, sig_t)
            with torch.no_grad():
                u_nn = mdl(u0_test, theta, x_grid, t_grid, feats_c, orders_c, sig_t, shift_t=None)["u"]
            qn = compute_qois(u_nn, t_grid, loc_mask=lms[rname])
            qr = q_refs[rname]
            rec["metrics"][rname] = {
                "rel_err_Q_st": float((qn["Q_st"] - qr["Q_st"]).abs().mean() / (qr["Q_st"].abs().mean() + 1e-12)),
                "rel_err_Q_T": float((qn["Q_T"] - qr["Q_T"]).abs().mean() / (qr["Q_T"].abs().mean() + 1e-12)),
            }

            # DWR on reduced grid
            eps_d = torch.full((n_dwr,), ev, device=device)
            sig_d = torch.full((n_dwr,), sv, device=device)
            th_d = normalize_ac_theta(eps_d, sig_d)
            with torch.no_grad():
                u_hat = mdl(u0_b_dwr, th_d, x_dwr, t_grid, feats_c, orders_c, sig_d, shift_t=None)["u"]
            derivs = compute_spectral_derivatives(u_hat, t_grid)
            res_act = compute_allencahn_wce_loss(
                u=u_hat, u_t=derivs["u_t"], u_xx=derivs["u_xx"], u0_col=u0_dwr,
                eps=eps_d, sigma=sig_d, x_grid=x_dwr, t_grid=t_grid,
                index_set=idx_c, triple_product=tri_c, num_modes_kx=kx, num_modes_kt=kt_c,
                active_order=p_c, use_triangular_stopgrad=False,
            )["residual"]
            u_ref_d = solve_classical_wce_allencahn(
                u0_dwr, eps=ev, sigma=sv, index_set=idx_ref, triple_product=tri_ref,
                kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_grid,
            )
            lm_d = compute_top20_grad_mask(u_ref_d[:, 0])
            rec["dwr"][rname] = {}
            for qn_name in ("Q_st", "Q_T"):
                dwr = estimate_3way_dwr_allencahn(
                    u_act=u_hat, res_act=res_act, u0_col=u0_dwr, idx_act=idx_c, idx_ref=idx_ref,
                    kx=kx, kt_act=kt_c, kt_ref=kt_ref, p_act=p_c, t_rec=t_grid,
                    eps=ev, sigma=sv, qname=qn_name, loc_mask=lm_d, dt=dt_wce,
                    triple_act=tri_c, triple_ref=tri_ref,
                )
                rec["dwr"][rname][qn_name] = dwr
        print(
            f"[4B CL {cname}] ID Q_st err={rec['metrics'][regimes[0][0]]['rel_err_Q_st']:.4f} "
            f"(axis={rec['dwr'][regimes[0][0]]['Q_st']['recommended_axis']}) | "
            f"OOD Q_T err={rec['metrics'][regimes[1][0]]['rel_err_Q_T']:.4f} "
            f"(axis={rec['dwr'][regimes[1][0]]['Q_T']['recommended_axis']})",
            flush=True,
        )
        return rec

    for cfg in (start_cfg, kt_branch, p_branch):
        cl_trace["steps"][f"Kt{cfg[0]}_P{cfg[1]}"] = _eval_and_audit(cfg)

    # 2. High-noise live D_{2,2}-gated C_{2,3} GPU comparison
    idx_hn = MultiIndexSet(num_modes_k=kx * hn_kt, max_order_p=2)
    tp_hn = WickTripleProduct(idx_hn).to(device)
    ec_hn = EnrichedCubicContraction(idx_hn).to(device)
    hn_sig_range = (0.25, 0.55)
    hn_eps, hn_sig = 0.08, 0.50
    n_hn = min(4, n_test)
    u0_hn = u0_test[:n_hn]

    mc_m, mc_v = [], []
    for i in range(n_hn):
        s_mc = solve_mc_allencahn(u0_hn[i], hn_eps, hn_sig, n_mc=n_mc, kx=kx, dt=dt_wce, t_max=1.0, seed=900 + i)
        mc_m.append(s_mc.mean(dim=0))
        mc_v.append(s_mc.var(dim=0, unbiased=False))
    ref_hn_m = torch.stack(mc_m)
    ref_hn_v = torch.stack(mc_v)

    hn_results: Dict[str, object] = {"eps": hn_eps, "sigma": hn_sig, "n_mc_ref": n_mc, "kt": hn_kt, "models": {}}
    feats_hn = idx_hn.features(device=device)
    orders_hn = idx_hn.orders.to(device)
    eps_t_hn = torch.full((n_hn,), hn_eps, device=device)
    sig_t_hn = torch.full((n_hn,), hn_sig, device=device)
    th_hn = normalize_ac_theta(eps_t_hn, sig_t_hn, sig_range=hn_sig_range)

    for label, gated in (("fixed_Pint2", False), ("dp_gated_C23", True)):
        mdl, tr_stats = _train_high_noise_allencahn(
            device=device, nx=nx, nt=nt, kx=kx, kt=hn_kt, epochs=ep_hn, batch_size=batch_size,
            hidden=hidden, latent_r=latent_r, latent_low=latent_low,
            idx_set=idx_hn, tp=tp_hn, ec=ec_hn, x_grid=x_grid, t_grid=t_grid,
            use_dp_gate=gated, tau_cl=1.0e-4, sig_range=hn_sig_range, seed=42,
        )
        with torch.no_grad():
            u_p = mdl(u0_hn, th_hn, x_grid, t_grid[-1:], feats_hn, orders_hn, sig_t_hn, shift_t=None)["u"][:, :, :, 0]
        pred_m = u_p[:, 0]
        pred_v = (u_p[:, 1:] ** 2).sum(dim=1)
        e_m = float(((pred_m - ref_hn_m).pow(2).sum(dim=1).sqrt() / (ref_hn_m.pow(2).sum(dim=1).sqrt() + 1e-12)).mean().item())
        e_v = float(((pred_v - ref_hn_v).pow(2).sum(dim=1).sqrt() / (ref_hn_v.pow(2).sum(dim=1).sqrt() + 1e-12)).mean().item())
        e_qt = float(((pred_v.mean(dim=1) - ref_hn_v.mean(dim=1)).abs() / (ref_hn_v.mean(dim=1).abs() + 1e-12)).mean().item())
        hn_results["models"][label] = {
            **tr_stats,
            "e_mean_T_vs_MC": e_m,
            "e_var_T_vs_MC": e_v,
            "rel_err_Q_T_vs_MC": e_qt,
        }
        print(
            f"[4B HighNoise {label:12s}] trig={tr_stats['gate_trigger_rate']:.2f} "
            f"d22_max={tr_stats['d22_mean_max']:.3e} e_mean_T={e_m:.4f} e_var_T={e_v:.4f} "
            f"err_Q_T={e_qt:.4f} tr={tr_stats['train_s']:.1f}s",
            flush=True,
        )

    return {"closed_loop_algorithm1": cl_trace, "high_noise_dp_gate": hn_results}, saved_models


def run_part_4c_nonlinear_ouu(
    device: torch.device,
    smoke: bool,
    out_dir: Path,
    saved_models: Dict[str, torch.nn.Module],
) -> Dict[str, object]:
    """In-distribution nonlinear interior-optimum OUU with executed L-BFGS-B WCE baselines."""
    if smoke:
        nx, nt = 32, 11
        kx, kt_ref = 2, 3
        ep_52 = 3
        batch_size, dt_wce, n_mc = 4, 2.0e-2, 64
        hidden, latent_r, latent_low = (32, 32), 32, 16
        kt_p1, kt_p2 = 3, 2
        betas = [0.0, 1.0, 3.0]
        max_iter_lbfgs = 4
        ouu_steps = 15
    else:
        nx, nt = 64, 32
        kx, kt_ref = 3, 7
        ep_52 = 1500
        batch_size, dt_wce, n_mc = 16, 4.0e-3, 500
        hidden, latent_r, latent_low = (256, 256, 256), 256, 128
        kt_p1, kt_p2 = 5, 5
        betas = [0.0, 0.05, 0.10, 0.20, 0.40]
        max_iter_lbfgs = 25
        ouu_steps = 150

    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)
    t_last = t_grid[-1:]
    idx_ref = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=2)
    tri_ref = WickTripleProduct(idx_ref).to(device)
    idx_p1 = MultiIndexSet(num_modes_k=kx * kt_p1, max_order_p=1)
    idx_p2 = MultiIndexSet(num_modes_k=kx * kt_p2, max_order_p=2)
    tri_p2 = WickTripleProduct(idx_p2).to(device)

    # Reuse Kt5_P1 from Part 4B; train Kt5_P2 once
    m_p1 = saved_models[f"Kt{kt_p1}_P1"]
    m_p2_key = f"Kt{kt_p2}_P2"
    if m_p2_key in saved_models:
        m_p2 = saved_models[m_p2_key]
        tr_p2_s = 0.0
    else:
        m_p2, tr_p2_s = train_allencahn_run(
            seed=42, device=device, nx=nx, nt=nt, kx=kx, kt=kt_p2, p_ord=2,
            epochs=ep_52, batch_size=batch_size, lr=1.0e-3,
            hidden=hidden, latent_r=latent_r, latent_low=latent_low,
            idx_set=idx_p2, triple_product=tri_p2, x_grid=x_grid, t_grid=t_grid,
        )
        torch.save(m_p2.state_dict(), out_dir / f"ac_{m_p2_key}_seed42.pt")
        print(f"[4C] Trained {m_p2_key} in {tr_p2_s:.1f}s", flush=True)

    # Strictly in-distribution box matching sample_periodic_initial_conditions
    c0_base = 0.90
    bounds = [(-0.5, 0.5), (-0.5, 0.5), (-0.5 / 2.0, 0.5 / 2.0)]
    a_tar = torch.tensor([0.28, -0.18, 0.08], device=device)
    a_init = torch.tensor([-0.15, 0.12, -0.05], device=device)
    eps_ouu, sig_ouu = 0.08, 0.22

    def _u0_from_a(a_vec: torch.Tensor) -> torch.Tensor:
        return (
            c0_base
            + a_vec[0] * torch.cos(2.0 * math.pi * x_grid)
            + a_vec[1] * torch.sin(2.0 * math.pi * x_grid)
            + a_vec[2] * torch.cos(4.0 * math.pi * x_grid)
        ).unsqueeze(0)

    # Reference interior target field: mean terminal state of a_tar
    with torch.no_grad():
        u_tar_wce = solve_classical_wce_allencahn(
            _u0_from_a(a_tar), eps=eps_ouu, sigma=sig_ouu, index_set=idx_ref,
            triple_product=tri_ref, kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_last,
        )
        u_tar = u_tar_wce[0, 0, :, 0].detach()

    def _wce_risk_tensor(
        u_T_modes: torch.Tensor, tp: WickTripleProduct | None, beta: float, a_vec: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # u_T_modes: (J, Nx)
        mean_err = ((u_T_modes[0] - u_tar) ** 2).mean()
        var_sum = (u_T_modes[1:] ** 2).sum(dim=0).mean()
        exp_track = mean_err + var_sum
        if tp is not None:
            u2_modes = fast_wick_triple_product(u_T_modes.unsqueeze(0), u_T_modes.unsqueeze(0), tp)[0]
            y_modes = u2_modes.mean(dim=-1)
            sd_energy = torch.sqrt(y_modes[1:].pow(2).sum() + 1.0e-12)
        else:
            # P=1 exact Gaussian first-order variance of ||u||^2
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
            "mc_exp_track": float(e_mc.item()),
            "mc_sd_energy": float(sd_mc.item()),
        }

    def _is_interior(a_np: np.ndarray, tol: float = 1.0e-2) -> bool:
        return all((lo + tol) < float(val) < (hi - tol) for val, (lo, hi) in zip(a_np, bounds))

    lb_t = torch.tensor([b[0] for b in bounds], device=device)
    ub_t = torch.tensor([b[1] for b in bounds], device=device)
    eps_t = torch.tensor([eps_ouu], device=device)
    sig_t = torch.tensor([sig_ouu], device=device)
    th_t = normalize_ac_theta(eps_t, sig_t)

    surrogate_sweeps: Dict[str, List[Dict[str, object]]] = {"Kt5_P1": [], "Kt5_P2": []}
    for label, mdl, idx_c, tp_c in (
        ("Kt5_P1", m_p1, idx_p1, None),
        ("Kt5_P2", m_p2, idx_p2, tri_p2),
    ):
        feats_c = idx_c.features(device=device)
        orders_c = idx_c.orders.to(device)
        for beta in betas:
            # Map box via sigmoid so Adam stays strictly in-distribution
            a_norm0 = ((a_init - lb_t) / (ub_t - lb_t)).clamp(0.01, 0.99)
            z = torch.logit(a_norm0).detach().clone().requires_grad_(True)
            opt_a = torch.optim.Adam([z], lr=0.05)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            surr_risk = 0.0
            for _st in range(ouu_steps):
                a_cur = lb_t + (ub_t - lb_t) * torch.sigmoid(z)
                u_p = mdl(_u0_from_a(a_cur), th_t, x_grid, t_last, feats_c, orders_c, sig_t, shift_t=None)["u"][0, :, :, 0]
                r_obj, _, _ = _wce_risk_tensor(u_p, tp_c, beta, a_cur)
                opt_a.zero_grad()
                r_obj.backward()
                opt_a.step()
                surr_risk = float(r_obj.item())
            if device.type == "cuda":
                torch.cuda.synchronize()
            wall_s = time.perf_counter() - t0
            a_opt = (lb_t + (ub_t - lb_t) * torch.sigmoid(z)).detach().cpu().numpy()
            truth = _eval_truth(a_opt, beta)
            surrogate_sweeps[label].append({
                "beta": beta,
                "a_opt": a_opt.tolist(),
                "is_interior": _is_interior(a_opt),
                "surrogate_risk": surr_risk,
                "wall_s": wall_s,
                "rel_surr_err": abs(surr_risk - truth["wce_risk"]) / max(abs(truth["wce_risk"]), 1e-8),
                **truth,
            })

    # Executed classical baselines: L-BFGS-B with PyTorch autodiff/adjoint WCE AND L-BFGS-B FD-WCE
    wce_ad_runs: List[Dict[str, object]] = []
    wce_fd_runs: List[Dict[str, object]] = []
    a0_np = a_init.detach().cpu().numpy().astype(np.float64)

    for beta in betas:
        # 1. Executed L-BFGS-B + exact PyTorch autodiff through matched (Kt=5, P=2) Classical WCE
        ad_evals = {"n": 0}
        def _val_and_grad(a_np: np.ndarray) -> tuple[float, np.ndarray]:
            ad_evals["n"] += 1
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
        res_ad = minimize(_val_and_grad, a0_np, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": max_iter_lbfgs})
        if device.type == "cuda":
            torch.cuda.synchronize()
        ad_s = time.perf_counter() - t0
        tr_ad = _eval_truth(res_ad.x, beta)
        wce_ad_runs.append({
            "beta": beta, "a_opt": res_ad.x.tolist(), "is_interior": _is_interior(res_ad.x),
            "evals": ad_evals["n"], "wall_s": ad_s, "opt_risk": float(res_ad.fun), **tr_ad,
        })

        # 2. Executed L-BFGS-B + FD-WCE (no extrapolation)
        fd_evals = {"n": 0}
        def _val_only(a_np: np.ndarray) -> float:
            fd_evals["n"] += 1
            with torch.no_grad():
                a_t = torch.tensor(a_np, dtype=torch.float32, device=device)
                uw = solve_classical_wce_allencahn(
                    _u0_from_a(a_t), eps=eps_ouu, sigma=sig_ouu, index_set=idx_ref,
                    triple_product=tri_ref, kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_last,
                )[0, :, :, 0]
                rw, _, _ = _wce_risk_tensor(uw, tri_ref, beta, a_t)
            return float(rw.item())

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res_fd = minimize(_val_only, a0_np, method="L-BFGS-B", jac=False, bounds=bounds, options={"maxiter": max_iter_lbfgs})
        if device.type == "cuda":
            torch.cuda.synchronize()
        fd_s = time.perf_counter() - t0
        tr_fd = _eval_truth(res_fd.x, beta)
        wce_fd_runs.append({
            "beta": beta, "a_opt": res_fd.x.tolist(), "is_interior": _is_interior(res_fd.x),
            "evals": fd_evals["n"], "wall_s": fd_s, "opt_risk": float(res_fd.fun), **tr_fd,
        })
        print(
            f"[4C OUU beta={beta:.1f}] AD-WCE={ad_s:.2f}s({ad_evals['n']}ev) risk={tr_ad['wce_risk']:.4f} | "
            f"FD-WCE={fd_s:.2f}s({fd_evals['n']}ev) | "
            f"P2={surrogate_sweeps['Kt5_P2'][-1]['wall_s']:.2f}s risk={surrogate_sweeps['Kt5_P2'][-1]['wce_risk']:.4f} "
            f"(surr_err={surrogate_sweeps['Kt5_P2'][-1]['rel_surr_err']:.3f}, int={surrogate_sweeps['Kt5_P2'][-1]['is_interior']})",
            flush=True,
        )

    tot_p1 = sum(r["wall_s"] for r in surrogate_sweeps["Kt5_P1"])
    tot_p2 = sum(r["wall_s"] for r in surrogate_sweeps["Kt5_P2"])
    tot_ad = sum(r["wall_s"] for r in wce_ad_runs)
    tot_fd = sum(r["wall_s"] for r in wce_fd_runs)

    return {
        "c0_base": c0_base,
        "bounds": bounds,
        "a_tar": a_tar.tolist(),
        "a_init": a_init.tolist(),
        "eps": eps_ouu,
        "sigma": sig_ouu,
        "betas": betas,
        "train_Kt5_P2_s": tr_p2_s,
        "surrogate_sweeps": surrogate_sweeps,
        "classical_wce_lbfgs_ad": wce_ad_runs,
        "classical_wce_lbfgs_fd": wce_fd_runs,
        "totals_5query": {
            "surr_P1_s": tot_p1,
            "surr_P2_s": tot_p2,
            "wce_ad_s": tot_ad,
            "wce_fd_s": tot_fd,
            "speedup_P2_vs_ad": tot_ad / max(tot_p2, 1e-6),
            "speedup_P2_vs_fd": tot_fd / max(tot_p2, 1e-6),
            "speedup_P1_vs_ad": tot_ad / max(tot_p1, 1e-6),
            "speedup_P1_vs_fd": tot_fd / max(tot_p1, 1e-6),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--output-dir", type=str, default="results/milestone4")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(4)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    part_4a = run_part_4a_burgers(device, args.smoke, out_dir)
    part_4b, saved_models = run_part_4b_closed_loop_and_gate(device, args.smoke, out_dir)
    part_4c = run_part_4c_nonlinear_ouu(device, args.smoke, out_dir, saved_models)

    summary = {
        "device": str(device),
        "smoke": args.smoke,
        "total_elapsed_s": time.perf_counter() - t0,
        "part_4a_burgers_deconfound_overshoot_dwr": part_4a,
        "part_4b_closed_loop_and_dp_gate": part_4b,
        "part_4c_nonlinear_interior_ouu": part_4c,
    }
    out_json = out_dir / "summary_milestone4_strengthening.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_json} in {summary['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
