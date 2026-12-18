"""Milestone 3: Anisotropic (Kt, P) Allen-Cahn + Risk-Averse OUU + Burgers Mode-0 Fix.

Runs three GPU-benchmarked parts (and fast CPU --smoke verification):
  Part 3A: Allen-Cahn 3-seed comparison across Kt5_P1 (J=16), Kt3_P2 (J=55),
           and Kt5_P2 (J=136) vs Kt7_P2 (J=253) for Q_st, Q_T, Q_loc + 3-way DWR audit.
  Part 3B: Differentiable Goal-Oriented Risk-Averse OUU
           min_a E[Q_f] + beta * SD[Q_f], comparing surrogate OUU wall-clock & accuracy
           against Classical WCE (Kt7_P2) and Monte Carlo (N_mc=500).
  Part 3C: Burgers 3-seed verification of mode-0-unweighted signed_comp_energy vs uniform.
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

import torch

from experiments.run_milestone2_burgers_gpu import (
    evaluate_model_regime,
    normalize_burgers_theta,
    train_single_run as train_burgers_run,
    update_ema,
)
from src.diagnostics import (
    compute_qois,
    compute_top20_grad_mask,
    estimate_3way_dwr_allencahn,
    sample_periodic_initial_conditions,
    solve_classical_wce_allencahn,
    solve_classical_wce_burgers,
    solve_mc_allencahn,
)
from src.models import TransportAlignedPIWCEDeepONet
from src.training import compute_allencahn_wce_loss, compute_spectral_derivatives
from src.wce import MultiIndexSet, WickTripleProduct


def normalize_ac_theta(
    eps: torch.Tensor,
    sigma: torch.Tensor,
    eps_range: tuple[float, float] = (0.04, 0.12),
    sig_range: tuple[float, float] = (0.05, 0.25),
) -> torch.Tensor:
    eps_mid = 0.5 * (eps_range[0] + eps_range[1])
    eps_half = 0.5 * (eps_range[1] - eps_range[0])
    sig_mid = 0.5 * (sig_range[0] + sig_range[1])
    sig_half = 0.5 * (sig_range[1] - sig_range[0])
    return torch.stack([(eps - eps_mid) / eps_half, (sigma - sig_mid) / sig_half], dim=-1)


def _agg(runs: List[Dict[str, float]], key: str) -> Dict[str, float]:
    vals = [r[key] for r in runs]
    return {
        "mean": statistics.mean(vals),
        "std": 0.0 if len(vals) <= 1 else statistics.stdev(vals),
    }


def train_allencahn_run(
    seed: int,
    device: torch.device,
    nx: int,
    nt: int,
    kx: int,
    kt: int,
    p_ord: int,
    epochs: int,
    batch_size: int,
    lr: float,
    hidden: tuple[int, ...],
    latent_r: int,
    latent_low: int,
    idx_set: MultiIndexSet,
    triple_product: WickTripleProduct | None,
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
) -> tuple[torch.nn.Module, float]:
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

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.05)
    gen = torch.Generator(device=device).manual_seed(seed * 200 + 7)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for _ep in range(epochs):
        u0_b = sample_periodic_initial_conditions(batch_size, x_grid, generator=gen)
        eps_b = torch.empty(batch_size, device=device).uniform_(0.04, 0.12, generator=gen)
        sig_b = torch.empty(batch_size, device=device).uniform_(0.05, 0.25, generator=gen)
        theta_b = normalize_ac_theta(eps_b, sig_b)

        u = model(u0_b, theta_b, x_grid, t_grid, feats, orders, sig_b, shift_t=None)["u"]
        derivs = compute_spectral_derivatives(u, t_grid)
        losses = compute_allencahn_wce_loss(
            u=u,
            u_t=derivs["u_t"],
            u_xx=derivs["u_xx"],
            u0_col=u0_b,
            eps=eps_b,
            sigma=sig_b,
            x_grid=x_grid,
            t_grid=t_grid,
            index_set=idx_set,
            triple_product=triple_product,
            num_modes_kx=kx,
            num_modes_kt=kt,
            active_order=p_ord,
            lambda_ic=10.0,
            parseval_loss=True,
            causal_eps=1.0,
            order0_weight=10.0,
            order1_weight=2.0,
            order2_weight=1.0,
            use_triangular_stopgrad=True,
        )
        opt.zero_grad()
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        update_ema(ema_model, model, decay=min(0.999, (1.0 + _ep) / (10.0 + _ep)))

    if device.type == "cuda":
        torch.cuda.synchronize()
    return ema_model, time.perf_counter() - t0


def run_part_3a_and_3b(
    device: torch.device,
    smoke: bool,
    out_dir: Path,
) -> tuple[Dict[str, object], Dict[str, object]]:
    if smoke:
        nx, nt = 32, 11
        kx = 2
        kt_ref, p_ref = 3, 2
        epochs = 3
        batch_size = 4
        n_test = 2
        dt_wce = 5.0e-3
        seeds = [42]
        hidden = (32, 32)
        latent_r, latent_low = 32, 16
        ouu_steps, n_mc = 5, 16
        configs = [(3, 1), (2, 2), (3, 2)]
    else:
        nx, nt = 64, 32
        kx = 3
        kt_ref, p_ref = 7, 2
        epochs = 1500
        batch_size = 16
        n_test = 12
        dt_wce = 4.0e-3
        seeds = [42, 43, 44]
        hidden = (256, 256, 256)
        latent_r, latent_low = 256, 128
        ouu_steps, n_mc = 150, 500
        configs = [(5, 1), (3, 2), (5, 2)]

    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)
    idx_ref = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=p_ref)
    tri_ref = WickTripleProduct(idx_ref).to(device)

    gen_te = torch.Generator(device=device).manual_seed(2026)
    u0_test = sample_periodic_initial_conditions(n_test, x_grid, generator=gen_te)
    regimes = [("ID_eps0.08_sig0.12", 0.08, 0.12), ("OOD_eps0.08_sig0.25", 0.08, 0.25)]

    refs: Dict[str, torch.Tensor] = {}
    q_refs: Dict[str, Dict[str, torch.Tensor]] = {}
    loc_masks: Dict[str, torch.Tensor] = {}
    wce_ref_times: Dict[str, float] = {}
    for rname, eps_v, sig_v in regimes:
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        refs[rname] = solve_classical_wce_allencahn(
            u0_test, eps=eps_v, sigma=sig_v, index_set=idx_ref, triple_product=tri_ref,
            kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_grid,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        wce_ref_times[rname] = time.perf_counter() - t0
        loc_masks[rname] = compute_top20_grad_mask(refs[rname][:, 0])
        q_refs[rname] = compute_qois(refs[rname], t_grid, loc_mask=loc_masks[rname])

    part_3a: Dict[str, object] = {
        "wce_ref_Kt7_P2_time_s": wce_ref_times,
        "configs": {},
        "dwr_audit": {},
    }
    seed0_models: Dict[str, tuple[torch.nn.Module, MultiIndexSet, WickTripleProduct | None, int, int]] = {}

    for kt_c, p_c in configs:
        idx_c = MultiIndexSet(num_modes_k=kx * kt_c, max_order_p=p_c)
        tri_c = WickTripleProduct(idx_c).to(device)
        cname = f"Kt{kt_c}_P{p_c}_J{idx_c.num_indices}"
        feats_c = idx_c.features(device=device)
        orders_c = idx_c.orders.to(device)

        per_reg_runs: Dict[str, List[Dict[str, float]]] = {r: [] for r, _, _ in regimes}
        train_times = []
        for s in seeds:
            model, tr_s = train_allencahn_run(
                seed=s,
                device=device,
                nx=nx,
                nt=nt,
                kx=kx,
                kt=kt_c,
                p_ord=p_c,
                epochs=epochs,
                batch_size=batch_size,
                lr=1.0e-3,
                hidden=hidden,
                latent_r=latent_r,
                latent_low=latent_low,
                idx_set=idx_c,
                triple_product=tri_c,
                x_grid=x_grid,
                t_grid=t_grid,
            )
            train_times.append(tr_s)
            if s == seeds[0]:
                seed0_models[cname] = (model, idx_c, tri_c, kt_c, p_c)

            for rname, eps_v, sig_v in regimes:
                eps_t = torch.full((n_test,), eps_v, device=device)
                sig_t = torch.full((n_test,), sig_v, device=device)
                theta = normalize_ac_theta(eps_t, sig_t)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                ti0 = time.perf_counter()
                with torch.no_grad():
                    u_nn = model(u0_test, theta, x_grid, t_grid, feats_c, orders_c, sig_t, shift_t=None)["u"]
                if device.type == "cuda":
                    torch.cuda.synchronize()
                inf_s = time.perf_counter() - ti0

                q_nn = compute_qois(u_nn, t_grid, loc_mask=loc_masks[rname])
                q_r = q_refs[rname]
                e_mean = float(
                    ((u_nn[:, 0] - refs[rname][:, 0]).pow(2).sum(dim=(1, 2)).sqrt()
                     / (refs[rname][:, 0].pow(2).sum(dim=(1, 2)).sqrt() + 1e-12)).mean()
                )
                run_row = {
                    "seed": s,
                    "e_mean": e_mean,
                    "rel_err_Q_st": float((q_nn["Q_st"] - q_r["Q_st"]).abs().mean() / (q_r["Q_st"].abs().mean() + 1e-12)),
                    "rel_err_Q_T": float((q_nn["Q_T"] - q_r["Q_T"]).abs().mean() / (q_r["Q_T"].abs().mean() + 1e-12)),
                    "rel_err_Q_loc": float((q_nn["Q_loc"] - q_r["Q_loc"]).abs().mean() / (q_r["Q_loc"].abs().mean() + 1e-12)),
                    "infer_s": inf_s,
                }
                per_reg_runs[rname].append(run_row)

        cfg_out: Dict[str, object] = {"train_s_mean": statistics.mean(train_times), "regimes": {}}
        for rname, _, _ in regimes:
            runs = per_reg_runs[rname]
            agg = {k: _agg(runs, k) for k in ("e_mean", "rel_err_Q_st", "rel_err_Q_T", "rel_err_Q_loc", "infer_s")}
            cfg_out["regimes"][rname] = {"summary": agg, "runs": runs}
            print(
                f"[AC {cname:13s} | {rname:19s}] "
                f"e_mean={agg['e_mean']['mean']:.4f}, "
                f"err_Q_st={agg['rel_err_Q_st']['mean']:.4f}, "
                f"err_Q_T={agg['rel_err_Q_T']['mean']:.4f}, "
                f"err_Q_loc={agg['rel_err_Q_loc']['mean']:.4f}, tr={cfg_out['train_s_mean']:.1f}s",
                flush=True,
            )
        part_3a["configs"][cname] = cfg_out

    # DWR audit on seed-42 P=2 models against Kt_ref
    n_dwr = min(4, n_test)
    nx_dwr = min(nx, 32)
    stride = max(1, nx // nx_dwr)
    x_dwr = torch.linspace(0.0, 1.0, nx_dwr + 1, device=device)[:-1]
    u0_b_dwr = u0_test[:n_dwr]
    u0_dwr = u0_b_dwr[:, ::stride].contiguous()

    for rname, eps_v, sig_v in regimes:
        u_ref_ex = solve_classical_wce_allencahn(
            u0_dwr, eps=eps_v, sigma=sig_v, index_set=idx_ref, triple_product=tri_ref,
            kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_grid,
        )
        lm = compute_top20_grad_mask(u_ref_ex[:, 0])
        q_ref_ex = compute_qois(u_ref_ex, t_grid, loc_mask=lm)
        part_3a["dwr_audit"][rname] = {}

        for cname, (mdl, idx_c, tri_c, kt_c, p_c) in seed0_models.items():
            feats_c = idx_c.features(device=device)
            orders_c = idx_c.orders.to(device)
            eps_t = torch.full((n_dwr,), eps_v, device=device)
            sig_t = torch.full((n_dwr,), sig_v, device=device)
            theta = normalize_ac_theta(eps_t, sig_t)
            with torch.no_grad():
                u_hat = mdl(u0_b_dwr, theta, x_dwr, t_grid, feats_c, orders_c, sig_t, shift_t=None)["u"]
            derivs = compute_spectral_derivatives(u_hat, t_grid)
            res_act = compute_allencahn_wce_loss(
                u=u_hat, u_t=derivs["u_t"], u_xx=derivs["u_xx"], u0_col=u0_dwr,
                eps=eps_t, sigma=sig_t, x_grid=x_dwr, t_grid=t_grid,
                index_set=idx_c, triple_product=tri_c, num_modes_kx=kx, num_modes_kt=kt_c,
                active_order=p_c, use_triangular_stopgrad=False,
            )["residual"]
            u_act_ex = solve_classical_wce_allencahn(
                u0_dwr, eps=eps_v, sigma=sig_v, index_set=idx_c, triple_product=tri_c,
                kx=kx, kt=kt_c, dt=dt_wce, t_record=t_grid,
            )
            q_act_ex = compute_qois(u_act_ex, t_grid, loc_mask=lm)
            q_hat = compute_qois(u_hat, t_grid, loc_mask=lm)
            c_dwr = {}
            for qname in ("Q_st", "Q_T"):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                td0 = time.perf_counter()
                dwr = estimate_3way_dwr_allencahn(
                    u_act=u_hat, res_act=res_act, u0_col=u0_dwr, idx_act=idx_c, idx_ref=idx_ref,
                    kx=kx, kt_act=kt_c, kt_ref=kt_ref, p_act=p_c, t_rec=t_grid,
                    eps=eps_v, sigma=sig_v, qname=qname, loc_mask=lm, dt=dt_wce,
                    triple_act=tri_c, triple_ref=tri_ref,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                dwr_s = time.perf_counter() - td0
                err_nn = float((q_act_ex[qname] - q_hat[qname]).mean().item())
                err_kt = float((q_ref_ex[qname] - q_act_ex[qname]).mean().item())
                c_dwr[qname] = {
                    **dwr,
                    "dwr_wall_s": dwr_s,
                    "err_NN_true": err_nn,
                    "err_Kt_true": err_kt,
                    "I_eff_Kt": dwr["eta_Kt_net"] / err_kt if abs(err_kt) > 1e-12 else float("nan"),
                }
            part_3a["dwr_audit"][rname][cname] = c_dwr

    # Part 3B: Risk-Averse OUU: min_{a in [-0.5, 0.5]^3} E[Q_f(u)] + beta * SD[Q_f(u)]
    eps_ouu, sig_ouu, beta = 0.08, 0.20, 1.0
    f_sensor = torch.cos(2.0 * math.pi * x_grid)

    def _u0_from_a(a: torch.Tensor) -> torch.Tensor:
        return (
            0.5
            + a[0] * torch.cos(2.0 * math.pi * x_grid)
            + a[1] * torch.sin(2.0 * math.pi * x_grid)
            + a[2] * torch.cos(4.0 * math.pi * x_grid)
        ).unsqueeze(0)

    def _eval_true_wce_and_mc_risk(a_vec: torch.Tensor) -> Dict[str, float]:
        u0_a = _u0_from_a(a_vec)
        if device.type == "cuda":
            torch.cuda.synchronize()
        tw0 = time.perf_counter()
        u_w = solve_classical_wce_allencahn(
            u0_a, eps=eps_ouu, sigma=sig_ouu, index_set=idx_ref, triple_product=tri_ref,
            kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_grid[-1:],
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        wce_s = time.perf_counter() - tw0
        qf_modes = (u_w[0, :, :, -1] * f_sensor.unsqueeze(0)).mean(dim=-1)
        mean_w = float(qf_modes[0].item())
        sd_w = float(qf_modes[1:].pow(2).sum().clamp_min(1e-12).sqrt().item())

        if device.type == "cuda":
            torch.cuda.synchronize()
        tm0 = time.perf_counter()
        u_mc_T = solve_mc_allencahn(
            u0_a[0], eps=eps_ouu, sigma=sig_ouu, n_mc=n_mc, kx=kx, dt=dt_wce, t_max=1.0, seed=777
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        mc_s = time.perf_counter() - tm0
        qf_mc = (u_mc_T * f_sensor.unsqueeze(0)).mean(dim=-1)
        mean_mc = float(qf_mc.mean().item())
        sd_mc = float(qf_mc.std(unbiased=False).item())
        return {
            "wce_risk": mean_w + beta * sd_w,
            "wce_mean": mean_w,
            "wce_sd": sd_w,
            "wce_single_s": wce_s,
            "mc_risk": mean_mc + beta * sd_mc,
            "mc_mean": mean_mc,
            "mc_sd": sd_mc,
            "mc_single_s": mc_s,
        }

    a_init = torch.tensor([0.25, -0.20, 0.15], device=device)
    init_truth = _eval_true_wce_and_mc_risk(a_init)
    part_3b: Dict[str, object] = {
        "beta": beta,
        "ouu_steps": ouu_steps,
        "n_mc_ref": n_mc,
        "a_init": a_init.tolist(),
        "init_truth": init_truth,
        "surrogates": {},
    }

    for cname, (mdl, idx_c, _tri_c, _kt_c, _p_c) in seed0_models.items():
        feats_c = idx_c.features(device=device)
        orders_c = idx_c.orders.to(device)
        eps_t = torch.tensor([eps_ouu], device=device)
        sig_t = torch.tensor([sig_ouu], device=device)
        theta_t = normalize_ac_theta(eps_t, sig_t)
        t_last = t_grid[-1:]

        z = torch.atanh((a_init / 0.5).clamp(-0.99, 0.99)).detach().clone().requires_grad_(True)
        opt_a = torch.optim.Adam([z], lr=0.05)

        if device.type == "cuda":
            torch.cuda.synchronize()
        to0 = time.perf_counter()
        surr_risk = 0.0
        for _st in range(ouu_steps):
            a_cur = 0.5 * torch.tanh(z)
            u0_a = _u0_from_a(a_cur)
            u_pred_T = mdl(u0_a, theta_t, x_grid, t_last, feats_c, orders_c, sig_t, shift_t=None)["u"][0, :, :, 0]
            qf_m = (u_pred_T * f_sensor.unsqueeze(0)).mean(dim=-1)
            risk_obj = qf_m[0] + beta * torch.sqrt(qf_m[1:].pow(2).sum() + 1.0e-12)
            opt_a.zero_grad()
            risk_obj.backward()
            opt_a.step()
            surr_risk = float(risk_obj.item())
        if device.type == "cuda":
            torch.cuda.synchronize()
        ouu_wall_s = time.perf_counter() - to0

        a_opt = (0.5 * torch.tanh(z)).detach()
        opt_truth = _eval_true_wce_and_mc_risk(a_opt)
        proj_wce_fd_s = ouu_steps * 4 * opt_truth["wce_single_s"]
        proj_mc_fd_s = ouu_steps * 4 * opt_truth["mc_single_s"]
        part_3b["surrogates"][cname] = {
            "a_opt": a_opt.tolist(),
            "surrogate_risk": surr_risk,
            "ouu_wall_s": ouu_wall_s,
            "proj_classical_wce_fd_s": proj_wce_fd_s,
            "proj_mc_fd_s": proj_mc_fd_s,
            "speedup_vs_wce_fd": proj_wce_fd_s / max(ouu_wall_s, 1e-6),
            "speedup_vs_mc_fd": proj_mc_fd_s / max(ouu_wall_s, 1e-6),
            "opt_truth": opt_truth,
        }
        print(
            f"[OUU {cname:13s}] risk_init={init_truth['mc_risk']:.4f} -> "
            f"risk_opt_MC={opt_truth['mc_risk']:.4f} (WCE={opt_truth['wce_risk']:.4f}) | "
            f"wall={ouu_wall_s:.2f}s vs MC_FD~{proj_mc_fd_s:.1f}s",
            flush=True,
        )

    return part_3a, part_3b


def run_part_3c_burgers_fix(
    device: torch.device,
    smoke: bool,
) -> Dict[str, object]:
    if smoke:
        nx, nt = 32, 11
        kx, kt, p_ord = 2, 2, 2
        epochs, batch_size, n_test, dt_wce = 4, 4, 2, 5.0e-3
        seeds = [42]
        hidden, latent_r, latent_low = (32, 32), 32, 16
    else:
        nx, nt = 64, 32
        kx, kt, p_ord = 3, 5, 2
        epochs, batch_size, n_test, dt_wce = 3000, 16, 12, 2.0e-3
        seeds = [42, 43, 44]
        hidden, latent_r, latent_low = (256, 256, 256), 256, 128

    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)
    idx_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=p_ord)
    tp = WickTripleProduct(idx_set).to(device)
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

    out: Dict[str, object] = {"epochs": epochs, "schemes": {}}
    mkeys = ["e_mean", "e_var", "e_ord1", "e_ord2", "B_norm", "B_proj", "rad_frac", "top20_comp_var_err_share"]
    for sc in ("uniform", "signed_comp", "signed_comp_energy"):
        per_reg: Dict[str, List[Dict[str, float]]] = {r: [] for r, _, _ in regimes}
        tr_times = []
        for s in seeds:
            model, tr_s = train_burgers_run(
                scheme=sc, seed=s, device=device, nx=nx, nt=nt, kx=kx, kt=kt, p_ord=p_ord,
                epochs=epochs, batch_size=batch_size, lr=1.0e-3, c_comp=2.0, lambda_eng=0.5,
                hidden=hidden, latent_r=latent_r, latent_low=latent_low,
                idx_set=idx_set, triple_product=tp, x_grid=x_grid, t_grid=t_grid,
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
                f"[Burgers-Mode0Fix {sc:18s} | {rname:18s}] "
                f"e_mean={agg['e_mean']['mean']:.4f}, e_var={agg['e_var']['mean']:.4f}+/-{agg['e_var']['std']:.4f}, "
                f"B_norm={agg['B_norm']['mean']:+.4f}, rad_frac={agg['rad_frac']['mean']:.3f}, tr={sc_res['train_s_mean']:.1f}s",
                flush=True,
            )
        out["schemes"][sc] = sc_res
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--output-dir", type=str, default="results/milestone3")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(4)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    part_3a, part_3b = run_part_3a_and_3b(device, args.smoke, out_dir)
    part_3c = run_part_3c_burgers_fix(device, args.smoke)
    summary = {
        "device": str(device),
        "smoke": args.smoke,
        "total_elapsed_s": time.perf_counter() - t0,
        "part_3a_allencahn_adaptive_kt_p": part_3a,
        "part_3b_risk_averse_ouu": part_3b,
        "part_3c_burgers_mode0_fix": part_3c,
    }
    out_json = out_dir / "summary_milestone3_adaptive_ouu.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_json} in {summary['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
