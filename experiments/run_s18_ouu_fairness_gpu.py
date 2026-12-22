"""Milestone S18 (v31): Unified Single-Session OUU Fairness Benchmark (incl. Supervised WCE-DeepONet).

Compares on 1D Allen-Cahn risk-averse OUU (d_a=3 60 queries & d_a=6 20 queries, 3 seeds 42, 43, 44)
in ONE unified T4 GPU session against the SAME AD-WCE (unrolled autograd) & FD-WCE baselines:
  1. Label-free PI-WCE Surr (5,1), Surr (5,2), and Surr (5,2) + 1-step classical polish.
  2. Supervised Data-Driven WCE-DeepONet (N_data = 32 and N_data = 64 classical WCE (5,2) solves)
     — explicitly reporting data_gen_s + train_s + online_ouu_s + suboptimality (McGreivy & Hakim 2024 fairness!).
  3. Both single-stage break-even AND full Algorithm-1 ((3,1)+(5,1)+(5,2)+DWR) amortized break-even.
  4. 4000-sample Ito MC verification on representative 3-seed d_a=3 and d_a=6 optima.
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

from experiments.run_s13_multiseed_ouu_dwr_gpu import (
    _agg,
    _build_ac_model,
    _normalize_ac_theta,
    _set_seed,
    _train_ac_model,
    _update_ema,
)
from src.diagnostics.dwr_allencahn import (
    estimate_ouu_risk_dwr_allencahn,
    solve_classical_wce_allencahn,
    solve_mc_allencahn,
)
from src.diagnostics.dwr_wce import fast_wick_triple_product
from src.training.allencahn_adaptive_loss import compute_allencahn_wce_loss
from src.training.burgers_energy_loss import compute_spectral_derivatives
from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import WickTripleProduct


def _train_supervised_ac_model(
    cfg: Dict[str, object],
    u0_fn,
    bounds: List[tuple[float, float]],
    n_data: int,
    eps_ouu: float,
    sig_ouu: float,
    idx_p2: MultiIndexSet,
    tri_p2: WickTripleProduct,
    kx: int,
    kt_p2: int,
    dt_wce: float,
    x_o: torch.Tensor,
    t_last: torch.Tensor,
    seed: int,
    device: torch.device,
    smoke: bool,
) -> tuple[torch.nn.Module, float, float]:
    """Generate n_data labeled WCE (5,2) terminal profiles & train supervised WCE-DeepONet."""
    feats = idx_p2.features(device=device)
    orders = idx_p2.orders.to(device)
    gen = torch.Generator(device="cpu").manual_seed(seed * 500 + n_data)

    # 1. Data generation timing
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0_d = time.perf_counter()
    u0_list, y_list = [], []
    with torch.no_grad():
        for _ in range(n_data):
            a_l = [
                float(torch.empty(1).uniform_(lo, hi, generator=gen).item())
                for lo, hi in bounds
            ]
            u0_i = u0_fn(torch.tensor(a_l, dtype=torch.float32, device=device))
            y_i = solve_classical_wce_allencahn(
                u0_i, eps=eps_ouu, sigma=sig_ouu, index_set=idx_p2, triple_product=tri_p2,
                kx=kx, kt=kt_p2, dt=dt_wce, t_record=t_last,
            )[0, :, :, 0]  # (J, Nx)
            u0_list.append(u0_i[0])
            y_list.append(y_i)
    if device.type == "cuda":
        torch.cuda.synchronize()
    data_gen_s = time.perf_counter() - t0_d
    u0_tr = torch.stack(u0_list, dim=0)
    y_tr = torch.stack(y_list, dim=0)  # (N, J, Nx)
    eps_t = torch.full((n_data,), eps_ouu, device=device)
    sig_t = torch.full((n_data,), sig_ouu, device=device)
    th_t = _normalize_ac_theta(eps_t, sig_t)

    # 2. Supervised MSE training (with EMA warmup)
    _set_seed(seed + 1000)
    model = _build_ac_model(cfg, feats.shape[-1], device, smoke=smoke)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.Adam(model.parameters(), lr=2.0e-3)
    epochs = 20 if smoke else 1500
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1.0e-4)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0_t = time.perf_counter()
    for ep in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        pred = model(u0_tr, th_t, x_o, t_last, feats, orders, sig_t, shift_t=None)["u"][..., 0]
        # Scale-balanced loss between mode 0 and stochastic modes
        loss_0 = ((pred[:, 0] - y_tr[:, 0]) ** 2).mean()
        loss_hi = (((pred[:, 1:] - y_tr[:, 1:]) / sig_ouu) ** 2).mean()
        loss = loss_0 + 5.0 * loss_hi
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        _update_ema(ema, model, min(0.999, (1.0 + ep) / (10.0 + ep)))
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0_t
    ema.eval()
    return ema, float(data_gen_s), float(train_s)


def main() -> None:
    parser = argparse.ArgumentParser(description="S18 Unified 3-Seed OUU Fairness Benchmark")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", type=str, default="results/s18_ouu_fairness")
    parser.add_argument("--config", type=str, default="configs/allencahn_enriched.yaml")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with Path(args.config).open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    device = torch.device("cpu" if args.smoke else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[S18] device={device}, smoke={args.smoke}", flush=True)

    if args.smoke:
        seeds, kx, kt_p1, kt_p2, kt_ref = [42], 2, 2, 2, 3
        nx_o, nt_o, dt_wce, max_it = 32, 11, 1.0e-2, 4
        n_t3, betas3 = 2, [0.0, 2.0]
        n_t6, betas6 = 1, [0.0, 2.0]
        n_data_list = [4]
        n_mc = 128
    else:
        seeds, kx, kt_p1, kt_p2, kt_ref = [42, 43, 44], 3, 5, 5, 7
        nx_o, nt_o, dt_wce, max_it = 64, 32, 4.0e-3, 25
        n_t3, betas3 = 12, [0.0, 0.25, 0.5, 1.0, 2.0]
        n_t6, betas6 = 4, [0.0, 0.5, 1.0, 2.0, 4.0]
        n_data_list = [32, 64]
        n_mc = 4000

    x_o = torch.linspace(0.0, 1.0, nx_o + 1, device=device)[:-1]
    t_o = torch.linspace(0.0, 1.0, nt_o, device=device)
    t_last = t_o[-1:]
    c0_base, eps_ouu, sig_ouu, eps_sd, fd_eps = 0.90, 0.08, 0.22, 1.0e-12, 1.0e-3
    eps_to = torch.tensor([eps_ouu], device=device)
    sig_to = torch.tensor([sig_ouu], device=device)
    th_to = _normalize_ac_theta(eps_to, sig_to)

    idx_31 = MultiIndexSet(num_modes_k=kx * (2 if args.smoke else 3), max_order_p=1)
    idx_p1 = MultiIndexSet(num_modes_k=kx * kt_p1, max_order_p=1)
    idx_p2 = MultiIndexSet(num_modes_k=kx * kt_p2, max_order_p=2)
    idx_ref = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=2)
    tri_p1 = WickTripleProduct(idx_p1).to(device)
    tri_p2 = WickTripleProduct(idx_p2).to(device)
    tri_ref = WickTripleProduct(idx_ref).to(device)
    feats_p1, orders_p1 = idx_p1.features(device=device), idx_p1.orders.to(device)
    feats_p2, orders_p2 = idx_p2.features(device=device), idx_p2.orders.to(device)

    def _risk(u_T: torch.Tensor, tp: WickTripleProduct, beta: float, a_v: torch.Tensor, u_tar: torch.Tensor) -> torch.Tensor:
        e_q1 = ((u_T[0] - u_tar) ** 2).mean() + (u_T[1:] ** 2).sum(dim=0).mean()
        y_m = fast_wick_triple_product(u_T.unsqueeze(0), u_T.unsqueeze(0), tp)[0].mean(dim=-1)
        var_q2 = y_m[1:].pow(2).sum()
        return e_q1 + beta * torch.sqrt(var_q2 + eps_sd) + 0.02 * (a_v ** 2).sum()

    # 1. Train label-free PI-WCE (5,1), (5,2), plus one (3,1) timing to account for full Algorithm-1 exploration cost
    m_31_tmp, ts_31 = _train_ac_model(cfg, 2 if args.smoke else 3, 1, 42, device, smoke=args.smoke)
    del m_31_tmp
    models_p1, models_p2, tr_p1, tr_p2 = {}, {}, {}, {}
    for s in seeds:
        models_p1[s], tr_p1[s] = _train_ac_model(cfg, kt_p1, 1, s, device, smoke=args.smoke)
        models_p2[s], tr_p2[s] = _train_ac_model(cfg, kt_p2, 2, s, device, smoke=args.smoke)
        print(f"[S18 PI-WCE Train s{s}] P1={tr_p1[s]:.1f}s | P2={tr_p2[s]:.1f}s", flush=True)

    def _run_campaign(tag, bounds, a0_np, targets, betas, u0_fn, run_fd: bool) -> Dict[str, object]:
        # Reference AD-WCE (unrolled autograd) & FD-WCE timed in THIS session
        ref_cache, tot_ad_s, tot_fd_s = [], 0.0, 0.0
        for ti, a_tar_l in enumerate(targets):
            with torch.no_grad():
                u_tar = solve_classical_wce_allencahn(
                    u0_fn(torch.tensor(a_tar_l, dtype=torch.float32, device=device)),
                    eps=eps_ouu, sigma=sig_ouu, index_set=idx_ref, triple_product=tri_ref,
                    kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_last,
                )[0, 0, :, 0].detach()
            for beta in betas:
                def _ad_vg(a_np: np.ndarray):
                    at = torch.tensor(a_np, dtype=torch.float32, device=device, requires_grad=True)
                    uw = solve_classical_wce_allencahn(
                        u0_fn(at), eps=eps_ouu, sigma=sig_ouu, index_set=idx_p2,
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
                tot_ad_s += time.perf_counter() - t0

                if run_fd:
                    def _fd_vg(a_np: np.ndarray):
                        with torch.no_grad():
                            def _ev(vec: np.ndarray) -> float:
                                at = torch.tensor(vec, dtype=torch.float32, device=device)
                                uw = solve_classical_wce_allencahn(
                                    u0_fn(at), eps=eps_ouu, sigma=sig_ouu, index_set=idx_p2,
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
                    minimize(_fd_vg, a0_np, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": max_it})
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    tot_fd_s += time.perf_counter() - t0

                a_ad_t = torch.tensor(res_ad.x, dtype=torch.float32, device=device)
                with torch.no_grad():
                    u_ref_ad = solve_classical_wce_allencahn(
                        u0_fn(a_ad_t), eps=eps_ouu, sigma=sig_ouu, index_set=idx_ref,
                        triple_product=tri_ref, kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_last,
                    )[0, :, :, 0]
                    r_ref_ad = float(_risk(u_ref_ad, tri_ref, beta, a_ad_t, u_tar).item())
                ref_cache.append({"ti": ti, "beta": beta, "u_tar": u_tar, "a_ad": res_ad.x.copy(), "r_ref_ad": r_ref_ad})

        n_q = len(ref_cache)
        ad_pq = tot_ad_s / n_q
        fd_pq = tot_fd_s / n_q if run_fd else 0.0

        def _eval_surrogate_method(name: str, get_model_and_off, is_p1: bool = False, polish_1step: bool = False) -> Dict[str, object]:
            seed_rows = []
            for s in seeds:
                mdl, off_s, data_s, tr_s = get_model_and_off(s)
                idx_m = idx_p1 if is_p1 else idx_p2
                tri_m = tri_p1 if is_p1 else tri_p2
                feats_m = feats_p1 if is_p1 else feats_p2
                orders_m = orders_p1 if is_p1 else orders_p2
                tot_on, sub, rel_e, ok_2pt, ok_loc = 0.0, [], [], 0, 0
                mc_err_rep = float("nan")
                for qi, q_item in enumerate(ref_cache):
                    beta, u_tar, r_ref_ad = float(q_item["beta"]), q_item["u_tar"], float(q_item["r_ref_ad"])
                    a_ad_t = torch.tensor(q_item["a_ad"], dtype=torch.float32, device=device)

                    def _vg(a_np: np.ndarray):
                        at = torch.tensor(a_np, dtype=torch.float32, device=device, requires_grad=True)
                        up = mdl(u0_fn(at), th_to, x_o, t_last, feats_m, orders_m, sig_to, shift_t=None)["u"][0, :, :, 0]
                        ro = _risk(up, tri_m, beta, at, u_tar)
                        ro.backward()
                        return float(ro.item()), at.grad.detach().cpu().numpy().astype(np.float64)

                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    res_m = minimize(_vg, a0_np, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": max_it})
                    x_opt = res_m.x
                    if polish_1step:
                        def _ad_1(a_np: np.ndarray):
                            at = torch.tensor(a_np, dtype=torch.float32, device=device, requires_grad=True)
                            uw = solve_classical_wce_allencahn(
                                u0_fn(at), eps=eps_ouu, sigma=sig_ouu, index_set=idx_p2,
                                triple_product=tri_p2, kx=kx, kt=kt_p2, dt=dt_wce, t_record=t_last,
                            )[0, :, :, 0]
                            ro = _risk(uw, tri_p2, beta, at, u_tar)
                            ro.backward()
                            return float(ro.item()), at.grad.detach().cpu().numpy().astype(np.float64)
                        res_p = minimize(_ad_1, x_opt, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 1})
                        x_opt = res_p.x
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    tot_on += time.perf_counter() - t0

                    at_o = torch.tensor(x_opt, dtype=torch.float32, device=device)
                    with torch.no_grad():
                        u_s = mdl(u0_fn(at_o), th_to, x_o, t_last, feats_m, orders_m, sig_to, shift_t=None)["u"][0, :, :, 0]
                        u_s_ad = mdl(u0_fn(a_ad_t), th_to, x_o, t_last, feats_m, orders_m, sig_to, shift_t=None)["u"][0, :, :, 0]
                        u_r = solve_classical_wce_allencahn(
                            u0_fn(at_o), eps=eps_ouu, sigma=sig_ouu, index_set=idx_ref,
                            triple_product=tri_ref, kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_last,
                        )[0, :, :, 0]
                        r_s = float(_risk(u_s, tri_m, beta, at_o, u_tar).item())
                        r_s_ad = float(_risk(u_s_ad, tri_m, beta, a_ad_t, u_tar).item())
                        r_r = float(_risk(u_r, tri_ref, beta, at_o, u_tar).item())
                    gap = max(0.0, r_r - r_ref_ad)
                    sub.append(gap)
                    rel_e.append(abs(r_s - r_r) / max(abs(r_r), 1e-12))
                    d2pt = max(abs(r_r - r_s), abs(r_ref_ad - r_s_ad))
                    if gap <= 2.0 * d2pt + 1e-9:
                        ok_2pt += 1
                    if gap <= 2.0 * abs(r_r - r_s) + 1e-9:
                        ok_loc += 1

                    # Representative 4000-MC check on last query (max beta)
                    if (not is_p1) and (not polish_1step) and name == "pi_wce_p2" and qi == n_q - 1:
                        mc_samples = solve_mc_allencahn(
                            u0_fn(at_o)[0], eps=eps_ouu, sigma=sig_ouu, n_mc=n_mc, kx=kx,
                            dt=dt_wce, t_max=1.0, seed=8080 + s,
                        )
                        e_q1_mc = float(((mc_samples - u_tar.unsqueeze(0)) ** 2).mean().item())
                        e_q1_r = float((((u_r[0] - u_tar) ** 2).mean() + (u_r[1:] ** 2).sum(dim=0).mean()).item())
                        mc_err_rep = abs(e_q1_r - e_q1_mc) / max(abs(e_q1_mc), 1e-12)

                on_pq = tot_on / n_q
                be_ad = off_s / max(ad_pq - on_pq, 1e-9)
                be_fd = (off_s / max(fd_pq - on_pq, 1e-9)) if run_fd else float("nan")
                seed_rows.append({
                    "seed": float(s), "data_gen_s": data_s, "train_s": tr_s, "offline_s": off_s,
                    "online_s": tot_on, "end_to_end_s": off_s + tot_on,
                    "speedup_ad": tot_ad_s / max(tot_on, 1e-9),
                    "speedup_fd": (tot_fd_s / max(tot_on, 1e-9)) if run_fd else float("nan"),
                    "be_ad": be_ad, "be_fd": be_fd,
                    "surr_rel_err": float(np.mean(rel_e)),
                    "subopt_mean": float(np.mean(sub)), "subopt_max": float(np.max(sub)),
                    "cov_2pt": ok_2pt / n_q, "cov_loc": ok_loc / n_q,
                    "mc_eq1_rel_err_last_q": mc_err_rep,
                })
            mkeys = ["data_gen_s", "train_s", "offline_s", "online_s", "end_to_end_s", "speedup_ad", "speedup_fd",
                     "be_ad", "be_fd", "surr_rel_err", "subopt_mean", "subopt_max", "cov_2pt", "cov_loc", "mc_eq1_rel_err_last_q"]
            out = {"per_seed": seed_rows, "summary": {k: _agg([r[k] for r in seed_rows]) for k in mkeys}}
            sm = out["summary"]
            print(
                f"[{tag} {name:16s}] off={sm['offline_s']['mean']:.1f}s on={sm['online_s']['mean']:.1f}s "
                f"spd={sm['speedup_ad']['mean']:.2f}x BE={sm['be_ad']['mean']:.1f} "
                f"sub={sm['subopt_mean']['mean']:.5f} max={sm['subopt_max']['mean']:.5f} 2pt={sm['cov_2pt']['mean']:.3f}",
                flush=True,
            )
            return out

        methods: Dict[str, object] = {}
        methods["pi_wce_p1"] = _eval_surrogate_method(
            "pi_wce_p1", lambda s: (models_p1[s], tr_p1[s], 0.0, tr_p1[s]), is_p1=True
        )
        methods["pi_wce_p2"] = _eval_surrogate_method(
            "pi_wce_p2", lambda s: (models_p2[s], tr_p2[s], 0.0, tr_p2[s])
        )
        methods["pi_wce_p2_polish1"] = _eval_surrogate_method(
            "pi_wce_p2_polish1", lambda s: (models_p2[s], tr_p2[s], 0.0, tr_p2[s]), polish_1step=True
        )
        # Full Algorithm-1 amortized break-even (includes (3,1)+(5,1)+(5,2) training + ~2s DWR)
        full_alg1_off = {s: ts_31 + tr_p1[s] + tr_p2[s] + 2.0 for s in seeds}
        p2_on_pq = [r["online_s"] / n_q for r in methods["pi_wce_p2"]["per_seed"]]  # type: ignore[index]
        full_alg1_be_ad = _agg([full_alg1_off[s] / max(ad_pq - pq, 1e-9) for s, pq in zip(seeds, p2_on_pq)])
        full_alg1_be_fd = _agg([full_alg1_off[s] / max(fd_pq - pq, 1e-9) for s, pq in zip(seeds, p2_on_pq)]) if run_fd else {"mean": float("nan"), "std": float("nan")}

        # Supervised data-driven WCE-DeepONet baselines (McGreivy & Hakim 2024 fairness)
        for nd in n_data_list:
            sup_cache = {}
            for s in seeds:
                sup_cache[s] = _train_supervised_ac_model(
                    cfg, u0_fn, bounds, nd, eps_ouu, sig_ouu, idx_p2, tri_p2, kx, kt_p2,
                    dt_wce, x_o, t_last, s, device, smoke=args.smoke,
                )
            methods[f"supervised_N{nd}"] = _eval_surrogate_method(
                f"supervised_N{nd}",
                lambda s, sc=sup_cache: (sc[s][0], sc[s][1] + sc[s][2], sc[s][1], sc[s][2]),
            )

        return {
            "n_queries": n_q,
            "ad_total_s": tot_ad_s,
            "fd_total_s": tot_fd_s if run_fd else None,
            "ad_note": "Unrolled PyTorch autograd through Heun WCE steps (reverse-mode graph retained).",
            "full_alg1_offline_s": _agg(list(full_alg1_off.values())),
            "full_alg1_be_ad": full_alg1_be_ad,
            "full_alg1_be_fd": full_alg1_be_fd,
            "methods": methods,
        }

    # d_a = 3 (60 queries)
    gen3 = torch.Generator(device="cpu").manual_seed(4041)
    tars3 = [[float(torch.empty(1).uniform_(-0.35, 0.35, generator=gen3).item()),
              float(torch.empty(1).uniform_(-0.35, 0.35, generator=gen3).item()),
              float(torch.empty(1).uniform_(-0.15, 0.15, generator=gen3).item())] for _ in range(n_t3)]
    def _u0_d3(a_v: torch.Tensor) -> torch.Tensor:
        return (c0_base + a_v[0] * torch.cos(2.0 * math.pi * x_o) + a_v[1] * torch.sin(2.0 * math.pi * x_o)
                + a_v[2] * torch.cos(4.0 * math.pi * x_o)).unsqueeze(0)

    part_d3 = _run_campaign(
        "S18 d3", [(-0.5, 0.5), (-0.5, 0.5), (-0.25, 0.25)],
        np.array([-0.15, 0.12, -0.05], dtype=np.float64), tars3, betas3, _u0_d3, run_fd=False,
    )

    # d_a = 6 (20 queries)
    gen6 = torch.Generator(device="cpu").manual_seed(6061)
    tars6 = [[float(torch.empty(1).uniform_(-0.34, 0.34, generator=gen6).item()),
              float(torch.empty(1).uniform_(-0.34, 0.34, generator=gen6).item()),
              float(torch.empty(1).uniform_(-0.16, 0.16, generator=gen6).item()),
              float(torch.empty(1).uniform_(-0.16, 0.16, generator=gen6).item()),
              float(torch.empty(1).uniform_(-0.10, 0.10, generator=gen6).item()),
              float(torch.empty(1).uniform_(-0.10, 0.10, generator=gen6).item())] for _ in range(n_t6)]
    def _u0_d6(a_v: torch.Tensor) -> torch.Tensor:
        return (c0_base + a_v[0] * torch.cos(2.0 * math.pi * x_o) + a_v[1] * torch.sin(2.0 * math.pi * x_o)
                + a_v[2] * torch.cos(4.0 * math.pi * x_o) + a_v[3] * torch.sin(4.0 * math.pi * x_o)
                + a_v[4] * torch.cos(6.0 * math.pi * x_o) + a_v[5] * torch.sin(6.0 * math.pi * x_o)).unsqueeze(0)

    part_d6 = _run_campaign(
        "S18 d6", [(-0.48, 0.48), (-0.48, 0.48), (-0.24, 0.24), (-0.24, 0.24), (-0.15, 0.15), (-0.15, 0.15)],
        np.array([-0.08, 0.06, -0.04, 0.03, -0.02, 0.02], dtype=np.float64), tars6, betas6, _u0_d6, run_fd=True,
    )

    summary = {
        "experiment": "S18 Unified 3-seed OUU fairness benchmark incl. supervised WCE-DeepONet (v31)",
        "device": str(device), "smoke": args.smoke, "seeds": seeds, "ts_31": ts_31,
        "train_s_p1": _agg(list(tr_p1.values())), "train_s_p2": _agg(list(tr_p2.values())),
        "part_d3": part_d3, "part_d6": part_d6,
    }
    out_json = out_dir / "summary_s18_ouu_fairness.json"
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[S18] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
