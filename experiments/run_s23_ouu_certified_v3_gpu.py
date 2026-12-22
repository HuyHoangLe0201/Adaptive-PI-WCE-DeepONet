"""Milestone S23 (v33): Certified OUU Benchmark w/ Vectorized Joint 8D & Box QP / Local Hessian Certificates.

Fixes both referee flaws identified in S19:
  1. Genuinely vectorized batched (eps, sigma) in Joint 8D supervised data generation
     (eliminates artificial B=1 slowdown).
  2. Replaces broken global PL Eq. (15) & invalid mu_reg=0.04 floor with:
       - Exact box-constrained quadratic lower-bound certificate Psi_mu(a)
       - Local Hessian curvature classification (locally_strongly_convex / boundary_reduced_convex /
         nonconvex_indefinite), exact box QP Psi_{H_loc}(a), conservative Psi_{0.8*lam_min}(a),
         Frank-Wolfe gap G_FW, and strict complementarity / reduced-face SOSC check
       - Both exact Adj-WCE FD-Hessian and zero-PDE-cost surrogate autograd Hessian!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import torch
import yaml
from scipy.optimize import minimize
from torch.quasirandom import SobolEngine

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
    solve_adjoint_risk_grad_allencahn,
    solve_classical_wce_allencahn,
    solve_mc_allencahn,
)
from src.diagnostics.dwr_wce import fast_wick_triple_product
from src.diagnostics.ouu_certificate import (
    box_hessian_lower_bound,
    estimate_adjoint_hessian_fd,
)
from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import WickTripleProduct


def _sobol_samples(n: int, bounds: List[tuple[float, float]], seed: int) -> np.ndarray:
    d = len(bounds)
    eng = SobolEngine(dimension=d, scramble=True, seed=seed)
    u = eng.draw(n).numpy().astype(np.float64)
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    return lo + u * (hi - lo)


def _train_supervised_ac_fair_batched(
    cfg: Dict[str, object],
    u0_batch_fn: Callable[[torch.Tensor], torch.Tensor],
    bounds_design: List[tuple[float, float]],
    n_data: int,
    eps_fixed: float | None,
    sig_fixed: float | None,
    eps_range: tuple[float, float],
    sig_range: tuple[float, float],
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
    gen_batch: int = 64,
    train_batch: int = 64,
) -> tuple[torch.nn.Module, float, float]:
    """Fair Supervised WCE-DeepONet: Sobol + genuinely batched GPU data gen (incl. Joint 8D!)."""
    orders = idx_p2.orders.to(device)
    feats = idx_p2.features(device=device)
    joint_param = (eps_fixed is None) or (sig_fixed is None)
    full_bounds = list(bounds_design)
    if joint_param:
        full_bounds.extend([eps_range, sig_range])
    pts_np = _sobol_samples(n_data, full_bounds, seed=seed * 1009 + n_data)
    d_a = len(bounds_design)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0_d = time.perf_counter()
    u0_chunks, y_chunks, eps_chunks, sig_chunks = [], [], [], []
    with torch.no_grad():
        for i in range(0, n_data, gen_batch):
            a_b = torch.tensor(pts_np[i : i + gen_batch, :d_a], dtype=torch.float32, device=device)
            u0_b = u0_batch_fn(a_b)
            bs_cur = u0_b.shape[0]
            if not joint_param:
                assert eps_fixed is not None and sig_fixed is not None
                eps_arg: float | torch.Tensor = eps_fixed
                sig_arg: float | torch.Tensor = sig_fixed
                eps_t = torch.full((bs_cur,), eps_fixed, device=device)
                sig_t = torch.full((bs_cur,), sig_fixed, device=device)
            else:
                eps_t = torch.tensor(pts_np[i : i + gen_batch, d_a], dtype=torch.float32, device=device)
                sig_t = torch.tensor(pts_np[i : i + gen_batch, d_a + 1], dtype=torch.float32, device=device)
                eps_arg = eps_t
                sig_arg = sig_t
            y_b = solve_classical_wce_allencahn(
                u0_b, eps=eps_arg, sigma=sig_arg, index_set=idx_p2,
                triple_product=tri_p2, kx=kx, kt=kt_p2, dt=dt_wce, t_record=t_last,
            )[..., 0]
            u0_chunks.append(u0_b)
            y_chunks.append(y_b)
            eps_chunks.append(eps_t)
            sig_chunks.append(sig_t)
    if device.type == "cuda":
        torch.cuda.synchronize()
    data_gen_s = time.perf_counter() - t0_d

    u0_tr = torch.cat(u0_chunks, dim=0)
    y_tr = torch.cat(y_chunks, dim=0)
    eps_tr = torch.cat(eps_chunks, dim=0)
    sig_tr = torch.cat(sig_chunks, dim=0)
    th_tr = _normalize_ac_theta(eps_tr, sig_tr)
    scale_tr = torch.pow(sig_tr.view(-1, 1), orders.float().view(1, -1)).clamp_min(1.0e-6).unsqueeze(-1)

    _set_seed(seed + 1000 + n_data)
    model = _build_ac_model(cfg, feats.shape[-1], device, smoke=smoke)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.Adam(model.parameters(), lr=2.0e-3)
    epochs = 20 if smoke else 1500
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1.0e-4)
    gen_mb = torch.Generator(device=device).manual_seed(seed * 77 + n_data)
    mb = min(train_batch, n_data)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0_t = time.perf_counter()
    for ep in range(epochs):
        model.train()
        if mb < n_data:
            idx_b = torch.randint(0, n_data, (mb,), device=device, generator=gen_mb)
        else:
            idx_b = torch.arange(n_data, device=device)
        opt.zero_grad(set_to_none=True)
        pred = model(
            u0_tr[idx_b], th_tr[idx_b], x_o, t_last, feats, orders, sig_tr[idx_b], shift_t=None
        )["u"][..., 0]
        diff_sc = (pred - y_tr[idx_b]) / scale_tr[idx_b]
        loss = (diff_sc[:, 0] ** 2).mean() + 5.0 * (diff_sc[:, 1:] ** 2).mean()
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


def _eval_full_risk_vs_mc(
    u_s: torch.Tensor,
    u_r: torch.Tensor,
    u0_vec: torch.Tensor,
    u_tar: torch.Tensor,
    a_t: torch.Tensor,
    eps_v: float,
    sig_v: float,
    beta: float,
    reg_lam: float,
    kx: int,
    dt_wce: float,
    n_mc: int,
    seed: int,
    risk_fn: Callable,
    tri_s: WickTripleProduct,
    tri_r: WickTripleProduct,
) -> tuple[float, float]:
    mc_samples = solve_mc_allencahn(
        u0_vec, eps=eps_v, sigma=sig_v, n_mc=n_mc, kx=kx, dt=dt_wce, t_max=1.0, seed=seed
    )
    e_q1_mc = float(((mc_samples - u_tar.unsqueeze(0)) ** 2).mean().item())
    q2_mc = (mc_samples ** 2).mean(dim=-1)
    var_q2_mc = float(q2_mc.var(unbiased=False).item())
    reg_val = float((reg_lam * (a_t ** 2).sum()).item())
    r_mc = e_q1_mc + beta * math.sqrt(var_q2_mc + 1.0e-12) + reg_val
    r_s = float(risk_fn(u_s, tri_s, beta, a_t, u_tar).item())
    r_r = float(risk_fn(u_r, tri_r, beta, a_t, u_tar).item())
    denom = max(abs(r_mc), 1.0e-12)
    return abs(r_s - r_mc) / denom, abs(r_r - r_mc) / denom


def _summarize_certs(rows: List[Dict[str, object]]) -> Dict[str, object]:
    n = max(len(rows), 1)
    sc = [r for r in rows if r["regime"] == "locally_strongly_convex"]
    br = [r for r in rows if r["regime"] == "boundary_reduced_convex"]
    nc = [r for r in rows if r["regime"] == "nonconvex_indefinite"]

    def _cov_stats(sub: List[Dict[str, object]], key: str) -> Dict[str, float]:
        if not sub:
            return {"count": 0.0, "cov": float("nan"), "tight_median": float("nan")}
        covs = [1.0 if float(r["gap"]) <= float(r[key]) + 1.0e-8 else 0.0 for r in sub]
        rats = [float(r[key]) / max(float(r["gap"]), 1.0e-12) for r in sub if float(r["gap"]) > 1.0e-8]
        return {
            "count": float(len(sub)),
            "cov": float(np.mean(covs)),
            "tight_median": float(np.median(rats)) if rats else float("nan"),
        }

    return {
        "n_total": float(len(rows)),
        "frac_strongly_convex": len(sc) / n,
        "frac_boundary_reduced": len(br) / n,
        "frac_nonconvex": len(nc) / n,
        "frac_sosc": float(np.mean([1.0 if r["sosc"] else 0.0 for r in rows])),
        "fw_gap_mean": float(np.mean([float(r["fw_gap"]) for r in rows])),
        "proj_grad_mean": float(np.mean([float(r["pg_norm"]) for r in rows])),
        "lam_min_min": float(np.min([float(r["lam_min"]) for r in rows])),
        "lam_min_median": float(np.median([float(r["lam_min"]) for r in rows])),
        "sc_psi_mu_loc": _cov_stats(sc, "psi_mu_loc"),
        "sc_psi_hess_loc": _cov_stats(sc, "psi_hess_loc"),
        "br_psi_mu_loc": _cov_stats(br, "psi_mu_loc"),
        "br_psi_hess_loc": _cov_stats(br, "psi_hess_loc"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="S23 Certified OUU Benchmark (v33)")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", type=str, default="results/s23_ouu_certified_v3")
    parser.add_argument("--config", type=str, default="configs/allencahn_enriched.yaml")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with Path(args.config).open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    device = torch.device("cpu" if args.smoke else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[S23] device={device}, smoke={args.smoke}", flush=True)

    if args.smoke:
        seeds, kx, kt_p1, kt_p2, kt_ref = [42], 2, 2, 2, 3
        nx_o, nt_o, dt_wce, max_it = 32, 11, 1.0e-2, 4
        n_t3, betas3 = 2, [0.0, 2.0]
        n_t6, betas6 = 1, [0.0, 2.0]
        joint_ps, n_tj, betasj = [(0.06, 0.20)], 1, [0.0, 2.0]
        nd_d3, nd_d6, nd_8d = [4], [4], [4]
        n_mc, ad_subset_d3 = 128, 2
    else:
        seeds, kx, kt_p1, kt_p2, kt_ref = [42, 43, 44], 3, 5, 5, 7
        nx_o, nt_o, dt_wce, max_it = 64, 32, 4.0e-3, 25
        n_t3, betas3 = 12, [0.0, 0.25, 0.5, 1.0, 2.0]
        n_t6, betas6 = 4, [0.0, 0.5, 1.0, 2.0, 4.0]
        joint_ps = [(0.06, 0.15), (0.08, 0.22), (0.10, 0.25)]
        n_tj, betasj = 2, [0.0, 0.5, 1.5, 3.0]
        nd_d3, nd_d6, nd_8d = [32, 64, 256], [64, 256, 512], [64, 256, 512]
        n_mc, ad_subset_d3 = 4000, 15

    x_o = torch.linspace(0.0, 1.0, nx_o + 1, device=device)[:-1]
    t_o = torch.linspace(0.0, 1.0, nt_o, device=device)
    t_last = t_o[-1:]
    c0_base, eps_ouu, sig_ouu, reg_lam, eps_sd, fd_eps = 0.90, 0.08, 0.22, 0.02, 1.0e-12, 1.0e-3
    eps_range, sig_range = (0.04, 0.12), (0.05, 0.25)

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
        return e_q1 + beta * torch.sqrt(var_q2 + eps_sd) + reg_lam * (a_v ** 2).sum()

    m_31_tmp, ts_31 = _train_ac_model(cfg, 2 if args.smoke else 3, 1, 42, device, smoke=args.smoke)
    del m_31_tmp
    models_p1, models_p2, tr_p1, tr_p2 = {}, {}, {}, {}
    for s in seeds:
        models_p1[s], tr_p1[s] = _train_ac_model(cfg, kt_p1, 1, s, device, smoke=args.smoke)
        models_p2[s], tr_p2[s] = _train_ac_model(cfg, kt_p2, 2, s, device, smoke=args.smoke)
        print(f"[S23 PI-WCE Train s{s}] P1={tr_p1[s]:.1f}s | P2={tr_p2[s]:.1f}s", flush=True)

    def _build_basis_jac(d_a: int) -> torch.Tensor:
        rows = []
        for k in range(d_a):
            freq = (k // 2) + 1
            rows.append(torch.cos(2.0 * math.pi * freq * x_o) if k % 2 == 0 else torch.sin(2.0 * math.pi * freq * x_o))
        return torch.stack(rows, dim=0)

    def _run_campaign(
        tag: str,
        bounds: List[tuple[float, float]],
        a0_np: np.ndarray,
        queries: List[tuple[List[float], float, float, float]],
        n_data_list: List[int],
        eps_fixed: float | None,
        sig_fixed: float | None,
        run_fd_batched: bool,
        ad_max_q: int | None = None,
    ) -> Dict[str, object]:
        d_a = len(bounds)
        jac = _build_basis_jac(d_a)
        lb_t = torch.tensor([b[0] for b in bounds], dtype=torch.float64, device=device)
        ub_t = torch.tensor([b[1] for b in bounds], dtype=torch.float64, device=device)

        def _u0_single(a_v: torch.Tensor) -> torch.Tensor:
            return (c0_base + a_v @ jac).unsqueeze(0)

        def _u0_batch(a_b: torch.Tensor) -> torch.Tensor:
            return c0_base + a_b @ jac

        tar_cache: Dict[tuple, torch.Tensor] = {}
        ref_cache = []
        tot_adj_s, tot_ad_s, tot_fd_s = 0.0, 0.0, 0.0
        ad_n = 0

        for qi, (a_tar_l, ev, sv, beta) in enumerate(queries):
            tkey = (tuple(a_tar_l), ev, sv)
            if tkey not in tar_cache:
                with torch.no_grad():
                    tar_cache[tkey] = solve_classical_wce_allencahn(
                        _u0_single(torch.tensor(a_tar_l, dtype=torch.float32, device=device)),
                        eps=ev, sigma=sv, index_set=idx_ref, triple_product=tri_ref,
                        kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_last,
                    )[0, 0, :, 0].detach()
            u_tar = tar_cache[tkey]

            def _adj_vg(a_np: np.ndarray):
                at = torch.tensor(a_np, dtype=torch.float32, device=device)
                r_v, g_t = solve_adjoint_risk_grad_allencahn(
                    _u0_single(at)[0], jac, u_tar, at, eps=ev, sigma=sv,
                    beta=beta, reg_lam=reg_lam, idx_act=idx_p2, triple_act=tri_p2,
                    kx=kx, kt=kt_p2, dt=dt_wce, t_max=1.0, eps_sd=eps_sd,
                )
                return r_v, g_t.detach().cpu().numpy().astype(np.float64)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            res_adj = minimize(_adj_vg, a0_np, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": max_it})
            if device.type == "cuda":
                torch.cuda.synchronize()
            tot_adj_s += time.perf_counter() - t0

            if ad_max_q is None or qi < ad_max_q:
                def _ad_vg(a_np: np.ndarray):
                    at = torch.tensor(a_np, dtype=torch.float32, device=device, requires_grad=True)
                    uw = solve_classical_wce_allencahn(
                        _u0_single(at), eps=ev, sigma=sv, index_set=idx_p2,
                        triple_product=tri_p2, kx=kx, kt=kt_p2, dt=dt_wce, t_record=t_last,
                    )[0, :, :, 0]
                    ro = _risk(uw, tri_p2, beta, at, u_tar)
                    ro.backward()
                    return float(ro.item()), at.grad.detach().cpu().numpy().astype(np.float64)

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                minimize(_ad_vg, a0_np, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": max_it})
                if device.type == "cuda":
                    torch.cuda.synchronize()
                tot_ad_s += time.perf_counter() - t0
                ad_n += 1

            if run_fd_batched:
                def _fd_vg(a_np: np.ndarray):
                    with torch.no_grad():
                        pts = np.repeat(a_np[None, :], d_a + 1, axis=0)
                        steps = np.zeros(d_a, dtype=np.float64)
                        for k in range(d_a):
                            st = fd_eps if (a_np[k] + fd_eps <= bounds[k][1]) else -fd_eps
                            pts[k + 1, k] += st
                            steps[k] = st
                        at_b = torch.tensor(pts, dtype=torch.float32, device=device)
                        uw_b = solve_classical_wce_allencahn(
                            _u0_batch(at_b), eps=ev, sigma=sv, index_set=idx_p2,
                            triple_product=tri_p2, kx=kx, kt=kt_p2, dt=dt_wce, t_record=t_last,
                        )[..., 0]
                        vals = [float(_risk(uw_b[j], tri_p2, beta, at_b[j], u_tar).item()) for j in range(d_a + 1)]
                        f0 = vals[0]
                        grad = np.array([(vals[k + 1] - f0) / steps[k] for k in range(d_a)], dtype=np.float64)
                    return f0, grad

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                minimize(_fd_vg, a0_np, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": max_it})
                if device.type == "cuda":
                    torch.cuda.synchronize()
                tot_fd_s += time.perf_counter() - t0

            a_ref_t = torch.tensor(res_adj.x, dtype=torch.float32, device=device)
            with torch.no_grad():
                u_ref_opt = solve_classical_wce_allencahn(
                    _u0_single(a_ref_t), eps=ev, sigma=sv, index_set=idx_ref,
                    triple_product=tri_ref, kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_last,
                )[0, :, :, 0]
                r_ref_opt = float(_risk(u_ref_opt, tri_ref, beta, a_ref_t, u_tar).item())
            ref_cache.append({
                "qi": qi, "eps": ev, "sig": sv, "beta": beta, "u_tar": u_tar,
                "a_opt": res_adj.x.copy(), "r_ref_opt": r_ref_opt,
            })

        n_q = len(ref_cache)
        adj_pq = tot_adj_s / n_q
        ad_pq = tot_ad_s / max(ad_n, 1)
        ad_total_est = ad_pq * n_q
        fd_pq = tot_fd_s / n_q if run_fd_batched else 0.0
        print(
            f"[{tag} Classical] n_q={n_q} Adj={tot_adj_s:.2f}s ({adj_pq:.2f}s/q) | AD={ad_total_est:.2f}s"
            + (f" | FD={tot_fd_s:.2f}s" if run_fd_batched else ""),
            flush=True,
        )

        mc_q_idxs = sorted({0, n_q // 2, n_q - 1})

        def _eval_method(
            name: str, get_mdl_off, is_p1: bool = False, polish_1step: bool = False, full_cert: bool = False
        ) -> Dict[str, object]:
            seed_rows = []
            cert_adj_all: List[Dict[str, object]] = []
            cert_surr_all: List[Dict[str, object]] = []
            for s in seeds:
                mdl, off_s, data_s, tr_s = get_mdl_off(s)
                idx_m = idx_p1 if is_p1 else idx_p2
                tri_m = tri_p1 if is_p1 else tri_p2
                feats_m = feats_p1 if is_p1 else feats_p2
                orders_m = orders_p1 if is_p1 else orders_p2

                tot_on, tot_cert_s = 0.0, 0.0
                sub, rel_e, pg_norms, fw_gaps = [], [], [], []
                ok_2pt, ok_loc = 0, 0
                mc_s_errs, mc_r_errs = [], []

                for q_item in ref_cache:
                    qi = int(q_item["qi"])
                    ev, sv, beta = float(q_item["eps"]), float(q_item["sig"]), float(q_item["beta"])
                    u_tar, r_ref_opt = q_item["u_tar"], float(q_item["r_ref_opt"])
                    a_opt_t = torch.tensor(q_item["a_opt"], dtype=torch.float32, device=device)
                    th_q = _normalize_ac_theta(torch.tensor([ev], device=device), torch.tensor([sv], device=device))
                    sig_q = torch.tensor([sv], device=device)

                    def _vg(a_np: np.ndarray):
                        at = torch.tensor(a_np, dtype=torch.float32, device=device, requires_grad=True)
                        up = mdl(_u0_single(at), th_q, x_o, t_last, feats_m, orders_m, sig_q, shift_t=None)["u"][0, :, :, 0]
                        ro = _risk(up, tri_m, beta, at, u_tar)
                        ro.backward()
                        return float(ro.item()), at.grad.detach().cpu().numpy().astype(np.float64)

                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    res_m = minimize(_vg, a0_np, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": max_it})
                    x_opt = res_m.x
                    if polish_1step:
                        def _adj_1(a_np: np.ndarray):
                            at = torch.tensor(a_np, dtype=torch.float32, device=device)
                            r_v, g_t = solve_adjoint_risk_grad_allencahn(
                                _u0_single(at)[0], jac, u_tar, at, eps=ev, sigma=sv,
                                beta=beta, reg_lam=reg_lam, idx_act=idx_p2, triple_act=tri_p2,
                                kx=kx, kt=kt_p2, dt=dt_wce, t_max=1.0, eps_sd=eps_sd,
                            )
                            return r_v, g_t.detach().cpu().numpy().astype(np.float64)
                        x_opt = minimize(_adj_1, x_opt, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 1}).x
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    tot_on += time.perf_counter() - t0

                    at_o = torch.tensor(x_opt, dtype=torch.float32, device=device)
                    at_o_d = torch.tensor(x_opt, dtype=torch.float64, device=device)
                    with torch.no_grad():
                        u_s = mdl(_u0_single(at_o), th_q, x_o, t_last, feats_m, orders_m, sig_q, shift_t=None)["u"][0, :, :, 0]
                        u_s_opt = mdl(_u0_single(a_opt_t), th_q, x_o, t_last, feats_m, orders_m, sig_q, shift_t=None)["u"][0, :, :, 0]
                        u_r = solve_classical_wce_allencahn(
                            _u0_single(at_o), eps=ev, sigma=sv, index_set=idx_ref,
                            triple_product=tri_ref, kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_last,
                        )[0, :, :, 0]
                        r_s = float(_risk(u_s, tri_m, beta, at_o, u_tar).item())
                        r_s_opt = float(_risk(u_s_opt, tri_m, beta, a_opt_t, u_tar).item())
                        r_r = float(_risk(u_r, tri_ref, beta, at_o, u_tar).item())

                    gap = max(0.0, r_r - r_ref_opt)
                    sub.append(gap)
                    rel_e.append(abs(r_s - r_r) / max(abs(r_r), 1e-12))
                    d2pt = max(abs(r_r - r_s), abs(r_ref_opt - r_s_opt))
                    if gap <= 2.0 * d2pt + 1e-9:
                        ok_2pt += 1
                    if gap <= 2.0 * abs(r_r - r_s) + 1e-9:
                        ok_loc += 1

                    # Exact adjoint gradient at x_opt (1 reference adjoint solve)
                    def _ref_grad_fn(av_d: torch.Tensor) -> torch.Tensor:
                        av_f = av_d.to(dtype=torch.float32)
                        _rv, gv = solve_adjoint_risk_grad_allencahn(
                            _u0_single(av_f)[0], jac, u_tar, av_f, eps=ev, sigma=sv,
                            beta=beta, reg_lam=reg_lam, idx_act=idx_ref, triple_act=tri_ref,
                            kx=kx, kt=kt_ref, dt=dt_wce, t_max=1.0, eps_sd=eps_sd,
                        )
                        return gv.to(dtype=torch.float64)

                    g_ref_d = _ref_grad_fn(at_o_d)
                    pg_vec = at_o_d - torch.clamp(at_o_d - g_ref_d, min=lb_t, max=ub_t)
                    pg_norms.append(float(torch.linalg.norm(pg_vec).item()))
                    fw_val = float(torch.maximum(g_ref_d * (at_o_d - lb_t), g_ref_d * (at_o_d - ub_t)).sum().item())
                    fw_gaps.append(max(0.0, fw_val))

                    if full_cert:
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        tc0 = time.perf_counter()
                        h_ref = estimate_adjoint_hessian_fd(_ref_grad_fn, at_o_d, lb_t, ub_t, eps_fd=2.0e-3)
                        c_adj = box_hessian_lower_bound(at_o_d, g_ref_d, h_ref, lb_t, ub_t)
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        tot_cert_s += time.perf_counter() - tc0
                        cert_adj_all.append({
                            "gap": gap, "regime": c_adj["regime"], "sosc": c_adj["sosc_satisfied"],
                            "lam_min": c_adj["lam_min"], "fw_gap": c_adj["fw_gap"], "pg_norm": c_adj["proj_grad_norm"],
                            "psi_mu_loc": c_adj["psi_mu_loc"] if c_adj["psi_mu_loc"] is not None else float("nan"),
                            "psi_hess_loc": c_adj["psi_hess_loc"] if c_adj["psi_hess_loc"] is not None else float("nan"),
                        })

                        # Zero-PDE-cost surrogate autograd Hessian at x_opt
                        def _surr_scalar(av_s: torch.Tensor) -> torch.Tensor:
                            up_s = mdl(_u0_single(av_s), th_q, x_o, t_last, feats_m, orders_m, sig_q, shift_t=None)["u"][0, :, :, 0]
                            return _risk(up_s, tri_m, beta, av_s, u_tar)

                        h_surr = torch.autograd.functional.hessian(_surr_scalar, at_o).detach().to(dtype=torch.float64)
                        c_surr = box_hessian_lower_bound(at_o_d, g_ref_d, h_surr, lb_t, ub_t)
                        cert_surr_all.append({
                            "gap": gap, "regime": c_surr["regime"], "sosc": c_surr["sosc_satisfied"],
                            "lam_min": c_surr["lam_min"], "fw_gap": c_surr["fw_gap"], "pg_norm": c_surr["proj_grad_norm"],
                            "psi_mu_loc": c_surr["psi_mu_loc"] if c_surr["psi_mu_loc"] is not None else float("nan"),
                            "psi_hess_loc": c_surr["psi_hess_loc"] if c_surr["psi_hess_loc"] is not None else float("nan"),
                        })

                    if name == "pi_wce_p2" and qi in mc_q_idxs:
                        es, er = _eval_full_risk_vs_mc(
                            u_s, u_r, _u0_single(at_o)[0], u_tar, at_o, ev, sv, beta, reg_lam,
                            kx, dt_wce, n_mc, 8100 + s * 31 + qi, _risk, tri_m, tri_ref,
                        )
                        mc_s_errs.append(es)
                        mc_r_errs.append(er)

                on_pq = tot_on / n_q
                be_adj = off_s / max(adj_pq - on_pq, 1e-9) if adj_pq > on_pq else float("inf")
                be_ad = off_s / max(ad_pq - on_pq, 1e-9) if ad_pq > on_pq else float("inf")
                be_fd = (off_s / max(fd_pq - on_pq, 1e-9)) if (run_fd_batched and fd_pq > on_pq) else float("nan")
                seed_rows.append({
                    "seed": float(s), "data_gen_s": data_s, "train_s": tr_s, "offline_s": off_s,
                    "online_s": tot_on, "end_to_end_s": off_s + tot_on, "cert_s": tot_cert_s,
                    "speedup_adj": tot_adj_s / max(tot_on, 1e-9),
                    "speedup_ad": ad_total_est / max(tot_on, 1e-9),
                    "speedup_fd": (tot_fd_s / max(tot_on, 1e-9)) if run_fd_batched else float("nan"),
                    "be_adj": be_adj, "be_ad": be_ad, "be_fd": be_fd,
                    "surr_rel_err": float(np.mean(rel_e)),
                    "subopt_mean": float(np.mean(sub)), "subopt_max": float(np.max(sub)),
                    "cov_2pt": ok_2pt / n_q, "cov_loc": ok_loc / n_q,
                    "proj_grad_mean": float(np.mean(pg_norms)),
                    "fw_gap_mean": float(np.mean(fw_gaps)),
                    "mc_full_risk_surr_err": float(np.mean(mc_s_errs)) if mc_s_errs else float("nan"),
                    "mc_full_risk_ref_err": float(np.mean(mc_r_errs)) if mc_r_errs else float("nan"),
                })

            mkeys = [
                "data_gen_s", "train_s", "offline_s", "online_s", "end_to_end_s", "cert_s",
                "speedup_adj", "speedup_ad", "speedup_fd", "be_adj", "be_ad", "be_fd",
                "surr_rel_err", "subopt_mean", "subopt_max", "cov_2pt", "cov_loc",
                "proj_grad_mean", "fw_gap_mean", "mc_full_risk_surr_err", "mc_full_risk_ref_err",
            ]
            out: Dict[str, object] = {
                "per_seed": seed_rows,
                "summary": {k: _agg([r[k] for r in seed_rows]) for k in mkeys},
            }
            if full_cert:
                out["box_hess_cert_adj"] = _summarize_certs(cert_adj_all)
                out["box_hess_cert_surr"] = _summarize_certs(cert_surr_all)
            sm = out["summary"]  # type: ignore[assignment]
            print(
                f"[{tag} {name:18s}] off={sm['offline_s']['mean']:.1f}s (gen={sm['data_gen_s']['mean']:.1f}s) "
                f"on={sm['online_s']['mean']:.1f}s spdAdj={sm['speedup_adj']['mean']:.2f}x "
                f"sub={sm['subopt_mean']['mean']:.5f} 2pt={sm['cov_2pt']['mean']:.3f} FW={sm['fw_gap_mean']['mean']:.4f}",
                flush=True,
            )
            if full_cert:
                ca = out["box_hess_cert_adj"]  # type: ignore[assignment]
                print(
                    f"  [Cert-Adj] SC={ca['frac_strongly_convex']:.2f} (mu={ca['sc_psi_mu_loc']['cov']:.2f}, "
                    f"H={ca['sc_psi_hess_loc']['cov']:.2f}, tight={ca['sc_psi_hess_loc']['tight_median']:.2f}) | "
                    f"BR={ca['frac_boundary_reduced']:.2f} | NC={ca['frac_nonconvex']:.2f} | SOSC={ca['frac_sosc']:.2f}",
                    flush=True,
                )
                cs = out["box_hess_cert_surr"]  # type: ignore[assignment]
                print(
                    f"  [Cert-Sur] SC={cs['frac_strongly_convex']:.2f} (mu={cs['sc_psi_mu_loc']['cov']:.2f}, "
                    f"H={cs['sc_psi_hess_loc']['cov']:.2f}) | BR={cs['frac_boundary_reduced']:.2f} | NC={cs['frac_nonconvex']:.2f}",
                    flush=True,
                )
            return out

        methods: Dict[str, object] = {}
        methods["pi_wce_p1"] = _eval_method(
            "pi_wce_p1", lambda s: (models_p1[s], tr_p1[s], 0.0, tr_p1[s]), is_p1=True, full_cert=True
        )
        methods["pi_wce_p2"] = _eval_method(
            "pi_wce_p2", lambda s: (models_p2[s], tr_p2[s], 0.0, tr_p2[s]), full_cert=True
        )
        methods["pi_wce_p2_polish1"] = _eval_method(
            "pi_wce_p2_polish1", lambda s: (models_p2[s], tr_p2[s], 0.0, tr_p2[s]), polish_1step=True
        )

        full_alg1_off = {s: ts_31 + tr_p1[s] + tr_p2[s] + 2.0 for s in seeds}
        p2_on_pq = [r["online_s"] / n_q for r in methods["pi_wce_p2"]["per_seed"]]  # type: ignore[index]
        full_alg1_be_adj = _agg([full_alg1_off[s] / max(adj_pq - pq, 1e-9) if adj_pq > pq else float("inf") for s, pq in zip(seeds, p2_on_pq)])
        full_alg1_be_ad = _agg([full_alg1_off[s] / max(ad_pq - pq, 1e-9) if ad_pq > pq else float("inf") for s, pq in zip(seeds, p2_on_pq)])

        for nd in n_data_list:
            sup_cache = {}
            for s in seeds:
                sup_cache[s] = _train_supervised_ac_fair_batched(
                    cfg, _u0_batch, bounds, nd, eps_fixed, sig_fixed, eps_range, sig_range,
                    idx_p2, tri_p2, kx, kt_p2, dt_wce, x_o, t_last, s, device, smoke=args.smoke,
                )
            methods[f"supervised_fair_N{nd}"] = _eval_method(
                f"supervised_fair_N{nd}",
                lambda s, sc=sup_cache: (sc[s][0], sc[s][1] + sc[s][2], sc[s][1], sc[s][2]),
            )

        return {
            "n_queries": n_q,
            "adj_total_s": tot_adj_s,
            "ad_measured_n": ad_n,
            "ad_measured_s": tot_ad_s,
            "ad_total_est_s": ad_total_est,
            "fd_batched_total_s": tot_fd_s if run_fd_batched else None,
            "full_alg1_offline_s": _agg(list(full_alg1_off.values())),
            "full_alg1_be_adj": full_alg1_be_adj,
            "full_alg1_be_ad": full_alg1_be_ad,
            "methods": methods,
        }

    # Campaign 1: d_a = 3 (60 queries)
    gen3 = torch.Generator(device="cpu").manual_seed(4041)
    q_d3 = [
        (t, eps_ouu, sig_ouu, b)
        for t in [
            [float(torch.empty(1).uniform_(-0.35, 0.35, generator=gen3).item()),
             float(torch.empty(1).uniform_(-0.35, 0.35, generator=gen3).item()),
             float(torch.empty(1).uniform_(-0.15, 0.15, generator=gen3).item())]
            for _ in range(n_t3)
        ]
        for b in betas3
    ]
    part_d3 = _run_campaign(
        "S23 d3", [(-0.5, 0.5), (-0.5, 0.5), (-0.25, 0.25)],
        np.array([-0.15, 0.12, -0.05], dtype=np.float64), q_d3, nd_d3,
        eps_fixed=eps_ouu, sig_fixed=sig_ouu, run_fd_batched=False, ad_max_q=ad_subset_d3,
    )

    # Campaign 2: d_a = 6 (20 queries)
    gen6 = torch.Generator(device="cpu").manual_seed(6061)
    q_d6 = [
        (t, eps_ouu, sig_ouu, b)
        for t in [
            [float(torch.empty(1).uniform_(-0.34, 0.34, generator=gen6).item()),
             float(torch.empty(1).uniform_(-0.34, 0.34, generator=gen6).item()),
             float(torch.empty(1).uniform_(-0.16, 0.16, generator=gen6).item()),
             float(torch.empty(1).uniform_(-0.16, 0.16, generator=gen6).item()),
             float(torch.empty(1).uniform_(-0.10, 0.10, generator=gen6).item()),
             float(torch.empty(1).uniform_(-0.10, 0.10, generator=gen6).item())]
            for _ in range(n_t6)
        ]
        for b in betas6
    ]
    bounds6 = [(-0.48, 0.48), (-0.48, 0.48), (-0.24, 0.24), (-0.24, 0.24), (-0.15, 0.15), (-0.15, 0.15)]
    a0_6 = np.array([-0.08, 0.06, -0.04, 0.03, -0.02, 0.02], dtype=np.float64)
    part_d6 = _run_campaign(
        "S23 d6", bounds6, a0_6, q_d6, nd_d6,
        eps_fixed=eps_ouu, sig_fixed=sig_ouu, run_fd_batched=True, ad_max_q=None,
    )

    # Campaign 3: Joint parametric + design 8D OUU (genuinely batched!)
    gen8 = torch.Generator(device="cpu").manual_seed(8081)
    tars8 = [
        [float(torch.empty(1).uniform_(-0.34, 0.34, generator=gen8).item()),
         float(torch.empty(1).uniform_(-0.34, 0.34, generator=gen8).item()),
         float(torch.empty(1).uniform_(-0.16, 0.16, generator=gen8).item()),
         float(torch.empty(1).uniform_(-0.16, 0.16, generator=gen8).item()),
         float(torch.empty(1).uniform_(-0.10, 0.10, generator=gen8).item()),
         float(torch.empty(1).uniform_(-0.10, 0.10, generator=gen8).item())]
        for _ in range(n_tj)
    ]
    q_8d = [(t, ev, sv, b) for (ev, sv) in joint_ps for t in tars8 for b in betasj]
    part_8d = _run_campaign(
        "S23 8D", bounds6, a0_6, q_8d, nd_8d,
        eps_fixed=None, sig_fixed=None, run_fd_batched=False, ad_max_q=None,
    )

    summary = {
        "experiment": "S23 Certified OUU Benchmark (Batched Joint 8D + Box QP Local Hessian Cert, v33)",
        "device": str(device), "smoke": args.smoke, "seeds": seeds, "ts_31": ts_31,
        "train_s_p1": _agg(list(tr_p1.values())), "train_s_p2": _agg(list(tr_p2.values())),
        "part_d3": part_d3, "part_d6": part_d6, "part_joint_8d": part_8d,
    }
    out_json = out_dir / "summary_s23_ouu_certified_v3.json"
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[S23] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
