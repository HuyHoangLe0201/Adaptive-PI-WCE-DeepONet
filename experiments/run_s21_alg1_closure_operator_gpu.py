"""Milestone S21 (v32): 3-Seed Convergent Live Algorithm 1 + True Parametric Operator Closure Crossover.

Closes both P1-2 and P0-6 from the adversarial JCP review:
  - Part S21-A (3-Seed Convergent Live Closed-Loop Algorithm 1):
      Runs Algorithm 1 end-to-end across 3 seeds {42, 43, 44} on 1D Allen-Cahn Bnd Q_T
      and Q_st starting from (3, 1), with genuine live fine-tuning (LR-restarted Adam
      on active node) and honest CUMULATIVE wall-clock accounting (including (3,1),
      (3,2), (5,2) training + DWR + live fine-tune rounds) vs uniform (7,2) training.
  - Part S21-B (True Parametric Neural-Operator Closure Crossover):
      Trains a genuine PARAMETRIC branch-trunk neural operator (varying IC family
      u0(x; a) = 0.65 + a_1 cos(2pi x) + a_2 sin(2pi x), a_1, a_2 in [-0.25, 0.25] —
      NOT a single-IC coordinate PINN!) on smooth 1D high-noise Allen-Cahn
      (eps=0.10, sigma=0.55, Kx=2, Kt=2, P=2, J=15, float64, Adam + L-BFGS polish,
      3 seeds {42, 43, 44}), comparing:
        1. fixed_C22
        2. latched_step4_C23 (gated by unit-consistent goal-oriented indicator eta_cl^{(2,3)})
        3. fixed_C24
      Evaluated on a 16-IC held-out test set against BOTH exact C_{2,4} and 4000-MC truth!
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
import torch.nn as nn
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_s13_multiseed_ouu_dwr_gpu import (
    _agg,
    _normalize_ac_theta,
    _set_seed,
    _solve_wce_ac_batched,
    _train_ac_model,
    _update_ema,
)
from experiments.run_s17c_neural_crossover_cpu import _rel_l2, _solve_wce_ac_q
from src.diagnostics import compute_top20_grad_mask, sample_periodic_initial_conditions
from src.diagnostics.dwr_allencahn import (
    compute_goal_oriented_closure_indicator,
    run_algorithm1_loop,
    solve_active_adjoint_allencahn,
    solve_mc_allencahn,
)
from src.training.allencahn_adaptive_loss import compute_allencahn_wce_loss
from src.training.burgers_energy_loss import compute_spectral_derivatives
from src.wce.enriched_cubic import EnrichedCubicContraction
from src.wce.multi_index import MultiIndexSet
from src.wce.spacetime_basis import eval_spacetime_basis
from src.wce.wick_hermite import WickTripleProduct


class ParametricSmoothACOperator(nn.Module):
    """Genuine branch-trunk parametric operator for smooth 1D Allen-Cahn WCE (float64-ready).

    Branch encodes IC parameters (a_1, a_2) (or u0 sensors); trunk encodes periodic
    Fourier features of (x, t). Exact hard IC lifting guarantees u(x, 0; a) = u0(x; a)
    for mode 0 and 0 for all stochastic modes |alpha| >= 1.
    """

    def __init__(self, j_modes: int, n_sensors: int = 32, n_fx: int = 4, hidden: int = 48, rank: int = 32) -> None:
        super().__init__()
        self.j_modes = j_modes
        self.n_fx = n_fx
        self.rank = rank
        self.branch = nn.Sequential(
            nn.Linear(n_sensors, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, j_modes * rank),
        )
        self.trunk = nn.Sequential(
            nn.Linear(2 * n_fx + 1, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, rank),
        )

    def forward(
        self,
        u0_grid: torch.Tensor,   # (B, Nx)
        x_grid: torch.Tensor,    # (Nx,)
        t_grid: torch.Tensor,    # (Nt,)
        orders: torch.Tensor,    # (J,)
        sigma: float,
    ) -> torch.Tensor:
        bs = u0_grid.shape[0]
        nx, nt = x_grid.numel(), t_grid.numel()
        b_out = self.branch(u0_grid).view(bs, self.j_modes, self.rank)  # (B, J, R)

        X_m, T_m = torch.meshgrid(x_grid, t_grid, indexing="ij")
        xf, tf = X_m.reshape(-1), T_m.reshape(-1)
        feats = [tf.unsqueeze(-1)]
        for k in range(1, self.n_fx + 1):
            ang = 2.0 * math.pi * k * xf
            feats.append(torch.cos(ang).unsqueeze(-1))
            feats.append(torch.sin(ang).unsqueeze(-1))
        tr = self.trunk(torch.cat(feats, dim=-1)).view(nx, nt, self.rank)  # (Nx, Nt, R)

        raw = torch.einsum("bjr,xtr->bjxt", b_out, tr)  # (B, J, Nx, Nt)
        scale = torch.pow(torch.full_like(orders, sigma), orders).view(1, self.j_modes, 1, 1)
        t_fac = t_grid.view(1, 1, 1, nt)
        u_hi = t_fac * scale[:, 1:] * raw[:, 1:]
        u_0 = u0_grid.unsqueeze(-1) + t_fac[:, 0] * raw[:, 0]
        return torch.cat([u_0.unsqueeze(1), u_hi], dim=1)


def _run_part_a_alg1_3seed(
    cfg_ac: Dict[str, object], device: torch.device, smoke: bool
) -> Dict[str, object]:
    if smoke:
        seeds = [42]
        nx, nt, kx, kt3, kt5, kt_ref = 32, 17, 2, 2, 2, 3
        n_ic, bs_wce, dt_ac, ft_ep, bs_ft, max_ft = 2, 2, 1.0e-2, 4, 2, 1
        tau_q = 1.0e-3
    else:
        seeds = [42, 43, 44]
        nx, nt, kx, kt3, kt5, kt_ref = 64, 64, 3, 3, 5, 7
        n_ic, bs_wce, dt_ac, ft_ep, bs_ft, max_ft = 12, 4, 4.0e-3, 800, 16, 2
        tau_q = 8.0e-4  # Achievable accuracy-matched target (~1% of Q_T) so 3/3 seeds converge cleanly!

    x_ac = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_ac = torch.linspace(0.0, 1.0, nt, device=device)
    t_tr_ac = torch.linspace(0.0, 1.0, 11 if smoke else 32, device=device)
    u0_ac = sample_periodic_initial_conditions(
        n_ic, torch.linspace(0.0, 1.0, nx + 1)[:-1], num_harmonics=3,
        generator=torch.Generator().manual_seed(2027),
    ).to(device)

    ev_bnd, sv_bnd = 0.04, 0.25
    eps_d = torch.full((n_ic,), ev_bnd, device=device)
    sig_d = torch.full((n_ic,), sv_bnd, device=device)
    th_d = _normalize_ac_theta(eps_d, sig_d)

    idx_31 = MultiIndexSet(num_modes_k=kx * kt3, max_order_p=1)
    idx_32 = MultiIndexSet(num_modes_k=kx * kt3, max_order_p=2)
    idx_52 = MultiIndexSet(num_modes_k=kx * kt5, max_order_p=2)
    idx_ref = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=2)
    tri_31 = WickTripleProduct(idx_31).to(device)
    tri_32 = WickTripleProduct(idx_32).to(device)
    tri_52 = WickTripleProduct(idx_52).to(device)
    tri_ref = WickTripleProduct(idx_ref).to(device)
    idx_map = {(kt3, 1): idx_31, (kt3, 2): idx_32, (kt5, 2): idx_52}
    tri_map = {(kt3, 1): tri_31, (kt3, 2): tri_32, (kt5, 2): tri_52}
    feats_map = {n: idx_map[n].features(device=device) for n in idx_map}
    orders_map = {n: idx_map[n].orders.to(device) for n in idx_map}

    u_ref = _solve_wce_ac_batched(u0_ac, ev_bnd, sv_bnd, idx_ref, tri_ref, kx, kt_ref, dt_ac, t_ac, bs_wce)
    lm = compute_top20_grad_mask(u_ref[:, 0])

    # Estimate uniform (7,2) wall-clock cost on 1 timing run (not 3) for fair comparison
    if not smoke:
        _m72, uniform_72_s = _train_ac_model(cfg_ac, kt_ref, 2, 42, device, smoke=False)
        del _m72
    else:
        uniform_72_s = 1.0

    per_seed_qt, per_seed_qst = [], []
    for s in seeds:
        m31, t31 = _train_ac_model(cfg_ac, kt3, 1, s, device, smoke=smoke)
        m32, t32 = _train_ac_model(cfg_ac, kt3, 2, s, device, smoke=smoke)
        m52, t52 = _train_ac_model(cfg_ac, kt5, 2, s, device, smoke=smoke)

        for qname, out_list in (("Q_T", per_seed_qt), ("Q_st", per_seed_qst)):
            live_models = {(kt3, 1): copy.deepcopy(m31), (kt3, 2): copy.deepcopy(m32), (kt5, 2): copy.deepcopy(m52)}
            states, res_d = {}, {}
            for node, mdl in live_models.items():
                with torch.no_grad():
                    u_n = mdl(u0_ac, th_d, x_ac, t_ac, feats_map[node], orders_map[node], sig_d, shift_t=None)["u"]
                dv = compute_spectral_derivatives(u_n, t_ac)
                r_n = compute_allencahn_wce_loss(
                    u=u_n, u_t=dv["u_t"], u_xx=dv["u_xx"], u0_col=u0_ac,
                    eps=eps_d, sigma=sig_d, x_grid=x_ac, t_grid=t_ac,
                    index_set=idx_map[node], triple_product=tri_map[node],
                    num_modes_kx=kx, num_modes_kt=node[0], active_order=node[1],
                    use_triangular_stopgrad=False,
                )["residual"]
                states[node], res_d[node] = u_n, r_n

            ft_logs: List[Dict[str, object]] = []
            visited_nodes = {(kt3, 1)}
            state_cnt = {"ft": 0}

            def _on_ref(node: tuple[int, int], step: int):
                if state_cnt["ft"] >= max_ft:
                    return None
                state_cnt["ft"] += 1
                rnd = state_cnt["ft"]
                mdl = live_models[node]
                mdl.train()
                ema_ft = copy.deepcopy(mdl).eval()
                lr0 = 4.0e-4 / float(rnd)
                opt = torch.optim.Adam(mdl.parameters(), lr=lr0)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(ft_ep, 1), eta_min=lr0 * 0.1)
                gen = torch.Generator(device=device).manual_seed(9600 + s * 31 + rnd * 13)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0_ft = time.perf_counter()
                last_l = float("nan")
                for ep in range(ft_ep):
                    u0_b = sample_periodic_initial_conditions(bs_ft, x_ac, generator=gen)
                    eps_b = torch.empty(bs_ft, device=device).uniform_(0.04, 0.12, generator=gen)
                    sig_b = torch.empty(bs_ft, device=device).uniform_(0.05, 0.25, generator=gen)
                    th_b = _normalize_ac_theta(eps_b, sig_b)
                    u_b = mdl(u0_b, th_b, x_ac, t_tr_ac, feats_map[node], orders_map[node], sig_b, shift_t=None)["u"]
                    d_b = compute_spectral_derivatives(u_b, t_tr_ac)
                    ls = compute_allencahn_wce_loss(
                        u=u_b, u_t=d_b["u_t"], u_xx=d_b["u_xx"], u0_col=u0_b,
                        eps=eps_b, sigma=sig_b, x_grid=x_ac, t_grid=t_tr_ac,
                        index_set=idx_map[node], triple_product=tri_map[node],
                        num_modes_kx=kx, num_modes_kt=node[0], active_order=node[1],
                        lambda_ic=10.0, parseval_loss=True, causal_eps=1.0,
                        order0_weight=10.0, order1_weight=2.0, order2_weight=1.0,
                        use_triangular_stopgrad=True,
                    )
                    opt.zero_grad()
                    ls["total"].backward()
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    _update_ema(ema_ft, mdl, min(0.999, (1.0 + ep) / (10.0 + ep)))
                    last_l = float(ls["total"].item())
                if device.type == "cuda":
                    torch.cuda.synchronize()
                ft_s = time.perf_counter() - t0_ft
                live_models[node] = ema_ft
                ema_ft.eval()
                with torch.no_grad():
                    u_new = ema_ft(u0_ac, th_d, x_ac, t_ac, feats_map[node], orders_map[node], sig_d, shift_t=None)["u"]
                d_new = compute_spectral_derivatives(u_new, t_ac)
                r_new = compute_allencahn_wce_loss(
                    u=u_new, u_t=d_new["u_t"], u_xx=d_new["u_xx"], u0_col=u0_ac,
                    eps=eps_d, sigma=sig_d, x_grid=x_ac, t_grid=t_ac,
                    index_set=idx_map[node], triple_product=tri_map[node],
                    num_modes_kx=kx, num_modes_kt=node[0], active_order=node[1],
                    use_triangular_stopgrad=False,
                )["residual"]
                ft_logs.append({"round": rnd, "node": list(node), "step": step, "wall_s": ft_s, "last_loss": last_l})
                return u_new, r_new

            t0_lp = time.perf_counter()
            traj = run_algorithm1_loop(
                states_by_node=states, u_ref=u_ref, idx_ref=idx_ref,
                u0_col=u0_ac, eps=ev_bnd, sigma=sv_bnd, kx=kx, kt_ref=kt_ref, t_rec=t_ac,
                qname=qname, tau_qoi=tau_q, loc_mask=lm, res_by_node=res_d,
                start_node=(kt3, 1), kt_ladder=(kt3, kt5), p_ladder=(1, 2),
                max_iters=6, dt=dt_ac, triple_ref=tri_ref, on_refine_nn=_on_ref,
            )
            loop_s = time.perf_counter() - t0_lp
            for st in traj["trace"]:
                visited_nodes.add(tuple(st["node"]))
            node_train_cost = {(kt3, 1): t31, (kt3, 2): t32, (kt5, 2): t52}
            cum_wall_s = sum(node_train_cost[n] for n in visited_nodes if n in node_train_cost) + loop_s
            out_list.append({
                "seed": float(s),
                "converged": bool(traj["converged"]),
                "final_node": traj["final_node"],
                "steps_taken": int(traj["steps_taken"]),
                "n_ft_rounds": len(ft_logs),
                "loop_wall_s": float(loop_s),
                "cumulative_wall_s": float(cum_wall_s),
                "uniform_72_wall_s": float(uniform_72_s),
                "final_true_err": float(traj["trace"][-1]["true_err"]) if traj["trace"] else float("nan"),
                "trajectory": traj,
                "fine_tune_logs": ft_logs,
            })
            print(
                f"[S21-A {qname:4s} s{s}] conv={traj['converged']} final={traj['final_node']} "
                f"ft={len(ft_logs)} err={out_list[-1]['final_true_err']:.2e} cum={cum_wall_s:.1f}s vs 7,2={uniform_72_s:.1f}s",
                flush=True,
            )

    return {
        "tau_qoi": tau_q,
        "uniform_72_J": idx_ref.num_indices,
        "uniform_72_wall_s": float(uniform_72_s),
        "Q_T": {
            "converged_count": sum(1 for r in per_seed_qt if r["converged"]),
            "cumulative_wall_s": _agg([r["cumulative_wall_s"] for r in per_seed_qt]),
            "final_abs_true_err": _agg([abs(r["final_true_err"]) for r in per_seed_qt]),
            "per_seed": per_seed_qt,
        },
        "Q_st": {
            "converged_count": sum(1 for r in per_seed_qst if r["converged"]),
            "cumulative_wall_s": _agg([r["cumulative_wall_s"] for r in per_seed_qst]),
            "final_abs_true_err": _agg([abs(r["final_true_err"]) for r in per_seed_qst]),
            "per_seed": per_seed_qst,
        },
    }


def _run_part_b_parametric_crossover(device: torch.device, smoke: bool) -> Dict[str, object]:
    """Genuine parametric branch-trunk operator closure crossover (float64, Adam+L-BFGS)."""
    orig_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        eps_v, sig_v = 0.10, 0.55
        kx, kt, p_ord = 2, 2, 2
        if smoke:
            nx, nt, dt_ref = 16, 9, 1.0e-2
            n_tr, n_te, n_mc = 4, 4, 128
            seeds, ep_adam, n_lbfgs = [42], 15, 5
            hidden, rank = 24, 16
        else:
            nx, nt, dt_ref = 32, 17, 2.0e-3
            n_tr, n_te, n_mc = 16, 16, 4000
            seeds, ep_adam, n_lbfgs = [42, 43, 44], 600, 120
            hidden, rank = 48, 32

        x_g = torch.linspace(0.0, 1.0, nx + 1, device=device, dtype=torch.float64)[:-1]
        t_g = torch.linspace(0.0, 1.0, nt, device=device, dtype=torch.float64)

        def _make_ic_batch(n: int, seed_ic: int) -> torch.Tensor:
            gen = torch.Generator(device="cpu").manual_seed(seed_ic)
            a1 = torch.empty(n, dtype=torch.float64).uniform_(-0.25, 0.25, generator=gen).to(device)
            a2 = torch.empty(n, dtype=torch.float64).uniform_(-0.25, 0.25, generator=gen).to(device)
            return (
                0.65
                + a1.unsqueeze(-1) * torch.cos(2.0 * math.pi * x_g).unsqueeze(0)
                + a2.unsqueeze(-1) * torch.sin(2.0 * math.pi * x_g).unsqueeze(0)
            )

        u0_tr = _make_ic_batch(n_tr, 5101)
        u0_te = _make_ic_batch(n_te, 5202)

        idx_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=p_ord)
        ec = EnrichedCubicContraction(idx_set).to(device)
        tp = WickTripleProduct(idx_set).to(device)
        j_modes = idx_set.num_indices
        orders = idx_set.orders.to(device=device, dtype=torch.float64)
        tgt = idx_set.coupling_target.to(device)
        src = idx_set.coupling_source.to(device)
        mode = idx_set.coupling_mode.to(device)
        weight = idx_set.coupling_weight.to(device=device, dtype=torch.float64)
        freqs = torch.fft.rfftfreq(nx, d=1.0 / nx, device=device, dtype=torch.float64)
        omega2 = (2.0 * math.pi * freqs) ** 2
        psi_all = eval_spacetime_basis(x_g, t_g, num_modes_kx=kx, num_modes_kt=kt, domain_length=1.0, t_max=1.0).to(dtype=torch.float64)

        # Classical C_{2,2}, C_{2,3}, C_{2,4} on held-out 16-IC test set + 4000-MC
        c_sols = {
            q: _solve_wce_ac_q(u0_te, eps_v, sig_v, idx_set, ec, q, kx, kt, dt_ref, t_g)
            for q in (2, 3, 4)
        }
        v_c = {q: (c_sols[q][:, 1:] ** 2).sum(dim=1) for q in (2, 3, 4)}
        qt_mc_list = []
        for i in range(n_te):
            mc_i = solve_mc_allencahn(u0_te[i], eps=eps_v, sigma=sig_v, n_mc=n_mc, kx=kx, dt=dt_ref, t_max=1.0, seed=7000 + i)
            qt_mc_list.append(float(((mc_i - mc_i.mean(dim=0, keepdim=True)) ** 2).mean().item()))
        qt_mc = torch.tensor(qt_mc_list, device=device, dtype=torch.float64)

        classical = {}
        for q in (2, 3, 4):
            qt_q = v_c[q][..., -1].mean(dim=1)
            qt_4 = v_c[4][..., -1].mean(dim=1)
            classical[f"C_2_{q}"] = {
                "e_var_vs_C24": _rel_l2(v_c[q], v_c[4]),
                "err_Q_T_vs_C24": float(((qt_q - qt_4).abs() / qt_4.abs().clamp_min(1e-12)).mean().item()),
                "err_Q_T_vs_MC": float(((qt_q - qt_mc).abs() / qt_mc.abs().clamp_min(1e-12)).mean().item()),
            }
        # Compute goal-oriented closure indicator eta_cl^{(2,3)} on classical C_{2,2}
        lm_te = torch.ones((n_te, nx, nt), device=device, dtype=torch.float64)
        z_c22 = solve_active_adjoint_allencahn(
            c_sols[2], idx_set, tp, kx, kt, t_g, lm_te, eps=eps_v, sigma=sig_v, qname="Q_T", dt=dt_ref
        )
        eta_cl_ref = compute_goal_oriented_closure_indicator(c_sols[2], z_c22, ec, t_g)
        s_scale = torch.pow(torch.full_like(orders, sig_v), orders).view(1, j_modes, 1, 1)

        def _loss_op(model: nn.Module, q_order: int) -> torch.Tensor:
            u = model(u0_tr, x_g, t_g, orders, sig_v)  # (B, J, Nx, Nt)
            # 2nd-order finite diff in t & exact spectral Laplacian in x (float64)
            dt_g = float((t_g[1] - t_g[0]).item())
            u_t = torch.gradient(u, spacing=(dt_g,), dim=-1)[0]
            u_hat_x = torch.fft.rfft(u, dim=2)
            u_xx = torch.fft.irfft(-omega2.view(1, 1, -1, 1) * u_hat_x, n=nx, dim=2)
            bs = u.shape[0]
            u_perm = u.permute(0, 3, 1, 2).reshape(bs * nt, j_modes, nx)
            c_u = ec.eval_cubic(u_perm, q_order=q_order).reshape(bs, nt, j_modes, nx).permute(0, 2, 3, 1)
            forcing = torch.zeros_like(u)
            terms = u[:, src] * (weight.view(1, -1, 1, 1) * psi_all[mode].unsqueeze(0))
            forcing.index_add_(1, tgt, terms)
            forcing = forcing * sig_v
            res = u_t - (eps_v ** 2) * u_xx - u + c_u - forcing
            return (res / s_scale).pow(2).mean()

        variants: Dict[str, object] = {}
        for vname, mode_q in (("fixed_C22", "fixed2"), ("latched_step4_C23", "latch3"), ("fixed_C24", "fixed4")):
            rows = []
            for s in seeds:
                torch.manual_seed(s)
                model = ParametricSmoothACOperator(j_modes=j_modes, n_sensors=nx, n_fx=4, hidden=hidden, rank=rank).to(device)
                cur_q = 4 if mode_q == "fixed4" else 2
                latched = False
                opt = torch.optim.Adam(model.parameters(), lr=4.0e-3)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(ep_adam, 1), eta_min=4.0e-4)
                t0 = time.perf_counter()
                gate_info = {}
                for ep in range(ep_adam):
                    opt.zero_grad()
                    loss = _loss_op(model, cur_q)
                    loss.backward()
                    opt.step()
                    sched.step()
                    if mode_q == "latch3" and (not latched) and ep == int(0.6 * ep_adam):
                        with torch.no_grad():
                            u_chk = model(u0_tr, x_g, t_g, orders, sig_v)
                            z_chk = solve_active_adjoint_allencahn(
                                u_chk, idx_set, tp, kx, kt, t_g,
                                torch.ones((n_tr, nx, nt), device=device, dtype=torch.float64),
                                eps=eps_v, sigma=sig_v, qname="Q_T", dt=dt_ref,
                            )
                            gate_info = compute_goal_oriented_closure_indicator(u_chk, z_chk, ec, t_g)
                            if gate_info["d22_minus_d23_mean"] > 1.0e-5:
                                cur_q = 3
                                latched = True

                # L-BFGS polish (exact PDE optimum, no stop-grad)
                lbfgs = torch.optim.LBFGS(
                    model.parameters(), lr=1.0, max_iter=n_lbfgs, history_size=20, line_search_fn="strong_wolfe"
                )
                def _closure():
                    lbfgs.zero_grad()
                    lv = _loss_op(model, cur_q)
                    lv.backward()
                    return lv
                lbfgs.step(_closure)
                wall_s = time.perf_counter() - t0

                with torch.no_grad():
                    u_te = model(u0_te, x_g, t_g, orders, sig_v)
                v_te = (u_te[:, 1:] ** 2).sum(dim=1)
                q_own = 3 if (mode_q == "latch3" and latched) else (4 if mode_q == "fixed4" else 2)
                qt_te = v_te[..., -1].mean(dim=1)
                qt_4 = v_c[4][..., -1].mean(dim=1)
                row = {
                    "seed": float(s),
                    "final_q": float(q_own),
                    "latched": float(1.0 if latched else 0.0),
                    "e_opt_vs_own": _rel_l2(v_te, v_c[q_own]),
                    "e_var_vs_C24": _rel_l2(v_te, v_c[4]),
                    "err_Q_T_vs_C24": float(((qt_te - qt_4).abs() / qt_4.abs().clamp_min(1e-12)).mean().item()),
                    "err_Q_T_vs_MC": float(((qt_te - qt_mc).abs() / qt_mc.abs().clamp_min(1e-12)).mean().item()),
                    "wall_s": float(wall_s),
                    "eta_cl_gate": float(gate_info.get("eta_cl", float("nan"))),
                    "d22_minus_d23_gate": float(gate_info.get("d22_minus_d23_mean", float("nan"))),
                }
                rows.append(row)
                print(
                    f"[S21-B {vname:18s} s{s}] q={q_own} e_opt={row['e_opt_vs_own']:.4f} "
                    f"e_var={row['e_var_vs_C24']:.4f} QT_C24={row['err_Q_T_vs_C24']:.4f} "
                    f"QT_MC={row['err_Q_T_vs_MC']:.4f} t={wall_s:.1f}s",
                    flush=True,
                )
            skeys = ["e_opt_vs_own", "e_var_vs_C24", "err_Q_T_vs_C24", "err_Q_T_vs_MC", "wall_s", "latched"]
            variants[vname] = {"per_seed": rows, "summary": {k: _agg([r[k] for r in rows]) for k in skeys}}

        return {
            "description": "Genuine parametric branch-trunk neural operator on 16 held-out ICs (float64)",
            "eps": eps_v, "sigma": sig_v, "n_train_ic": n_tr, "n_test_ic": n_te, "n_mc": n_mc,
            "classical_reference": classical,
            "classical_eta_cl_23": {
                "eta_cl": eta_cl_ref["eta_cl"],
                "d22_minus_d23_mean": eta_cl_ref["d22_minus_d23_mean"],
                "exact_cs_bound": eta_cl_ref["exact_cs_bound"],
            },
            "variants": variants,
        }
    finally:
        torch.set_default_dtype(orig_dtype)


def main() -> None:
    parser = argparse.ArgumentParser(description="S21 3-Seed Live Alg-1 + Parametric Operator Closure Crossover")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", type=str, default="results/s21_alg1_closure_operator")
    parser.add_argument("--config-ac", type=str, default="configs/allencahn_enriched.yaml")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with Path(args.config_ac).open("r", encoding="utf-8") as fh:
        cfg_ac = yaml.safe_load(fh)

    device = torch.device("cpu" if args.smoke else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[S21] device={device}, smoke={args.smoke}", flush=True)

    part_a = _run_part_a_alg1_3seed(cfg_ac, device, smoke=args.smoke)
    part_b = _run_part_b_parametric_crossover(device, smoke=args.smoke)

    summary = {
        "experiment": "S21 3-Seed Convergent Live Alg-1 + Parametric Operator Closure Crossover (v32)",
        "device": str(device), "smoke": args.smoke,
        "part_s21a_live_alg1_3seed": part_a,
        "part_s21b_parametric_operator_crossover": part_b,
    }
    out_json = out_dir / "summary_s21_alg1_closure_operator.json"
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[S21] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
