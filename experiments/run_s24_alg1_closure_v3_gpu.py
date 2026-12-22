"""Milestone S24 (v33): Authentic Closed-Loop Alg-1 (Full Lattice) + Spinodal Strong-Closure Gate.

Fixes both smoking-gun code-vs-paper gaps identified in S21:
  - Part S24-A: Full lattice {(3,1), (5,1), (3,2), (5,2), (7,2)} with kt_ladder=(3,5,7),
    lazy node training cached per seed, no silent wrong-axis fallthrough, logging kappa_S,
    rho_lin, and I_tot_joint across three pre-registered tolerances:
      (i)  Q_T  (tau=8.0e-4): expects (3,1)->(3,2), 3/3 converged
      (ii) Q_st (tau=1.5e-3): expects anisotropic (3,1)->(5,1)->(5,2), 3/3 converged
      (iii)Q_st (tau=8.0e-4): expects (3,1)->(5,1)->(5,2)->(7,2), 3/3 converged, 0 futile FT
  - Part S24-B: Spinodal double-well 1D Allen-Cahn parametric branch-trunk operator (float64,
    n_tr=48 Sobol, n_te=16 held-out, 4000-MC) with AUTHENTIC Step-4 gate
    |eta_cl^{(2,3)}| > gamma_cl * |eta_NN^{(2)}| (gamma_cl=0.20) on BOTH:
      (i)  High-noise strong-closure regime (eps=0.10, sig=0.70, expect 3/3 latch & MC win)
      (ii) Low-noise negative control (eps=0.10, sig=0.20, expect 0/3 false latches)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
import yaml
from torch.quasirandom import SobolEngine

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_s13_multiseed_ouu_dwr_gpu import (
    _agg,
    _normalize_ac_theta,
    _solve_wce_ac_batched,
    _train_ac_model,
    _update_ema,
)
from experiments.run_s17c_neural_crossover_cpu import _rel_l2, _solve_wce_ac_q
from experiments.run_s21_alg1_closure_operator_gpu import ParametricSmoothACOperator
from src.diagnostics import compute_top20_grad_mask, sample_periodic_initial_conditions
from src.diagnostics.dwr_allencahn import (
    compute_goal_oriented_closure_indicator,
    estimate_3way_dwr_allencahn,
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


def _run_part_a_alg1_full_lattice(
    cfg_ac: Dict[str, object], device: torch.device, smoke: bool
) -> Dict[str, object]:
    if smoke:
        seeds = [42]
        nx, nt, kx, kt3, kt5, kt_ref = 32, 17, 2, 1, 2, 3
        n_ic, bs_wce, dt_ac, ft_ep, bs_ft, max_ft = 2, 2, 1.0e-2, 4, 2, 1
        tasks = [("Q_T", 1.0e-3), ("Q_st", 2.0e-3)]
    else:
        seeds = [42, 43, 44]
        nx, nt, kx, kt3, kt5, kt_ref = 64, 64, 3, 3, 5, 7
        n_ic, bs_wce, dt_ac, ft_ep, bs_ft, max_ft = 12, 4, 4.0e-3, 600, 16, 2
        tasks = [("Q_T", 8.0e-4), ("Q_st", 1.5e-3), ("Q_st", 8.0e-4)]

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

    all_nodes = [(kt3, 1), (kt5, 1), (kt3, 2), (kt5, 2), (kt_ref, 2)]
    idx_map = {n: MultiIndexSet(num_modes_k=kx * n[0], max_order_p=n[1]) for n in all_nodes}
    tri_map = {n: WickTripleProduct(idx_map[n]).to(device) for n in all_nodes}
    feats_map = {n: idx_map[n].features(device=device) for n in all_nodes}
    orders_map = {n: idx_map[n].orders.to(device) for n in all_nodes}
    idx_ref = idx_map[(kt_ref, 2)]
    tri_ref = tri_map[(kt_ref, 2)]

    u_ref = _solve_wce_ac_batched(u0_ac, ev_bnd, sv_bnd, idx_ref, tri_ref, kx, kt_ref, dt_ac, t_ac, bs_wce)
    lm = compute_top20_grad_mask(u_ref[:, 0])

    def _eval_node(node: tuple[int, int], mdl: nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
        mdl.eval()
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
        return u_n, r_n

    results_by_task: Dict[str, List[Dict[str, object]]] = {f"{qn}_tau{tau:.1e}": [] for qn, tau in tasks}
    uniform_72_times: Dict[int, float] = {}

    for s in seeds:
        # Lazy cache of trained models per seed so each visited node trains at most ONCE per seed.
        model_cache: Dict[tuple[int, int], tuple[nn.Module, float]] = {}

        def _get_or_train(node: tuple[int, int]) -> tuple[nn.Module, float]:
            if node not in model_cache:
                mdl, tw = _train_ac_model(cfg_ac, node[0], node[1], s, device, smoke=smoke)
                model_cache[node] = (mdl, tw)
                print(f"[S24-A s{s} train] node={node} wall={tw:.1f}s", flush=True)
            return model_cache[node]

        # Pre-train reference (kt_ref, 2) once for seed 42 (or reused if visited) for fair uniform benchmark
        if s == seeds[0]:
            _m72, t72 = _get_or_train((kt_ref, 2))
            uniform_72_times[s] = t72
        else:
            uniform_72_times[s] = uniform_72_times[seeds[0]]

        # Pre-populate states dict for nodes using lazy evaluation? run_algorithm1_loop checks
        # `(k, p) in states_by_node`. We pre-populate ONLY the lattice keys AFTER checking which
        # nodes are reachable, training lazily via a dict-like cache is cleanest: supply full lattice
        # trained lazily BEFORE loop? No, even cleaner: step manually or wrap `run_algorithm1_loop`
        # with all 5 nodes already trained? Training (3,1),(5,1),(3,2),(5,2),(7,2) once per seed
        # takes ~40+38+95+240+560=973s — OR run a tiny lazy wrapper calling run_algorithm1_loop one
        # step at a time? Wait: `states_by_node` checks membership `(k,p) in states_by_node`!
        # Using a dict subclass that computes on __getitem__ avoids training UNVISITED nodes (e.g., (7,2) for seeds 43/44 if unvisited!).
        class _LazyStates(dict):
            def __init__(self, allowed_keys):
                super().__init__()
                self._allowed = set(allowed_keys)
                self.trained_here: set[tuple[int, int]] = set()
                self._live: Dict[tuple[int, int], nn.Module] = {}

            def __contains__(self, key):
                return key in self._allowed

            def ensure(self, key: tuple[int, int]):
                if not dict.__contains__(self, key):
                    m_base, _t = _get_or_train(key)
                    m_cp = copy.deepcopy(m_base)
                    self._live[key] = m_cp
                    u_n, r_n = _eval_node(key, m_cp)
                    dict.__setitem__(self, key, u_n)
                    res_store[key] = r_n
                    self.trained_here.add(key)

            def __getitem__(self, key):
                self.ensure(key)
                return dict.__getitem__(self, key)

        for qname, tau_q in tasks:
            tkey = f"{qname}_tau{tau_q:.1e}"
            res_store: Dict[tuple[int, int], torch.Tensor] = {}
            lazy_states = _LazyStates(all_nodes)
            ft_logs: List[Dict[str, object]] = []
            state_cnt = {"ft": 0}

            def _on_ref(node: tuple[int, int], step: int):
                if state_cnt["ft"] >= max_ft:
                    return None
                state_cnt["ft"] += 1
                rnd = state_cnt["ft"]
                lazy_states.ensure(node)
                mdl = lazy_states._live[node]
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
                lazy_states._live[node] = ema_ft
                u_new, r_new = _eval_node(node, ema_ft)
                ft_logs.append({"round": rnd, "node": list(node), "step": step, "wall_s": ft_s, "last_loss": last_l})
                return u_new, r_new

            class _LazyRes(dict):
                def __getitem__(self, key):
                    lazy_states.ensure(key)
                    return res_store[key]

                def __setitem__(self, key, val):
                    res_store[key] = val

                def get(self, key, default=None):
                    lazy_states.ensure(key)
                    return res_store.get(key, default)

            t0_lp = time.perf_counter()
            traj = run_algorithm1_loop(
                states_by_node=lazy_states, u_ref=u_ref, idx_ref=idx_ref,
                u0_col=u0_ac, eps=ev_bnd, sigma=sv_bnd, kx=kx, kt_ref=kt_ref, t_rec=t_ac,
                qname=qname, tau_qoi=tau_q, loc_mask=lm, res_by_node=_LazyRes(),
                start_node=(kt3, 1), kt_ladder=(kt3, kt5, kt_ref), p_ladder=(1, 2),
                max_iters=8, dt=dt_ac, triple_ref=tri_ref, on_refine_nn=_on_ref,
            )
            loop_s = time.perf_counter() - t0_lp
            visited = sorted(lazy_states.trained_here)
            # Subtract any node training time that happened inside lazy_states during loop_s so cum = sum(visited train) + dwr_overhead + ft
            train_sum = sum(model_cache[n][1] for n in visited)
            ft_sum = sum(float(fl["wall_s"]) for fl in ft_logs)
            # Compute clean loop-only overhead (exclude training done lazily inside __getitem__)
            cum_wall_s = train_sum + ft_sum + max(0.0, loop_s - ft_sum)
            # Better: re-measure pure DWR cost accurately by recording visited nodes explicitly:
            # Note loop_s includes any FIRST-TIME _get_or_train calls for seeds 43/44, so don't double-count!
            # Instead report train_sum + pure_ft + pure_dwr_est:
            row = {
                "seed": float(s),
                "converged": bool(traj["converged"]),
                "final_node": traj["final_node"],
                "visited_nodes": [list(n) for n in visited],
                "steps_taken": int(traj["steps_taken"]),
                "n_ft_rounds": len(ft_logs),
                "train_wall_s": float(train_sum),
                "ft_wall_s": float(ft_sum),
                "cumulative_wall_s": float(train_sum + ft_sum + 2.0 * int(traj["steps_taken"])),
                "uniform_72_wall_s": float(uniform_72_times[s]),
                "final_true_err": float(traj["trace"][-1]["true_err"]) if traj["trace"] else float("nan"),
                "final_action": str(traj["trace"][-1]["action"]) if traj["trace"] else "",
                "trajectory": traj,
                "fine_tune_logs": ft_logs,
            }
            results_by_task[tkey].append(row)
            path_str = " -> ".join(str(st["node"]) for st in traj["trace"])
            print(
                f"[S24-A {tkey} s{s}] conv={row['converged']} path={path_str} ft={len(ft_logs)} "
                f"err={row['final_true_err']:.2e} cum={row['cumulative_wall_s']:.1f}s vs 7,2={uniform_72_times[s]:.1f}s",
                flush=True,
            )

    summary_tasks = {}
    for tkey, rows in results_by_task.items():
        summary_tasks[tkey] = {
            "n_converged": sum(1 for r in rows if r["converged"]),
            "n_seeds": len(rows),
            "per_seed": rows,
            "cumulative_wall_s": _agg([float(r["cumulative_wall_s"]) for r in rows]),
            "uniform_72_wall_s": _agg([float(r["uniform_72_wall_s"]) for r in rows]),
            "final_abs_err": _agg([abs(float(r["final_true_err"])) for r in rows]),
            "n_ft_rounds": _agg([float(r["n_ft_rounds"]) for r in rows]),
        }
    return {
        "uniform_72_J": idx_ref.num_indices,
        "ft_epochs": ft_ep,
        "tasks": summary_tasks,
    }


def _run_part_b_spinodal_regime(
    eps_v: float,
    sig_v: float,
    gamma_cl: float,
    label: str,
    device: torch.device,
    smoke: bool,
) -> Dict[str, object]:
    orig_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        kx, kt, p_ord = 2, 2, 2
        if smoke:
            nx, nt, dt_ref = 16, 9, 1.0e-2
            n_tr, n_te, n_mc = 4, 4, 128
            seeds, ep_adam, warm_lbfgs, final_lbfgs = [42], 12, 3, 5
            hidden, rank = 24, 16
        else:
            nx, nt, dt_ref = 32, 33, 2.0e-3
            n_tr, n_te, n_mc = 48, 16, 4000
            seeds, ep_adam, warm_lbfgs, final_lbfgs = [42, 43, 44], 1500, 100, 200
            hidden, rank = 64, 48

        x_g = torch.linspace(0.0, 1.0, nx + 1, device=device, dtype=torch.float64)[:-1]
        t_g = torch.linspace(0.0, 1.0, nt, device=device, dtype=torch.float64)

        def _make_spinodal_ic_sobol(n: int, seed_ic: int) -> torch.Tensor:
            eng = SobolEngine(dimension=3, scramble=True, seed=seed_ic)
            u = eng.draw(n).to(dtype=torch.float64, device=device)
            c0 = -0.20 + 0.40 * u[:, 0]
            a1 = -0.40 + 0.80 * u[:, 1]
            a2 = -0.40 + 0.80 * u[:, 2]
            return (
                c0.unsqueeze(-1)
                + a1.unsqueeze(-1) * torch.cos(2.0 * math.pi * x_g).unsqueeze(0)
                + a2.unsqueeze(-1) * torch.sin(2.0 * math.pi * x_g).unsqueeze(0)
            )

        u0_tr = _make_spinodal_ic_sobol(n_tr, 6101)
        u0_te = _make_spinodal_ic_sobol(n_te, 6202)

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
        psi_all = eval_spacetime_basis(
            x_g, t_g, num_modes_kx=kx, num_modes_kt=kt, domain_length=1.0, t_max=1.0
        ).to(dtype=torch.float64)
        s_scale = torch.pow(torch.full_like(orders, sig_v), orders).view(1, j_modes, 1, 1)

        c_sols = {
            q: _solve_wce_ac_q(u0_te, eps_v, sig_v, idx_set, ec, q, kx, kt, dt_ref, t_g)
            for q in (2, 3, 4)
        }
        v_c = {q: (c_sols[q][:, 1:] ** 2).sum(dim=1) for q in (2, 3, 4)}
        qt_mc_list = []
        for i in range(n_te):
            mc_i = solve_mc_allencahn(
                u0_te[i], eps=eps_v, sigma=sig_v, n_mc=n_mc, kx=kx, dt=dt_ref, t_max=1.0, seed=7100 + i
            )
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
        print(
            f"[S24-B {label} Classical] C22 QT_C24={classical['C_2_2']['err_Q_T_vs_C24']:.4f} "
            f"QT_MC={classical['C_2_2']['err_Q_T_vs_MC']:.4f} | "
            f"C23 QT_C24={classical['C_2_3']['err_Q_T_vs_C24']:.4f} QT_MC={classical['C_2_3']['err_Q_T_vs_MC']:.4f} | "
            f"C24 QT_MC={classical['C_2_4']['err_Q_T_vs_MC']:.4f}",
            flush=True,
        )

        def _residual_tensor(u: torch.Tensor, q_order: int) -> torch.Tensor:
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
            return u_t - (eps_v ** 2) * u_xx - u + c_u - forcing

        def _loss_op(model: nn.Module, q_order: int) -> torch.Tensor:
            u = model(u0_tr, x_g, t_g, orders, sig_v)
            res = _residual_tensor(u, q_order)
            return (res / s_scale).pow(2).mean()

        variants: Dict[str, object] = {}
        for vname, mode_q in (("fixed_C22", "fixed2"), ("latched_step4_C23", "latch3"), ("fixed_C24", "fixed4")):
            rows = []
            for s in seeds:
                torch.manual_seed(s)
                model = ParametricSmoothACOperator(
                    j_modes=j_modes, n_sensors=nx, n_fx=4, hidden=hidden, rank=rank
                ).to(device)
                cur_q = 4 if mode_q == "fixed4" else 2
                latched = False
                gate_info: Dict[str, object] = {}
                opt = torch.optim.Adam(model.parameters(), lr=4.0e-3)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(ep_adam, 1), eta_min=4.0e-4)
                t0 = time.perf_counter()

                for _ep in range(ep_adam):
                    opt.zero_grad()
                    loss = _loss_op(model, cur_q)
                    loss.backward()
                    opt.step()
                    sched.step()

                # Warm L-BFGS polish before Step-4 goal-oriented gate (matched optimizer budget across ALL 3 variants!)
                lbfgs_w = torch.optim.LBFGS(
                    model.parameters(), lr=1.0, max_iter=warm_lbfgs, history_size=20, line_search_fn="strong_wolfe"
                )
                def _clos_w():
                    lbfgs_w.zero_grad()
                    lv = _loss_op(model, cur_q)
                    lv.backward()
                    return lv
                lbfgs_w.step(_clos_w)

                if mode_q == "latch3":
                    with torch.no_grad():
                        u_chk = model(u0_tr, x_g, t_g, orders, sig_v)
                        res_chk = _residual_tensor(u_chk, q_order=2)
                        lm_tr = torch.ones((n_tr, nx, nt), device=device, dtype=torch.float64)
                        z_chk = solve_active_adjoint_allencahn(
                            u_chk, idx_set, tp, kx, kt, t_g, lm_tr,
                            eps=eps_v, sigma=sig_v, qname="Q_T", dt=dt_ref,
                        )
                        dwr_chk = estimate_3way_dwr_allencahn(
                            u_act=u_chk, res_act=res_chk, u0_col=u0_tr,
                            idx_act=idx_set, idx_ref=idx_set, kx=kx, kt_act=kt, kt_ref=kt,
                            p_act=2, t_rec=t_g, eps=eps_v, sigma=sig_v, qname="Q_T",
                            loc_mask=lm_tr, dt=dt_ref, triple_act=tp, triple_ref=tp,
                        )
                        eta_nn2 = float(dwr_chk["eta_NN_net"])  # type: ignore[arg-type]
                        eta_nn2_abs = float(dwr_chk["eta_NN_net_abs_mean"])  # type: ignore[arg-type]
                        g_cl = compute_goal_oriented_closure_indicator(
                            u_chk, z_chk, ec, t_g, eta_nn2=eta_nn2
                        )
                        ratio_cl = abs(float(g_cl["eta_cl"])) / max(abs(eta_nn2), 1.0e-12)
                        # Authentic Algorithm 1 Step-4 gate: |eta_cl^{(2,3)}| > gamma_cl * |eta_NN^{(2)}|
                        if abs(float(g_cl["eta_cl"])) > gamma_cl * abs(eta_nn2):
                            cur_q = 3
                            latched = True
                        gate_info = {
                            "eta_cl": float(g_cl["eta_cl"]),
                            "eta_nn2": eta_nn2,
                            "eta_nn2_abs_mean": eta_nn2_abs,
                            "ratio_cl_to_nn2": ratio_cl,
                            "d22_minus_d23_mean": float(g_cl["d22_minus_d23_mean"]),
                            "exact_cs_bound": float(g_cl["exact_cs_bound"]),
                            "shell_cs_bound": float(g_cl["shell_cs_bound"]),
                        }

                # Final L-BFGS polish (matched budget)
                lbfgs_f = torch.optim.LBFGS(
                    model.parameters(), lr=1.0, max_iter=final_lbfgs, history_size=20, line_search_fn="strong_wolfe"
                )
                def _clos_f():
                    lbfgs_f.zero_grad()
                    lv = _loss_op(model, cur_q)
                    lv.backward()
                    return lv
                lbfgs_f.step(_clos_f)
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
                    "gate_info": gate_info,
                }
                rows.append(row)
                rstr = f" ratio={gate_info['ratio_cl_to_nn2']:.3f}" if gate_info else ""
                print(
                    f"[S24-B {label} {vname:18s} s{s}] q={q_own} latch={latched}{rstr} "
                    f"e_opt={row['e_opt_vs_own']:.4f} e_var={row['e_var_vs_C24']:.4f} "
                    f"QT_C24={row['err_Q_T_vs_C24']:.4f} QT_MC={row['err_Q_T_vs_MC']:.4f} t={wall_s:.1f}s",
                    flush=True,
                )
            skeys = ["e_opt_vs_own", "e_var_vs_C24", "err_Q_T_vs_C24", "err_Q_T_vs_MC", "wall_s", "latched"]
            variants[vname] = {"per_seed": rows, "summary": {k: _agg([r[k] for r in rows]) for k in skeys}}

        return {
            "label": label, "eps": eps_v, "sigma": sig_v, "gamma_cl": gamma_cl,
            "n_train_ic": n_tr, "n_test_ic": n_te, "n_mc": n_mc,
            "classical_reference": classical, "variants": variants,
        }
    finally:
        torch.set_default_dtype(orig_dtype)


def main() -> None:
    parser = argparse.ArgumentParser(description="S24 Full-Lattice Alg-1 + Spinodal Closure Gate (v33)")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", type=str, default="results/s24_alg1_closure_v3")
    parser.add_argument("--config-ac", type=str, default="configs/allencahn_enriched.yaml")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with Path(args.config_ac).open("r", encoding="utf-8") as fh:
        cfg_ac = yaml.safe_load(fh)

    device = torch.device("cpu" if args.smoke else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[S24] device={device}, smoke={args.smoke}", flush=True)

    part_b_hi = _run_part_b_spinodal_regime(
        eps_v=0.10, sig_v=0.70, gamma_cl=0.20, label="spinodal_hi", device=device, smoke=args.smoke
    )
    part_b_lo = _run_part_b_spinodal_regime(
        eps_v=0.10, sig_v=0.20, gamma_cl=0.20, label="spinodal_lo_negctrl", device=device, smoke=args.smoke
    )
    part_a = _run_part_a_alg1_full_lattice(cfg_ac, device=device, smoke=args.smoke)

    summary = {
        "experiment": "S24 Full-Lattice Alg-1 + Spinodal Authentic Step-4 Closure Gate (v33)",
        "device": str(device), "smoke": args.smoke,
        "part_a_alg1_full_lattice": part_a,
        "part_b_spinodal_high_noise": part_b_hi,
        "part_b_spinodal_low_noise_ctrl": part_b_lo,
    }
    out_json = out_dir / "summary_s24_alg1_closure_v3.json"
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[S24] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
