"""Milestone S24-B2 (v33): Clean 2D Near-Spinodal Authentic Step-4 Closure Operator Benchmark.

Replaces the fold-bifurcation-crossing 3D IC family in S24-B with the smooth 2D near-spinodal
family u0(x) = 0.15 + a1 cos(2*pi*x) + a2 sin(2*pi*x), (a1, a2) in [-0.25, 0.25]^2, which has:
  - Zero spinodal fold crossing
  - Strong classical closure signal at eps=0.10, sig=0.70
  - Exact analytical d(tr)/dt through the Linear/Tanh trunk (machine-precision float64 u_t)
  - Matched optimizer budget: 2000 Adam + 300 warm L-BFGS -> Step-4 gate -> 600 final L-BFGS
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.quasirandom import SobolEngine

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_s13_multiseed_ouu_dwr_gpu import _agg
from experiments.run_s17c_neural_crossover_cpu import _rel_l2, _solve_wce_ac_q
from experiments.run_s21_alg1_closure_operator_gpu import ParametricSmoothACOperator
from src.diagnostics.dwr_allencahn import (
    compute_goal_oriented_closure_indicator,
    estimate_3way_dwr_allencahn,
    solve_active_adjoint_allencahn,
    solve_mc_allencahn,
)
from src.wce.enriched_cubic import EnrichedCubicContraction
from src.wce.multi_index import MultiIndexSet
from src.wce.spacetime_basis import eval_spacetime_basis
from src.wce.wick_hermite import WickTripleProduct


class AnalyticTimeACOperator(ParametricSmoothACOperator):
    """ParametricSmoothACOperator with exact analytical d(u)/dt via trunk chain rule."""

    def forward_with_ut(
        self,
        u0_grid: torch.Tensor,   # (B, Nx)
        x_grid: torch.Tensor,    # (Nx,)
        t_grid: torch.Tensor,    # (Nt,)
        orders: torch.Tensor,    # (J,)
        sigma: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bs = u0_grid.shape[0]
        nx, nt = x_grid.numel(), t_grid.numel()
        b_out = self.branch(u0_grid).view(bs, self.j_modes, self.rank)

        X_m, T_m = torch.meshgrid(x_grid, t_grid, indexing="ij")
        xf, tf = X_m.reshape(-1), T_m.reshape(-1)
        feats = [tf.unsqueeze(-1)]
        for k in range(1, self.n_fx + 1):
            ang = 2.0 * math.pi * k * xf
            feats.append(torch.cos(ang).unsqueeze(-1))
            feats.append(torch.sin(ang).unsqueeze(-1))
        h = torch.cat(feats, dim=-1)
        dh = torch.zeros_like(h)
        dh[:, 0] = 1.0
        for layer in self.trunk:
            if isinstance(layer, nn.Linear):
                h = layer(h)
                dh = dh @ layer.weight.t()
            elif isinstance(layer, nn.Tanh):
                h = torch.tanh(h)
                dh = dh * (1.0 - h * h)
            else:
                raise TypeError(f"Unsupported trunk layer for analytic d/dt: {type(layer)}")

        tr = h.view(nx, nt, self.rank)
        dtr = dh.view(nx, nt, self.rank)
        t_view = t_grid.view(1, nt, 1)
        raw = torch.einsum("bjr,xtr->bjxt", b_out, tr)
        draw_prod = torch.einsum("bjr,xtr->bjxt", b_out, tr + t_view * dtr)

        scale = torch.pow(torch.full_like(orders, sigma), orders).view(1, self.j_modes, 1, 1)
        t_fac = t_grid.view(1, 1, 1, nt)
        u_0 = u0_grid.unsqueeze(-1) + t_fac[:, 0] * raw[:, 0]
        u_hi = t_fac * scale[:, 1:] * raw[:, 1:]
        u = torch.cat([u_0.unsqueeze(1), u_hi], dim=1)
        u_t = torch.cat([draw_prod[:, 0:1], scale[:, 1:] * draw_prod[:, 1:]], dim=1)
        return u, u_t


def _verify_analytic_ut(device: torch.device) -> float:
    """Inline assertion confirming exact analytical u_t matches autograd to < 1e-12."""
    torch.manual_seed(0)
    idx_tmp = MultiIndexSet(num_modes_k=4, max_order_p=2)
    m = AnalyticTimeACOperator(j_modes=idx_tmp.num_indices, n_sensors=8, n_fx=2, hidden=12, rank=6).to(device)
    x_g = torch.linspace(0.0, 1.0, 9, device=device, dtype=torch.float64)[:-1]
    t_g = torch.linspace(0.0, 1.0, 5, device=device, dtype=torch.float64).detach().requires_grad_(True)
    u0 = torch.randn((2, 8), device=device, dtype=torch.float64)
    orders = idx_tmp.orders.to(device=device, dtype=torch.float64)
    u, u_t = m.forward_with_ut(u0, x_g, t_g, orders, 0.70)
    max_err = 0.0
    for it in range(t_g.numel()):
        # Scalar probe across all batch/mode/space entries with fixed random weights
        probe = torch.cos(torch.arange(u[..., it].numel(), device=device, dtype=torch.float64)).view_as(u[..., it])
        s_val = (u[..., it] * probe).sum()
        g_t = torch.autograd.grad(s_val, t_g, retain_graph=True)[0][it]
        a_t = (u_t[..., it] * probe).sum()
        max_err = max(max_err, float((g_t - a_t).abs().item()))
    if max_err >= 1.0e-12:
        raise AssertionError(f"Analytic u_t mismatch vs autograd: max_err={max_err:.3e}")
    return max_err


def _run_regime(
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
            n_tr, n_te, n_mc = 24, 16, 4000
            seeds, ep_adam, warm_lbfgs, final_lbfgs = [42, 43, 44], 2000, 300, 600
            hidden, rank = 64, 48

        x_g = torch.linspace(0.0, 1.0, nx + 1, device=device, dtype=torch.float64)[:-1]
        t_g = torch.linspace(0.0, 1.0, nt, device=device, dtype=torch.float64)

        def _make_2d_ic_sobol(n: int, seed_ic: int) -> torch.Tensor:
            eng = SobolEngine(dimension=2, scramble=True, seed=seed_ic)
            u = eng.draw(n).to(dtype=torch.float64, device=device)
            a1 = -0.25 + 0.50 * u[:, 0]
            a2 = -0.25 + 0.50 * u[:, 1]
            return (
                0.15
                + a1.unsqueeze(-1) * torch.cos(2.0 * math.pi * x_g).unsqueeze(0)
                + a2.unsqueeze(-1) * torch.sin(2.0 * math.pi * x_g).unsqueeze(0)
            )

        u0_tr = _make_2d_ic_sobol(n_tr, 6101)
        u0_te = _make_2d_ic_sobol(n_te, 6202)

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

        c_sols_tr = {
            q: _solve_wce_ac_q(u0_tr, eps_v, sig_v, idx_set, ec, q, kx, kt, dt_ref, t_g)
            for q in (2, 3, 4)
        }
        v_c_tr = {q: (c_sols_tr[q][:, 1:] ** 2).sum(dim=1) for q in (2, 3, 4)}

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
                "signed_Q_T_vs_C24": float(((qt_q - qt_4) / qt_4.abs().clamp_min(1e-12)).mean().item()),
                "err_Q_T_vs_MC": float(((qt_q - qt_mc).abs() / qt_mc.abs().clamp_min(1e-12)).mean().item()),
            }
        print(
            f"[S24-B2 {label} Classical] C22 e_var={classical['C_2_2']['e_var_vs_C24']:.4f} "
            f"QT_C24={classical['C_2_2']['err_Q_T_vs_C24']:.4f} QT_MC={classical['C_2_2']['err_Q_T_vs_MC']:.4f} | "
            f"C23 e_var={classical['C_2_3']['e_var_vs_C24']:.4f} QT_C24={classical['C_2_3']['err_Q_T_vs_C24']:.4f} "
            f"QT_MC={classical['C_2_3']['err_Q_T_vs_MC']:.4f} | C24 QT_MC={classical['C_2_4']['err_Q_T_vs_MC']:.4f}",
            flush=True,
        )

        def _residual_tensor(u: torch.Tensor, u_t: torch.Tensor, q_order: int) -> torch.Tensor:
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

        def _loss_op(model: AnalyticTimeACOperator, q_order: int) -> torch.Tensor:
            u, u_t = model.forward_with_ut(u0_tr, x_g, t_g, orders, sig_v)
            res = _residual_tensor(u, u_t, q_order)
            return (res / s_scale).pow(2).mean()

        variants: Dict[str, object] = {}
        for vname, mode_q in (("fixed_C22", "fixed2"), ("latched_step4_C23", "latch3"), ("fixed_C24", "fixed4")):
            rows = []
            for s in seeds:
                torch.manual_seed(s)
                model = AnalyticTimeACOperator(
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

                lbfgs_w = torch.optim.LBFGS(
                    model.parameters(), lr=1.0, max_iter=warm_lbfgs, history_size=50, line_search_fn="strong_wolfe"
                )
                def _clos_w():
                    lbfgs_w.zero_grad()
                    lv = _loss_op(model, cur_q)
                    lv.backward()
                    return lv
                lbfgs_w.step(_clos_w)

                if mode_q == "latch3":
                    with torch.no_grad():
                        u_chk, u_t_chk = model.forward_with_ut(u0_tr, x_g, t_g, orders, sig_v)
                        res_chk = _residual_tensor(u_chk, u_t_chk, q_order=2)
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

                lbfgs_f = torch.optim.LBFGS(
                    model.parameters(), lr=1.0, max_iter=final_lbfgs, history_size=50, line_search_fn="strong_wolfe"
                )
                def _clos_f():
                    lbfgs_f.zero_grad()
                    lv = _loss_op(model, cur_q)
                    lv.backward()
                    return lv
                lbfgs_f.step(_clos_f)
                wall_s = time.perf_counter() - t0

                with torch.no_grad():
                    u_tr_ev = model(u0_tr, x_g, t_g, orders, sig_v)
                    u_te = model(u0_te, x_g, t_g, orders, sig_v)
                    final_loss = float(_loss_op(model, cur_q).item())
                v_tr = (u_tr_ev[:, 1:] ** 2).sum(dim=1)
                v_te = (u_te[:, 1:] ** 2).sum(dim=1)
                q_own = 3 if (mode_q == "latch3" and latched) else (4 if mode_q == "fixed4" else 2)
                qt_te = v_te[..., -1].mean(dim=1)
                qt_4 = v_c[4][..., -1].mean(dim=1)
                row = {
                    "seed": float(s),
                    "final_q": float(q_own),
                    "latched": float(1.0 if latched else 0.0),
                    "final_loss": final_loss,
                    "e_opt_train_vs_own": _rel_l2(v_tr, v_c_tr[q_own]),
                    "e_opt_vs_own": _rel_l2(v_te, v_c[q_own]),
                    "e_var_vs_C24": _rel_l2(v_te, v_c[4]),
                    "err_Q_T_vs_C24": float(((qt_te - qt_4).abs() / qt_4.abs().clamp_min(1e-12)).mean().item()),
                    "signed_Q_T_vs_C24": float(((qt_te - qt_4) / qt_4.abs().clamp_min(1e-12)).mean().item()),
                    "err_Q_T_vs_MC": float(((qt_te - qt_mc).abs() / qt_mc.abs().clamp_min(1e-12)).mean().item()),
                    "wall_s": float(wall_s),
                    "gate_info": gate_info,
                }
                rows.append(row)
                rstr = f" ratio={gate_info['ratio_cl_to_nn2']:.3f}" if gate_info else ""
                print(
                    f"[S24-B2 {label} {vname:18s} s{s}] q={q_own} latch={latched}{rstr} "
                    f"loss={final_loss:.2e} e_tr={row['e_opt_train_vs_own']:.4f} e_opt={row['e_opt_vs_own']:.4f} "
                    f"e_var={row['e_var_vs_C24']:.4f} QT_C24={row['err_Q_T_vs_C24']:.4f} "
                    f"sQT_C24={row['signed_Q_T_vs_C24']:+.4f} QT_MC={row['err_Q_T_vs_MC']:.4f} t={wall_s:.1f}s",
                    flush=True,
                )
            skeys = [
                "final_loss", "e_opt_train_vs_own", "e_opt_vs_own", "e_var_vs_C24",
                "err_Q_T_vs_C24", "signed_Q_T_vs_C24", "err_Q_T_vs_MC", "wall_s", "latched",
            ]
            variants[vname] = {"per_seed": rows, "summary": {k: _agg([r[k] for r in rows]) for k in skeys}}

        return {
            "label": label, "eps": eps_v, "sigma": sig_v, "gamma_cl": gamma_cl,
            "n_train_ic": n_tr, "n_test_ic": n_te, "n_mc": n_mc,
            "nx": nx, "nt": nt, "dt_ref": dt_ref,
            "ep_adam": ep_adam, "warm_lbfgs": warm_lbfgs, "final_lbfgs": final_lbfgs,
            "hidden": hidden, "rank": rank,
            "classical_reference": classical, "variants": variants,
        }
    finally:
        torch.set_default_dtype(orig_dtype)


def main() -> None:
    parser = argparse.ArgumentParser(description="S24-B2 Clean 2D Near-Spinodal Closure Gate (v33)")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", type=str, default="results/s24b2_closure_operator_v3")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if args.smoke else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[S24-B2] device={device}, smoke={args.smoke}", flush=True)

    orig_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        ut_err = _verify_analytic_ut(device)
    finally:
        torch.set_default_dtype(orig_dtype)
    print(f"[S24-B2] Analytic u_t vs autograd max_err={ut_err:.3e}", flush=True)

    part_hi = _run_regime(
        eps_v=0.10, sig_v=0.70, gamma_cl=0.20, label="spinodal_hi", device=device, smoke=args.smoke
    )
    part_lo = _run_regime(
        eps_v=0.10, sig_v=0.20, gamma_cl=0.20, label="spinodal_lo_negctrl", device=device, smoke=args.smoke
    )

    summary = {
        "experiment": "S24-B2 Clean 2D Near-Spinodal Authentic Step-4 Closure Operator (v33)",
        "device": str(device), "smoke": args.smoke,
        "analytic_ut_max_err": ut_err,
        "ic_family": "u0(x) = 0.15 + a1 cos(2*pi*x) + a2 sin(2*pi*x), (a1, a2) in [-0.25, 0.25]^2",
        "part_b2_spinodal_high_noise": part_hi,
        "part_b2_spinodal_low_noise_ctrl": part_lo,
    }
    out_json = out_dir / "summary_s24b2_closure_operator_v3.json"
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[S24-B2] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
