"""Milestone S9 (v23): 2D Periodic Stochastic Allen-Cahn with D_P-Gated Closure C_{2, Q}.

Extends Pillar 2 (D_P-gated intermediate closure enrichment) to d = 2 spatial dimensions:
  du/dt = eps^2 * (d_xx u + d_yy u) + u - u^3 + sigma * u * dW(t, x, y) on T_1^2.

Compares:
  - Classical 2D WCE (P=2, J=55) at Q=2, Q=3, Q=4 (with exact D_{2,2}, D_{2,3} on Q=4).
  - 2D log-normal Ito Monte Carlo (n_mc=1024 on GPU).
  - Separable 2D PI-WCE-DeepONet (3 seeds: 42, 43, 44):
      1. fixed_Q2: fixed C_{2,2} contraction (use_dp_gate=False)
      2. dp_gated_C23: live D_{2,2} > tau_cl gate switching to C_{2,3} (use_dp_gate=True)

Evaluates on two regimes over 8 unseen 2D initial conditions:
  - Int: eps=0.10, sigma=0.30
  - Bnd: eps=0.08, sigma=0.50
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.allencahn_2d_wce import (
    SeparableWCE2DAllenCahnDeepONet,
    compute_2d_allencahn_wce_loss,
    sample_2d_allencahn_ics,
    solve_classical_wce_allencahn_2d,
    solve_mc_allencahn_2d,
)
from src.models.burgers_2d_wce import eval_2d_spacetime_basis
from src.wce.enriched_cubic import EnrichedCubicContraction
from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import WickTripleProduct


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.mul_(decay).add_(p, alpha=1.0 - decay)


def _norm_ac_coeffs(coeffs: torch.Tensor) -> torch.Tensor:
    scale = torch.tensor(
        [0.30, 0.22, 0.22, 0.22, 0.22, 0.18],
        dtype=coeffs.dtype,
        device=coeffs.device,
    )
    return coeffs / scale


def _norm_ac_params(
    eps_t: torch.Tensor,
    sig_t: torch.Tensor,
    eps_range: tuple[float, float] = (0.06, 0.14),
    sig_range: tuple[float, float] = (0.25, 0.55),
) -> torch.Tensor:
    eps_mid = 0.5 * (eps_range[0] + eps_range[1])
    eps_half = 0.5 * (eps_range[1] - eps_range[0])
    sig_mid = 0.5 * (sig_range[0] + sig_range[1])
    sig_half = 0.5 * (sig_range[1] - sig_range[0])
    return torch.stack([(eps_t - eps_mid) / eps_half, (sig_t - sig_mid) / sig_half], dim=-1)


def _rel_l2_per_sample(pred: torch.Tensor, ref: torch.Tensor) -> float:
    diff = (pred - ref).reshape(pred.shape[0], -1)
    den = ref.reshape(ref.shape[0], -1).norm(dim=1).clamp_min(1.0e-12)
    return float((diff.norm(dim=1) / den).mean().item())


def _eval_moments_metrics(
    pred_mean: torch.Tensor,
    pred_var: torch.Tensor,
    ref_mean_q4: torch.Tensor,
    ref_var_q4: torch.Tensor,
    ref_mean_mc: torch.Tensor,
    ref_var_mc: torch.Tensor,
) -> Dict[str, float]:
    e_mean_q4 = _rel_l2_per_sample(pred_mean, ref_mean_q4)
    e_var_q4 = _rel_l2_per_sample(pred_var, ref_var_q4)
    e_mean_mc = _rel_l2_per_sample(pred_mean, ref_mean_mc)
    e_var_mc = _rel_l2_per_sample(pred_var, ref_var_mc)

    q_st_pred = pred_var.mean(dim=(1, 2, 3))
    q_st_q4 = ref_var_q4.mean(dim=(1, 2, 3))
    q_t_pred = pred_var[..., -1].mean(dim=(1, 2))
    q_t_q4 = ref_var_q4[..., -1].mean(dim=(1, 2))
    q_t_mc = ref_var_mc[..., -1].mean(dim=(1, 2))

    rel_q_st_q4 = float(((q_st_pred - q_st_q4).abs() / q_st_q4.abs().clamp_min(1.0e-12)).mean().item())
    rel_q_t_q4 = float(((q_t_pred - q_t_q4).abs() / q_t_q4.abs().clamp_min(1.0e-12)).mean().item())
    rel_q_t_mc = float(((q_t_pred - q_t_mc).abs() / q_t_mc.abs().clamp_min(1.0e-12)).mean().item())

    return {
        "e_mean_vs_Q4": e_mean_q4,
        "e_var_vs_Q4": e_var_q4,
        "e_mean_vs_MC": e_mean_mc,
        "e_var_vs_MC": e_var_mc,
        "rel_err_Q_st_vs_Q4": rel_q_st_q4,
        "rel_err_Q_T_vs_Q4": rel_q_t_q4,
        "rel_err_Q_T_vs_MC": rel_q_t_mc,
    }


def _agg(runs: List[Dict[str, float]], key: str) -> Dict[str, float]:
    vals = [float(r[key]) for r in runs]
    return {
        "mean": float(statistics.mean(vals)),
        "std": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
    }


def run_s9_allencahn_2d(
    device: torch.device,
    smoke: bool,
    out_dir: Path,
    out_name: str,
) -> Dict[str, object]:
    if smoke:
        nx = ny = 8
        nt = 5
        kx, kt = 2, 2
        epochs = 4
        batch_size = 2
        n_test = 2
        n_mc = 64
        dt_ref = 2.0e-2
        seeds = [42]
        latent_dim = 16
        hdims = (32, 32)
        chunk_size = 64
        mc_chunk = 64
    else:
        nx = ny = 24
        nt = 21
        kx, kt = 3, 3
        epochs = 1800
        batch_size = 8
        n_test = 8
        n_mc = 1024
        dt_ref = 5.0e-3
        seeds = [42, 43, 44]
        latent_dim = 96
        hdims = (128, 128)
        chunk_size = 256
        mc_chunk = 128

    lr = 2.0e-3
    gate_check_every = 5

    eps_range = (0.06, 0.14)
    sig_range = (0.25, 0.55)
    tau_cl = 1.0e-4
    regimes = [
        ("Int_eps0.10_sig0.30", 0.10, 0.30),
        ("Bnd_eps0.08_sig0.50", 0.08, 0.50),
    ]

    idx_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=2)
    tp = WickTripleProduct(idx_set).to(device)
    ec = EnrichedCubicContraction(idx_set).to(device)
    feats = idx_set.features(device=device)
    orders = idx_set.orders.to(device)

    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    y_grid = torch.linspace(0.0, 1.0, ny + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)
    psi_all = eval_2d_spacetime_basis(x_grid, y_grid, t_grid, kx=kx, kt=kt)

    u0_test, coeffs_test = sample_2d_allencahn_ics(
        n_test, x_grid, y_grid, generator=torch.Generator(device="cpu").manual_seed(4099)
    )

    # 1. Classical WCE (Q=2,3,4) and 2D Ito MC references
    classical_refs: Dict[str, Dict[str, object]] = {}
    ref_tensors: Dict[str, Dict[str, torch.Tensor]] = {}
    for rname, eps_v, sig_v in regimes:
        t0 = time.perf_counter()
        u_q4 = solve_classical_wce_allencahn_2d(
            u0_test, eps=eps_v, sigma=sig_v, kx=kx, kt=kt, max_order_p=2,
            closure_q_order=4, dt=dt_ref, t_max=1.0, t_record=t_grid, chunk_size=chunk_size,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        q4_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        u_q3 = solve_classical_wce_allencahn_2d(
            u0_test, eps=eps_v, sigma=sig_v, kx=kx, kt=kt, max_order_p=2,
            closure_q_order=3, dt=dt_ref, t_max=1.0, t_record=t_grid, chunk_size=chunk_size,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        q3_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        u_q2 = solve_classical_wce_allencahn_2d(
            u0_test, eps=eps_v, sigma=sig_v, kx=kx, kt=kt, max_order_p=2,
            closure_q_order=2, dt=dt_ref, t_max=1.0, t_record=t_grid, chunk_size=chunk_size,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        q2_s = time.perf_counter() - t0

        with torch.no_grad():
            d22_q4 = float(ec.closure_indicator_dp(u_q4, q_order=2, chunk_size=chunk_size).mean().item())
            d23_q4 = float(ec.closure_indicator_dp(u_q4, q_order=3, chunk_size=chunk_size).mean().item())
            d22_q4_max = float(ec.closure_indicator_dp(u_q4, q_order=2, chunk_size=chunk_size).max().item())

        t0 = time.perf_counter()
        mc_m_list, mc_v_list = [], []
        for i in range(n_test):
            mc_out = solve_mc_allencahn_2d(
                u0_test[i], eps=eps_v, sigma=sig_v, n_mc=n_mc, kx=kx,
                dt=dt_ref, t_max=1.0, seed=1200 + i, t_record=t_grid, batch_chunk=mc_chunk,
            )
            mc_m_list.append(mc_out["u_mean"])
            mc_v_list.append(mc_out["u_var"])
        if device.type == "cuda":
            torch.cuda.synchronize()
        mc_s = time.perf_counter() - t0
        ref_mean_mc = torch.stack(mc_m_list, dim=0)
        ref_var_mc = torch.stack(mc_v_list, dim=0)

        m_q4, v_q4 = u_q4[:, 0], (u_q4[:, 1:] ** 2).sum(dim=1)
        m_q3, v_q3 = u_q3[:, 0], (u_q3[:, 1:] ** 2).sum(dim=1)
        m_q2, v_q2 = u_q2[:, 0], (u_q2[:, 1:] ** 2).sum(dim=1)

        ref_tensors[rname] = {
            "m_q4": m_q4, "v_q4": v_q4,
            "m_mc": ref_mean_mc, "v_mc": ref_var_mc,
        }
        classical_refs[rname] = {
            "eps": eps_v,
            "sigma": sig_v,
            "solve_s": {"Q2": q2_s, "Q3": q3_s, "Q4": q4_s, "MC": mc_s},
            "d22_mean_on_Q4": d22_q4,
            "d22_max_on_Q4": d22_q4_max,
            "d23_mean_on_Q4": d23_q4,
            "Q2_metrics": _eval_moments_metrics(m_q2, v_q2, m_q4, v_q4, ref_mean_mc, ref_var_mc),
            "Q3_metrics": _eval_moments_metrics(m_q3, v_q3, m_q4, v_q4, ref_mean_mc, ref_var_mc),
            "Q4_metrics": _eval_moments_metrics(m_q4, v_q4, m_q4, v_q4, ref_mean_mc, ref_var_mc),
        }
        print(
            f"[S9 Ref {rname}] D22={d22_q4:.3e} (max={d22_q4_max:.3e}) D23={d23_q4:.3e} | "
            f"Q2 e_var_Q4={classical_refs[rname]['Q2_metrics']['e_var_vs_Q4']:.4e} "
            f"Q3 e_var_Q4={classical_refs[rname]['Q3_metrics']['e_var_vs_Q4']:.4e} | "
            f"Q4 e_mean_MC={classical_refs[rname]['Q4_metrics']['e_mean_vs_MC']:.4f} "
            f"Q4 e_var_MC={classical_refs[rname]['Q4_metrics']['e_var_vs_MC']:.4f} "
            f"(Q4={q4_s:.1f}s MC={mc_s:.1f}s)",
            flush=True,
        )

    # 2. Neural 3-seed training: fixed_Q2 vs dp_gated_C23
    variants = (("fixed_Q2", False), ("dp_gated_C23", True))
    neural_results: Dict[str, object] = {}

    metric_keys = (
        "e_mean_vs_Q4",
        "e_var_vs_Q4",
        "e_mean_vs_MC",
        "e_var_vs_MC",
        "rel_err_Q_st_vs_Q4",
        "rel_err_Q_T_vs_Q4",
        "rel_err_Q_T_vs_MC",
        "d22_mean_eval",
        "d23_mean_eval",
    )

    for vname, use_dp_gate in variants:
        per_regime_runs: Dict[str, List[Dict[str, float]]] = {r[0]: [] for r in regimes}
        train_stats_runs: List[Dict[str, object]] = []

        for seed in seeds:
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)

            model = SeparableWCE2DAllenCahnDeepONet(
                branch_in_dim=8,
                chaos_feat_dim=feats.shape[-1],
                latent_dim=latent_dim,
                hidden_dims=hdims,
            ).to(device)
            ema_model = copy.deepcopy(model).eval()
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(epochs, 1), eta_min=5.0e-5
            )
            gen_ic = torch.Generator(device="cpu").manual_seed(seed * 300 + 7)
            gen_p = torch.Generator(device=device).manual_seed(seed * 300 + 19)

            dp_history: List[float] = []
            gate_triggers = 0
            q_cur = 2
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            for ep in range(epochs):
                u0_b, c_b = sample_2d_allencahn_ics(batch_size, x_grid, y_grid, generator=gen_ic)
                eps_b = torch.empty(batch_size, device=device).uniform_(
                    eps_range[0], eps_range[1], generator=gen_p
                )
                sig_b = torch.empty(batch_size, device=device).uniform_(
                    sig_range[0], sig_range[1], generator=gen_p
                )
                b_in = torch.cat(
                    [_norm_ac_coeffs(c_b), _norm_ac_params(eps_b, sig_b, eps_range, sig_range)],
                    dim=-1,
                )
                u_pred = model(b_in, u0_b, feats, orders, x_grid, y_grid, t_grid, sig_b)

                if use_dp_gate:
                    if ep == 0 or ep % gate_check_every == 0 or ep == epochs - 1:
                        with torch.no_grad():
                            d2_val = float(
                                ec.closure_indicator_dp(
                                    u_pred.detach(), q_order=2, chunk_size=chunk_size
                                ).mean().item()
                            )
                        dp_history.append(d2_val)
                        q_cur = 3 if d2_val > tau_cl else 2
                    if q_cur == 3:
                        gate_triggers += 1
                else:
                    q_cur = 2
                    if ep % max(1, epochs // 12) == 0 or ep == epochs - 1:
                        with torch.no_grad():
                            dp_history.append(
                                float(
                                    ec.closure_indicator_dp(
                                        u_pred.detach(), q_order=2, chunk_size=chunk_size
                                    ).mean().item()
                                )
                            )

                losses = compute_2d_allencahn_wce_loss(
                    u_pred=u_pred,
                    eps=eps_b,
                    sigma=sig_b,
                    psi_all=psi_all,
                    t_grid=t_grid,
                    index_set=idx_set,
                    triple_product=tp,
                    enriched_cubic=ec if q_cur >= 3 else None,
                    closure_q_order=q_cur,
                    parseval_loss=True,
                    causal_eps=1.0,
                    order0_weight=10.0,
                    order1_weight=2.0,
                    order2_weight=1.0,
                    use_triangular_stopgrad=True,
                    chunk_size=chunk_size,
                )
                opt.zero_grad()
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                update_ema(ema_model, model, decay=min(0.999, (1.0 + ep) / (10.0 + ep)))

            if device.type == "cuda":
                torch.cuda.synchronize()
            tr_s = time.perf_counter() - t0
            trig_rate = gate_triggers / max(epochs, 1)
            d2_max = max(dp_history) if dp_history else 0.0
            d2_fin = dp_history[-1] if dp_history else 0.0

            train_stats_runs.append({
                "seed": seed,
                "train_s": tr_s,
                "gate_triggers": gate_triggers,
                "gate_trigger_rate": trig_rate,
                "d22_train_max": d2_max,
                "d22_train_final": d2_fin,
                "d22_trace": dp_history[:: max(1, len(dp_history) // 10)] if dp_history else [],
            })

            ema_model.eval()
            for rname, eps_v, sig_v in regimes:
                eps_t = torch.full((n_test,), eps_v, device=device)
                sig_t = torch.full((n_test,), sig_v, device=device)
                b_in_t = torch.cat(
                    [
                        _norm_ac_coeffs(coeffs_test),
                        _norm_ac_params(eps_t, sig_t, eps_range, sig_range),
                    ],
                    dim=-1,
                )
                with torch.no_grad():
                    u_hat = ema_model(b_in_t, u0_test, feats, orders, x_grid, y_grid, t_grid, sig_t)
                    d22_eval = float(
                        ec.closure_indicator_dp(u_hat, q_order=2, chunk_size=chunk_size).mean().item()
                    )
                    d23_eval = float(
                        ec.closure_indicator_dp(u_hat, q_order=3, chunk_size=chunk_size).mean().item()
                    )
                pm = u_hat[:, 0]
                pv = (u_hat[:, 1:] ** 2).sum(dim=1)
                rt = ref_tensors[rname]
                metrics = _eval_moments_metrics(
                    pm, pv, rt["m_q4"], rt["v_q4"], rt["m_mc"], rt["v_mc"]
                )
                metrics["d22_mean_eval"] = d22_eval
                metrics["d23_mean_eval"] = d23_eval
                metrics["gate_trigger_rate"] = trig_rate
                metrics["d22_train_max"] = d2_max
                metrics["d22_train_final"] = d2_fin
                metrics["train_s"] = tr_s
                per_regime_runs[rname].append({"seed": seed, **metrics})

            print(
                f"[S9 {vname:12s} s={seed}] tr={tr_s:.1f}s trig={trig_rate:.3f} "
                f"d22_max={d2_max:.3e} d22_fin={d2_fin:.3e} | "
                f"Int e_m={per_regime_runs[regimes[0][0]][-1]['e_mean_vs_Q4']:.4f} "
                f"e_v={per_regime_runs[regimes[0][0]][-1]['e_var_vs_Q4']:.4f} | "
                f"Bnd e_m={per_regime_runs[regimes[1][0]][-1]['e_mean_vs_Q4']:.4f} "
                f"e_v={per_regime_runs[regimes[1][0]][-1]['e_var_vs_Q4']:.4f} "
                f"QT_MC={per_regime_runs[regimes[1][0]][-1]['rel_err_Q_T_vs_MC']:.4f}",
                flush=True,
            )

        reg_out: Dict[str, object] = {}
        for rname, _, _ in regimes:
            agg = {k: _agg(per_regime_runs[rname], k) for k in metric_keys}
            reg_out[rname] = {"summary": agg, "runs": per_regime_runs[rname]}

        neural_results[vname] = {
            "use_dp_gate": use_dp_gate,
            "tau_cl": tau_cl,
            "train_s": _agg(train_stats_runs, "train_s"),  # type: ignore[arg-type]
            "gate_trigger_rate": _agg(train_stats_runs, "gate_trigger_rate"),  # type: ignore[arg-type]
            "d22_train_max": _agg(train_stats_runs, "d22_train_max"),  # type: ignore[arg-type]
            "d22_train_final": _agg(train_stats_runs, "d22_train_final"),  # type: ignore[arg-type]
            "train_runs": train_stats_runs,
            "regimes": reg_out,
        }

    summary: Dict[str, object] = {
        "benchmark": "S9_2D_AllenCahn_DP_Gated_Closure",
        "device": str(device),
        "smoke": smoke,
        "config": {
            "nx": nx,
            "ny": ny,
            "nt": nt,
            "kx": kx,
            "kt": kt,
            "max_order_p": 2,
            "j_modes": idx_set.num_indices,
            "epochs": epochs,
            "lr": lr,
            "gate_check_every": gate_check_every,
            "batch_size": batch_size,
            "n_test": n_test,
            "n_mc": n_mc,
            "dt_ref": dt_ref,
            "tau_cl": tau_cl,
            "eps_range": list(eps_range),
            "sig_range": list(sig_range),
            "seeds": seeds,
            "latent_dim": latent_dim,
            "hidden_dims": list(hdims),
            "chunk_size": chunk_size,
        },
        "classical_refs": classical_refs,
        "neural": neural_results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / out_name
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run S9 2D Allen-Cahn D_P-gated closure benchmark.")
    parser.add_argument("--smoke", action="store_true", help="Run tiny CPU smoke test.")
    parser.add_argument("--device", type=str, default=None, help="Device override (cpu/cuda).")
    parser.add_argument("--out-dir", type=str, default="results/s9_allencahn_2d")
    parser.add_argument("--out-name", type=str, default="summary_s9_allencahn_2d.json")
    args = parser.parse_args()

    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cpu" if args.smoke else ("cuda" if torch.cuda.is_available() else "cpu"))

    t0 = time.perf_counter()
    print(f"=== S9 2D Allen-Cahn Benchmark | device={device} | smoke={args.smoke} ===", flush=True)
    summary = run_s9_allencahn_2d(
        device=device,
        smoke=args.smoke,
        out_dir=Path(args.out_dir),
        out_name=args.out_name,
    )
    wall = time.perf_counter() - t0
    summary["total_wall_s"] = wall
    out_path = Path(args.out_dir) / args.out_name
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"=== Saved {out_path} ({wall:.1f} s) ===", flush=True)


if __name__ == "__main__":
    main()
