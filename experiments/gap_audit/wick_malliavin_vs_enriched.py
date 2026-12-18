"""E4: Decisive novelty & accuracy comparison of Wick-Malliavin (WM-Q) vs EnrichedCubicContraction C_{2,Q}.

On Allen-Cahn classical WCE states (M=15, P=2, J=136) for 8 ICs (seed 2026),
compares C_{2,2}, C_{2,3}, C_{2,4} (exact Galerkin) against WM_Q(WM_Q(u, u), u) for:
  - intermediate u^2 truncated at P = 2 (Q in {0, 1, 2})
  - intermediate u^2 truncated at 2P = 4 (Q in {0, 1, 2, 3})
Reports nnz contraction counts, order-0/1/2 relative errors, and total relative L2 defect against C_{2,4}.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from experiments.gap_audit.closure_bottleneck import solve_wce_allencahn_with_closure
from src.diagnostics import sample_periodic_initial_conditions
from src.wce import EnrichedCubicContraction, MultiIndexSet
from src.wce.wick_malliavin import WickMalliavinProduct


def _eval_errors(pred: torch.Tensor, exact: torch.Tensor, orders: torch.Tensor) -> dict:
    bs = pred.shape[0]
    diff = (pred - exact).double()
    ref = exact.double()
    tot_err = (
        torch.linalg.norm(diff.reshape(bs, -1), dim=-1)
        / torch.linalg.norm(ref.reshape(bs, -1), dim=-1).clamp_min(1.0e-12)
    )
    out = {
        "total_rel_mean": float(tot_err.mean().item()),
        "total_rel_max": float(tot_err.max().item()),
    }
    for p in (0, 1, 2):
        mask = orders == p
        dp = torch.linalg.norm(diff[:, mask].reshape(bs, -1), dim=-1)
        ep = torch.linalg.norm(ref[:, mask].reshape(bs, -1), dim=-1).clamp_min(1.0e-12)
        rp = dp / ep
        out[f"p{p}_rel_mean"] = float(rp.mean().item())
        out[f"p{p}_rel_max"] = float(rp.max().item())
        out[f"p{p}_abs_max"] = float(dp.max().item())
    return out


def main() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(2026)
    torch.set_num_threads(4)

    idx_p2 = MultiIndexSet(num_modes_k=15, max_order_p=2)
    idx_p4 = MultiIndexSet(num_modes_k=15, max_order_p=4)
    ec = EnrichedCubicContraction(idx_p2)

    wm_p2 = {q: WickMalliavinProduct(idx_p2, q_order=q) for q in (0, 1, 2)}
    wm_p4_sq = {
        q: WickMalliavinProduct(idx_p2, q_order=q, index_set_b=idx_p2, index_set_c=idx_p4)
        for q in (0, 1, 2, 3)
    }
    wm_p4_cb = {
        q: WickMalliavinProduct(idx_p2, q_order=q, index_set_b=idx_p4, index_set_c=idx_p2)
        for q in (0, 1, 2, 3)
    }

    nnz_base_p2 = int(ec.triple_p2.idx_a.numel())
    costs = {
        "C_2_2": 2 * nnz_base_p2,
        "C_2_3": 2 * nnz_base_p2 + int(ec.sq3[0].numel()) + int(ec.cb3[0].numel()),
        "C_2_4": 2 * nnz_base_p2
        + int(ec.sq4[0].numel())
        + int(ec.cb4[0].numel())
        + int(ec.sq3[0].numel())
        + int(ec.cb3[0].numel()),
    }
    for q in (0, 1, 2):
        costs[f"WM_P2_Q{q}"] = 2 * int(wm_p2[q].idx_a.numel())
    for q in (0, 1, 2, 3):
        costs[f"WM_P4_Q{q}"] = int(wm_p4_sq[q].idx_a.numel()) + int(wm_p4_cb[q].idx_a.numel())

    x = torch.linspace(0.0, 1.0, 65)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21)
    u0_8 = sample_periodic_initial_conditions(8, x, generator=torch.Generator().manual_seed(2026))
    orders = idx_p2.orders

    regimes = [
        ("InDist_eps0.08_sig0.12", 0.08, 0.12),
        ("OOD_eps0.08_sig0.28", 0.08, 0.28),
        ("OOD_eps0.06_sig0.28", 0.06, 0.28),
    ]

    reg_out = {}
    for rname, eps_v, sig_v in regimes:
        u_sol = solve_wce_allencahn_with_closure(
            u0_8, eps_v, sig_v, idx_p2, ec, q_order=2, kx=3, kt=5, dt=1.0e-3, t_record=t_eval
        )
        u_flat = u_sol.reshape(8, idx_p2.num_indices, -1).double()

        c24 = ec.eval_cubic(u_flat, q_order=4)
        c23 = ec.eval_cubic(u_flat, q_order=3)
        c22 = ec.eval_cubic(u_flat, q_order=2)

        methods = {
            "C_2_2": _eval_errors(c22, c24, orders),
            "C_2_3": _eval_errors(c23, c24, orders),
            "C_2_4": _eval_errors(c24, c24, orders),
        }
        for q in (0, 1, 2):
            u2 = wm_p2[q].product(u_flat, u_flat)
            u3 = wm_p2[q].product(u_flat, u2)
            methods[f"WM_P2_Q{q}"] = _eval_errors(u3, c24, orders)
        for q in (0, 1, 2, 3):
            u2 = wm_p4_sq[q].product(u_flat, u_flat)
            u3 = wm_p4_cb[q].product(u_flat, u2)
            methods[f"WM_P4_Q{q}"] = _eval_errors(u3, c24, orders)

        reg_out[rname] = methods
        print(
            f"[E4 {rname}] C22 tot={methods['C_2_2']['total_rel_mean']:.3e} (p1={methods['C_2_2']['p1_rel_mean']:.3e}) | "
            f"C23 tot={methods['C_2_3']['total_rel_mean']:.3e} (p1={methods['C_2_3']['p1_rel_mean']:.3e}) | "
            f"WM_P2_Q1 tot={methods['WM_P2_Q1']['total_rel_mean']:.3e} (p1={methods['WM_P2_Q1']['p1_rel_mean']:.3e}) | "
            f"WM_P4_Q1 tot={methods['WM_P4_Q1']['total_rel_mean']:.3e} (p1={methods['WM_P4_Q1']['p1_rel_mean']:.3e}) | "
            f"WM_P4_Q2 tot={methods['WM_P4_Q2']['total_rel_mean']:.3e} (p1={methods['WM_P4_Q2']['p1_rel_mean']:.3e})"
        )

    out = {
        "meta": {"M": 15, "P": 2, "J": idx_p2.num_indices, "J_p4": idx_p4.num_indices, "num_ics": 8, "seed": 2026},
        "nnz_contraction_counts": costs,
        "regimes": reg_out,
        "elapsed_s": time.perf_counter() - t0,
    }
    out_dir = Path(__file__).resolve().parents[2] / "results" / "gap_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "e4_wick_malliavin_vs_enriched.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {out['elapsed_s']:.2f}s")


if __name__ == "__main__":
    main()
