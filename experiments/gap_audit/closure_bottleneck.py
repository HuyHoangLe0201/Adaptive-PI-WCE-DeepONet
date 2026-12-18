"""E5: Impact test for Gap 1.1B — how much does C_{2,2} vs C_{2,4} closure actually change Allen-Cahn mean/variance?

Solves Classical WCE Allen-Cahn (M=15, P=2, J=136) with three cubic closures:
  - C_{2,2} (Paper A baseline)
  - C_{2,3} (order-1 exact enriched)
  - C_{2,4} (exact Galerkin Pi_{M,2}(u^3))
Evaluates relative L2 mean and variance differences between C_{2,2} and C_{2,4} across
8 unseen ICs (seed 2026) in In-Dist (eps=0.08, sigma=0.12) and OOD (eps=0.06, sigma=0.28 and eps=0.08, sigma=0.28),
and compares against Paper A's network error (1.84% In-Dist / 4.56% OOD variance).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch

from src.diagnostics import sample_periodic_initial_conditions
from src.wce import EnrichedCubicContraction, MultiIndexSet
from src.wce.spacetime_basis import eval_spacetime_basis


def solve_wce_allencahn_with_closure(
    u0_batch: torch.Tensor,
    eps: float,
    sigma: float,
    index_set: MultiIndexSet,
    enriched_cubic: EnrichedCubicContraction,
    q_order: int,
    kx: int = 3,
    kt: int = 5,
    dt: float = 1.0e-3,
    t_max: float = 1.0,
    t_record: torch.Tensor | None = None,
) -> torch.Tensor:
    """Heun + spectral diffusion Classical WCE Allen-Cahn solver with pluggable C_{2,Q} closure."""
    bs, n_x = u0_batch.shape
    device = u0_batch.device
    j_modes = index_set.num_indices
    n_steps = int(round(t_max / dt))

    x_grid = torch.linspace(0.0, 1.0, n_x + 1, device=device)[:-1]
    t_all = torch.linspace(0.0, t_max, n_steps + 1, device=device)
    psi_all = eval_spacetime_basis(x_grid, t_all, kx, kt, t_max=t_max)

    freqs = torch.fft.rfftfreq(n_x, d=1.0 / n_x, device=device)
    omega = 2.0 * math.pi * freqs
    exp_full = torch.exp(-(eps ** 2) * (omega ** 2) * dt)

    tgt = index_set.coupling_target.to(device)
    src = index_set.coupling_source.to(device)
    mode = index_set.coupling_mode.to(device)
    weight = index_set.coupling_weight.to(device).view(1, -1, 1, 1)
    psi_weighted = sigma * weight * psi_all[mode].unsqueeze(0)

    u = torch.zeros((bs, j_modes, n_x), device=device, dtype=u0_batch.dtype)
    u[:, 0, :] = u0_batch

    rec_map: dict[int, list[int]] = {}
    u_rec: torch.Tensor | None = None
    if t_record is not None:
        u_rec = torch.zeros((bs, j_modes, n_x, int(t_record.numel())), device=device, dtype=u.dtype)
        for out_idx, tv in enumerate(t_record.detach().cpu().tolist()):
            st = int(round(float(tv) / dt))
            rec_map.setdefault(st, []).append(out_idx)
        for out_idx in rec_map.get(0, []):
            u_rec[:, :, :, out_idx] = u

    for step in range(n_steps):
        u3_1 = enriched_cubic.eval_cubic(u, q_order=q_order)
        k1 = u - u3_1
        if tgt.numel() > 0:
            k1.index_add_(1, tgt, u[:, src] * psi_weighted[:, :, :, step])

        u_stage = torch.fft.irfft(
            torch.fft.rfft(u + dt * k1, dim=-1) * exp_full, n=n_x, dim=-1
        )
        u3_2 = enriched_cubic.eval_cubic(u_stage, q_order=q_order)
        k2 = u_stage - u3_2
        if tgt.numel() > 0:
            k2.index_add_(1, tgt, u_stage[:, src] * psi_weighted[:, :, :, step + 1])

        u_det_diff = torch.fft.irfft(
            torch.fft.rfft(u + 0.5 * dt * k1, dim=-1) * exp_full, n=n_x, dim=-1
        )
        u = u_det_diff + 0.5 * dt * k2

        if u_rec is not None:
            for out_idx in rec_map.get(step + 1, []):
                u_rec[:, :, :, out_idx] = u

    return u_rec if u_rec is not None else u


def _rel_l2_stats(a: torch.Tensor, b: torch.Tensor) -> dict:
    # a, b: (B, Nx, Nt) or (B, ...)
    bs = a.shape[0]
    diff = (a - b).double().reshape(bs, -1)
    ref = b.double().reshape(bs, -1)
    per_ic = torch.linalg.norm(diff, dim=-1) / torch.linalg.norm(ref, dim=-1).clamp_min(1e-12)
    return {
        "mean": float(per_ic.mean().item()),
        "median": float(per_ic.median().item()),
        "max": float(per_ic.max().item()),
        "per_ic": [float(v) for v in per_ic.tolist()],
    }


def main() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(2026)
    torch.set_num_threads(4)

    idx = MultiIndexSet(num_modes_k=15, max_order_p=2)
    ec = EnrichedCubicContraction(idx)
    x = torch.linspace(0.0, 1.0, 65)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21)
    u0_8 = sample_periodic_initial_conditions(8, x, generator=torch.Generator().manual_seed(2026))

    regimes = [
        ("InDist_eps0.08_sig0.12", 0.08, 0.12, 0.0184),
        ("OOD_eps0.06_sig0.28", 0.06, 0.28, 0.0456),
        ("OOD_eps0.08_sig0.28", 0.08, 0.28, 0.0456),
    ]

    reg_out = {}
    for rname, eps_v, sig_v, net_var_err in regimes:
        sols = {}
        for q in (2, 3, 4):
            sols[q] = solve_wce_allencahn_with_closure(
                u0_8, eps_v, sig_v, idx, ec, q_order=q, kx=3, kt=5, dt=1.0e-3, t_record=t_eval
            )
        m2, v2 = sols[2][:, 0], (sols[2][:, 1:] ** 2).sum(dim=1)
        m3, v3 = sols[3][:, 0], (sols[3][:, 1:] ** 2).sum(dim=1)
        m4, v4 = sols[4][:, 0], (sols[4][:, 1:] ** 2).sum(dim=1)

        diff_24_mean = _rel_l2_stats(m2, m4)
        diff_24_var = _rel_l2_stats(v2, v4)
        diff_24_var_T = _rel_l2_stats(v2[:, :, -1], v4[:, :, -1])
        diff_34_var = _rel_l2_stats(v3, v4)

        reg_out[rname] = {
            "eps": eps_v,
            "sigma": sig_v,
            "paper_a_network_var_err": net_var_err,
            "C22_vs_C24_mean": diff_24_mean,
            "C22_vs_C24_var": diff_24_var,
            "C22_vs_C24_var_T": diff_24_var_T,
            "C23_vs_C24_var": diff_34_var,
            "ratio_C22_closure_var_to_net_err": diff_24_var["mean"] / net_var_err,
        }
        print(
            f"[E5 {rname}] C22 vs C24: mean={diff_24_mean['mean']:.4e}, "
            f"var={diff_24_var['mean']:.4e} (max={diff_24_var['max']:.4e}), "
            f"var_T={diff_24_var_T['mean']:.4e} | "
            f"PaperA net_var={net_var_err:.4f} -> ratio={diff_24_var['mean']/net_var_err:.4f}x | "
            f"C23 vs C24 var={diff_34_var['mean']:.4e}"
        )

    out = {
        "meta": {"M": 15, "P": 2, "J": idx.num_indices, "num_ics": 8, "seed": 2026},
        "regimes": reg_out,
        "elapsed_s": time.perf_counter() - t0,
    }
    out_dir = Path(__file__).resolve().parents[2] / "results" / "gap_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "e5_closure_bottleneck.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {out['elapsed_s']:.2f}s")


if __name__ == "__main__":
    main()
