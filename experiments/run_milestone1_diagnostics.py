"""Milestone 1 CPU Diagnostics: Multi-IC Transport Alignment SVD & Enriched Cubic Audit.

Tests whether aligning Burgers solutions by the deterministic circular-mean front
trajectory s(t; a) reduces multi-instance Kolmogorov / SVD complexity across 8 unseen
periodic initial conditions, and verifies EnrichedCubicContraction C_{2,Q} costs.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch

from src.diagnostics import sample_periodic_initial_conditions, solve_deterministic_burgers
from src.wce import EnrichedCubicContraction, MultiIndexSet


def fourier_shift_periodic(u_field: torch.Tensor, shift_t: torch.Tensor, domain_length: float = 1.0) -> torch.Tensor:
    """Shift u(x, t) to co-moving frame u(x + s(t) mod L, t) exactly via Fourier phase shift.

    Args:
        u_field: Tensor of shape (B, N_x, N_t).
        shift_t: Tensor of shape (B, N_t).
    """
    n_x = u_field.shape[1]
    freqs = torch.fft.rfftfreq(n_x, d=domain_length / n_x, device=u_field.device)
    omega = (2.0 * math.pi * freqs).view(1, -1, 1)  # (1, Nf, 1)
    u_hat = torch.fft.rfft(u_field, dim=1)  # (B, Nf, N_t)
    phase = omega * shift_t.unsqueeze(1)
    rot = torch.complex(torch.cos(phase), torch.sin(phase))
    return torch.fft.irfft(u_hat * rot, n=n_x, dim=1)


def svd_rank_metrics(mat: torch.Tensor, ranks=(4, 8, 16, 32, 48)) -> dict:
    s = torch.linalg.svdvals(mat.double())
    total_sq = float((s ** 2).sum().item())
    e_r = {}
    for r in ranks:
        tail = 0.0 if r >= s.numel() else float((s[r:] ** 2).sum().item())
        e_r[str(r)] = math.sqrt(max(tail, 0.0) / max(total_sq, 1e-30))
    cum = torch.sqrt(
        torch.clamp(torch.flip(torch.cumsum(torch.flip(s ** 2, [0]), 0), [0]), min=0.0)
        / max(total_sq, 1e-30)
    )
    r99 = int(s.numel())
    r999 = int(s.numel())
    for r in range(1, s.numel()):
        val = float(cum[r].item())
        if val <= 1e-2 and r99 == s.numel():
            r99 = r
        if val <= 1e-3 and r999 == s.numel():
            r999 = r
    return {"r_99": r99, "r_99_9": r999, "e_r": e_r, "top8_sv": [float(v) for v in s[:8]]}


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(4)
    x = torch.linspace(0.0, 1.0, 65)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21)
    u0_8 = sample_periodic_initial_conditions(8, x, generator=torch.Generator().manual_seed(2026))

    alignment_results = {}
    for nu_v in (0.04, 0.015):
        res = solve_deterministic_burgers(u0_8, nu=nu_v, dt=1.0e-3, t_record=t_eval)
        u_eu = res["u_bar"]  # (8, Nx, Nt)
        # Centered around its own spatial mean so shifting isolates front structure
        u_al = fourier_shift_periodic(u_eu, res["front_shift"])  # u(x + s(t), t)

        # Stack across 8 ICs and t: matrix (8 * Nt, Nx) or (Nx, 8 * Nt) -> singular values across x-space
        # More relevant to DeepONet trunk(x): matrix (Nx, 8 * Nt) and spacetime (8, Nx * Nt)
        mat_eu_xt = u_eu.permute(1, 0, 2).reshape(64, -1)
        mat_al_xt = u_al.permute(1, 0, 2).reshape(64, -1)

        # Also profile-x-time tensor flattened as (8 * Nt, Nx) — singular values identical!
        # And rank over t-slices: (Nx * Nt, 8) captures multi-IC instance diversity in fixed vs moving frame
        mat_eu_inst = u_eu.reshape(8, -1)  # (8, Nx*Nt)
        mat_al_inst = u_al.reshape(8, -1)

        alignment_results[f"nu_{nu_v}"] = {
            "gammas": [float(g) for g in res["gamma"].tolist()],
            "eulerian_spatial_svd": svd_rank_metrics(mat_eu_xt),
            "aligned_spatial_svd": svd_rank_metrics(mat_al_xt),
            "eulerian_instance_svd": svd_rank_metrics(mat_eu_inst, ranks=(1, 2, 4, 6)),
            "aligned_instance_svd": svd_rank_metrics(mat_al_inst, ranks=(1, 2, 4, 6)),
        }
        eu_s = alignment_results[f"nu_{nu_v}"]["eulerian_spatial_svd"]
        al_s = alignment_results[f"nu_{nu_v}"]["aligned_spatial_svd"]
        print(
            f"[nu={nu_v}] Spatial basis rank across 8 ICs x 21t: "
            f"Eulerian r99={eu_s['r_99']}, r99.9={eu_s['r_99_9']} (e16={eu_s['e_r']['16']:.4f}) -> "
            f"Transport-Aligned r99={al_s['r_99']}, r99.9={al_s['r_99_9']} (e16={al_s['e_r']['16']:.4f})"
        )

    # Enriched cubic contraction summary on M=15, P=2
    idx_15 = MultiIndexSet(num_modes_k=15, max_order_p=2)
    ec = EnrichedCubicContraction(idx_15)
    out = {
        "alignment_svd_8ic": alignment_results,
        "enriched_cubic_m15_p2": {
            "num_modes_J": idx_15.num_indices,
            "base_p2_nnz": int(ec.triple_p2.idx_a.numel()),
            "n_tail3": ec.n_tail3,
            "q3_sq_nnz": int(ec.sq3[0].numel()),
            "q3_cb_nnz": int(ec.cb3[0].numel()),
            "n_tail4": ec.n_tail4,
            "q4_sq_nnz": int(ec.sq4[0].numel()),
            "q4_cb_nnz": int(ec.cb4[0].numel()),
        },
        "elapsed_s": time.time() - t0,
    }
    res_dir = Path(__file__).resolve().parents[1] / "results"
    res_dir.mkdir(exist_ok=True)
    out_path = res_dir / "milestone1_alignment_svd.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {out['elapsed_s']:.2f}s")


if __name__ == "__main__":
    main()
