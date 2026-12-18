"""E9: Stress-test C_{2,Q} closure vs (Kt, P) truncation across weak-to-strong noise Allen-Cahn.

Compares C_{2,2}, C_{2,3}, C_{2,4} (M=15, Kx=3, Kt=5, P=2, J=136) against
an N_mc=2000 Euler-Maruyama/Heun Monte Carlo reference across sigma in {0.12, 0.28, 0.50, 0.75, 1.00}
at eps=0.08, 4 unseen ICs (seed 2026).
Saves results to results/gap_audit/e9_closure_stress_test.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict

import torch

from experiments.gap_audit.closure_bottleneck import solve_wce_allencahn_with_closure
from src.diagnostics import sample_periodic_initial_conditions
from src.wce import EnrichedCubicContraction, MultiIndexSet

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "results" / "gap_audit" / "e9_closure_stress_test.json"


def solve_mc_allencahn(
    u0_batch: torch.Tensor,
    eps: float,
    sigma: float,
    n_mc: int = 2000,
    dt: float = 2.0e-3,
    t_max: float = 1.0,
    nt_rec: int = 21,
    seed: int = 999,
) -> Dict[str, torch.Tensor]:
    """Ito stochastic Allen-Cahn MC reference: du = (eps^2 u_xx + u - u^3) dt + sigma u dW_t (spatial Kx=3)."""
    bs, nx = u0_batch.shape
    device = u0_batch.device
    n_steps = int(round(t_max / dt))
    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    freqs = torch.fft.rfftfreq(nx, d=1.0 / nx, device=device)
    omega = 2.0 * math.pi * freqs
    exp_full = torch.exp(-(eps ** 2) * (omega ** 2) * dt)

    # Kx=3 orthonormal spatial noise basis: 1, sqrt(2)cos(2pi x), sqrt(2)sin(2pi x)
    kx = 3
    basis = [torch.ones_like(x_grid)]
    if kx >= 2:
        basis.append(math.sqrt(2.0) * torch.cos(2.0 * math.pi * x_grid))
    if kx >= 3:
        basis.append(math.sqrt(2.0) * torch.sin(2.0 * math.pi * x_grid))
    sp_basis = torch.stack(basis, dim=0)  # (Kx, Nx)

    rec_steps = set(int(round(k * (n_steps / (nt_rec - 1)))) for k in range(nt_rec))
    step_to_idx = {int(round(k * (n_steps / (nt_rec - 1)))): k for k in range(nt_rec)}

    gen = torch.Generator(device=device).manual_seed(seed)
    mean_out = torch.zeros((bs, nx, nt_rec), device=device)
    var_out = torch.zeros((bs, nx, nt_rec), device=device)

    # Process in chunks of 500 MC trajectories
    chunk = 500
    sum1 = torch.zeros((bs, nx, nt_rec), device=device)
    sum2 = torch.zeros((bs, nx, nt_rec), device=device)
    sqrt_dt = math.sqrt(dt)

    for _ in range(n_mc // chunk):
        u = u0_batch.unsqueeze(1).expand(bs, chunk, nx).clone()
        sum1[:, :, 0] += u.sum(dim=1)
        sum2[:, :, 0] += (u ** 2).sum(dim=1)
        for st in range(1, n_steps + 1):
            xi = torch.randn((bs, chunk, kx), device=device, generator=gen) * sqrt_dt
            dW = torch.einsum("bmk,kx->bmx", xi, sp_basis)
            # Ito Euler-Maruyama + exact spectral diffusion
            drift = u - u ** 3
            u_drift = torch.fft.irfft(torch.fft.rfft(u + dt * drift, dim=-1) * exp_full, n=nx, dim=-1)
            u = u_drift + sigma * u * dW
            if st in rec_steps:
                idx = step_to_idx[st]
                sum1[:, :, idx] += u.sum(dim=1)
                sum2[:, :, idx] += (u ** 2).sum(dim=1)

    mean_out = sum1 / n_mc
    var_out = torch.clamp(sum2 / n_mc - mean_out ** 2, min=0.0)
    return {"mean": mean_out, "var": var_out}


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        ((a - b) ** 2).sum(dim=(-2, -1)).sqrt().mean()
        / (((b ** 2).sum(dim=(-2, -1)).sqrt().mean()) + 1e-12)
    )


def main() -> None:
    device = torch.device("cpu")
    nx, nt = 32, 21
    kx, kt = 3, 5
    eps = 0.08
    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_rec = torch.linspace(0.0, 1.0, nt, device=device)
    gen = torch.Generator(device=device).manual_seed(2026)
    u0 = sample_periodic_initial_conditions(4, x_grid, generator=gen)

    idx_p2 = MultiIndexSet(num_modes_k=kx * kt, max_order_p=2)
    ec = EnrichedCubicContraction(idx_p2)

    sigmas = [0.12, 0.28, 0.50, 0.75, 1.00]
    out = {}
    for sig in sigmas:
        mc = solve_mc_allencahn(u0, eps=eps, sigma=sig, n_mc=1000, dt=4e-3, nt_rec=nt, seed=999)
        u_q2 = solve_wce_allencahn_with_closure(u0, eps=eps, sigma=sig, index_set=idx_p2, enriched_cubic=ec, q_order=2, kx=kx, kt=kt, dt=4e-3, t_record=t_rec)
        u_q3 = solve_wce_allencahn_with_closure(u0, eps=eps, sigma=sig, index_set=idx_p2, enriched_cubic=ec, q_order=3, kx=kx, kt=kt, dt=4e-3, t_record=t_rec)
        u_q4 = solve_wce_allencahn_with_closure(u0, eps=eps, sigma=sig, index_set=idx_p2, enriched_cubic=ec, q_order=4, kx=kx, kt=kt, dt=4e-3, t_record=t_rec)

        v_q2 = (u_q2[:, 1:] ** 2).sum(dim=1)
        v_q3 = (u_q3[:, 1:] ** 2).sum(dim=1)
        v_q4 = (u_q4[:, 1:] ** 2).sum(dim=1)

        res = {
            "closure_q2_vs_q4_mean": rel_l2(u_q2[:, 0], u_q4[:, 0]),
            "closure_q2_vs_q4_var": rel_l2(v_q2, v_q4),
            "closure_q3_vs_q4_var": rel_l2(v_q3, v_q4),
            "wce_q2_vs_mc_mean": rel_l2(u_q2[:, 0], mc["mean"]),
            "wce_q2_vs_mc_var": rel_l2(v_q2, mc["var"]),
            "wce_q4_vs_mc_mean": rel_l2(u_q4[:, 0], mc["mean"]),
            "wce_q4_vs_mc_var": rel_l2(v_q4, mc["var"]),
        }
        out[f"sigma_{sig:.2f}"] = res
        print(
            f"[sigma={sig:.2f}] closure(Q2 vs Q4) var={res['closure_q2_vs_q4_var']:.5f}, "
            f"closure(Q3 vs Q4) var={res['closure_q3_vs_q4_var']:.5f} | "
            f"WCE_Q4 vs MC var={res['wce_q4_vs_mc_var']:.4f}"
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
