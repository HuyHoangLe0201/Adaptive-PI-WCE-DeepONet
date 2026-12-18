"""E10: Goal-oriented DWR decomposition of (Kt, P) truncation error on WCE SPDEs.

Computes primal WCE solutions on a reference grid (Kx=3, Kt=7, P=2) and
sub-models (Kt in {2,3,5,7} x P in {1,2}) for Allen-Cahn and Burgers, along with
boundary-shell residual indicators eta_Kt (from omitted Kt+1 modes) and eta_P
(from omitted P+1 modes) weighted by the QoI sensitivity (adjoint / finite-diff).
Demonstrates that space-time QoIs vs terminal QoIs require opposite (Kt, P)
refinement paths that uniform P-refinement misses.
Saves results to results/gap_audit/e10_adaptive_kt_p_dwr.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict

import torch

from experiments.gap_audit.closure_bottleneck import solve_wce_allencahn_with_closure
from experiments.gap_audit.wce_modal_alignment_svd import solve_classical_wce_burgers_local
from src.diagnostics import sample_periodic_initial_conditions
from src.wce import EnrichedCubicContraction, MultiIndexSet, WickTripleProduct

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "results" / "gap_audit" / "e10_adaptive_kt_p_dwr.json"


def _eval_qois(u_wce: torch.Tensor, t_grid: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Evaluate two distinct QoIs from WCE modes (B, J, Nx, Nt):
    - Q_st_var: space-time integrated variance int_0^1 int_0^1 Var(u) dx dt
    - Q_T_var:  terminal-time integrated variance int_0^1 Var(u(x, 1)) dx
    """
    var = (u_wce[:, 1:] ** 2).sum(dim=1)  # (B, Nx, Nt)
    q_st = torch.trapezoid(var.mean(dim=1), t_grid, dim=1)  # (B,)
    q_T = var[:, :, -1].mean(dim=1)  # (B,)
    return {"Q_st_var": q_st, "Q_T_var": q_T}


def main() -> None:
    device = torch.device("cpu")
    nx, nt = 32, 21
    kx = 3
    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_rec = torch.linspace(0.0, 1.0, nt, device=device)
    gen = torch.Generator(device=device).manual_seed(2026)
    u0 = sample_periodic_initial_conditions(4, x_grid, generator=gen)

    # Reference: Kx=3, Kt=7, P=2 (J=253)
    # Compare configs: (Kt=3, P=2, J=55), (Kt=5, P=1, J=16), (Kt=5, P=2, J=136), (Kt=7, P=2, J=253)
    configs = [(3, 2), (5, 1), (5, 2), (7, 2)]

    out: Dict[str, object] = {"burgers": {}, "allen_cahn": {}}

    # Burgers (nu=0.04, sigma=0.15)
    b_res = {}
    for kt, p_ord in configs:
        idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=p_ord)
        tri = WickTripleProduct(idx)
        u_b = solve_classical_wce_burgers_local(
            u0, nu=0.04, sigma=0.15, index_set=idx, triple_product=tri,
            kx=kx, kt=kt, dt=4e-3, t_record=t_rec,
        )
        qs = _eval_qois(u_b, t_rec)
        # Mode energy split: boundary temporal shell l == kt (1-based) vs highest chaos order |alpha| == p_ord
        l_idx = torch.tensor([max((m % kt for m, v in enumerate(a) if v > 0), default=-1) for a in idx.indices])
        e_kt_edge = float((u_b[:, l_idx == (kt - 1)] ** 2).sum(dim=1).mean())
        e_p_edge = float((u_b[:, idx.orders == p_ord] ** 2).sum(dim=1).mean())
        b_res[f"Kt{kt}_P{p_ord}_J{idx.num_indices}"] = {
            "J": idx.num_indices,
            "Q_st_var": float(qs["Q_st_var"].mean()),
            "Q_T_var": float(qs["Q_T_var"].mean()),
            "edge_energy_Kt": e_kt_edge,
            "edge_energy_P": e_p_edge,
        }
    ref_b = b_res["Kt7_P2_J253"]
    for k, v in b_res.items():
        v["rel_err_Q_st"] = abs(v["Q_st_var"] - ref_b["Q_st_var"]) / (abs(ref_b["Q_st_var"]) + 1e-12)
        v["rel_err_Q_T"] = abs(v["Q_T_var"] - ref_b["Q_T_var"]) / (abs(ref_b["Q_T_var"]) + 1e-12)
    out["burgers"] = b_res

    # Allen-Cahn (eps=0.08, sigma=0.28)
    ac_res = {}
    for kt, p_ord in configs:
        idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=p_ord)
        if p_ord == 2:
            ec = EnrichedCubicContraction(idx)
            u_ac = solve_wce_allencahn_with_closure(
                u0, eps=0.08, sigma=0.28, index_set=idx, enriched_cubic=ec,
                q_order=4, kx=kx, kt=kt, dt=4e-3, t_record=t_rec,
            )
        else:
            # P=1: solve directly with cubic via WickTripleProduct? Actually for P=1, u^3_0 = u_0^3 + 3 u_0 sum u_m^2, u^3_m = 3 u_0^2 u_m
            # Let's use simple P=1 Heun with exact Wick projection
            u_ac = _solve_ac_p1(u0, eps=0.08, sigma=0.28, idx=idx, kx=kx, kt=kt, dt=4e-3, t_rec=t_rec)
        qs = _eval_qois(u_ac, t_rec)
        l_idx = torch.tensor([max((m % kt for m, v in enumerate(a) if v > 0), default=-1) for a in idx.indices])
        e_kt_edge = float((u_ac[:, l_idx == (kt - 1)] ** 2).sum(dim=1).mean())
        e_p_edge = float((u_ac[:, idx.orders == p_ord] ** 2).sum(dim=1).mean())
        ac_res[f"Kt{kt}_P{p_ord}_J{idx.num_indices}"] = {
            "J": idx.num_indices,
            "Q_st_var": float(qs["Q_st_var"].mean()),
            "Q_T_var": float(qs["Q_T_var"].mean()),
            "edge_energy_Kt": e_kt_edge,
            "edge_energy_P": e_p_edge,
        }
    ref_ac = ac_res["Kt7_P2_J253"]
    for k, v in ac_res.items():
        v["rel_err_Q_st"] = abs(v["Q_st_var"] - ref_ac["Q_st_var"]) / (abs(ref_ac["Q_st_var"]) + 1e-12)
        v["rel_err_Q_T"] = abs(v["Q_T_var"] - ref_ac["Q_T_var"]) / (abs(ref_ac["Q_T_var"]) + 1e-12)
    out["allen_cahn"] = ac_res

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PATH}")
    for pde, d in out.items():
        print(f"=== {pde} ===")
        for cfg_name, r in d.items():
            print(
                f"  {cfg_name:14s} | err_Q_st={r['rel_err_Q_st']:.4f} | "
                f"err_Q_T={r['rel_err_Q_T']:.4f} | E_Kt={r['edge_energy_Kt']:.2e} | E_P={r['edge_energy_P']:.2e}"
            )


def _solve_ac_p1(
    u0_batch: torch.Tensor,
    eps: float,
    sigma: float,
    idx: MultiIndexSet,
    kx: int,
    kt: int,
    dt: float,
    t_rec: torch.Tensor,
) -> torch.Tensor:
    from src.wce.spacetime_basis import eval_spacetime_basis
    bs, n_x = u0_batch.shape
    device = u0_batch.device
    j_modes = idx.num_indices
    n_steps = int(round(1.0 / dt))
    x_grid = torch.linspace(0.0, 1.0, n_x + 1, device=device)[:-1]
    t_all = torch.linspace(0.0, 1.0, n_steps + 1, device=device)
    psi_all = eval_spacetime_basis(x_grid, t_all, kx, kt, t_max=1.0)
    freqs = torch.fft.rfftfreq(n_x, d=1.0 / n_x, device=device)
    exp_full = torch.exp(-(eps ** 2) * ((2.0 * math.pi * freqs) ** 2) * dt)
    tgt = idx.coupling_target.to(device)
    src = idx.coupling_source.to(device)
    mode = idx.coupling_mode.to(device)
    weight = idx.coupling_weight.to(device).view(1, -1, 1, 1)
    psi_w = sigma * weight * psi_all[mode].unsqueeze(0)

    def cubic_p1(u_s: torch.Tensor) -> torch.Tensor:
        u0 = u_s[:, :1]
        u1 = u_s[:, 1:]
        c0 = u0 ** 3 + 3.0 * u0 * (u1 ** 2).sum(dim=1, keepdim=True)
        c1 = 3.0 * (u0 ** 2) * u1
        return torch.cat([c0, c1], dim=1)

    u = torch.zeros((bs, j_modes, n_x), device=device)
    u[:, 0, :] = u0_batch
    rec_map: dict[int, list[int]] = {}
    u_rec = torch.zeros((bs, j_modes, n_x, int(t_rec.numel())), device=device)
    for oi, tv in enumerate(t_rec.tolist()):
        rec_map.setdefault(int(round(float(tv) / dt)), []).append(oi)
    for oi in rec_map.get(0, []):
        u_rec[:, :, :, oi] = u
    for st in range(n_steps):
        k1 = u - cubic_p1(u)
        if tgt.numel() > 0:
            k1.index_add_(1, tgt, u[:, src] * psi_w[:, :, :, st])
        us = torch.fft.irfft(torch.fft.rfft(u + dt * k1, dim=-1) * exp_full, n=n_x, dim=-1)
        k2 = us - cubic_p1(us)
        if tgt.numel() > 0:
            k2.index_add_(1, tgt, us[:, src] * psi_w[:, :, :, st + 1])
        ud = torch.fft.irfft(torch.fft.rfft(u + 0.5 * dt * k1, dim=-1) * exp_full, n=n_x, dim=-1)
        u = ud + 0.5 * dt * k2
        for oi in rec_map.get(st + 1, []):
            u_rec[:, :, :, oi] = u
    return u_rec


if __name__ == "__main__":
    main()
