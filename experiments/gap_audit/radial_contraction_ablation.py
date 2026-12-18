"""E11: Mechanism & fix for radial amplitude contraction (B_tot < 0) in Burgers WCE.

Compares 3 training objectives at equal collocation/grid budget on steep multiplicative
Stochastic Burgers (nu=0.02, sigma=0.20, Kx=3, Kt=2 -> J1=6 order-1 modes):
  1. uniform: unweighted strong-form PDE residual MSE
  2. signed_comp: signed compressive-layer weighting w ~ 1 + 4.0 * (-d_x u_bar)_+^2
  3. signed_comp_energy: signed_comp + explicit WCE second-moment energy-balance
     conservation regularizer r_eng(t) = int (u_m u_mt + nu u_mx^2 + 0.5 u_bar_x u_m^2
     - sigma psi_m u_bar u_m) dx = 0.

Uses exact spectral spatial derivatives and 2nd-order finite-difference temporal
derivatives on the (Nx=32, Nt=21) periodic space-time grid (fast single forward pass
per step). Evaluates on 8 unseen test ICs across 3 seeds [42, 43, 44].
Saves results to results/gap_audit/e11_radial_contraction_ablation.json.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path
from typing import Dict, List

import torch

from experiments.gap_audit.sampling_poc import CompactOrder1DeepONet
from experiments.gap_audit.wce_modal_alignment_svd import solve_classical_wce_burgers_local
from src.diagnostics import sample_periodic_initial_conditions, solve_deterministic_burgers
from src.wce import MultiIndexSet, WickTripleProduct, eval_spacetime_basis

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "results" / "gap_audit" / "e11_radial_contraction_ablation.json"


def train_and_eval_e11(
    scheme: str,
    seed: int,
    u0_train: torch.Tensor,
    u_bar_tr: torch.Tensor,
    du_dx_tr: torch.Tensor,
    u0_test: torch.Tensor,
    du_dx_test: torch.Tensor,
    u1_ref_test: torch.Tensor,
    nu: float,
    sigma: float,
    kx: int,
    kt: int,
    steps: int = 250,
    batch_size: int = 8,
    lr: float = 3.0e-3,
    lambda_eng: float = 0.5,
) -> Dict[str, float]:
    torch.manual_seed(seed)
    device = u0_train.device
    n_tr, nx, nt = u_bar_tr.shape
    j1 = kx * kt

    model = CompactOrder1DeepONet(n_sensors=nx, j1=j1, hidden=64, latent=48).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)
    dt_grid = 1.0 / (nt - 1)
    psi_grid = eval_spacetime_basis(x_grid, t_grid, kx, kt, t_max=1.0)  # (J1, Nx, Nt)

    freqs = torch.fft.rfftfreq(nx, d=1.0 / nx, device=device)
    omega = 2.0 * math.pi * freqs

    XX, TT = torch.meshgrid(x_grid, t_grid, indexing="ij")
    xf_tr = XX.reshape(1, -1).expand(batch_size, -1)
    tf_tr = TT.reshape(1, -1).expand(batch_size, -1)

    t0 = time.perf_counter()
    for _step in range(steps):
        idx = torch.randint(0, n_tr, (batch_size,), device=device)
        u0_b = u0_train[idx]
        ub_b = u_bar_tr[idx]       # (B, Nx, Nt)
        ubx_b = du_dx_tr[idx]      # (B, Nx, Nt)

        u1_pred = model(u0_b, xf_tr, tf_tr).reshape(batch_size, j1, nx, nt)

        # Differentiable spectral x-derivatives and 2nd-order t-derivative
        u_hat = torch.fft.rfft(u1_pred, dim=2)
        u_x = torch.fft.irfft(1j * omega.view(1, 1, -1, 1) * u_hat, n=nx, dim=2)
        u_xx = torch.fft.irfft(-(omega.view(1, 1, -1, 1) ** 2) * u_hat, n=nx, dim=2)
        u_t = torch.gradient(u1_pred, spacing=(dt_grid,), dim=-1)[0]

        res = (
            u_t
            + ub_b.unsqueeze(1) * u_x
            + ubx_b.unsqueeze(1) * u1_pred
            - nu * u_xx
            - sigma * ub_b.unsqueeze(1) * psi_grid.unsqueeze(0)
        )
        res_sq = ((res / sigma) ** 2).mean(dim=1)  # (B, Nx, Nt)

        with torch.no_grad():
            if scheme == "uniform":
                w = torch.ones_like(res_sq)
            elif scheme in ("signed_comp", "signed_comp_energy"):
                c2 = torch.clamp(-ubx_b, min=0.0) ** 2
                w = 1.0 + 4.0 * c2 / (c2.mean() + 1e-8)
            else:
                raise ValueError(f"Unknown scheme: {scheme}")
            w = w / (w.mean() + 1e-8)

        loss = (w * res_sq).mean()

        if scheme == "signed_comp_energy":
            # Periodic WCE order-1 second-moment energy balance on t_idx >= 1
            r_eng = (
                u1_pred * u_t
                + nu * (u_x ** 2)
                + 0.5 * ubx_b.unsqueeze(1) * (u1_pred ** 2)
                - sigma * psi_grid.unsqueeze(0) * ub_b.unsqueeze(1) * u1_pred
            )[:, :, :, 1:].mean(dim=2)  # (B, J1, Nt-1)
            loss_eng = ((r_eng / (sigma ** 2)) ** 2).mean()
            loss = loss + lambda_eng * loss_eng

        opt.zero_grad()
        loss.backward()
        opt.step()

    elapsed = time.perf_counter() - t0

    # Evaluate on unseen test ICs
    with torch.no_grad():
        n_te = u0_test.shape[0]
        xf_te = XX.reshape(1, -1).expand(n_te, -1)
        tf_te = TT.reshape(1, -1).expand(n_te, -1)
        pred = model(u0_test, xf_te, tf_te).reshape(n_te, j1, nx, nt)

        var_pred = (pred ** 2).sum(dim=1)
        var_ref = (u1_ref_test ** 2).sum(dim=1)

        e_stoch = float(
            (pred - u1_ref_test).pow(2).sum(dim=(1, 2, 3)).sqrt().mean()
            / (u1_ref_test.pow(2).sum(dim=(1, 2, 3)).sqrt().mean() + 1e-12)
        )
        e_var = float(
            (var_pred - var_ref).pow(2).sum(dim=(1, 2)).sqrt().mean()
            / (var_ref.pow(2).sum(dim=(1, 2)).sqrt().mean() + 1e-12)
        )

        # Signed radial contraction metrics
        norm_pred = pred.pow(2).sum(dim=(1, 2, 3)).sqrt()
        norm_ref = u1_ref_test.pow(2).sum(dim=(1, 2, 3)).sqrt()
        b_tot_norm = float(((norm_pred - norm_ref) / (norm_ref + 1e-12)).mean())

        dot_st = (pred * u1_ref_test).sum(dim=(1, 2, 3))
        norm2_st = u1_ref_test.pow(2).sum(dim=(1, 2, 3)) + 1e-12
        alpha_proj = dot_st / norm2_st
        b_tot_proj = float((alpha_proj - 1.0).mean())
        orth_sq = (pred - alpha_proj.view(-1, 1, 1, 1) * u1_ref_test).pow(2).sum(dim=(1, 2, 3))
        rad_sq = ((alpha_proj - 1.0) ** 2) * norm2_st
        rad_frac = float((rad_sq / (rad_sq + orth_sq + 1e-12)).mean())

        # Top-20% compressive cell share of variance squared error
        comp = torch.clamp(-du_dx_test, min=0.0)
        q80 = torch.quantile(comp.reshape(n_te, -1), 0.80, dim=1, keepdim=True).reshape(n_te, 1, 1)
        top20_mask = (comp >= q80).float()
        sq_var_err = (var_pred - var_ref) ** 2
        top20_share = float(
            ((sq_var_err * top20_mask).sum(dim=(1, 2)) / (sq_var_err.sum(dim=(1, 2)) + 1e-12)).mean()
        )

    return {
        "seed": seed,
        "e_var": e_var,
        "e_stoch": e_stoch,
        "b_tot_radial_bias": b_tot_norm,
        "b_tot_proj_bias": b_tot_proj,
        "radial_err_fraction": rad_frac,
        "top20_comp_var_err_share": top20_share,
        "train_s": elapsed,
    }


def _agg(runs: List[Dict[str, float]], key: str) -> Dict[str, float]:
    vals = [r[key] for r in runs]
    return {
        "mean": statistics.mean(vals),
        "std": 0.0 if len(vals) == 1 else statistics.stdev(vals),
    }


def main() -> None:
    torch.set_num_threads(4)
    device = torch.device("cpu")
    nx, nt = 32, 21
    kx, kt = 3, 2
    nu, sigma = 0.02, 0.20
    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)

    gen = torch.Generator(device=device).manual_seed(101)
    u0_train = sample_periodic_initial_conditions(12, x_grid, generator=gen)
    det_tr = solve_deterministic_burgers(u0_train, nu=nu, dt=1e-3, t_record=t_grid)

    u0_test = sample_periodic_initial_conditions(8, x_grid, generator=gen)
    det_te = solve_deterministic_burgers(u0_test, nu=nu, dt=1e-3, t_record=t_grid)
    idx_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=1)
    triple = WickTripleProduct(idx_set)
    u_wce_test = solve_classical_wce_burgers_local(
        u0_test,
        nu=nu,
        sigma=sigma,
        index_set=idx_set,
        triple_product=triple,
        kx=kx,
        kt=kt,
        dt=1e-3,
        t_record=t_grid,
    )
    u1_ref_test = u_wce_test[:, 1:]

    schemes = ["uniform", "signed_comp", "signed_comp_energy"]
    seeds = [42, 43, 44]
    out: Dict[str, object] = {
        "config": {
            "nu": nu,
            "sigma": sigma,
            "nx": nx,
            "nt": nt,
            "kx": kx,
            "kt": kt,
            "n_train": 12,
            "n_test": 8,
            "steps": 250,
            "batch_size": 8,
            "lr": 3.0e-3,
            "lambda_eng": 0.5,
            "seeds": seeds,
        },
        "schemes": {},
    }

    metrics = [
        "e_var",
        "e_stoch",
        "b_tot_radial_bias",
        "b_tot_proj_bias",
        "radial_err_fraction",
        "top20_comp_var_err_share",
        "train_s",
    ]
    for sc in schemes:
        runs = [
            train_and_eval_e11(
                sc,
                s,
                u0_train,
                det_tr["u_bar"],
                det_tr["du_dx"],
                u0_test,
                det_te["du_dx"],
                u1_ref_test,
                nu=nu,
                sigma=sigma,
                kx=kx,
                kt=kt,
            )
            for s in seeds
        ]
        summary = {m: _agg(runs, m) for m in metrics}
        out["schemes"][sc] = {"summary": summary, "runs": runs}
        print(
            f"[{sc:18s}] e_var={summary['e_var']['mean']:.4f}+/-{summary['e_var']['std']:.4f}, "
            f"e_stoch={summary['e_stoch']['mean']:.4f}, "
            f"B_norm={summary['b_tot_radial_bias']['mean']:+.4f}, "
            f"B_proj={summary['b_tot_proj_bias']['mean']:+.4f}, "
            f"rad_frac={summary['radial_err_fraction']['mean']:.3f}, "
            f"top20={summary['top20_comp_var_err_share']['mean']:.3f}, "
            f"t={summary['train_s']['mean']:.1f}s",
            flush=True,
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
