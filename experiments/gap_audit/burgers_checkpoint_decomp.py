"""E6: Decompose Paper A's actual trained Burgers v3 checkpoint errors on CPU.

Runs a read-only subprocess in ../gap_1_pi_wce_deeponet to load the 3-seed
Table-3 Burgers v3 ensemble (seeds 42, 43, 44) and compares against Paper A's
classical WCE solver across ID (nu=0.04, sigma=0.15) and OOD (nu=0.02, sigma=0.20).
Saves results to results/gap_audit/e6_burgers_checkpoint_decomp.json.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER_A_DIR = ROOT.parent / "gap_1_pi_wce_deeponet"
OUT_PATH = ROOT / "results" / "gap_audit" / "e6_burgers_checkpoint_decomp.json"

SUBPROCESS_CODE = r"""
import json
import math
import sys
import torch
from experiments.revision_utils import (
    load_selected_v3_ensemble,
    normalize_burgers_theta,
    solve_classical_wce_burgers_vec,
)
from src.wce.wick_hermite import WickTripleProduct

torch.manual_seed(2026)
device = torch.device("cpu")
models, cfg, idx_set = load_selected_v3_ensemble("burgers", seeds=(42, 43, 44), device=device)
triple_product = WickTripleProduct(idx_set)
prob = cfg["problem"]
feats = idx_set.features(device=device)

nx = 64
nt = 21
x = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
t = torch.linspace(0.0, 1.0, nt, device=device)
XX, TT = torch.meshgrid(x, t, indexing="ij")
xt = torch.stack([XX.reshape(-1), TT.reshape(-1)], dim=-1)  # (Nx*Nt, 2)

# Sample 12 deterministic ICs matching Paper A IC distribution
n_ic = 12
gen = torch.Generator(device=device).manual_seed(2026)
c0 = torch.empty((n_ic, 1), device=device).uniform_(0.5, 1.5, generator=gen)
u0 = c0.expand(n_ic, nx).clone()
for k in range(1, 4):
    ak = torch.empty((n_ic, 1), device=device).uniform_(-0.5, 0.5, generator=gen) / k
    bk = torch.empty((n_ic, 1), device=device).uniform_(-0.5, 0.5, generator=gen) / k
    ang = 2.0 * math.pi * k * x.unsqueeze(0)
    u0 = u0 + ak * torch.cos(ang) + bk * torch.sin(ang)

# Subsample u0 to branch sensors (64 == nx)
regimes = [
    ("ID_nu0.04_sig0.15", 0.04, 0.15),
    ("OOD_nu0.02_sig0.20", 0.02, 0.20),
]

out = {}
for name, nu_val, sig_val in regimes:
    nu_t = torch.full((n_ic,), nu_val, device=device)
    sig_t = torch.full((n_ic,), sig_val, device=device)
    theta = normalize_burgers_theta(nu_t, sig_t, prob)

    # Classical WCE reference: (B, J, Nx, Nt)
    u_wce = solve_classical_wce_burgers_vec(
        u0_batch=u0,
        nu=nu_val,
        sigma=sig_val,
        index_set=idx_set,
        triple_product=triple_product,
        kx=cfg["wce"]["num_spatial_modes_Kx"],
        kt=cfg["wce"]["num_temporal_modes_Kt"],
        dt=0.002,
        t_record=t,
    )
    # Compute base-flow -du0/dx and Gamma(a) from u_bar = u_wce[:, 0]
    u_bar = u_wce[:, 0]  # (B, Nx, Nt)
    dx = 1.0 / nx
    du_dx = (torch.roll(u_bar, -1, dims=1) - torch.roll(u_bar, 1, dims=1)) / (2.0 * dx)
    comp = torch.clamp(-du_dx, min=0.0)  # (B, Nx, Nt)
    gamma = torch.trapezoid(comp.amax(dim=1), t, dim=1)  # (B,)
    u_rms = torch.sqrt((u0 ** 2).mean(dim=1))
    re_eff = u_rms / nu_val

    var_wce = (u_wce[:, 1:] ** 2).sum(dim=1)  # (B, Nx, Nt)
    ord1_mask = (idx_set.orders == 1)
    ord2_mask = (idx_set.orders == 2)

    seed_metrics = []
    chaos_orders = idx_set.orders.to(device)
    for seed, model in models:
        with torch.no_grad():
            pred_dict = model(u0, theta, x, t, feats, noise_amp=sig_t, chaos_orders=chaos_orders)
        u_nn = pred_dict["u"]
        var_nn = (u_nn[:, 1:] ** 2).sum(dim=1)

        # Relative L2 errors
        e_mean = ((u_nn[:, 0] - u_wce[:, 0]) ** 2).sum(dim=(1, 2)).sqrt() / (
            (u_wce[:, 0] ** 2).sum(dim=(1, 2)).sqrt() + 1e-12
        )
        e_var = ((var_nn - var_wce) ** 2).sum(dim=(1, 2)).sqrt() / (
            (var_wce ** 2).sum(dim=(1, 2)).sqrt() + 1e-12
        )
        e_stoch = ((u_nn[:, 1:] - u_wce[:, 1:]) ** 2).sum(dim=(1, 2, 3)).sqrt() / (
            (u_wce[:, 1:] ** 2).sum(dim=(1, 2, 3)).sqrt() + 1e-12
        )
        e_ord1 = ((u_nn[:, ord1_mask] - u_wce[:, ord1_mask]) ** 2).sum(dim=(1, 2, 3)).sqrt() / (
            (u_wce[:, ord1_mask] ** 2).sum(dim=(1, 2, 3)).sqrt() + 1e-12
        )
        e_ord2 = ((u_nn[:, ord2_mask] - u_wce[:, ord2_mask]) ** 2).sum(dim=(1, 2, 3)).sqrt() / (
            (u_wce[:, ord2_mask] ** 2).sum(dim=(1, 2, 3)).sqrt() + 1e-12
        )

        # Radial amplitude bias B_tot = (<u_nn, u_wce> / ||u_wce||^2) - 1 on stochastic modes
        dot_st = (u_nn[:, 1:] * u_wce[:, 1:]).sum(dim=(1, 2, 3))
        norm2_st = (u_wce[:, 1:] ** 2).sum(dim=(1, 2, 3)) + 1e-12
        alpha_proj = dot_st / norm2_st
        b_tot = alpha_proj - 1.0
        orth_err_sq = ((u_nn[:, 1:] - alpha_proj.view(-1, 1, 1, 1) * u_wce[:, 1:]) ** 2).sum(dim=(1, 2, 3))
        rad_err_sq = ((alpha_proj - 1.0) ** 2) * norm2_st
        rad_frac = rad_err_sq / (rad_err_sq + orth_err_sq + 1e-12)

        # Compressive top-20% region share of squared variance error and squared stochastic error
        sq_var_err = (var_nn - var_wce) ** 2
        sq_st_err = ((u_nn[:, 1:] - u_wce[:, 1:]) ** 2).sum(dim=1)
        flat_comp = comp.reshape(n_ic, -1)
        q80 = torch.quantile(flat_comp, 0.80, dim=1, keepdim=True).reshape(n_ic, 1, 1)
        top20_mask = (comp >= q80).float()
        top20_var_share = (sq_var_err * top20_mask).sum(dim=(1, 2)) / (sq_var_err.sum(dim=(1, 2)) + 1e-12)
        top20_st_share = (sq_st_err * top20_mask).sum(dim=(1, 2)) / (sq_st_err.sum(dim=(1, 2)) + 1e-12)

        # Correlations across ICs
        def corr(a, b):
            a0 = a - a.mean()
            b0 = b - b.mean()
            return float((a0 * b0).sum() / (a0.norm() * b0.norm() + 1e-12))

        seed_metrics.append({
            "seed": seed,
            "e_mean": float(e_mean.mean()),
            "e_var": float(e_var.mean()),
            "e_stoch": float(e_stoch.mean()),
            "e_ord1": float(e_ord1.mean()),
            "e_ord2": float(e_ord2.mean()),
            "b_tot_radial_bias": float(b_tot.mean()),
            "radial_err_fraction": float(rad_frac.mean()),
            "top20_comp_var_err_share": float(top20_var_share.mean()),
            "top20_comp_stoch_err_share": float(top20_st_share.mean()),
            "corr_e_var_gamma": corr(e_var, gamma),
            "corr_e_var_re_eff": corr(e_var, re_eff),
            "corr_b_tot_gamma": corr(b_tot, gamma),
        })

    # Average across 3 seeds
    keys = [k for k in seed_metrics[0].keys() if k != "seed"]
    agg = {k: sum(m[k] for m in seed_metrics) / len(seed_metrics) for k in keys}
    out[name] = {
        "nu": nu_val,
        "sigma": sig_val,
        "gamma_mean": float(gamma.mean()),
        "gamma_min": float(gamma.min()),
        "gamma_max": float(gamma.max()),
        "mean_over_seeds": agg,
        "per_seed": seed_metrics,
    }

print("JSON_START")
print(json.dumps(out, indent=2))
"""


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [sys.executable, "-c", SUBPROCESS_CODE],
        cwd=str(PAPER_A_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        print("STDERR:", proc.stderr)
        raise RuntimeError(f"Subprocess failed with code {proc.returncode}")
    marker = "JSON_START"
    idx = proc.stdout.find(marker)
    if idx == -1:
        print("STDOUT:", proc.stdout)
        raise RuntimeError("Missing JSON_START marker")
    payload = json.loads(proc.stdout[idx + len(marker):].strip())
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PATH}")
    for reg, data in payload.items():
        m = data["mean_over_seeds"]
        print(
            f"[{reg}] e_mean={m['e_mean']:.4f}, e_var={m['e_var']:.4f}, "
            f"e_ord1={m['e_ord1']:.4f}, e_ord2={m['e_ord2']:.4f}, "
            f"B_tot={m['b_tot_radial_bias']:+.4f}, rad_frac={m['radial_err_fraction']:.3f}, "
            f"top20_var_share={m['top20_comp_var_err_share']:.3f}, "
            f"corr(e_var,Gamma)={m['corr_e_var_gamma']:+.3f}"
        )


if __name__ == "__main__":
    main()
