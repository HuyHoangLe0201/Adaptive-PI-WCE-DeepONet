"""E8: Fast CPU POC comparing collocation weighting on multiplicative Burgers WCE (order 1).

Trains a compact DeepONet-style network (branch on u0, trunk on (x, t)) to solve the
first-order WCE PDE (3 spatial x 2 temporal = 6 modes, with exact base flow u_bar)
at equal collocation budget across 4 weighting schemes:
  1. uniform
  2. unsigned_grad: w ~ 1 + c * |d_x u_bar|^2
  3. rad: Residual-based Adaptive Distribution w ~ |res|^1 / mean(|res|) + 1
  4. signed_comp: w ~ 1 + c * (-d_x u_bar)_+^2  (compressive shock layer only)

Evaluates on 8 unseen test ICs (nu=0.025, sigma=0.15) across 3 seeds.
Saves results to results/gap_audit/e8_sampling_poc.json.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn

from experiments.gap_audit.wce_modal_alignment_svd import solve_classical_wce_burgers_local
from src.diagnostics import sample_periodic_initial_conditions, solve_deterministic_burgers
from src.wce import MultiIndexSet, WickTripleProduct, eval_spacetime_basis

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "results" / "gap_audit" / "e8_sampling_poc.json"


class CompactOrder1DeepONet(nn.Module):
    """Compact DeepONet predicting J_1 = Kx * Kt order-1 WCE modes for fixed (nu, sigma)."""

    def __init__(self, n_sensors: int, j1: int, hidden: int = 64, latent: int = 48) -> None:
        super().__init__()
        self.j1 = j1
        self.latent = latent
        self.branch = nn.Sequential(
            nn.Linear(n_sensors, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, j1 * latent),
        )
        # Periodic Fourier features in x + t
        self.trunk = nn.Sequential(
            nn.Linear(7, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, latent),
        )

    def forward(self, u0: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """u0: (B, Nx), x: (B, Np), t: (B, Np) -> (B, J1, Np)."""
        bs, np_pts = x.shape
        b_out = self.branch(u0).view(bs, self.j1, self.latent)
        ang1 = 2.0 * math.pi * x
        ang2 = 4.0 * math.pi * x
        tf = torch.stack(
            [
                t,
                torch.sin(ang1),
                torch.cos(ang1),
                torch.sin(ang2),
                torch.cos(ang2),
                t * torch.sin(ang1),
                t * torch.cos(ang1),
            ],
            dim=-1,
        )
        t_out = self.trunk(tf)  # (B, Np, latent)
        # Enforce exact IC u_1(x, 0) = 0 via multiplicative factor t
        raw = torch.einsum("bjr,bpr->bjp", b_out, t_out)
        return t.unsqueeze(1) * raw


def _interp_bilinear(field: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Differentiable periodic-x, linear-t interpolation of field (B, Nx, Nt) at (x, t) in [0,1)."""
    bs, nx, nt = field.shape
    xf = (x % 1.0) * nx
    i0 = torch.floor(xf).long() % nx
    i1 = (i0 + 1) % nx
    wx = xf - torch.floor(xf)

    tf = torch.clamp(t, 0.0, 1.0 - 1e-6) * (nt - 1)
    j0 = torch.floor(tf).long()
    j1 = torch.clamp(j0 + 1, max=nt - 1)
    wt = tf - torch.floor(tf)

    b_idx = torch.arange(bs, device=field.device).unsqueeze(1)
    v00 = field[b_idx, i0, j0]
    v10 = field[b_idx, i1, j0]
    v01 = field[b_idx, i0, j1]
    v11 = field[b_idx, i1, j1]
    return (1 - wx) * (1 - wt) * v00 + wx * (1 - wt) * v10 + (1 - wx) * wt * v01 + wx * wt * v11


def train_and_eval(
    scheme: str,
    seed: int,
    u0_train: torch.Tensor,
    u_bar_tr: torch.Tensor,
    du_dx_tr: torch.Tensor,
    u0_test: torch.Tensor,
    u1_ref_test: torch.Tensor,
    nu: float,
    sigma: float,
    kx: int,
    kt: int,
    steps: int = 200,
    n_colloc: int = 96,
) -> Dict[str, float]:
    torch.manual_seed(seed)
    device = u0_train.device
    n_tr, nx, nt = u_bar_tr.shape
    j1 = kx * kt
    model = CompactOrder1DeepONet(nx, j1).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2.0e-3)

    # Precompute spatial-temporal basis on grid for forcing: psi (J1, Nx, Nt)
    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)
    psi_grid = eval_spacetime_basis(x_grid, t_grid, kx, kt, t_max=1.0)  # (J1, Nx, Nt)

    # Precompute u_bar_x on grid
    u_bar_x_tr = du_dx_tr

    t0 = time.perf_counter()
    for step in range(steps):
        idx = torch.randint(0, n_tr, (12,), device=device)
        u0_b = u0_train[idx]
        ub_b = u_bar_tr[idx]
        ubx_b = u_bar_x_tr[idx]

        # Sample candidate collocation points
        x_c = torch.rand((12, n_colloc), device=device, requires_grad=True)
        t_c = torch.rand((12, n_colloc), device=device, requires_grad=True)

        ub_c = _interp_bilinear(ub_b, x_c, t_c).detach()
        ubx_c = _interp_bilinear(ubx_b, x_c, t_c).detach()
        psi_c = torch.stack([_interp_bilinear(psi_grid[m].unsqueeze(0).expand(12, -1, -1), x_c, t_c) for m in range(j1)], dim=1).detach()

        u1_pred = model(u0_b, x_c, t_c)  # (B, J1, Np)
        res_list = []
        for m in range(j1):
            um = u1_pred[:, m, :]
            ut_m = torch.autograd.grad(um.sum(), t_c, create_graph=True)[0]
            ux_m = torch.autograd.grad(um.sum(), x_c, create_graph=True)[0]
            uxx_m = torch.autograd.grad(ux_m.sum(), x_c, create_graph=True)[0]
            # Order-1 Burgers WCE PDE: d_t u_m + d_x(u_bar * u_m) - nu d_xx u_m = sigma * u_bar * psi_m
            res_m = ut_m + ub_c * ux_m + ubx_c * um - nu * uxx_m - sigma * ub_c * psi_c[:, m, :]
            res_list.append(res_m)
        res = torch.stack(res_list, dim=1)  # (B, J1, Np)
        res_sq = (res ** 2).mean(dim=1)  # (B, Np)

        with torch.no_grad():
            if scheme == "uniform":
                w = torch.ones_like(res_sq)
            elif scheme == "unsigned_grad":
                g2 = ubx_c ** 2
                w = 1.0 + 0.5 * g2 / (g2.mean() + 1e-6)
            elif scheme == "signed_comp":
                c2 = torch.clamp(-ubx_c, min=0.0) ** 2
                w = 1.0 + 1.0 * c2 / (c2.mean() + 1e-6)
            elif scheme == "rad":
                r_mag = res_sq.sqrt().clamp(min=1e-6)
                w = 0.5 + 0.5 * r_mag / (r_mag.mean() + 1e-6)
            else:
                raise ValueError(scheme)
            w = w / (w.mean() + 1e-8)

        loss = (w * res_sq).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    elapsed = time.perf_counter() - t0

    # Evaluate on unseen test ICs
    with torch.no_grad():
        XX, TT = torch.meshgrid(x_grid, t_grid, indexing="ij")
        xf = XX.reshape(1, -1).expand(u0_test.shape[0], -1)
        tf = TT.reshape(1, -1).expand(u0_test.shape[0], -1)
        pred = model(u0_test, xf, tf).reshape(u0_test.shape[0], j1, nx, nt)
        var_pred = (pred ** 2).sum(dim=1)
        var_ref = (u1_ref_test ** 2).sum(dim=1)
        e_modes = float(
            (pred - u1_ref_test).pow(2).sum(dim=(1, 2, 3)).sqrt().mean()
            / ((u1_ref_test).pow(2).sum(dim=(1, 2, 3)).sqrt().mean() + 1e-12)
        )
        e_var = float(
            (var_pred - var_ref).pow(2).sum(dim=(1, 2)).sqrt().mean()
            / ((var_ref).pow(2).sum(dim=(1, 2)).sqrt().mean() + 1e-12)
        )
    return {"e_modes": e_modes, "e_var": e_var, "train_s": elapsed}


def main() -> None:
    device = torch.device("cpu")
    nx, nt = 48, 21
    kx, kt = 3, 2
    nu, sigma = 0.025, 0.15
    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)

    gen = torch.Generator(device=device).manual_seed(101)
    u0_train = sample_periodic_initial_conditions(24, x_grid, generator=gen)
    det_tr = solve_deterministic_burgers(u0_train, nu=nu, dt=1e-3, t_record=t_grid)

    u0_test = sample_periodic_initial_conditions(8, x_grid, generator=gen)
    idx_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=1)
    triple = WickTripleProduct(idx_set)
    u_wce_test = solve_classical_wce_burgers_local(
        u0_test, nu=nu, sigma=sigma, index_set=idx_set, triple_product=triple,
        kx=kx, kt=kt, dt=1e-3, t_record=t_grid,
    )
    u1_ref_test = u_wce_test[:, 1:]

    schemes = ["uniform", "rad", "unsigned_grad", "signed_comp"]
    seeds = [42, 43, 44]
    out: Dict[str, object] = {}
    for sc in schemes:
        runs = [
            train_and_eval(
                sc, s, u0_train, det_tr["u_bar"], det_tr["du_dx"],
                u0_test, u1_ref_test, nu=nu, sigma=sigma, kx=kx, kt=kt,
            )
            for s in seeds
        ]
        out[sc] = {
            "e_modes_mean": sum(r["e_modes"] for r in runs) / len(runs),
            "e_var_mean": sum(r["e_var"] for r in runs) / len(runs),
            "train_s_mean": sum(r["train_s"] for r in runs) / len(runs),
            "runs": runs,
        }
        print(
            f"[{sc:14s}] e_modes={out[sc]['e_modes_mean']:.4f}, "
            f"e_var={out[sc]['e_var_mean']:.4f}, time={out[sc]['train_s_mean']:.1f}s"
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
