"""Milestone S10-A2: Zero-hyperparameter rational-saturated Dirichlet Burgers weighting.

Matches S10-A protocol verbatim (D=[0,1], Nx=65 central FD, zero FFTs, zero mass lifting,
Kx=3, Kt=5, P=2, J=136, epochs=2500, seeds={42,43,44}, 12 test ICs seed=4041, exact refs).
Compares sat_unsigned_grad and sat_ic_peclet_energy (plus seed-42 Dirichlet 3-way DWR audit).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.burgers_dirichlet_wce import (
    DirichletPIWCEDeepONet,
    compute_dirichlet_burgers_loss,
    compute_qois_dirichlet,
    compute_top20_grad_mask_dirichlet,
    estimate_3way_dwr_burgers_dirichlet,
    sample_dirichlet_burgers_ics,
    solve_classical_wce_burgers_dirichlet,
)
from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import WickTripleProduct


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.mul_(decay).add_(p, alpha=1.0 - decay)


def _agg(runs: List[Dict[str, float]], key: str) -> Dict[str, float]:
    vals = [float(r[key]) for r in runs if math.isfinite(float(r[key]))]
    if not vals:
        return {"mean": float("nan"), "std": float("nan")}
    return {
        "mean": float(statistics.mean(vals)),
        "std": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
    }


def _eval_dirichlet_metrics(
    u_pred: torch.Tensor,
    u_ref: torch.Tensor,
    t_grid: torch.Tensor,
    loc_mask: torch.Tensor,
) -> Dict[str, float]:
    um_p = u_pred[:, 0, 1:-1, :]
    um_r = u_ref[:, 0, 1:-1, :]
    v_p = (u_pred[:, 1:, 1:-1, :] ** 2).sum(dim=1)
    v_r = (u_ref[:, 1:, 1:-1, :] ** 2).sum(dim=1)

    e_mean = float(((um_p - um_r).flatten(1).norm(dim=1) / um_r.flatten(1).norm(dim=1).clamp_min(1e-12)).mean().item())
    e_var = float(((v_p - v_r).flatten(1).norm(dim=1) / v_r.flatten(1).norm(dim=1).clamp_min(1e-12)).mean().item())
    n_p = u_pred[:, 1:, 1:-1, :].flatten(1).norm(dim=1)
    n_r = u_ref[:, 1:, 1:-1, :].flatten(1).norm(dim=1)
    b_norm = float(((n_p - n_r) / n_r.clamp_min(1e-12)).mean().item())

    q_p = compute_qois_dirichlet(u_pred, t_grid, loc_mask)
    q_r = compute_qois_dirichlet(u_ref, t_grid, loc_mask)
    return {
        "e_mean": e_mean,
        "e_var": e_var,
        "B_norm": b_norm,
        "err_Q_st": float(((q_p["Q_st"] - q_r["Q_st"]).abs() / q_r["Q_st"].abs().clamp_min(1e-12)).mean().item()),
        "err_Q_T": float(((q_p["Q_T"] - q_r["Q_T"]).abs() / q_r["Q_T"].abs().clamp_min(1e-12)).mean().item()),
        "err_Q_loc": float(((q_p["Q_loc"] - q_r["Q_loc"]).abs() / q_r["Q_loc"].abs().clamp_min(1e-12)).mean().item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run S10-A2 saturated Dirichlet Burgers GPU suite.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", type=str, default="results/s10a2_dirichlet_sat")
    args = parser.parse_args()

    device = torch.device("cpu" if args.smoke else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        nx, nt, kx, kt, dt_wce, dt_adj = 33, 13, 2, 2, 1.0e-2, 1.0e-2
        epochs, bs, n_test = 4, 2, 2
        seeds = [42]
        latent_r, latent_lo, hdims, cdims = 16, 8, (32, 32), (16, 16)
    else:
        nx, nt, kx, kt, dt_wce, dt_adj = 65, 21, 3, 5, 2.0e-3, 4.0e-3
        epochs, bs, n_test = 2500, 16, 12
        seeds = [42, 43, 44]
        latent_r, latent_lo, hdims, cdims = 96, 48, (128, 128), (64, 64)

    x_grid = torch.linspace(0.0, 1.0, nx, device=device)
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)
    idx_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=2)
    tri_set = WickTripleProduct(idx_set).to(device)
    c_feats = idx_set.features(device=device)
    c_orders = idx_set.orders.to(device)

    nu_lo, nu_hi = 0.008, 0.030
    sig_lo, sig_hi = 0.05, 0.20

    def _norm_p(nu_t: torch.Tensor, sig_t: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [
                (nu_t - 0.5 * (nu_lo + nu_hi)) / (0.5 * (nu_hi - nu_lo)),
                (sig_t - 0.5 * (sig_lo + sig_hi)) / (0.5 * (sig_hi - sig_lo)),
            ],
            dim=-1,
        )

    def _norm_c(coeffs: torch.Tensor) -> torch.Tensor:
        return torch.cat([(coeffs[:, 0:1] - 0.70) / 0.30, coeffs[:, 1:2] / 0.45, coeffs[:, 2:3] / 0.25], dim=-1)

    u0_test, coeffs_test = sample_dirichlet_burgers_ics(
        n_test, x_grid, generator=torch.Generator(device="cpu").manual_seed(4041)
    )
    regimes = [("Int_nu0.018_sig0.12", 0.018, 0.12), ("Bnd_nu0.008_sig0.20", 0.008, 0.20)]

    refs: Dict[str, torch.Tensor] = {}
    masks: Dict[str, torch.Tensor] = {}
    for rname, nu_v, sig_v in regimes:
        u_ref = solve_classical_wce_burgers_dirichlet(
            u0_test.double(), nu=nu_v, sigma=sig_v, index_set=idx_set, triple_product=tri_set,
            kx=kx, kt=kt, dt=dt_wce, t_record=t_grid.double(),
        ).float()
        refs[rname] = u_ref
        masks[rname] = compute_top20_grad_mask_dirichlet(u_ref[:, 0])

    schemes = ["sat_unsigned_grad", "sat_ic_peclet_energy"]
    scheme_results: Dict[str, object] = {}
    nn_dwr_audit: Dict[str, Dict[str, Dict[str, float]]] = {}
    mkeys = ("e_mean", "e_var", "B_norm", "err_Q_st", "err_Q_T", "err_Q_loc")

    t_start = time.perf_counter()
    print(f"=== S10-A2 Saturated Dirichlet | device={device} | smoke={args.smoke} ===", flush=True)
    for sc in schemes:
        per_reg: Dict[str, List[Dict[str, float]]] = {r[0]: [] for r in regimes}
        tr_times: List[float] = []
        for s in seeds:
            torch.manual_seed(s)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(s)
            mdl = DirichletPIWCEDeepONet(
                branch_in_dim=5,
                chaos_feat_dim=c_feats.shape[-1],
                latent_dim_r=latent_r,
                mean_latent_dim_r=latent_lo,
                order1_latent_dim_r=latent_lo,
                branch_hidden_dims=hdims,
                trunk_hidden_dims=hdims,
                chaos_embed_dims=cdims,
            ).to(device)
            ema_mdl = copy.deepcopy(mdl).eval()
            opt = torch.optim.Adam(mdl.parameters(), lr=1.5e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=5.0e-5)
            gen_ic = torch.Generator(device="cpu").manual_seed(s * 100 + 17)
            gen_p = torch.Generator(device=device).manual_seed(s * 100 + 29)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for ep in range(epochs):
                u0_b, c_b = sample_dirichlet_burgers_ics(bs, x_grid, generator=gen_ic)
                nu_b = torch.empty(bs, device=device).uniform_(nu_lo, nu_hi, generator=gen_p)
                sig_b = torch.empty(bs, device=device).uniform_(sig_lo, sig_hi, generator=gen_p)
                b_in = torch.cat([_norm_c(c_b), _norm_p(nu_b, sig_b)], dim=-1)
                u_pred = mdl(b_in, u0_b, x_grid, t_grid, c_feats, c_orders, sig_b)
                losses = compute_dirichlet_burgers_loss(
                    u_pred, nu_b, sig_b, x_grid, t_grid, idx_set, tri_set,
                    num_modes_kx=kx, num_modes_kt=kt, collocation_scheme=sc,
                    c_comp=2.0, lambda_eng=0.5,
                )
                opt.zero_grad()
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
                sched.step()
                update_ema(ema_mdl, mdl, decay=min(0.999, (1.0 + ep) / (10.0 + ep)))
            if device.type == "cuda":
                torch.cuda.synchronize()
            tr_times.append(time.perf_counter() - t0)

            ema_mdl.eval()
            for rname, nu_v, sig_v in regimes:
                nu_t = torch.full((n_test,), nu_v, device=device)
                sig_t = torch.full((n_test,), sig_v, device=device)
                b_in_t = torch.cat([_norm_c(coeffs_test), _norm_p(nu_t, sig_t)], dim=-1)
                with torch.no_grad():
                    u_hat = ema_mdl(b_in_t, u0_test, x_grid, t_grid, c_feats, c_orders, sig_t)
                per_reg[rname].append({"seed": s, **_eval_dirichlet_metrics(u_hat, refs[rname], t_grid, masks[rname])})

                if s == seeds[0] and sc == "sat_ic_peclet_energy":
                    n_dwr = min(4, n_test)
                    nn_dwr_audit[f"{sc}__{rname}"] = estimate_3way_dwr_burgers_dirichlet(
                        u_act=u_hat[:n_dwr], u_ref=refs[rname][:n_dwr], u0_col=u0_test[:n_dwr],
                        idx_act=idx_set, idx_ref=idx_set, triple_act=tri_set, triple_ref=tri_set,
                        kx=kx, kt_act=kt, kt_ref=kt, t_rec=t_grid, loc_mask=masks[rname][:n_dwr],
                        nu=nu_v, sigma=sig_v, dt_adj=dt_adj, compute_nn_second_order=True,
                    )

        sc_entry: Dict[str, object] = {"train_s_mean": float(statistics.mean(tr_times)), "regimes": {}}
        for rname, _, _ in regimes:
            agg = {k: _agg(per_reg[rname], k) for k in mkeys}
            sc_entry["regimes"][rname] = {"summary": agg, "runs": per_reg[rname]}  # type: ignore[index]
            print(
                f"[S10-A2 {sc:22s} | {rname[:3]}] em={agg['e_mean']['mean']:.4f} "
                f"ev={agg['e_var']['mean']:.4f}+/-{agg['e_var']['std']:.4f} "
                f"B={agg['B_norm']['mean']:+.4f} Qst={agg['err_Q_st']['mean']:.4f} "
                f"QT={agg['err_Q_T']['mean']:.4f} Qloc={agg['err_Q_loc']['mean']:.4f} tr={sc_entry['train_s_mean']:.1f}s",
                flush=True,
            )
        scheme_results[sc] = sc_entry

    summary = {
        "device": str(device),
        "smoke": args.smoke,
        "total_wall_s": time.perf_counter() - t_start,
        "nx": nx, "nt": nt, "kx": kx, "kt": kt, "p": 2, "j_modes": idx_set.num_indices,
        "epochs": epochs, "seeds": seeds, "n_test": n_test,
        "schemes": scheme_results,
        "nn_dwr_seed42": nn_dwr_audit,
    }
    out_path = out_dir / "summary_s10a2_dirichlet_sat.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"=== Saved {out_path} ({summary['total_wall_s']:.1f} s) ===", flush=True)


if __name__ == "__main__":
    main()
