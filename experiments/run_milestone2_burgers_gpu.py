"""Milestone 2: Multi-seed Burgers PI-WCE benchmark (Signed Compressive + Energy Balance + 3-Way DWR).

Compares 5 training schemes at equal collocation budget:
  1. uniform
  2. rad
  3. unsigned_grad
  4. signed_comp
  5. signed_comp_energy (Theorem 1)

Evaluates across ID (nu=0.04, sigma=0.15) and OOD (nu=0.02, sigma=0.20) on unseen
periodic initial conditions, reports radial amplitude bias (B_norm, B_proj, rad_frac),
top-20% compressive error share, wall-clock training/inference vs Classical WCE, and runs
the 3-way goal-oriented DWR estimator (Theorem 2) on seed-42 checkpoints.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import time
from pathlib import Path
from typing import Dict, List

import torch

from src.diagnostics import (
    compute_qois,
    compute_top20_grad_mask,
    estimate_3way_dwr_burgers,
    sample_periodic_initial_conditions,
    solve_classical_wce_burgers,
)
from src.models import TransportAlignedPIWCEDeepONet
from src.training import compute_burgers_wce_energy_loss, compute_spectral_derivatives
from src.wce import MultiIndexSet, WickTripleProduct

ROOT = Path(__file__).resolve().parents[1]


def normalize_burgers_theta(
    nu: torch.Tensor,
    sigma: torch.Tensor,
    nu_range: tuple[float, float] = (0.02, 0.08),
    sig_range: tuple[float, float] = (0.05, 0.20),
) -> torch.Tensor:
    nu_mid = 0.5 * (nu_range[0] + nu_range[1])
    nu_half = 0.5 * (nu_range[1] - nu_range[0])
    sig_mid = 0.5 * (sig_range[0] + sig_range[1])
    sig_half = 0.5 * (sig_range[1] - sig_range[0])
    return torch.stack([(nu - nu_mid) / nu_half, (sigma - sig_mid) / sig_half], dim=-1)


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.data.copy_(b.data)


def evaluate_model_regime(
    model: torch.nn.Module,
    u0_test: torch.Tensor,
    u_ref: torch.Tensor,
    nu_val: float,
    sig_val: float,
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    idx_set: MultiIndexSet,
) -> Dict[str, float]:
    device = u0_test.device
    n_ic, nx = u0_test.shape
    nu_t = torch.full((n_ic,), nu_val, device=device)
    sig_t = torch.full((n_ic,), sig_val, device=device)
    theta = normalize_burgers_theta(nu_t, sig_t)
    feats = idx_set.features(device=device)
    orders = idx_set.orders.to(device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        u_nn = model(
            u0_test, theta, x_grid, t_grid, feats, orders, sig_t, shift_t=None
        )["u"]
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_s = time.perf_counter() - t0

    var_nn = (u_nn[:, 1:] ** 2).sum(dim=1)
    var_ref = (u_ref[:, 1:] ** 2).sum(dim=1)
    o1 = orders == 1
    o2 = orders == 2

    e_mean = float(
        (
            (u_nn[:, 0] - u_ref[:, 0]).pow(2).sum(dim=(1, 2)).sqrt()
            / (u_ref[:, 0].pow(2).sum(dim=(1, 2)).sqrt() + 1e-12)
        ).mean()
    )
    e_var = float(
        (
            (var_nn - var_ref).pow(2).sum(dim=(1, 2)).sqrt()
            / (var_ref.pow(2).sum(dim=(1, 2)).sqrt() + 1e-12)
        ).mean()
    )
    e_stoch = float(
        (
            (u_nn[:, 1:] - u_ref[:, 1:]).pow(2).sum(dim=(1, 2, 3)).sqrt()
            / (u_ref[:, 1:].pow(2).sum(dim=(1, 2, 3)).sqrt() + 1e-12)
        ).mean()
    )
    e_ord1 = float(
        (
            (u_nn[:, o1] - u_ref[:, o1]).pow(2).sum(dim=(1, 2, 3)).sqrt()
            / (u_ref[:, o1].pow(2).sum(dim=(1, 2, 3)).sqrt() + 1e-12)
        ).mean()
    )
    e_ord2 = float(
        (
            (u_nn[:, o2] - u_ref[:, o2]).pow(2).sum(dim=(1, 2, 3)).sqrt()
            / (u_ref[:, o2].pow(2).sum(dim=(1, 2, 3)).sqrt() + 1e-12)
        ).mean()
    )

    norm_pred = u_nn[:, 1:].pow(2).sum(dim=(1, 2, 3)).sqrt()
    norm_ref = u_ref[:, 1:].pow(2).sum(dim=(1, 2, 3)).sqrt()
    b_norm = float(((norm_pred - norm_ref) / (norm_ref + 1e-12)).mean())

    dot_st = (u_nn[:, 1:] * u_ref[:, 1:]).sum(dim=(1, 2, 3))
    norm2_st = u_ref[:, 1:].pow(2).sum(dim=(1, 2, 3)) + 1e-12
    alpha_proj = dot_st / norm2_st
    b_proj = float((alpha_proj - 1.0).mean())
    orth_sq = (u_nn[:, 1:] - alpha_proj.view(-1, 1, 1, 1) * u_ref[:, 1:]).pow(2).sum(
        dim=(1, 2, 3)
    )
    rad_sq = ((alpha_proj - 1.0) ** 2) * norm2_st
    rad_frac = float((rad_sq / (rad_sq + orth_sq + 1e-12)).mean())

    dx = 1.0 / nx
    du_dx = (torch.roll(u_ref[:, 0], -1, dims=1) - torch.roll(u_ref[:, 0], 1, dims=1)) / (2.0 * dx)
    comp = torch.clamp(-du_dx, min=0.0)
    q80 = torch.quantile(comp.reshape(n_ic, -1), 0.80, dim=1, keepdim=True).reshape(n_ic, 1, 1)
    top20 = (comp >= q80).float()
    sq_var_err = (var_nn - var_ref) ** 2
    top20_share = float(
        ((sq_var_err * top20).sum(dim=(1, 2)) / (sq_var_err.sum(dim=(1, 2)) + 1e-12)).mean()
    )

    return {
        "e_mean": e_mean,
        "e_var": e_var,
        "e_stoch": e_stoch,
        "e_ord1": e_ord1,
        "e_ord2": e_ord2,
        "B_norm": b_norm,
        "B_proj": b_proj,
        "rad_frac": rad_frac,
        "top20_comp_var_err_share": top20_share,
        "infer_s": infer_s,
    }


def _agg(runs: List[Dict[str, float]], key: str) -> Dict[str, float]:
    vals = [r[key] for r in runs]
    return {
        "mean": statistics.mean(vals),
        "std": 0.0 if len(vals) <= 1 else statistics.stdev(vals),
    }


def train_single_run(
    scheme: str,
    seed: int,
    device: torch.device,
    nx: int,
    nt: int,
    kx: int,
    kt: int,
    p_ord: int,
    epochs: int,
    batch_size: int,
    lr: float,
    c_comp: float,
    lambda_eng: float,
    hidden: tuple[int, ...],
    latent_r: int,
    latent_low: int,
    idx_set: MultiIndexSet,
    triple_product: WickTripleProduct,
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    weight_mode0: bool = False,
) -> tuple[torch.nn.Module, float]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    feats = idx_set.features(device=device)
    orders = idx_set.orders.to(device)
    model = TransportAlignedPIWCEDeepONet(
        branch_sensors=nx,
        param_dim=2,
        chaos_feat_dim=feats.shape[-1],
        branch_hidden_dims=hidden,
        trunk_hidden_dims=hidden,
        chaos_embed_dims=(latent_low, latent_low),
        latent_dim_r=latent_r,
        mean_latent_dim_r=latent_low,
        order1_latent_dim_r=latent_low,
        exact_mass_conservation=True,
    ).to(device)
    ema_model = copy.deepcopy(model).eval()

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.05)
    gen = torch.Generator(device=device).manual_seed(seed * 100 + 1)

    eff_lambda_eng = lambda_eng if scheme == "signed_comp_energy" else 0.0

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for _ep in range(epochs):
        u0_b = sample_periodic_initial_conditions(batch_size, x_grid, generator=gen)
        nu_b = torch.empty(batch_size, device=device).uniform_(0.02, 0.08, generator=gen)
        sig_b = torch.empty(batch_size, device=device).uniform_(0.05, 0.20, generator=gen)
        theta_b = normalize_burgers_theta(nu_b, sig_b)

        pred = model(u0_b, theta_b, x_grid, t_grid, feats, orders, sig_b, shift_t=None)
        u = pred["u"]
        derivs = compute_spectral_derivatives(u, t_grid)

        losses = compute_burgers_wce_energy_loss(
            u=u,
            u_t=derivs["u_t"],
            u_x=derivs["u_x"],
            u_xx=derivs["u_xx"],
            u0_col=u0_b,
            nu=nu_b,
            sigma=sig_b,
            x_grid=x_grid,
            t_grid=t_grid,
            index_set=idx_set,
            triple_product=triple_product,
            num_modes_kx=kx,
            num_modes_kt=kt,
            active_order=p_ord,
            collocation_scheme=scheme,
            c_comp=c_comp,
            lambda_eng=eff_lambda_eng,
            lambda_ic=10.0,
            parseval_loss=True,
            causal_eps=1.0,
            order0_weight=10.0,
            order1_weight=2.0,
            order2_weight=1.0,
            use_triangular_stopgrad=True,
            weight_mode0=weight_mode0,
        )
        opt.zero_grad()
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        update_ema(ema_model, model, decay=min(0.999, (1.0 + _ep) / (10.0 + _ep)))

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    return ema_model, train_s


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--output-dir", type=str, default="results/milestone2")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument(
        "--schemes",
        type=str,
        nargs="+",
        default=["uniform", "rad", "unsigned_grad", "signed_comp", "signed_comp_energy"],
    )
    parser.add_argument("--weight-mode0", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(4)

    if args.smoke:
        nx, nt = 32, 11
        kx, kt, p_ord = 2, 2, 2
        kt_ref = 3
        epochs = 4
        batch_size = 4
        n_test = 2
        dt_wce = 5.0e-3
        seeds = [42]
        hidden = (32, 32)
        latent_r, latent_low = 32, 16
    else:
        nx, nt = 64, 32
        kx, kt, p_ord = 3, 5, 2
        kt_ref = 7
        epochs = args.epochs
        batch_size = args.batch_size
        n_test = 12
        dt_wce = 2.0e-3
        seeds = args.seeds
        hidden = (256, 256, 256)
        latent_r, latent_low = 256, 128

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)
    idx_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=p_ord)
    triple_product = WickTripleProduct(idx_set).to(device)
    idx_ref = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=p_ord)
    triple_ref = WickTripleProduct(idx_ref).to(device)

    gen_test = torch.Generator(device=device).manual_seed(2026)
    u0_test = sample_periodic_initial_conditions(n_test, x_grid, generator=gen_test)

    regimes = [("ID_nu0.04_sig0.15", 0.04, 0.15), ("OOD_nu0.02_sig0.20", 0.02, 0.20)]
    refs: Dict[str, torch.Tensor] = {}
    classical_times: Dict[str, float] = {}
    for rname, nu_v, sig_v in regimes:
        if device.type == "cuda":
            torch.cuda.synchronize()
        tc0 = time.perf_counter()
        refs[rname] = solve_classical_wce_burgers(
            u0_test,
            nu=nu_v,
            sigma=sig_v,
            index_set=idx_set,
            triple_product=triple_product,
            kx=kx,
            kt=kt,
            dt=dt_wce,
            t_record=t_grid,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        classical_times[rname] = time.perf_counter() - tc0

    summary: Dict[str, object] = {
        "config": {
            "device": str(device),
            "smoke": args.smoke,
            "nx": nx,
            "nt": nt,
            "kx": kx,
            "kt": kt,
            "p_ord": p_ord,
            "J": idx_set.num_indices,
            "epochs": epochs,
            "batch_size": batch_size,
            "seeds": seeds,
            "n_test": n_test,
        },
        "classical_wce_time_s": classical_times,
        "schemes": {},
        "dwr_audit": {},
    }

    first_seed_models: Dict[str, torch.nn.Module] = {}
    metric_keys = [
        "e_mean",
        "e_var",
        "e_stoch",
        "e_ord1",
        "e_ord2",
        "B_norm",
        "B_proj",
        "rad_frac",
        "top20_comp_var_err_share",
        "infer_s",
    ]

    for sc in args.schemes:
        per_reg_runs: Dict[str, List[Dict[str, float]]] = {r: [] for r, _, _ in regimes}
        train_times = []
        for s in seeds:
            model, tr_s = train_single_run(
                scheme=sc,
                seed=s,
                device=device,
                nx=nx,
                nt=nt,
                kx=kx,
                kt=kt,
                p_ord=p_ord,
                epochs=epochs,
                batch_size=batch_size,
                lr=1.0e-3,
                c_comp=2.0,
                lambda_eng=0.5,
                hidden=hidden,
                latent_r=latent_r,
                latent_low=latent_low,
                idx_set=idx_set,
                triple_product=triple_product,
                x_grid=x_grid,
                t_grid=t_grid,
                weight_mode0=args.weight_mode0,
            )
            train_times.append(tr_s)
            if s == seeds[0] and sc in ("uniform", "signed_comp_energy"):
                first_seed_models[sc] = model
                torch.save(model.state_dict(), out_dir / f"{sc}_seed{s}.pt")

            for rname, nu_v, sig_v in regimes:
                m = evaluate_model_regime(
                    model, u0_test, refs[rname], nu_v, sig_v, x_grid, t_grid, idx_set
                )
                per_reg_runs[rname].append({"seed": s, **m})

        sc_out: Dict[str, object] = {
            "train_s_mean": statistics.mean(train_times),
            "regimes": {},
        }
        for rname, _, _ in regimes:
            runs = per_reg_runs[rname]
            agg = {k: _agg(runs, k) for k in metric_keys}
            sc_out["regimes"][rname] = {"summary": agg, "runs": runs}
            print(
                f"[{sc:18s} | {rname:18s}] "
                f"e_mean={agg['e_mean']['mean']:.4f}, e_var={agg['e_var']['mean']:.4f}, "
                f"B_norm={agg['B_norm']['mean']:+.4f}, rad_frac={agg['rad_frac']['mean']:.3f}, "
                f"top20={agg['top20_comp_var_err_share']['mean']:.3f}, tr={sc_out['train_s_mean']:.1f}s",
                flush=True,
            )
        summary["schemes"][sc] = sc_out

    # Theorem 2: 3-Way Goal-Oriented DWR audit on seed[0] uniform vs signed_comp_energy
    n_dwr = min(4, n_test)
    nx_dwr = min(nx, 32)
    stride = max(1, nx // nx_dwr)
    x_dwr = torch.linspace(0.0, 1.0, nx_dwr + 1, device=device)[:-1]
    u0_branch_dwr = u0_test[:n_dwr]
    u0_dwr = u0_branch_dwr[:, ::stride].contiguous()

    for rname, nu_v, sig_v in regimes:
        u_act_exact = solve_classical_wce_burgers(
            u0_dwr, nu=nu_v, sigma=sig_v, index_set=idx_set, triple_product=triple_product,
            kx=kx, kt=kt, dt=dt_wce, t_record=t_grid,
        )
        u_ref_exact = solve_classical_wce_burgers(
            u0_dwr, nu=nu_v, sigma=sig_v, index_set=idx_ref, triple_product=triple_ref,
            kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_grid,
        )
        loc_mask = compute_top20_grad_mask(u_ref_exact[:, 0])
        q_act_ex = compute_qois(u_act_exact, t_grid, loc_mask=loc_mask)
        q_ref_ex = compute_qois(u_ref_exact, t_grid, loc_mask=loc_mask)

        feats = idx_set.features(device=device)
        orders = idx_set.orders.to(device)
        nu_t = torch.full((n_dwr,), nu_v, device=device)
        sig_t = torch.full((n_dwr,), sig_v, device=device)
        theta = normalize_burgers_theta(nu_t, sig_t)

        summary["dwr_audit"][rname] = {}
        for sc_name, mdl in first_seed_models.items():
            with torch.no_grad():
                u_hat = mdl(u0_branch_dwr, theta, x_dwr, t_grid, feats, orders, sig_t, shift_t=None)["u"]
            derivs = compute_spectral_derivatives(u_hat, t_grid)
            res_act = compute_burgers_wce_energy_loss(
                u=u_hat,
                u_t=derivs["u_t"],
                u_x=derivs["u_x"],
                u_xx=derivs["u_xx"],
                u0_col=u0_dwr,
                nu=nu_t,
                sigma=sig_t,
                x_grid=x_dwr,
                t_grid=t_grid,
                index_set=idx_set,
                triple_product=triple_product,
                num_modes_kx=kx,
                num_modes_kt=kt,
                active_order=p_ord,
                lambda_eng=0.0,
                use_triangular_stopgrad=False,
            )["residual"]

            q_hat = compute_qois(u_hat, t_grid, loc_mask=loc_mask)
            reg_dwr = {}
            for qname in ("Q_st", "Q_T", "Q_loc"):
                dwr = estimate_3way_dwr_burgers(
                    u_act=u_hat,
                    res_act=res_act,
                    u0_col=u0_dwr,
                    idx_act=idx_set,
                    idx_ref=idx_ref,
                    kx=kx,
                    kt_act=kt,
                    kt_ref=kt_ref,
                    p_act=p_ord,
                    t_rec=t_grid,
                    nu=nu_v,
                    sigma=sig_v,
                    qname=qname,
                    loc_mask=loc_mask,
                    dt=4.0e-3 if not args.smoke else 5.0e-3,
                    triple_act=triple_product,
                    triple_ref=triple_ref,
                )
                err_nn = float((q_act_ex[qname] - q_hat[qname]).mean().item())
                err_kt = float((q_ref_ex[qname] - q_act_ex[qname]).mean().item())
                v_e = ((u_act_exact[:, 1:] - u_hat[:, 1:]) ** 2).sum(dim=1)
                if qname == "Q_st":
                    q_quad = float(torch.trapezoid(v_e.mean(dim=1), t_grid, dim=1).mean().item())
                elif qname == "Q_T":
                    q_quad = float(v_e[:, :, -1].mean(dim=1).mean().item())
                else:
                    q_quad = float(torch.trapezoid((v_e * loc_mask).mean(dim=1), t_grid, dim=1).mean().item())
                lin_err = err_nn - q_quad
                reg_dwr[qname] = {
                    **dwr,
                    "err_NN_true": err_nn,
                    "Q_quad_eNN": q_quad,
                    "err_Kt_true": err_kt,
                    "I_eff_NN_lin": dwr["eta_NN_adj"] / lin_err if abs(lin_err) > 1e-12 else float("nan"),
                    "I_eff_NN": dwr["eta_NN_adj"] / err_nn if abs(err_nn) > 1e-12 else float("nan"),
                    "I_eff_Kt": dwr["eta_Kt_net"] / err_kt if abs(err_kt) > 1e-12 else float("nan"),
                }
            summary["dwr_audit"][rname][sc_name] = reg_dwr

    out_json = out_dir / "summary_milestone2_burgers.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
