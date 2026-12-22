"""Milestone S15 (v31): Baseline Integrity (Stateful EMA RBA & Stochastic RAD) + Cross-Architecture PI-WCE-FNO.

Runs on the exact 1D periodic stochastic Burgers Panel B setup (mode-0 unweighted,
nx=64, nt=32, kx=3, kt=5, P=2, J=136, seeds=42,43,44, 12 unseen test ICs):
  - Part S15-A (Baseline Integrity Fix, TransportAlignedPIWCEDeepONet, epochs=3000):
      1. ``rba_stateful``: genuine Anagnostopoulos et al. (CMAME 2024) stateful EMA
         attention lambda^{(k+1)} = gamma * lambda^{(k)} + eta * |r|/||r||_inf over
         a fixed N_pool=128 training-IC pool.
      2. ``rad_resample``: genuine Wu et al. (CMAME 2023) stochastic importance
         resampling p(x,t) proportional to |r|^k / E[|r|^k] + c.
  - Part S15-B (Cross-Architecture Proof, PIWCEFNO1D, epochs=2000):
      1. ``fno_uniform``: uniform collocation weights.
      2. ``fno_signed_comp_energy``: mode-0-unweighted signed compressive + L_eng.
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_milestone2_burgers_gpu import (
    _agg,
    evaluate_model_regime,
    normalize_burgers_theta,
    update_ema,
)
from src.diagnostics import compute_qois, compute_top20_grad_mask, sample_periodic_initial_conditions, solve_classical_wce_burgers
from src.models import TransportAlignedPIWCEDeepONet
from src.models.wce_fno import PIWCEFNO1D
from src.training.burgers_energy_loss import (
    compute_burgers_wce_energy_loss,
    compute_rad_resample_weights,
    compute_spectral_derivatives,
    update_rba_weights,
)
from src.wce import MultiIndexSet, WickTripleProduct


def _eval_with_qois(
    model: torch.nn.Module,
    u0_test: torch.Tensor,
    u_ref: torch.Tensor,
    nu_val: float,
    sig_val: float,
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    idx_set: MultiIndexSet,
    is_fno: bool,
) -> Dict[str, float]:
    device = u0_test.device
    n_ic = u0_test.shape[0]
    nu_t = torch.full((n_ic,), nu_val, device=device)
    sig_t = torch.full((n_ic,), sig_val, device=device)
    theta = normalize_burgers_theta(nu_t, sig_t)
    feats = idx_set.features(device=device)
    orders = idx_set.orders.to(device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        if is_fno:
            u_nn = model(u0_test, theta, x_grid, t_grid, orders, sig_t)["u"]
        else:
            u_nn = model(u0_test, theta, x_grid, t_grid, feats, orders, sig_t, shift_t=None)["u"]
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_s = time.perf_counter() - t0

    var_nn = (u_nn[:, 1:] ** 2).sum(dim=1)
    var_ref = (u_ref[:, 1:] ** 2).sum(dim=1)
    e_mean = float(
        ((u_nn[:, 0] - u_ref[:, 0]).pow(2).sum(dim=(1, 2)).sqrt()
         / (u_ref[:, 0].pow(2).sum(dim=(1, 2)).sqrt() + 1e-12)).mean()
    )
    e_var = float(
        ((var_nn - var_ref).pow(2).sum(dim=(1, 2)).sqrt()
         / (var_ref.pow(2).sum(dim=(1, 2)).sqrt() + 1e-12)).mean()
    )
    norm_pred = u_nn[:, 1:].pow(2).sum(dim=(1, 2, 3)).sqrt()
    norm_ref = u_ref[:, 1:].pow(2).sum(dim=(1, 2, 3)).sqrt()
    b_norm = float(((norm_pred - norm_ref) / (norm_ref + 1e-12)).mean())

    dot_st = (u_nn[:, 1:] * u_ref[:, 1:]).sum(dim=(1, 2, 3))
    norm2_st = u_ref[:, 1:].pow(2).sum(dim=(1, 2, 3)) + 1e-12
    alpha_proj = dot_st / norm2_st
    orth_sq = (u_nn[:, 1:] - alpha_proj.view(-1, 1, 1, 1) * u_ref[:, 1:]).pow(2).sum(dim=(1, 2, 3))
    rad_sq = ((alpha_proj - 1.0) ** 2) * norm2_st
    rad_frac = float((rad_sq / (rad_sq + orth_sq + 1e-12)).mean())

    nx = x_grid.numel()
    dx = 1.0 / nx
    du_dx = (torch.roll(u_ref[:, 0], -1, dims=1) - torch.roll(u_ref[:, 0], 1, dims=1)) / (2.0 * dx)
    comp = torch.clamp(-du_dx, min=0.0)
    q80 = torch.quantile(comp.reshape(n_ic, -1), 0.80, dim=1, keepdim=True).reshape(n_ic, 1, 1)
    top20 = (comp >= q80).float()
    sq_var_err = (var_nn - var_ref) ** 2
    top20_share = float(((sq_var_err * top20).sum(dim=(1, 2)) / (sq_var_err.sum(dim=(1, 2)) + 1e-12)).mean())

    loc_mask = compute_top20_grad_mask(u_ref[:, 0])
    q_nn = compute_qois(u_nn, t_grid, loc_mask=loc_mask)
    q_ex = compute_qois(u_ref, t_grid, loc_mask=loc_mask)
    err_qst = float(((q_nn["Q_st"] - q_ex["Q_st"]).abs() / q_ex["Q_st"].abs().clamp_min(1e-12)).mean())
    err_qt = float(((q_nn["Q_T"] - q_ex["Q_T"]).abs() / q_ex["Q_T"].abs().clamp_min(1e-12)).mean())
    err_qloc = float(((q_nn["Q_loc"] - q_ex["Q_loc"]).abs() / q_ex["Q_loc"].abs().clamp_min(1e-12)).mean())

    return {
        "e_mean": e_mean,
        "e_var": e_var,
        "B_norm": b_norm,
        "rad_frac": rad_frac,
        "top20_comp_var_err_share": top20_share,
        "err_Q_st": err_qst,
        "err_Q_T": err_qt,
        "err_Q_loc": err_qloc,
        "infer_s": infer_s,
    }


def _train_deeponet_baseline(
    mode: str,
    seed: int,
    device: torch.device,
    nx: int,
    nt: int,
    kx: int,
    kt: int,
    p_ord: int,
    epochs: int,
    batch_size: int,
    hidden: tuple[int, ...],
    latent_r: int,
    latent_low: int,
    idx_set: MultiIndexSet,
    tp: WickTripleProduct,
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    n_pool: int = 128,
) -> tuple[torch.nn.Module, float]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    feats = idx_set.features(device=device)
    orders = idx_set.orders.to(device)
    model = TransportAlignedPIWCEDeepONet(
        branch_sensors=nx, param_dim=2, chaos_feat_dim=feats.shape[-1],
        branch_hidden_dims=hidden, trunk_hidden_dims=hidden,
        chaos_embed_dims=(latent_low, latent_low),
        latent_dim_r=latent_r, mean_latent_dim_r=latent_low, order1_latent_dim_r=latent_low,
        exact_mass_conservation=True,
    ).to(device)
    ema_model = copy.deepcopy(model).eval()
    opt = torch.optim.Adam(model.parameters(), lr=1.0e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=5.0e-5)
    gen = torch.Generator(device=device).manual_seed(seed * 100 + 1)

    if mode == "rba_stateful":
        u0_pool = sample_periodic_initial_conditions(n_pool, x_grid, generator=gen)
        nu_pool = torch.empty(n_pool, device=device).uniform_(0.02, 0.08, generator=gen)
        sig_pool = torch.empty(n_pool, device=device).uniform_(0.05, 0.20, generator=gen)
        lambda_pool = torch.ones((n_pool, nx, nt), device=device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for ep in range(epochs):
        if mode == "rba_stateful":
            idx_b = torch.randint(0, n_pool, (batch_size,), device=device, generator=gen)
            u0_b, nu_b, sig_b = u0_pool[idx_b], nu_pool[idx_b], sig_pool[idx_b]
            w_in = lambda_pool[idx_b]
            w_in = w_in / w_in.mean(dim=(1, 2), keepdim=True).clamp_min(1e-8)
            sch_name = "rba"
        elif mode == "rad_resample":
            u0_b = sample_periodic_initial_conditions(batch_size, x_grid, generator=gen)
            nu_b = torch.empty(batch_size, device=device).uniform_(0.02, 0.08, generator=gen)
            sig_b = torch.empty(batch_size, device=device).uniform_(0.05, 0.20, generator=gen)
            theta_b = normalize_burgers_theta(nu_b, sig_b)
            # First pass (no grad) to evaluate residual density for Wu et al. (2023) RAD resampling
            with torch.no_grad():
                u_pre = model(u0_b, theta_b, x_grid, t_grid, feats, orders, sig_b, shift_t=None)["u"]
                d_pre = compute_spectral_derivatives(u_pre, t_grid)
                r_pre = compute_burgers_wce_energy_loss(
                    u=u_pre, u_t=d_pre["u_t"], u_x=d_pre["u_x"], u_xx=d_pre["u_xx"],
                    u0_col=u0_b, nu=nu_b, sigma=sig_b, x_grid=x_grid, t_grid=t_grid,
                    index_set=idx_set, triple_product=tp, num_modes_kx=kx, num_modes_kt=kt,
                    active_order=p_ord, collocation_scheme="uniform", lambda_eng=0.0,
                    use_triangular_stopgrad=False, weight_mode0=False,
                )["res_sq_agg"]
                w_in = compute_rad_resample_weights(r_pre, k=1.0, c=1.0, generator=gen)
            sch_name = "precomputed"
        else:
            raise ValueError(f"Unknown mode: {mode}")

        theta_b = normalize_burgers_theta(nu_b, sig_b)
        pred = model(u0_b, theta_b, x_grid, t_grid, feats, orders, sig_b, shift_t=None)
        u = pred["u"]
        derivs = compute_spectral_derivatives(u, t_grid)
        losses = compute_burgers_wce_energy_loss(
            u=u, u_t=derivs["u_t"], u_x=derivs["u_x"], u_xx=derivs["u_xx"],
            u0_col=u0_b, nu=nu_b, sigma=sig_b, x_grid=x_grid, t_grid=t_grid,
            index_set=idx_set, triple_product=tp, num_modes_kx=kx, num_modes_kt=kt,
            active_order=p_ord, collocation_scheme=sch_name, c_comp=2.0,
            lambda_eng=0.0, lambda_ic=10.0, parseval_loss=True, causal_eps=1.0,
            order0_weight=10.0, order1_weight=2.0, order2_weight=1.0,
            use_triangular_stopgrad=True, weight_mode0=False, rba_weights=w_in,
        )
        if mode == "rba_stateful":
            new_state, _ = update_rba_weights(
                lambda_pool[idx_b], losses["res_sq_agg"], gamma=0.999, eta=0.01
            )
            lambda_pool[idx_b] = new_state

        opt.zero_grad()
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        update_ema(ema_model, model, decay=min(0.999, (1.0 + ep) / (10.0 + ep)))

    if device.type == "cuda":
        torch.cuda.synchronize()
    return ema_model, time.perf_counter() - t0


def _train_fno(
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
    idx_set: MultiIndexSet,
    tp: WickTripleProduct,
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    smoke: bool,
) -> tuple[torch.nn.Module, float, int]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    orders = idx_set.orders.to(device)
    model = PIWCEFNO1D(
        num_modes_j=idx_set.num_indices,
        modes_x=6 if smoke else 10,
        modes_t=4 if smoke else 6,
        width=20 if smoke else 28,
        n_layers=2 if smoke else 3,
        t_pad=4,
        exact_mass_conservation=True,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    ema_model = copy.deepcopy(model).eval()
    opt = torch.optim.Adam(model.parameters(), lr=2.0e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1.0e-4)
    gen = torch.Generator(device=device).manual_seed(seed * 100 + 1)
    lambda_eng = 0.5 if scheme == "signed_comp_energy" else 0.0

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for ep in range(epochs):
        u0_b = sample_periodic_initial_conditions(batch_size, x_grid, generator=gen)
        nu_b = torch.empty(batch_size, device=device).uniform_(0.02, 0.08, generator=gen)
        sig_b = torch.empty(batch_size, device=device).uniform_(0.05, 0.20, generator=gen)
        theta_b = normalize_burgers_theta(nu_b, sig_b)
        u = model(u0_b, theta_b, x_grid, t_grid, orders, sig_b)["u"]
        derivs = compute_spectral_derivatives(u, t_grid)
        losses = compute_burgers_wce_energy_loss(
            u=u, u_t=derivs["u_t"], u_x=derivs["u_x"], u_xx=derivs["u_xx"],
            u0_col=u0_b, nu=nu_b, sigma=sig_b, x_grid=x_grid, t_grid=t_grid,
            index_set=idx_set, triple_product=tp, num_modes_kx=kx, num_modes_kt=kt,
            active_order=p_ord, collocation_scheme=scheme, c_comp=2.0,
            lambda_eng=lambda_eng, lambda_ic=10.0, parseval_loss=True, causal_eps=1.0,
            order0_weight=10.0, order1_weight=2.0, order2_weight=1.0,
            use_triangular_stopgrad=True, weight_mode0=False,
        )
        opt.zero_grad()
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        update_ema(ema_model, model, decay=min(0.999, (1.0 + ep) / (10.0 + ep)))

    if device.type == "cuda":
        torch.cuda.synchronize()
    return ema_model, time.perf_counter() - t0, n_params


def main() -> None:
    parser = argparse.ArgumentParser(description="S15 Stateful RBA, RAD, and PI-WCE-FNO Burgers GPU Suite")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", type=str, default="results/s15_rba_fno_burgers")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if args.smoke else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[S15] device={device}, smoke={args.smoke}", flush=True)

    if args.smoke:
        nx, nt, kx, kt, p_ord = 32, 11, 2, 2, 2
        ep_don, ep_fno, bs, n_test, dt_wce = 4, 4, 4, 2, 5.0e-3
        seeds = [42]
        hidden, latent_r, latent_low = (32, 32), 32, 16
        n_pool = 16
    else:
        nx, nt, kx, kt, p_ord = 64, 32, 3, 5, 2
        ep_don, ep_fno, bs, n_test, dt_wce = 3000, 1500, 16, 12, 2.0e-3
        seeds = [42, 43, 44]
        hidden, latent_r, latent_low = (256, 256, 256), 256, 128
        n_pool = 128

    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)
    idx_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=p_ord)
    tp = WickTripleProduct(idx_set).to(device)
    gen_test = torch.Generator(device=device).manual_seed(2026)
    u0_test = sample_periodic_initial_conditions(n_test, x_grid, generator=gen_test)

    regimes = [("ID_nu0.04_sig0.15", 0.04, 0.15), ("OOD_nu0.02_sig0.20", 0.02, 0.20)]
    refs = {
        rname: solve_classical_wce_burgers(
            u0_test, nu=nu_v, sigma=sig_v, index_set=idx_set, triple_product=tp,
            kx=kx, kt=kt, dt=dt_wce, t_record=t_grid,
        )
        for rname, nu_v, sig_v in regimes
    }

    metric_keys = [
        "e_mean", "e_var", "B_norm", "rad_frac", "top20_comp_var_err_share",
        "err_Q_st", "err_Q_T", "err_Q_loc", "infer_s",
    ]

    # Part S15-A: Stateful EMA RBA & Stochastic RAD on DeepONet (Panel B, mode-0 unweighted)
    part_a: Dict[str, object] = {}
    for mode in ("rba_stateful", "rad_resample"):
        per_reg: Dict[str, List[Dict[str, float]]] = {r: [] for r, _, _ in regimes}
        tr_times = []
        for s in seeds:
            mdl, tr_s = _train_deeponet_baseline(
                mode=mode, seed=s, device=device, nx=nx, nt=nt, kx=kx, kt=kt, p_ord=p_ord,
                epochs=ep_don, batch_size=bs, hidden=hidden, latent_r=latent_r, latent_low=latent_low,
                idx_set=idx_set, tp=tp, x_grid=x_grid, t_grid=t_grid, n_pool=n_pool,
            )
            tr_times.append(tr_s)
            for rname, nu_v, sig_v in regimes:
                m = _eval_with_qois(mdl, u0_test, refs[rname], nu_v, sig_v, x_grid, t_grid, idx_set, is_fno=False)
                per_reg[rname].append({"seed": float(s), **m})
                print(
                    f"[S15-A {mode:14s} s{s} {rname[:3]}] t={tr_s:.1f}s "
                    f"em={m['e_mean']:.4f} ev={m['e_var']:.4f} B={m['B_norm']:+.4f} "
                    f"Qst={m['err_Q_st']:.4f} QT={m['err_Q_T']:.4f}",
                    flush=True,
                )
        part_a[mode] = {
            "train_s_mean": float(statistics.mean(tr_times)),
            "regimes": {
                rname: {"summary": {k: _agg(per_reg[rname], k) for k in metric_keys}, "runs": per_reg[rname]}
                for rname, _, _ in regimes
            },
        }

    # Part S15-B: Cross-Architecture PI-WCE-FNO (Uniform vs Signed Comp + Eng, mode-0 unweighted)
    part_b: Dict[str, object] = {}
    fno_params = 0
    for sc in ("uniform", "signed_comp_energy"):
        per_reg = {r: [] for r, _, _ in regimes}
        tr_times = []
        for s in seeds:
            mdl, tr_s, fno_params = _train_fno(
                scheme=sc, seed=s, device=device, nx=nx, nt=nt, kx=kx, kt=kt, p_ord=p_ord,
                epochs=ep_fno, batch_size=bs, idx_set=idx_set, tp=tp, x_grid=x_grid, t_grid=t_grid,
                smoke=args.smoke,
            )
            tr_times.append(tr_s)
            for rname, nu_v, sig_v in regimes:
                m = _eval_with_qois(mdl, u0_test, refs[rname], nu_v, sig_v, x_grid, t_grid, idx_set, is_fno=True)
                per_reg[rname].append({"seed": float(s), **m})
                print(
                    f"[S15-B FNO-{sc:18s} s{s} {rname[:3]}] p={fno_params} t={tr_s:.1f}s "
                    f"em={m['e_mean']:.4f} ev={m['e_var']:.4f} B={m['B_norm']:+.4f} "
                    f"Qst={m['err_Q_st']:.4f} QT={m['err_Q_T']:.4f}",
                    flush=True,
                )
        part_b[f"fno_{sc}"] = {
            "n_params": fno_params,
            "epochs": ep_fno,
            "train_s_mean": float(statistics.mean(tr_times)),
            "regimes": {
                rname: {"summary": {k: _agg(per_reg[rname], k) for k in metric_keys}, "runs": per_reg[rname]}
                for rname, _, _ in regimes
            },
        }

    summary = {
        "experiment": "S15 Stateful RBA, Stochastic RAD, and PI-WCE-FNO Burgers (v31)",
        "device": str(device),
        "smoke": args.smoke,
        "nx": nx, "nt": nt, "kx": kx, "kt": kt, "p_ord": p_ord, "J": idx_set.num_indices,
        "epochs_deeponet": ep_don, "epochs_fno": ep_fno, "seeds": seeds, "n_test": n_test,
        "n_pool_rba": n_pool, "fno_n_params": fno_params,
        "part_s15a_baselines": part_a,
        "part_s15b_fno": part_b,
    }
    out_json = out_dir / "summary_s15_rba_fno_burgers.json"
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[S15] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
