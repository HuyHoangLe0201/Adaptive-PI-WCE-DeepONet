"""Milestone S20 (v32): Unified Single-Session 3-Seed Burgers Benchmarks + Capacity-Matched FNO.

Eliminates ALL cross-session stitching and baseline handicaps flagged in v31:
  - Part S20-A (TransportAlignedPIWCEDeepONet, 2.08M params, 3 seeds {42,43,44}, ONE session):
      1. uniform
      2. rba_fair: stateful EMA RBA with large IC pool (n_pool=2048, gamma=0.98, eta=0.02)
         so e_mean does NOT collapse from pool starvation!
      3. rad_resample: Wu et al. (CMAME 2023) stochastic importance resampling
      4. sapinn: McClenny & Braga-Neto (JCP 2023) learnable positive residual weights
      5. unsigned_grad
      6. signed_comp (c=2.0, mode-0 unweighted)
      7. signed_comp_energy (c=2.0, lambda_eng=0.5, mode-0 unweighted)
  - Part S20-B (Capacity-Matched PIWCEFNO1D, width=68, modes_x=12, modes_t=6, 2.04M params):
      1. fno_uniform
      2. fno_signed_comp
      3. fno_signed_comp_energy
Logs ALL metrics (e_mean, e_var, B_norm, rad_frac, top20, err_Q_st, err_Q_T, err_Q_loc, train_s)
for both Int and Bnd across all 3 seeds (zero cherry-picking!).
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
    normalize_burgers_theta,
    update_ema,
)
from experiments.run_s15_rba_fno_burgers_gpu import _eval_with_qois
from src.diagnostics import sample_periodic_initial_conditions, solve_classical_wce_burgers
from src.models import TransportAlignedPIWCEDeepONet
from src.models.wce_fno import PIWCEFNO1D
from src.training.burgers_energy_loss import (
    compute_burgers_wce_energy_loss,
    compute_rad_resample_weights,
    compute_sapinn_positive_weights,
    compute_spectral_derivatives,
    init_sapinn_weights,
    sapinn_ascent_step,
    update_rba_weights,
)
from src.wce import MultiIndexSet, WickTripleProduct


def _train_don_scheme(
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
    n_pool: int = 2048,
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

    lambda_eng = 0.5 if mode == "signed_comp_energy" else 0.0
    if mode == "rba_fair":
        u0_pool = sample_periodic_initial_conditions(n_pool, x_grid, generator=gen)
        nu_pool = torch.empty(n_pool, device=device).uniform_(0.02, 0.08, generator=gen)
        sig_pool = torch.empty(n_pool, device=device).uniform_(0.05, 0.20, generator=gen)
        lambda_pool = torch.ones((n_pool, nx, nt), device=device)
    elif mode == "sapinn":
        raw_sa = init_sapinn_weights(num_modes=1, n_x=nx, n_t=nt, device=device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for ep in range(epochs):
        if mode == "rba_fair":
            idx_b = torch.randint(0, n_pool, (batch_size,), device=device, generator=gen)
            u0_b, nu_b, sig_b = u0_pool[idx_b], nu_pool[idx_b], sig_pool[idx_b]
            w_in = lambda_pool[idx_b]
            w_in = w_in / w_in.mean(dim=(1, 2), keepdim=True).clamp_min(1e-8)
            sch_name = "precomputed"
        else:
            u0_b = sample_periodic_initial_conditions(batch_size, x_grid, generator=gen)
            nu_b = torch.empty(batch_size, device=device).uniform_(0.02, 0.08, generator=gen)
            sig_b = torch.empty(batch_size, device=device).uniform_(0.05, 0.20, generator=gen)
            if mode == "rad_resample":
                theta_b = normalize_burgers_theta(nu_b, sig_b)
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
            elif mode == "sapinn":
                w_sa = compute_sapinn_positive_weights(raw_sa, max_ratio=6.0)
                w_in = w_sa[:, 0].expand(batch_size, nx, nt)
                sch_name = "precomputed"
            else:
                w_in = None
                sch_name = mode

        theta_b = normalize_burgers_theta(nu_b, sig_b)
        u = model(u0_b, theta_b, x_grid, t_grid, feats, orders, sig_b, shift_t=None)["u"]
        derivs = compute_spectral_derivatives(u, t_grid)
        losses = compute_burgers_wce_energy_loss(
            u=u, u_t=derivs["u_t"], u_x=derivs["u_x"], u_xx=derivs["u_xx"],
            u0_col=u0_b, nu=nu_b, sigma=sig_b, x_grid=x_grid, t_grid=t_grid,
            index_set=idx_set, triple_product=tp, num_modes_kx=kx, num_modes_kt=kt,
            active_order=p_ord, collocation_scheme=sch_name, c_comp=2.0,
            lambda_eng=lambda_eng, lambda_ic=10.0, parseval_loss=True, causal_eps=1.0,
            order0_weight=10.0, order1_weight=2.0, order2_weight=1.0,
            use_triangular_stopgrad=True, weight_mode0=False,
            rba_weights=(w_in.detach() if mode in ("rba_fair", "rad_resample", "sapinn") else None),
            triple_chunk_size=16384,
        )
        total_loss = losses["total"]
        if mode == "sapinn":
            # Exact SA-PINN gradient-ascent update on learnable mask raw_sa (isolated from model grads)
            w_sa_pos = compute_sapinn_positive_weights(raw_sa, max_ratio=6.0)
            sa_pen = (losses["res_sq_agg"].unsqueeze(1) * w_sa_pos).mean()
            raw_sa.grad = torch.autograd.grad(sa_pen, raw_sa)[0].detach()

        if mode == "rba_fair":
            new_state, _ = update_rba_weights(
                lambda_pool[idx_b], losses["res_sq_agg"], gamma=0.98, eta=0.02
            )
            lambda_pool[idx_b] = new_state

        opt.zero_grad()
        total_loss.backward()
        if mode == "sapinn":
            sapinn_ascent_step(raw_sa, lr_sa=5.0e-2, raw_clip=3.0)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        update_ema(ema_model, model, decay=min(0.999, (1.0 + ep) / (10.0 + ep)))

    if device.type == "cuda":
        torch.cuda.synchronize()
    return ema_model, time.perf_counter() - t0


def _train_fno_cap_matched(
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
        modes_x=6 if smoke else 12,
        modes_t=4 if smoke else 6,
        width=20 if smoke else 68,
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
            triple_chunk_size=16384,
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
    parser = argparse.ArgumentParser(description="S20 Unified Single-Session Burgers + Capacity-Matched FNO")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", type=str, default="results/s20_burgers_unified_fno")
    parser.add_argument("--epochs-don", type=int, default=2000)
    parser.add_argument("--epochs-fno", type=int, default=2000)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if args.smoke else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[S20] device={device}, smoke={args.smoke}", flush=True)

    if args.smoke:
        nx, nt, kx, kt, p_ord = 32, 11, 2, 2, 2
        ep_don, ep_fno, bs, n_test, dt_wce = 3, 3, 4, 2, 5.0e-3
        seeds = [42]
        hidden, latent_r, latent_low = (32, 32), 32, 16
        n_pool = 32
    else:
        nx, nt, kx, kt, p_ord = 64, 32, 3, 5, 2
        ep_don, ep_fno, bs, n_test, dt_wce = args.epochs_don, args.epochs_fno, 16, 12, 2.0e-3
        seeds = [42, 43, 44]
        hidden, latent_r, latent_low = (256, 256, 256), 256, 128
        n_pool = 2048

    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)
    idx_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=p_ord)
    tp = WickTripleProduct(idx_set).to(device)
    u0_test = sample_periodic_initial_conditions(
        n_test, x_grid, generator=torch.Generator(device=device).manual_seed(2026)
    )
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

    don_schemes = [
        "uniform", "rba_fair", "rad_resample", "sapinn",
        "unsigned_grad", "signed_comp", "signed_comp_energy",
    ]
    part_a: Dict[str, object] = {}
    don_params = 0
    for mode in don_schemes:
        per_reg: Dict[str, List[Dict[str, float]]] = {r: [] for r, _, _ in regimes}
        tr_times = []
        for s in seeds:
            mdl, tr_s = _train_don_scheme(
                mode=mode, seed=s, device=device, nx=nx, nt=nt, kx=kx, kt=kt, p_ord=p_ord,
                epochs=ep_don, batch_size=bs, hidden=hidden, latent_r=latent_r, latent_low=latent_low,
                idx_set=idx_set, tp=tp, x_grid=x_grid, t_grid=t_grid, n_pool=n_pool,
            )
            don_params = sum(p.numel() for p in mdl.parameters())
            tr_times.append(tr_s)
            for rname, nu_v, sig_v in regimes:
                m = _eval_with_qois(mdl, u0_test, refs[rname], nu_v, sig_v, x_grid, t_grid, idx_set, is_fno=False)
                per_reg[rname].append({"seed": float(s), **m})
                print(
                    f"[S20-A DON-{mode:18s} s{s} {rname[:3]}] t={tr_s:.1f}s "
                    f"em={m['e_mean']:.4f} ev={m['e_var']:.4f} B={m['B_norm']:+.4f} "
                    f"Qst={m['err_Q_st']:.4f} QT={m['err_Q_T']:.4f} Qloc={m['err_Q_loc']:.4f}",
                    flush=True,
                )
        part_a[mode] = {
            "n_params": don_params,
            "epochs": ep_don,
            "train_s_mean": float(statistics.mean(tr_times)),
            "regimes": {
                rname: {"summary": {k: _agg(per_reg[rname], k) for k in metric_keys}, "runs": per_reg[rname]}
                for rname, _, _ in regimes
            },
        }

    part_b: Dict[str, object] = {}
    fno_params = 0
    for sc in ("uniform", "signed_comp", "signed_comp_energy"):
        per_reg = {r: [] for r, _, _ in regimes}
        tr_times = []
        for s in seeds:
            mdl, tr_s, fno_params = _train_fno_cap_matched(
                scheme=sc, seed=s, device=device, nx=nx, nt=nt, kx=kx, kt=kt, p_ord=p_ord,
                epochs=ep_fno, batch_size=bs, idx_set=idx_set, tp=tp, x_grid=x_grid, t_grid=t_grid,
                smoke=args.smoke,
            )
            tr_times.append(tr_s)
            for rname, nu_v, sig_v in regimes:
                m = _eval_with_qois(mdl, u0_test, refs[rname], nu_v, sig_v, x_grid, t_grid, idx_set, is_fno=True)
                per_reg[rname].append({"seed": float(s), **m})
                print(
                    f"[S20-B FNO-{sc:18s} s{s} {rname[:3]}] p={fno_params} t={tr_s:.1f}s "
                    f"em={m['e_mean']:.4f} ev={m['e_var']:.4f} B={m['B_norm']:+.4f} "
                    f"Qst={m['err_Q_st']:.4f} QT={m['err_Q_T']:.4f} Qloc={m['err_Q_loc']:.4f}",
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
        "experiment": "S20 Unified Single-Session Burgers (Fair RBA/RAD/SA-PINN + Capacity-Matched FNO, v32)",
        "device": str(device), "smoke": args.smoke,
        "nx": nx, "nt": nt, "kx": kx, "kt": kt, "p_ord": p_ord, "J": idx_set.num_indices,
        "epochs_deeponet": ep_don, "epochs_fno": ep_fno, "seeds": seeds, "n_test": n_test,
        "n_pool_rba": n_pool, "don_n_params": don_params, "fno_n_params": fno_params,
        "part_s20a_deeponet": part_a,
        "part_s20b_fno_cap_matched": part_b,
    }
    out_json = out_dir / "summary_s20_burgers_unified_fno.json"
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[S20] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
