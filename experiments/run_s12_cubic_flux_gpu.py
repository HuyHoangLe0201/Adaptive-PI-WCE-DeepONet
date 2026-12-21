"""Milestone S12 (v30): 3rd SPDE Class — Stochastic Cubic-Flux Modified Burgers.

SPDE on periodic T_1 = [0, 1], t in [0, 1]:
    du + d_x(u^3 / 3) dt = nu u_{xx} dt + sigma u dW_{K_x}.

Unlike quadratic Burgers where -d_x F'(u_bar) = -d_x u_bar, cubic flux has
F'(u_bar) = u_bar^2 and -d_x F'(u_bar) = -2 u_bar d_x u_bar, reversing sign on
negative lobes (u_bar < 0).

Parts:
  - S12-A: 5-scheme x 3-seed GPU ablation (uniform, naive_slope_sat, unsigned_flux_sat,
           prop1_unbounded, prop1_sat_energy) vs matched WCE (3,2), ref WCE (5,2),
           and 4000-sample Ito MC, including positive- vs negative-lobe variance error.
  - S12-B: Theorem 1 3-way hybrid DWR audit (clean shells (3,2)->(5,2), (3,1)->(3,2),
           and trained 3-seed surrogates uniform & prop1_sat_energy vs (5,2)).
  - S12-C: Convective cubic closure enrichment C_{2,2} -> C_{2,3} -> C_{2,4} vs
           4000-sample Ito MC at high noise (nu=0.02, sigma=0.35, 8 unseen ICs).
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

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.diagnostics.dwr_cubic_flux import (
    _cubic_flux_spectral_ops,
    apply_dealias_half,
    compute_top20_grad_mask,
    estimate_3way_dwr_cubic_flux,
    solve_classical_wce_cubic_flux,
    solve_mc_cubic_flux,
)
from src.diagnostics.dwr_wce import compute_qois
from src.models.transport_aligned_deeponet import TransportAlignedPIWCEDeepONet
from src.training.burgers_energy_loss import compute_spectral_derivatives
from src.training.cubic_flux_loss import (
    compute_cubic_flux_wce_loss,
    sample_sign_changing_periodic_ics,
)
from src.wce.enriched_cubic import EnrichedCubicContraction
from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import WickTripleProduct


@torch.no_grad()
def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.mul_(decay).add_(p, alpha=1.0 - decay)


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _agg(runs: List[Dict[str, float]], key: str) -> Dict[str, float]:
    vals = [float(r[key]) for r in runs if key in r and math.isfinite(float(r[key]))]
    if not vals:
        return {"mean": float("nan"), "std": float("nan")}
    return {
        "mean": float(statistics.mean(vals)),
        "std": 0.0 if len(vals) <= 1 else float(statistics.stdev(vals)),
    }


def _normalize_theta(
    nu: torch.Tensor,
    sigma: torch.Tensor,
    nu_range: tuple[float, float] = (0.015, 0.05),
    sig_range: tuple[float, float] = (0.05, 0.20),
) -> torch.Tensor:
    nm = 0.5 * (nu_range[0] + nu_range[1])
    nh = 0.5 * (nu_range[1] - nu_range[0])
    sm = 0.5 * (sig_range[0] + sig_range[1])
    sh = 0.5 * (sig_range[1] - sig_range[0])
    return torch.stack([(nu - nm) / nh, (sigma - sm) / sh], dim=-1)


def _build_model(
    cfg: Dict[str, object], chaos_feat_dim: int, device: torch.device, smoke: bool
) -> TransportAlignedPIWCEDeepONet:
    mcfg = cfg["model"]  # type: ignore[index]
    nx = 32 if smoke else int(mcfg["branch_sensors"])  # type: ignore[index]
    bh = (32, 32) if smoke else tuple(int(v) for v in mcfg["branch_hidden_dims"])  # type: ignore[index]
    th = (32, 32) if smoke else tuple(int(v) for v in mcfg["trunk_hidden_dims"])  # type: ignore[index]
    ce = (16, 16) if smoke else tuple(int(v) for v in mcfg["chaos_embed_dims"])  # type: ignore[index]
    r = 32 if smoke else int(mcfg["latent_dim_r"])  # type: ignore[index]
    r0 = 16 if smoke else int(mcfg["mean_latent_dim_r"])  # type: ignore[index]
    r1 = 16 if smoke else int(mcfg["order1_latent_dim_r"])  # type: ignore[index]
    return TransportAlignedPIWCEDeepONet(
        branch_sensors=nx,
        param_dim=2,
        chaos_feat_dim=chaos_feat_dim,
        branch_hidden_dims=bh,
        trunk_hidden_dims=th,
        chaos_embed_dims=ce,
        latent_dim_r=r,
        mean_latent_dim_r=r0,
        order1_latent_dim_r=r1,
        exact_mass_conservation=True,
    ).to(device)


def _eval_fields_and_lobes(
    u_pred: torch.Tensor,
    u_ref: torch.Tensor,
    t_grid: torch.Tensor,
    loc_mask: torch.Tensor,
) -> Dict[str, float]:
    um_p, um_r = u_pred[:, 0], u_ref[:, 0]
    v_p = (u_pred[:, 1:] ** 2).sum(dim=1)
    v_r = (u_ref[:, 1:] ** 2).sum(dim=1)

    e_mean = float(((um_p - um_r).flatten(1).norm(dim=1) / um_r.flatten(1).norm(dim=1).clamp_min(1e-12)).mean().item())
    e_var = float(((v_p - v_r).flatten(1).norm(dim=1) / v_r.flatten(1).norm(dim=1).clamp_min(1e-12)).mean().item())
    n_p = u_pred[:, 1:].flatten(1).norm(dim=1)
    n_r = u_ref[:, 1:].flatten(1).norm(dim=1)
    b_norm = float(((n_p - n_r) / n_r.clamp_min(1e-12)).mean().item())

    # Radial error fraction (defined when mode counts match)
    if u_pred.shape[1] == u_ref.shape[1]:
        ust_p = u_pred[:, 1:].flatten(1)
        ust_r = u_ref[:, 1:].flatten(1)
        rho = (ust_p * ust_r).sum(dim=1, keepdim=True) / (ust_r.pow(2).sum(dim=1, keepdim=True).clamp_min(1e-12))
        rad_num = ((rho - 1.0) * ust_r).pow(2).sum(dim=1)
        tot_den = (ust_p - ust_r).pow(2).sum(dim=1).clamp_min(1e-12)
        f_rad = float((rad_num / tot_den).mean().item())
    else:
        f_rad = float("nan")

    # Positive-lobe vs negative-lobe relative variance error (partitioned by u_bar sign)
    pos_m = (um_r > 0.05).to(v_r.dtype)
    neg_m = (um_r < -0.05).to(v_r.dtype)
    pos_num = ((v_p - v_r) * pos_m).flatten(1).norm(dim=1)
    pos_den = (v_r * pos_m).flatten(1).norm(dim=1).clamp_min(1e-12)
    neg_num = ((v_p - v_r) * neg_m).flatten(1).norm(dim=1)
    neg_den = (v_r * neg_m).flatten(1).norm(dim=1).clamp_min(1e-12)
    e_var_pos = float((pos_num / pos_den).mean().item())
    e_var_neg = float((neg_num / neg_den).mean().item())

    q_p = compute_qois(u_pred, t_grid, loc_mask=loc_mask)
    q_r = compute_qois(u_ref, t_grid, loc_mask=loc_mask)
    err_qst = float(((q_p["Q_st"] - q_r["Q_st"]).abs() / q_r["Q_st"].abs().clamp_min(1e-12)).mean().item())
    err_qt = float(((q_p["Q_T"] - q_r["Q_T"]).abs() / q_r["Q_T"].abs().clamp_min(1e-12)).mean().item())
    err_qloc = float(((q_p["Q_loc"] - q_r["Q_loc"]).abs() / q_r["Q_loc"].abs().clamp_min(1e-12)).mean().item())
    return {
        "e_mean": e_mean,
        "e_var": e_var,
        "e_var_pos_lobe": e_var_pos,
        "e_var_neg_lobe": e_var_neg,
        "B_norm": b_norm,
        "f_rad": f_rad,
        "err_Q_st": err_qst,
        "err_Q_T": err_qt,
        "err_Q_loc": err_qloc,
    }


def _eval_vs_mc(
    u_pred: torch.Tensor,
    mc_list: List[Dict[str, torch.Tensor]],
    t_grid: torch.Tensor,
    loc_mask: torch.Tensor,
) -> Dict[str, float]:
    q_p = compute_qois(u_pred, t_grid, loc_mask=loc_mask)
    e_mean_l, e_var_l, eqst_l, eqt_l, eqloc_l = [], [], [], [], []
    for i, mc in enumerate(mc_list):
        um_p = u_pred[i, 0]
        v_p = (u_pred[i, 1:] ** 2).sum(dim=0)
        um_m = mc["mean"]
        v_m = mc["var"]
        e_mean_l.append(float(((um_p - um_m).norm() / um_m.norm().clamp_min(1e-12)).item()))
        e_var_l.append(float(((v_p - v_m).norm() / v_m.norm().clamp_min(1e-12)).item()))
        eqst_l.append(float((abs(q_p["Q_st"][i].item() - mc["Q_st"].item()) / max(abs(mc["Q_st"].item()), 1e-12))))
        eqt_l.append(float((abs(q_p["Q_T"][i].item() - mc["Q_T"].item()) / max(abs(mc["Q_T"].item()), 1e-12))))
        eqloc_l.append(float((abs(q_p["Q_loc"][i].item() - mc["Q_loc"].item()) / max(abs(mc["Q_loc"].item()), 1e-12))))
    return {
        "e_mean_mc": float(np.mean(e_mean_l)),
        "e_var_mc": float(np.mean(e_var_l)),
        "err_Q_st_mc": float(np.mean(eqst_l)),
        "err_Q_T_mc": float(np.mean(eqt_l)),
        "err_Q_loc_mc": float(np.mean(eqloc_l)),
    }


def _solve_batched_wce(
    u0_all: torch.Tensor,
    nu: float,
    sigma: float,
    idx_set: MultiIndexSet,
    tp: WickTripleProduct | None,
    ec: EnrichedCubicContraction | None,
    closure_q: int,
    kx: int,
    kt: int,
    dt: float,
    t_rec: torch.Tensor,
    chunk: int = 4,
) -> torch.Tensor:
    outs = []
    for s in range(0, u0_all.shape[0], chunk):
        outs.append(
            solve_classical_wce_cubic_flux(
                u0_all[s : s + chunk],
                nu=nu, sigma=sigma, index_set=idx_set,
                triple_product=tp, enriched_cubic=ec, closure_q=closure_q,
                kx=kx, kt=kt, dt=dt, t_record=t_rec,
            )
        )
    return torch.cat(outs, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="S12 Cubic-Flux Modified Burgers GPU Suite")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", type=str, default="results/s12_cubic_flux")
    parser.add_argument("--config", type=str, default="configs/burgers_adaptive.yaml")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    with Path(args.config).open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    device = torch.device("cpu" if args.smoke else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[S12] device={device}, smoke={args.smoke}, out_dir={out_dir}", flush=True)

    if args.smoke:
        nx, nt, kx, kt_act, kt_ref = 32, 17, 2, 2, 3
        epochs, bs_train, bs_wce, n_ic, n_ic_c = 4, 2, 2, 2, 2
        dt_wce, n_mc, mc_chunk = 5.0e-3, 128, 64
        seeds = [42]
        schemes = ["uniform", "naive_slope_sat", "prop1_sat_energy"]
    else:
        nx, nt, kx, kt_act, kt_ref = 64, 32, 3, 3, 5
        epochs, bs_train, bs_wce, n_ic, n_ic_c = 3000, 16, 4, 12, 8
        dt_wce, n_mc, mc_chunk = 1.0e-3, 4000, 1000
        seeds = [42, 43, 44]
        schemes = ["uniform", "naive_slope_sat", "unsigned_flux_sat", "prop1_unbounded", "prop1_sat_energy"]

    nu_range = (0.015, 0.05)
    sig_range = (0.05, 0.20)
    regimes = [
        ("Int_nu0.030_sig0.15", 0.030, 0.15),
        ("Bnd_nu0.015_sig0.20", 0.015, 0.20),
    ]

    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)
    x_cpu = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    u0_test = sample_sign_changing_periodic_ics(n_ic, x_cpu, generator=torch.Generator().manual_seed(3031)).to(device)
    u0_c = sample_sign_changing_periodic_ics(n_ic_c, x_cpu, generator=torch.Generator().manual_seed(4041)).to(device)

    idx_act = MultiIndexSet(num_modes_k=kx * kt_act, max_order_p=2)
    tri_act = WickTripleProduct(idx_act).to(device)
    idx_p1 = MultiIndexSet(num_modes_k=kx * kt_act, max_order_p=1)
    tri_p1 = WickTripleProduct(idx_p1).to(device)
    idx_ref = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=2)
    tri_ref = WickTripleProduct(idx_ref).to(device)
    feats_act = idx_act.features(device=device)
    orders_act = idx_act.orders.to(device)

    # Precompute Classical WCE & 4000-MC truth
    wce_act: Dict[str, torch.Tensor] = {}
    wce_p1: Dict[str, torch.Tensor] = {}
    wce_ref: Dict[str, torch.Tensor] = {}
    mc_truth: Dict[str, List[Dict[str, torch.Tensor]]] = {}
    loc_masks: Dict[str, torch.Tensor] = {}
    truth_checks: Dict[str, Dict[str, float]] = {}

    for rname, nu_v, sig_v in regimes:
        t0 = time.perf_counter()
        ua = _solve_batched_wce(u0_test, nu_v, sig_v, idx_act, tri_act, None, 2, kx, kt_act, dt_wce, t_grid, bs_wce)
        up1 = _solve_batched_wce(u0_test, nu_v, sig_v, idx_p1, tri_p1, None, 2, kx, kt_act, dt_wce, t_grid, bs_wce)
        ur = _solve_batched_wce(u0_test, nu_v, sig_v, idx_ref, tri_ref, None, 2, kx, kt_ref, dt_wce, t_grid, bs_wce)
        t_wce = time.perf_counter() - t0
        lm = compute_top20_grad_mask(ur[:, 0])
        wce_act[rname], wce_p1[rname], wce_ref[rname], loc_masks[rname] = ua, up1, ur, lm

        mc_list = []
        for i in range(n_ic):
            mc_list.append(
                solve_mc_cubic_flux(
                    u0_test[i], nu=nu_v, sigma=sig_v, n_mc=n_mc, kx=kx,
                    dt=dt_wce, seed=5000 + i, t_record=t_grid, batch_chunk=mc_chunk,
                    loc_mask=lm[i],
                )
            )
        mc_truth[rname] = mc_list
        v_mc_act = _eval_vs_mc(ua, mc_list, t_grid, lm)
        v_mc_ref = _eval_vs_mc(ur, mc_list, t_grid, lm)
        truth_checks[rname] = {
            "wce_solve_s": float(t_wce),
            "wce_act_vs_mc": v_mc_act,
            "wce_ref_vs_mc": v_mc_ref,
        }
        print(
            f"[S12 Truth {rname}] wce_s={t_wce:.2f} | WCE({kt_act},2) vs MC: "
            f"e_mean={v_mc_act['e_mean_mc']:.4f} e_var={v_mc_act['e_var_mc']:.4f} Q_T={v_mc_act['err_Q_T_mc']:.4f} | "
            f"WCE({kt_ref},2) vs MC: e_var={v_mc_ref['e_var_mc']:.4f} Q_T={v_mc_ref['err_Q_T_mc']:.4f}",
            flush=True,
        )

    # ===== Part S12-A: 5-Scheme x 3-Seed GPU Ablation =====
    save_ckpts_for = {"uniform", "naive_slope_sat", "prop1_sat_energy"}
    results_a: Dict[str, object] = {"seeds": seeds, "schemes": {}}
    saved_models: Dict[tuple[str, int], torch.nn.Module] = {}

    for scheme in schemes:
        per_seed: Dict[str, List[Dict[str, float]]] = {rname: [] for rname, _, _ in regimes}
        train_times: List[float] = []
        lambda_eng = 0.5 if scheme == "prop1_sat_energy" else 0.0

        for seed in seeds:
            _set_seed(seed)
            gen_tr = torch.Generator(device=device).manual_seed(seed * 100 + 1)
            model = _build_model(cfg, feats_act.shape[-1], device, smoke=args.smoke)
            ema_model = copy.deepcopy(model)
            opt = torch.optim.Adam(model.parameters(), lr=1.0e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=5.0e-5)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for ep in range(epochs):
                model.train()
                opt.zero_grad(set_to_none=True)
                u0_b = sample_sign_changing_periodic_ics(bs_train, x_grid, generator=gen_tr)
                nu_b = nu_range[0] + (nu_range[1] - nu_range[0]) * torch.rand(bs_train, device=device, generator=gen_tr)
                sig_b = sig_range[0] + (sig_range[1] - sig_range[0]) * torch.rand(bs_train, device=device, generator=gen_tr)
                th_b = _normalize_theta(nu_b, sig_b, nu_range, sig_range)

                out_m = model(u0_b, th_b, x_grid, t_grid, feats_act, orders_act, sig_b, shift_t=None)
                u_p = out_m["u"]
                derivs = compute_spectral_derivatives(u_p, t_grid)
                loss_d = compute_cubic_flux_wce_loss(
                    u=u_p, u_t=derivs["u_t"], u_x=derivs["u_x"], u_xx=derivs["u_xx"],
                    u0_col=u0_b, nu=nu_b, sigma=sig_b, x_grid=x_grid, t_grid=t_grid,
                    index_set=idx_act, triple_product=tri_act,
                    num_modes_kx=kx, num_modes_kt=kt_act, active_order=2,
                    collocation_scheme=scheme, c_comp=2.0, lambda_eng=lambda_eng,
                    lambda_ic=10.0, parseval_loss=True, causal_eps=1.0,
                    order0_weight=10.0, order1_weight=2.0, order2_weight=1.0,
                    use_triangular_stopgrad=True, weight_mode0=False, dealias_half=True,
                )
                loss_d["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                ema_decay = min(0.999, (1.0 + ep) / (10.0 + ep))
                _update_ema(ema_model, model, ema_decay)

            if device.type == "cuda":
                torch.cuda.synchronize()
            tr_s = time.perf_counter() - t0
            train_times.append(tr_s)
            ema_model.eval()

            if scheme in save_ckpts_for:
                saved_models[(scheme, seed)] = ema_model
                if not args.smoke:
                    torch.save(ema_model.state_dict(), ckpt_dir / f"cubic_{scheme}_seed{seed}.pt")

            for rname, nu_v, sig_v in regimes:
                nu_t = torch.full((n_ic,), nu_v, device=device)
                sig_t = torch.full((n_ic,), sig_v, device=device)
                th_t = _normalize_theta(nu_t, sig_t, nu_range, sig_range)
                with torch.no_grad():
                    u_hat = ema_model(u0_test, th_t, x_grid, t_grid, feats_act, orders_act, sig_t, shift_t=None)["u"]
                m_act = _eval_fields_and_lobes(u_hat, wce_act[rname], t_grid, loc_masks[rname])
                m_ref = _eval_fields_and_lobes(u_hat, wce_ref[rname], t_grid, loc_masks[rname])
                m_mc = _eval_vs_mc(u_hat, mc_truth[rname], t_grid, loc_masks[rname])
                row = {
                    "seed": float(seed),
                    "train_s": float(tr_s),
                    **m_act,
                    "e_var_vs_ref": m_ref["e_var"],
                    "err_Q_st_vs_ref": m_ref["err_Q_st"],
                    "err_Q_T_vs_ref": m_ref["err_Q_T"],
                    **m_mc,
                }
                per_seed[rname].append(row)
                print(
                    f"[S12-A {scheme:22s} s{seed} {rname[:3]}] t={tr_s:.1f}s "
                    f"em={row['e_mean']:.4f} ev={row['e_var']:.4f} "
                    f"(pos={row['e_var_pos_lobe']:.4f} neg={row['e_var_neg_lobe']:.4f}) "
                    f"B={row['B_norm']:+.4f} frad={row['f_rad']:.4f} "
                    f"QT_mc={row['err_Q_T_mc']:.4f}",
                    flush=True,
                )

        agg_keys = [
            "e_mean", "e_var", "e_var_pos_lobe", "e_var_neg_lobe", "B_norm", "f_rad",
            "err_Q_st", "err_Q_T", "err_Q_loc", "e_var_vs_ref", "err_Q_st_vs_ref",
            "err_Q_T_vs_ref", "e_mean_mc", "e_var_mc", "err_Q_st_mc", "err_Q_T_mc", "err_Q_loc_mc",
        ]
        results_a["schemes"][scheme] = {  # type: ignore[index]
            "train_s_mean": float(statistics.mean(train_times)),
            "regimes": {
                rname: {
                    "per_seed": per_seed[rname],
                    "summary": {k: _agg(per_seed[rname], k) for k in agg_keys},
                }
                for rname, _, _ in regimes
            },
        }

    # Save physical-space field snapshot for Representative Bnd IC 0 (seed 42)
    bnd_name, bnd_nu, bnd_sig = regimes[1]
    nu_t = torch.full((n_ic,), bnd_nu, device=device)
    sig_t = torch.full((n_ic,), bnd_sig, device=device)
    th_t = _normalize_theta(nu_t, sig_t, nu_range, sig_range)
    with torch.no_grad():
        u_naive_bnd = saved_models[("naive_slope_sat", seeds[0])](
            u0_test[:1], th_t[:1], x_grid, t_grid, feats_act, orders_act, sig_t[:1], shift_t=None
        )["u"][0]
        u_prop1_bnd = saved_models[("prop1_sat_energy", seeds[0])](
            u0_test[:1], th_t[:1], x_grid, t_grid, feats_act, orders_act, sig_t[:1], shift_t=None
        )["u"][0]
    u_bar_bnd = wce_act[bnd_name][0, 0]
    dx_bar = compute_spectral_derivatives(wce_act[bnd_name][:1, :1], t_grid)["u_x"][0, 0]
    np.savez_compressed(
        out_dir / "fields_s12_cubic_flux.npz",
        x=x_grid.cpu().numpy(),
        t=t_grid.cpu().numpy(),
        u_bar=u_bar_bnd.cpu().numpy(),
        prop1_pump=torch.clamp(-2.0 * u_bar_bnd * dx_bar, min=0.0).cpu().numpy(),
        naive_slope=torch.clamp(-dx_bar, min=0.0).cpu().numpy(),
        var_ref=(wce_act[bnd_name][0, 1:] ** 2).sum(dim=0).cpu().numpy(),
        var_naive=(u_naive_bnd[1:] ** 2).sum(dim=0).cpu().numpy(),
        var_prop1=(u_prop1_bnd[1:] ** 2).sum(dim=0).cpu().numpy(),
    )

    # ===== Part S12-B: Theorem 1 3-Way Hybrid DWR (Clean Shells + 3-Seed Surrogates) =====
    results_b: Dict[str, object] = {"clean_shells": {}, "trained_surrogates": {}}
    for rname, nu_v, sig_v in regimes:
        lm = loc_masks[rname]
        results_b["clean_shells"][rname] = {"Kt_shell": {}, "P_shell": {}}  # type: ignore[index]
        for qname in ("Q_st", "Q_T", "Q_loc"):
            # (3,2) -> (5,2) Kt shell
            dq_kt = float((compute_qois(wce_ref[rname], t_grid, lm)[qname] - compute_qois(wce_act[rname], t_grid, lm)[qname]).mean().item())
            dwr_chunks = []
            ws = []
            for s in range(0, n_ic, bs_wce):
                sl = slice(s, s + bs_wce)
                dwr_chunks.append(
                    estimate_3way_dwr_cubic_flux(
                        u_act=wce_act[rname][sl], res_act=None, u0_col=u0_test[sl],
                        idx_act=idx_act, idx_ref=idx_ref, kx=kx, kt_act=kt_act, kt_ref=kt_ref, p_act=2,
                        t_rec=t_grid, nu=nu_v, sigma=sig_v, qname=qname, loc_mask=lm[sl],
                        dt=dt_wce, triple_act=tri_act, triple_ref=tri_ref,
                    )
                )
                ws.append(min(bs_wce, n_ic - s))
            eta_dir = float(np.average([float(d["eta_total_direct"]) for d in dwr_chunks], weights=ws))
            eta_net = float(np.average([float(d["eta_total_net"]) for d in dwr_chunks], weights=ws))
            results_b["clean_shells"][rname]["Kt_shell"][qname] = {  # type: ignore[index]
                "dQ_true": dq_kt,
                "eta_dir": eta_dir,
                "eta_net": eta_net,
                "I_dir": eta_dir / dq_kt if abs(dq_kt) > 1e-12 else float("nan"),
                "I_fb": eta_net / dq_kt if abs(dq_kt) > 1e-12 else float("nan"),
            }

            # (3,1) -> (3,2) P shell
            dq_p = float((compute_qois(wce_act[rname], t_grid, lm)[qname] - compute_qois(wce_p1[rname], t_grid, lm)[qname]).mean().item())
            dwr_p_chunks = []
            for s in range(0, n_ic, bs_wce):
                sl = slice(s, s + bs_wce)
                dwr_p_chunks.append(
                    estimate_3way_dwr_cubic_flux(
                        u_act=wce_p1[rname][sl], res_act=None, u0_col=u0_test[sl],
                        idx_act=idx_p1, idx_ref=idx_act, kx=kx, kt_act=kt_act, kt_ref=kt_act, p_act=1,
                        t_rec=t_grid, nu=nu_v, sigma=sig_v, qname=qname, loc_mask=lm[sl],
                        dt=dt_wce, triple_act=tri_p1, triple_ref=tri_act,
                    )
                )
            eta_p_dir = float(np.average([float(d["eta_total_direct"]) for d in dwr_p_chunks], weights=ws))
            eta_p_net = float(np.average([float(d["eta_total_net"]) for d in dwr_p_chunks], weights=ws))
            results_b["clean_shells"][rname]["P_shell"][qname] = {  # type: ignore[index]
                "dQ_true": dq_p,
                "eta_dir": eta_p_dir,
                "eta_net": eta_p_net,
                "I_dir": eta_p_dir / dq_p if abs(dq_p) > 1e-12 else float("nan"),
                "I_fb": eta_p_net / dq_p if abs(dq_p) > 1e-12 else float("nan"),
            }
            print(
                f"[S12-B Clean {rname[:3]} {qname:5s}] Kt: I_dir={eta_dir/max(abs(dq_kt),1e-12)*np.sign(dq_kt):.3f} I_fb={eta_net/dq_kt if abs(dq_kt)>1e-12 else float('nan'):.3f} | "
                f"P: I_dir={eta_p_dir/dq_p if abs(dq_p)>1e-12 else float('nan'):.3f} I_fb={eta_p_net/dq_p if abs(dq_p)>1e-12 else float('nan'):.3f}",
                flush=True,
            )

    # Trained surrogate DWR audit across ALL seeds for uniform & prop1_sat_energy
    for scheme in ("uniform", "prop1_sat_energy"):
        results_b["trained_surrogates"][scheme] = {}  # type: ignore[index]
        for rname, nu_v, sig_v in regimes:
            lm = loc_masks[rname]
            nu_t = torch.full((n_ic,), nu_v, device=device)
            sig_t = torch.full((n_ic,), sig_v, device=device)
            th_t = _normalize_theta(nu_t, sig_t, nu_range, sig_range)
            q_ex = compute_qois(wce_act[rname], t_grid, lm)
            q_ref = compute_qois(wce_ref[rname], t_grid, lm)
            rows_q: Dict[str, List[Dict[str, float]]] = {q: [] for q in ("Q_st", "Q_T", "Q_loc")}
            for seed in seeds:
                mdl = saved_models[(scheme, seed)]
                with torch.no_grad():
                    u_hat = mdl(u0_test, th_t, x_grid, t_grid, feats_act, orders_act, sig_t, shift_t=None)["u"]
                derivs = compute_spectral_derivatives(u_hat, t_grid)
                res_act = compute_cubic_flux_wce_loss(
                    u=u_hat, u_t=derivs["u_t"], u_x=derivs["u_x"], u_xx=derivs["u_xx"],
                    u0_col=u0_test, nu=nu_t, sigma=sig_t, x_grid=x_grid, t_grid=t_grid,
                    index_set=idx_act, triple_product=tri_act,
                    num_modes_kx=kx, num_modes_kt=kt_act, active_order=2,
                    collocation_scheme="uniform", lambda_eng=0.0, use_triangular_stopgrad=False,
                    dealias_half=True,
                )["residual"]
                q_hat = compute_qois(u_hat, t_grid, lm)
                for qname in ("Q_st", "Q_T", "Q_loc"):
                    dq_nn_ic = q_ex[qname] - q_hat[qname]
                    dq_kt_true = float((q_ref[qname] - q_ex[qname]).mean().item())
                    dwr_c = []
                    eta_nn1_ic_l, eta_nn2_ic_l = [], []
                    ws = []
                    for s in range(0, n_ic, bs_wce):
                        sl = slice(s, s + bs_wce)
                        dc = estimate_3way_dwr_cubic_flux(
                            u_act=u_hat[sl], res_act=res_act[sl], u0_col=u0_test[sl],
                            idx_act=idx_act, idx_ref=idx_ref, kx=kx, kt_act=kt_act, kt_ref=kt_ref, p_act=2,
                            t_rec=t_grid, nu=nu_v, sigma=sig_v, qname=qname, loc_mask=lm[sl],
                            dt=dt_wce, triple_act=tri_act, triple_ref=tri_ref,
                        )
                        dwr_c.append(dc)
                        eta_nn1_ic_l.append(dc["eta_NN_adj_ic"])
                        eta_nn2_ic_l.append(dc["eta_NN_net_ic"])
                        ws.append(min(bs_wce, n_ic - s))
                    eta_nn1 = float(np.average([float(d["eta_NN_adj"]) for d in dwr_c], weights=ws))
                    eta_nn2 = float(np.average([float(d["eta_NN_net"]) for d in dwr_c], weights=ws))
                    eta_kt = float(np.average([float(d["eta_Kt_net"]) for d in dwr_c], weights=ws))
                    rho_lin = float(np.average([float(d["rho_lin"]) for d in dwr_c], weights=ws))
                    dq_nn_m = float(dq_nn_ic.mean().item())
                    e2_arr = torch.cat(eta_nn2_ic_l).cpu().numpy()
                    dq_arr = dq_nn_ic.cpu().numpy()
                    valid = np.abs(dq_arr) > 1e-10
                    med_abs_i2 = float(np.median(np.abs(e2_arr[valid]) / np.abs(dq_arr[valid]))) if valid.any() else float("nan")
                    sign_ag = float(np.mean(np.sign(e2_arr[valid]) == np.sign(dq_arr[valid]))) if valid.any() else float("nan")
                    true_axis = "NN" if abs(dq_nn_m) >= abs(dq_kt_true) else "Kt"
                    pred1 = "NN" if abs(eta_nn1) >= abs(eta_kt) else "Kt"
                    pred2 = "NN" if abs(eta_nn2) >= abs(eta_kt) else "Kt"
                    rows_q[qname].append({
                        "seed": float(seed),
                        "dQ_NN_true": dq_nn_m,
                        "dQ_Kt_true": dq_kt_true,
                        "eta_NN_1": eta_nn1,
                        "eta_NN_2": eta_nn2,
                        "eta_Kt_net": eta_kt,
                        "rho_lin": rho_lin,
                        "I_NN_1": eta_nn1 / dq_nn_m if abs(dq_nn_m) > 1e-12 else float("nan"),
                        "I_NN_2": eta_nn2 / dq_nn_m if abs(dq_nn_m) > 1e-12 else float("nan"),
                        "I_Kt": eta_kt / dq_kt_true if abs(dq_kt_true) > 1e-12 else float("nan"),
                        "med_abs_I_NN_2": med_abs_i2,
                        "sign_agree_ic": sign_ag,
                        "axis_ok_1": 1.0 if pred1 == true_axis else 0.0,
                        "axis_ok_2": 1.0 if pred2 == true_axis else 0.0,
                    })
                    print(
                        f"[S12-B Sur {scheme[:5]} s{seed} {rname[:3]} {qname:5s}] "
                        f"I_NN1={rows_q[qname][-1]['I_NN_1']:.3f} I_NN2={rows_q[qname][-1]['I_NN_2']:.3f} "
                        f"med|I2|={med_abs_i2:.3f} I_Kt={rows_q[qname][-1]['I_Kt']:.3f} ax={pred2}/{true_axis}",
                        flush=True,
                    )
            results_b["trained_surrogates"][scheme][rname] = {  # type: ignore[index]
                q: {
                    "per_seed": rows_q[q],
                    "summary": {k: _agg(rows_q[q], k) for k in ("I_NN_1", "I_NN_2", "med_abs_I_NN_2", "I_Kt", "rho_lin", "sign_agree_ic", "axis_ok_1", "axis_ok_2")},
                }
                for q in ("Q_st", "Q_T", "Q_loc")
            }

    # ===== Part S12-C: Convective Cubic Closure Enrichment C_{2,2} -> C_{2,3} -> C_{2,4} =====
    nu_c, sig_c = 0.020, 0.35
    ec_act = EnrichedCubicContraction(idx_act).to(device)
    t_last = t_grid[-1:]
    c_sols = {}
    c_times = {}
    for q_ord in (2, 3, 4):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        c_sols[q_ord] = _solve_batched_wce(
            u0_c, nu_c, sig_c, idx_act, tri_act, ec_act, q_ord, kx, kt_act, dt_wce, t_grid, bs_wce
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        c_times[q_ord] = time.perf_counter() - t0

    lm_c = compute_top20_grad_mask(c_sols[4][:, 0])
    mc_c = [
        solve_mc_cubic_flux(
            u0_c[i], nu=nu_c, sigma=sig_c, n_mc=n_mc, kx=kx, dt=dt_wce,
            seed=7000 + i, t_record=t_grid, batch_chunk=mc_chunk, loc_mask=lm_c[i],
        )
        for i in range(n_ic_c)
    ]
    results_c: Dict[str, object] = {"nu": nu_c, "sigma": sig_c, "n_ic": n_ic_c, "closures": {}}
    for q_ord in (2, 3, 4):
        sol = c_sols[q_ord]
        um_p, um_r = sol[:, 0], c_sols[4][:, 0]
        v_p = (sol[:, 1:] ** 2).sum(dim=1)
        v_r = (c_sols[4][:, 1:] ** 2).sum(dim=1)
        em_4 = float(((um_p - um_r).flatten(1).norm(dim=1) / um_r.flatten(1).norm(dim=1).clamp_min(1e-12)).mean().item())
        ev_4 = float(((v_p - v_r).flatten(1).norm(dim=1) / v_r.flatten(1).norm(dim=1).clamp_min(1e-12)).mean().item())
        qt_p = compute_qois(sol, t_grid, lm_c)["Q_T"]
        qt_4 = compute_qois(c_sols[4], t_grid, lm_c)["Q_T"]
        eqt_4 = float(((qt_p - qt_4).abs() / qt_4.abs().clamp_min(1e-12)).mean().item())
        dp_flat = sol.permute(0, 3, 1, 2).reshape(-1, idx_act.num_indices, nx)
        dp_mean = float(ec_act.closure_indicator_dp(dp_flat, q_order=q_ord).mean().item()) if q_ord < 4 else 0.0
        vmc = _eval_vs_mc(sol, mc_c, t_grid, lm_c)
        results_c["closures"][f"C_2_{q_ord}"] = {  # type: ignore[index]
            "solve_s": float(c_times[q_ord]),
            "D_2_q_mean": dp_mean,
            "e_mean_vs_C24": em_4,
            "e_var_vs_C24": ev_4,
            "err_Q_T_vs_C24": eqt_4,
            **vmc,
        }
        print(
            f"[S12-C C_2_{q_ord}] t={c_times[q_ord]:.2f}s D={dp_mean:.3e} "
            f"e_var_vs_C24={ev_4:.3e} QT_vs_C24={eqt_4:.3e} QT_vs_MC={vmc['err_Q_T_mc']:.4f}",
            flush=True,
        )

    summary = {
        "spde": "du + d_x(u^3 / 3) dt = nu u_xx dt + sigma u dW_Kx",
        "device": str(device),
        "smoke": args.smoke,
        "nx": nx,
        "nt": nt,
        "kx": kx,
        "kt_act": kt_act,
        "kt_ref": kt_ref,
        "dt_wce": dt_wce,
        "n_mc": n_mc,
        "n_ic": n_ic,
        "truth_checks": truth_checks,
        "part_s12a_ablation": results_a,
        "part_s12b_dwr": results_b,
        "part_s12c_closure": results_c,
    }
    out_json = out_dir / "summary_s12_cubic_flux.json"
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[S12] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
