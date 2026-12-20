"""Milestone S8 (v20): Activity-Gated Compressive Weighting GPU Benchmark.

Evaluates the parameter-free Proposition-1 compressive Peclet activity gate
  Pe_comp(a, t) = 0.5 * max_x (-div F'(u_0))_+ / (nu * (2*pi/L)^2),
  c_eff(a, t)   = c * Pe_comp^2 / (1 + Pe_comp^2),
paired with per-(a, t) unit-mean spatial normalization and L_eng:
  - Part S8-A: 1D Periodic Stochastic Burgers T = 2.0 (3 seeds: 42, 43, 44),
    identical setup to S7-B (Int: nu=0.05, sig=0.10; Bnd: nu=0.02, sig=0.20),
    evaluated against matched (5, 2) Classical WCE and 4000-sample Ito MC.
  - Part S8-B: 2D Periodic Stochastic Burgers T = 1.0 (3 seeds: 42, 43, 44),
    identical setup to S6-A / Table 3 (Int: nu=0.04, sig=0.15; Bnd: nu=0.02, sig=0.20),
    evaluated against matched (3, 3, 1) Classical 2D WCE.

Also records time-resolved Pe_comp(t) and c_eff(t)/c profiles from both the
classical base flow and the seed-42 trained surrogate for Figure 6.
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
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.diagnostics import sample_periodic_initial_conditions
from src.diagnostics.dwr_wce import (
    compute_qois,
    compute_top20_grad_mask,
    solve_classical_wce_burgers,
    solve_mc_burgers,
)
from src.models.burgers_2d_wce import (
    SeparableWCE2DDeepONet,
    compute_2d_burgers_loss,
    eval_2d_spacetime_basis,
    sample_2d_burgers_ics,
    solve_classical_wce_burgers_2d,
    spectral_derivatives_2d,
)
from src.models.transport_aligned_deeponet import TransportAlignedPIWCEDeepONet
from src.training.burgers_energy_loss import (
    compute_burgers_wce_energy_loss,
    compute_compressive_peclet_gate,
    compute_ic_viscous_peclet_gate,
    compute_spectral_derivatives,
)
from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import WickTripleProduct


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.mul_(decay).add_(p, alpha=1.0 - decay)


def _load_yaml(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _norm_burgers_theta(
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


def _agg(runs: List[Dict[str, float]], key: str) -> Dict[str, float]:
    vals = [r[key] for r in runs]
    return {
        "mean": float(statistics.mean(vals)),
        "std": 0.0 if len(vals) <= 1 else float(statistics.stdev(vals)),
    }


def _build_1d_model(
    cfg: Dict[str, object],
    chaos_feat_dim: int,
    device: torch.device,
    smoke: bool,
) -> TransportAlignedPIWCEDeepONet:
    mcfg = cfg["model"]  # type: ignore[index]
    nx = 32 if smoke else int(mcfg["branch_sensors"])  # type: ignore[index]
    hidden = (32, 32) if smoke else tuple(int(v) for v in mcfg["branch_hidden_dims"])  # type: ignore[index]
    trunk_hidden = (32, 32) if smoke else tuple(int(v) for v in mcfg["trunk_hidden_dims"])  # type: ignore[index]
    latent_r = 32 if smoke else int(mcfg["latent_dim_r"])  # type: ignore[index]
    latent_low = 16 if smoke else int(mcfg["order1_latent_dim_r"])  # type: ignore[index]
    mean_low = 16 if smoke else int(mcfg["mean_latent_dim_r"])  # type: ignore[index]
    chaos_emb = (16, 16) if smoke else tuple(int(v) for v in mcfg["chaos_embed_dims"])  # type: ignore[index]
    return TransportAlignedPIWCEDeepONet(
        branch_sensors=nx,
        param_dim=2,
        chaos_feat_dim=chaos_feat_dim,
        branch_hidden_dims=hidden,
        trunk_hidden_dims=trunk_hidden,
        chaos_embed_dims=chaos_emb,
        latent_dim_r=latent_r,
        mean_latent_dim_r=mean_low,
        order1_latent_dim_r=latent_low,
        exact_mass_conservation=True,
    ).to(device)


def _eval_1d_slice_vs_mc(
    u_mean_pred: torch.Tensor,
    u_var_pred: torch.Tensor,
    mc_mean: torch.Tensor,
    mc_var: torch.Tensor,
    t_slice: torch.Tensor,
) -> Dict[str, float]:
    e_mean = float(
        (
            (u_mean_pred - mc_mean).pow(2).sum(dim=(1, 2)).sqrt()
            / (mc_mean.pow(2).sum(dim=(1, 2)).sqrt() + 1e-12)
        )
        .mean()
        .item()
    )
    e_var = float(
        (
            (u_var_pred - mc_var).pow(2).sum(dim=(1, 2)).sqrt()
            / (mc_var.pow(2).sum(dim=(1, 2)).sqrt() + 1e-12)
        )
        .mean()
        .item()
    )
    q_st_p = torch.trapezoid(u_var_pred.mean(dim=1), t_slice, dim=-1)
    q_st_m = torch.trapezoid(mc_var.mean(dim=1), t_slice, dim=-1)
    q_t_p = u_var_pred[..., -1].mean(dim=1)
    q_t_m = mc_var[..., -1].mean(dim=1)
    err_qst = float(((q_st_p - q_st_m).abs() / (q_st_m.abs() + 1e-12)).mean().item())
    err_qt = float(((q_t_p - q_t_m).abs() / (q_t_m.abs() + 1e-12)).mean().item())
    b_norm = float(
        (
            (u_var_pred.pow(2).sum(dim=(1, 2)).sqrt() - mc_var.pow(2).sum(dim=(1, 2)).sqrt())
            / (mc_var.pow(2).sum(dim=(1, 2)).sqrt() + 1e-12)
        )
        .mean()
        .item()
    )
    return {
        "e_mean": e_mean,
        "e_var": e_var,
        "err_Q_st": err_qst,
        "err_Q_T": err_qt,
        "B_var_norm": b_norm,
    }


def _eval_1d_model_metrics(
    u_nn: torch.Tensor,
    u_ref: torch.Tensor,
    mc_mean: torch.Tensor,
    mc_var: torch.Tensor,
    t_grid: torch.Tensor,
    loc_mask: torch.Tensor,
) -> Dict[str, float]:
    var_nn = (u_nn[:, 1:] ** 2).sum(dim=1)
    var_ref = (u_ref[:, 1:] ** 2).sum(dim=1)

    e_mean = float(
        (
            (u_nn[:, 0] - u_ref[:, 0]).pow(2).sum(dim=(1, 2)).sqrt()
            / (u_ref[:, 0].pow(2).sum(dim=(1, 2)).sqrt() + 1e-12)
        )
        .mean()
        .item()
    )
    e_var = float(
        (
            (var_nn - var_ref).pow(2).sum(dim=(1, 2)).sqrt()
            / (var_ref.pow(2).sum(dim=(1, 2)).sqrt() + 1e-12)
        )
        .mean()
        .item()
    )
    norm_p = u_nn[:, 1:].pow(2).sum(dim=(1, 2, 3)).sqrt()
    norm_r = u_ref[:, 1:].pow(2).sum(dim=(1, 2, 3)).sqrt()
    b_norm = float(((norm_p - norm_r) / (norm_r + 1e-12)).mean().item())

    q_nn = compute_qois(u_nn, t_grid, loc_mask)
    q_ref = compute_qois(u_ref, t_grid, loc_mask)
    err_qst = float(((q_nn["Q_st"] - q_ref["Q_st"]).abs() / (q_ref["Q_st"].abs() + 1e-12)).mean().item())
    err_qt = float(((q_nn["Q_T"] - q_ref["Q_T"]).abs() / (q_ref["Q_T"].abs() + 1e-12)).mean().item())
    err_qloc = float(((q_nn["Q_loc"] - q_ref["Q_loc"]).abs() / (q_ref["Q_loc"].abs() + 1e-12)).mean().item())

    mc_m = _eval_1d_slice_vs_mc(u_nn[:, 0], var_nn, mc_mean, mc_var, t_grid)
    return {
        "e_mean_vs_wce": e_mean,
        "e_var_vs_wce": e_var,
        "B_norm_vs_wce": b_norm,
        "err_Q_st_vs_wce": err_qst,
        "err_Q_T_vs_wce": err_qt,
        "err_Q_loc_vs_wce": err_qloc,
        "e_mean_vs_mc": mc_m["e_mean"],
        "e_var_vs_mc": mc_m["e_var"],
        "err_Q_st_vs_mc": mc_m["err_Q_st"],
        "err_Q_T_vs_mc": mc_m["err_Q_T"],
    }


def _eval_2d_metrics(
    u_pred: torch.Tensor,
    u_ref: torch.Tensor,
    t_grid: torch.Tensor,
) -> Dict[str, float]:
    e_mean = float((u_pred[:, 0] - u_ref[:, 0]).norm() / (u_ref[:, 0].norm() + 1.0e-12))
    v_pred = (u_pred[:, 1:] ** 2).sum(dim=1)
    v_ref = (u_ref[:, 1:] ** 2).sum(dim=1)
    e_var = float((v_pred - v_ref).norm() / (v_ref.norm() + 1.0e-12))
    vp_int = torch.trapezoid(v_pred.mean(dim=(1, 2)), t_grid, dim=-1)
    vr_int = torch.trapezoid(v_ref.mean(dim=(1, 2)), t_grid, dim=-1)
    b_norm = float(((vp_int - vr_int).mean() / (vr_int.mean() + 1.0e-12)).item())
    err_qst = float(((vp_int - vr_int).abs().mean() / (vr_int.abs().mean() + 1.0e-12)).item())
    vt_p = v_pred[..., -1].mean(dim=(1, 2))
    vt_r = v_ref[..., -1].mean(dim=(1, 2))
    err_qt = float(((vt_p - vt_r).abs().mean() / (vt_r.abs().mean() + 1.0e-12)).item())
    return {
        "e_mean": e_mean,
        "e_var": e_var,
        "B_norm": b_norm,
        "rel_err_Q_st": err_qst,
        "rel_err_Q_T": err_qt,
    }


def run_part_s8a_burgers_1d_t2(
    cfg_b: Dict[str, object],
    device: torch.device,
    smoke: bool,
    scheme: str = "ic_peclet_gated_comp_energy",
) -> Dict[str, object]:
    """1D Burgers T = 2.0 activity-gated benchmark (exact S7-B protocol)."""
    t_max = 2.0
    if smoke:
        nx, nt, kx, kt_low = 32, 33, 2, 3
        dt = 1.0e-2
        n_test, n_mc = 2, 64
        epochs, bs, col_t = 4, 2, 16
        seeds = [42]
    else:
        nx, nt, kx, kt_low = 64, 64, 3, 5
        dt = 2.0e-3
        n_test, n_mc = 4, 4000
        epochs, bs, col_t = 2000, 16, 48
        seeds = [42, 43, 44]

    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, t_max, nt, device=device)
    t_norm = t_grid / t_max
    t_col = torch.linspace(0.0, t_max, col_t, device=device)
    t_col_norm = t_col / t_max

    gen_cpu = torch.Generator(device="cpu").manual_seed(2026)
    u0_test = sample_periodic_initial_conditions(
        n_test, torch.linspace(0.0, 1.0, nx + 1)[:-1], num_harmonics=3, generator=gen_cpu
    ).to(device)
    regimes = [("Int_nu0.05_sig0.10", 0.05, 0.10), ("Bnd_nu0.02_sig0.20", 0.02, 0.20)]

    idx_low = MultiIndexSet(num_modes_k=kx * kt_low, max_order_p=2)
    tri_low = WickTripleProduct(idx_low).to(device)

    mc_refs: Dict[str, Dict[str, torch.Tensor]] = {}
    wce_low_refs: Dict[str, torch.Tensor] = {}
    loc_masks: Dict[str, torch.Tensor] = {}
    gate_profiles_classical: Dict[str, Dict[str, List[float]]] = {}
    gate_profiles_ic_viscous: Dict[str, Dict[str, List[float]]] = {}

    for rname, nu_v, sig_v in regimes:
        t0 = time.perf_counter()
        mc_means, mc_vars = [], []
        for ic_i in range(n_test):
            mc = solve_mc_burgers(
                u0_test[ic_i], nu=nu_v, sigma=sig_v, n_mc=n_mc, kx=kx,
                dt=dt, t_max=t_max, seed=8100 + ic_i * 17, t_record=t_grid,
                batch_chunk=min(1000, n_mc),
            )
            mc_means.append(mc["u_mean"])
            mc_vars.append(mc["u_var"])
        mc_refs[rname] = {"mean": torch.stack(mc_means, dim=0), "var": torch.stack(mc_vars, dim=0)}
        t_mc = time.perf_counter() - t0

        t0 = time.perf_counter()
        u_low = solve_classical_wce_burgers(
            u0_test, nu=nu_v, sigma=sig_v, index_set=idx_low, triple_product=tri_low,
            kx=kx, kt=kt_low, dt=dt, t_max=t_max, t_record=t_grid,
        )
        t_wlow = time.perf_counter() - t0
        if not torch.isfinite(u_low).all():
            raise RuntimeError(f"Non-finite T=2.0 WCE solution in {rname}")
        wce_low_refs[rname] = u_low
        loc_masks[rname] = compute_top20_grad_mask(u_low[:, 0])

        ux_cl = compute_spectral_derivatives(u_low[:, :1], t_grid)["u_x"][:, 0]
        nu_t = torch.full((n_test,), nu_v, device=device)
        pe_cl, c_cl = compute_compressive_peclet_gate(ux_cl, nu=nu_t, c_comp=2.0, spatial_dims=(1,))
        gate_profiles_classical[rname] = {
            "t_grid": [float(v) for v in t_grid.cpu().tolist()],
            "pe_comp_mean": [float(v) for v in pe_cl.mean(dim=0).cpu().tolist()],
            "gate_ratio_mean": [float(v) for v in (c_cl / 2.0).mean(dim=0).cpu().tolist()],
        }
        pe_ic, c_ic = compute_ic_viscous_peclet_gate(
            ux_cl[..., 0], nu=nu_t, t_grid=t_grid, c_comp=2.0, spatial_dims=(1,)
        )
        gate_profiles_ic_viscous[rname] = {
            "t_grid": [float(v) for v in t_grid.cpu().tolist()],
            "pe_visc_mean": [float(v) for v in pe_ic.mean(dim=0).cpu().tolist()],
            "gate_ratio_mean": [float(v) for v in (c_ic / 2.0).mean(dim=0).cpu().tolist()],
        }
        print(
            f"[S8A Ref {rname[:3]}] mc={t_mc:.1f}s wce={t_wlow:.1f}s "
            f"gate_ic(t=0->T)={gate_profiles_ic_viscous[rname]['gate_ratio_mean'][0]:.3f}"
            f"->{gate_profiles_ic_viscous[rname]['gate_ratio_mean'][-1]:.3f}",
            flush=True,
        )

    feats = idx_low.features(device=device)
    orders = idx_low.orders.to(device)
    tcfg = cfg_b["training"]  # type: ignore[index]
    nu_lo, nu_hi = 0.02, 0.08
    sig_lo, sig_hi = 0.05, 0.20

    sc = scheme
    lambda_eng = 0.5 if sc.endswith("_energy") else 0.0
    per_reg: Dict[str, List[Dict[str, float]]] = {r[0]: [] for r in regimes}
    tr_times: List[float] = []
    gate_profiles_surr_s42: Dict[str, Dict[str, List[float]]] = {}

    for s in seeds:
        torch.manual_seed(s)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(s)
        mdl = _build_1d_model(cfg_b, chaos_feat_dim=feats.shape[-1], device=device, smoke=smoke)
        ema_mdl = copy.deepcopy(mdl).eval()
        opt = torch.optim.Adam(mdl.parameters(), lr=float(tcfg["learning_rate"]))  # type: ignore[index]
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=5.0e-5)
        gen_ic = torch.Generator(device=device).manual_seed(s * 100 + 1)
        gen_p = torch.Generator(device=device).manual_seed(s * 100 + 2)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for ep in range(epochs):
            u0_b = sample_periodic_initial_conditions(bs, x_grid, num_harmonics=3, generator=gen_ic)
            nu_b = torch.empty(bs, device=device).uniform_(nu_lo, nu_hi, generator=gen_p)
            sig_b = torch.empty(bs, device=device).uniform_(sig_lo, sig_hi, generator=gen_p)
            theta_b = _norm_burgers_theta(nu_b, sig_b)

            out = mdl(u0_b, theta_b, x_grid, t_col_norm, feats, orders, sig_b, shift_t=None)
            u_p = out["u"]
            derivs = compute_spectral_derivatives(u_p, t_col)
            losses = compute_burgers_wce_energy_loss(
                u=u_p, u_t=derivs["u_t"], u_x=derivs["u_x"], u_xx=derivs["u_xx"],
                u0_col=u0_b, nu=nu_b, sigma=sig_b, x_grid=x_grid, t_grid=t_col,
                index_set=idx_low, triple_product=tri_low,
                num_modes_kx=kx, num_modes_kt=kt_low, active_order=2,
                collocation_scheme=sc, c_comp=2.0, lambda_eng=lambda_eng,
                lambda_ic=float(tcfg["lambda_ic"]), t_max=t_max,  # type: ignore[index]
                parseval_loss=bool(tcfg["parseval_loss"]),  # type: ignore[index]
                causal_eps=float(tcfg["causal_eps"]),  # type: ignore[index]
                order0_weight=float(tcfg["order0_weight"]),  # type: ignore[index]
                order1_weight=float(tcfg["order1_weight"]),  # type: ignore[index]
                order2_weight=float(tcfg["order2_weight"]),  # type: ignore[index]
                weight_mode0=False,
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
            theta_t = _norm_burgers_theta(nu_t, sig_t)
            with torch.no_grad():
                u_hat = ema_mdl(u0_test, theta_t, x_grid, t_norm, feats, orders, sig_t, shift_t=None)["u"]
            metrics = _eval_1d_model_metrics(
                u_hat, wce_low_refs[rname],
                mc_refs[rname]["mean"], mc_refs[rname]["var"],
                t_grid, loc_masks[rname],
            )
            per_reg[rname].append({"seed": s, **metrics})
            if s == seeds[0]:
                ux_s = compute_spectral_derivatives(u_hat[:, :1], t_grid)["u_x"][:, 0]
                pe_s, c_s = compute_compressive_peclet_gate(ux_s, nu=nu_t, c_comp=2.0, spatial_dims=(1,))
                gate_profiles_surr_s42[rname] = {
                    "t_grid": [float(v) for v in t_grid.cpu().tolist()],
                    "pe_comp_mean": [float(v) for v in pe_s.mean(dim=0).cpu().tolist()],
                    "gate_ratio_mean": [float(v) for v in (c_s / 2.0).mean(dim=0).cpu().tolist()],
                }

    mkeys = (
        "e_mean_vs_wce", "e_var_vs_wce", "B_norm_vs_wce",
        "err_Q_st_vs_wce", "err_Q_T_vs_wce", "err_Q_loc_vs_wce",
        "e_mean_vs_mc", "e_var_vs_mc", "err_Q_st_vs_mc", "err_Q_T_vs_mc",
    )
    sc_out: Dict[str, object] = {"train_s_mean": float(statistics.mean(tr_times)), "regimes": {}}
    for rname, _, _ in regimes:
        agg = {k: _agg(per_reg[rname], k) for k in mkeys}
        sc_out["regimes"][rname] = {"summary": agg, "runs": per_reg[rname]}  # type: ignore[index]
        print(
            f"[S8A {sc} | {rname[:3]}] e_mean={agg['e_mean_vs_wce']['mean']:.4f} "
            f"e_var(WCE/MC)={agg['e_var_vs_wce']['mean']:.4f}/{agg['e_var_vs_mc']['mean']:.4f} "
            f"B={agg['B_norm_vs_wce']['mean']:+.4f} Qst={agg['err_Q_st_vs_wce']['mean']:.4f} "
            f"QT(WCE/MC)={agg['err_Q_T_vs_wce']['mean']:.4f}/{agg['err_Q_T_vs_mc']['mean']:.4f} "
            f"Qloc={agg['err_Q_loc_vs_wce']['mean']:.4f} tr={sc_out['train_s_mean']:.1f}s",
            flush=True,
        )

    return {
        "t_max": t_max, "nx": nx, "nt": nt, "kx": kx, "kt_low": kt_low,
        "j_low": idx_low.num_indices, "dt": dt, "n_test": n_test, "n_mc": n_mc,
        "epochs": epochs, "seeds": seeds,
        "gate_profiles_classical": gate_profiles_classical,
        "gate_profiles_ic_viscous": gate_profiles_ic_viscous,
        "gate_profiles_surr_seed42": gate_profiles_surr_s42,
        "schemes": {sc: sc_out},
    }


def run_part_s8b_burgers_2d(
    device: torch.device,
    smoke: bool,
    scheme: str = "ic_peclet_gated_comp_energy",
) -> Dict[str, object]:
    """2D Burgers T = 1.0 activity-gated benchmark (exact S6-A / Table 3 protocol)."""
    if smoke:
        nx, ny, nt, kx, kt = 12, 12, 9, 3, 2
        epochs, bs, n_test, dt_wce = 4, 2, 2, 1.0e-2
        seeds = [42]
        latent_dim, hdims = 16, (32, 32)
    else:
        nx, ny, nt, kx, kt = 24, 24, 21, 3, 3
        epochs, bs, n_test, dt_wce = 1500, 8, 8, 5.0e-3
        seeds = [42, 43, 44]
        latent_dim, hdims = 48, (96, 96)

    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    y_grid = torch.linspace(0.0, 1.0, ny + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)
    psi_all = eval_2d_spacetime_basis(x_grid, y_grid, t_grid, kx=kx, kt=kt)
    c_feats = torch.tensor(
        [[ix / float(max(kx, 1)), it / float(max(kt, 1))] for ix in range(kx) for it in range(kt)],
        device=device, dtype=torch.float32,
    )

    u0_test, coeffs_test = sample_2d_burgers_ics(
        n_test, x_grid, y_grid, generator=torch.Generator(device="cpu").manual_seed(3031)
    )
    regimes = [("Int_nu0.04_sig0.15", 0.04, 0.15), ("Bnd_nu0.02_sig0.20", 0.02, 0.20)]

    refs: Dict[str, torch.Tensor] = {}
    gate_profiles_2d: Dict[str, Dict[str, List[float]]] = {}
    gate_profiles_2d_ic_viscous: Dict[str, Dict[str, List[float]]] = {}
    for rname, nu_v, sig_v in regimes:
        u_ref = solve_classical_wce_burgers_2d(
            u0_test, nu=nu_v, sigma=sig_v, kx=kx, kt=kt, dt=dt_wce, t_record=t_grid
        )
        refs[rname] = u_ref
        d0 = spectral_derivatives_2d(u_ref[:, :1], t_grid)
        div0 = (d0["u_x"] + d0["u_y"])[:, 0]
        nu_t = torch.full((n_test,), nu_v, device=device)
        pe_cl, c_cl = compute_compressive_peclet_gate(div0, nu=nu_t, c_comp=2.0, spatial_dims=(1, 2))
        gate_profiles_2d[rname] = {
            "t_grid": [float(v) for v in t_grid.cpu().tolist()],
            "pe_comp_mean": [float(v) for v in pe_cl.mean(dim=0).cpu().tolist()],
            "gate_ratio_mean": [float(v) for v in (c_cl / 2.0).mean(dim=0).cpu().tolist()],
        }
        pe_ic, c_ic = compute_ic_viscous_peclet_gate(
            div0[..., 0], nu=nu_t, t_grid=t_grid, c_comp=2.0, spatial_dims=(1, 2)
        )
        gate_profiles_2d_ic_viscous[rname] = {
            "t_grid": [float(v) for v in t_grid.cpu().tolist()],
            "pe_visc_mean": [float(v) for v in pe_ic.mean(dim=0).cpu().tolist()],
            "gate_ratio_mean": [float(v) for v in (c_ic / 2.0).mean(dim=0).cpu().tolist()],
        }

    nu_lo, nu_hi = 0.02, 0.05
    sig_lo, sig_hi = 0.10, 0.25

    def _norm_p(nu_t: torch.Tensor, sig_t: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [
                (nu_t - 0.5 * (nu_lo + nu_hi)) / (0.5 * (nu_hi - nu_lo)),
                (sig_t - 0.5 * (sig_lo + sig_hi)) / (0.5 * (sig_hi - sig_lo)),
            ],
            dim=-1,
        )

    sc = scheme
    per_reg: Dict[str, List[Dict[str, float]]] = {r[0]: [] for r in regimes}
    tr_times: List[float] = []
    for s in seeds:
        torch.manual_seed(s)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(s)
        mdl = SeparableWCE2DDeepONet(
            branch_in_dim=8, chaos_feat_dim=2, latent_dim=latent_dim, hidden_dims=hdims
        ).to(device)
        ema_mdl = copy.deepcopy(mdl).eval()
        opt = torch.optim.Adam(mdl.parameters(), lr=1.0e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=5.0e-5)
        gen_ic = torch.Generator(device="cpu").manual_seed(s * 100 + 3)
        gen_p = torch.Generator(device=device).manual_seed(s * 100 + 9)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for ep in range(epochs):
            u0_b, c_b = sample_2d_burgers_ics(bs, x_grid, y_grid, generator=gen_ic)
            nu_b = torch.empty(bs, device=device).uniform_(nu_lo, nu_hi, generator=gen_p)
            sig_b = torch.empty(bs, device=device).uniform_(sig_lo, sig_hi, generator=gen_p)
            b_in = torch.cat([c_b, _norm_p(nu_b, sig_b)], dim=-1)
            u_pred = mdl(b_in, u0_b, c_feats, x_grid, y_grid, t_grid, sig_b)
            losses = compute_2d_burgers_loss(
                u_pred, nu_b, sig_b, psi_all, t_grid,
                scheme=sc, comp_strength=2.0, w_eng=0.05,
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
            b_in_t = torch.cat([coeffs_test, _norm_p(nu_t, sig_t)], dim=-1)
            with torch.no_grad():
                u_hat = ema_mdl(b_in_t, u0_test, c_feats, x_grid, y_grid, t_grid, sig_t)
            metrics = _eval_2d_metrics(u_hat, refs[rname], t_grid)
            per_reg[rname].append({"seed": s, **metrics})

    mkeys = ("e_mean", "e_var", "B_norm", "rel_err_Q_st", "rel_err_Q_T")
    sc_out: Dict[str, object] = {"train_s_mean": float(statistics.mean(tr_times)), "regimes": {}}
    for rname, _, _ in regimes:
        agg = {k: _agg(per_reg[rname], k) for k in mkeys}
        sc_out["regimes"][rname] = {"summary": agg, "runs": per_reg[rname]}  # type: ignore[index]
        print(
            f"[S8B 2D {sc} | {rname[:3]}] e_mean={agg['e_mean']['mean']:.4f} "
            f"e_var={agg['e_var']['mean']:.4f}+/-{agg['e_var']['std']:.4f} "
            f"B={agg['B_norm']['mean']:+.4f} Qst={agg['rel_err_Q_st']['mean']:.4f} "
            f"QT={agg['rel_err_Q_T']['mean']:.4f} tr={sc_out['train_s_mean']:.1f}s",
            flush=True,
        )

    return {
        "nx": nx, "ny": ny, "nt": nt, "kx": kx, "kt": kt, "p": 1,
        "j_modes": 1 + kx * kt, "epochs": epochs, "seeds": seeds,
        "n_test": n_test,
        "gate_profiles_2d": gate_profiles_2d,
        "gate_profiles_2d_ic_viscous": gate_profiles_2d_ic_viscous,
        "schemes": {sc: sc_out},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run S8 activity-gated compressive weighting GPU benchmark.")
    parser.add_argument("--smoke", action="store_true", help="Run tiny CPU smoke test.")
    parser.add_argument("--scheme", type=str, default="ic_peclet_gated_comp_energy")
    parser.add_argument("--out-dir", type=str, default="results/s8_ic_peclet")
    parser.add_argument("--out-name", type=str, default="summary_s8_ic_peclet.json")
    args = parser.parse_args()

    device = torch.device("cpu" if args.smoke else ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg_b = _load_yaml(ROOT / "configs/burgers_adaptive.yaml")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"=== S8 Benchmark | scheme={args.scheme} | device={device} | smoke={args.smoke} ===", flush=True)
    res_a = run_part_s8a_burgers_1d_t2(cfg_b=cfg_b, device=device, smoke=args.smoke, scheme=args.scheme)
    res_b = run_part_s8b_burgers_2d(device=device, smoke=args.smoke, scheme=args.scheme)

    summary = {
        "scheme": args.scheme,
        "device": str(device),
        "smoke": args.smoke,
        "total_wall_s": time.perf_counter() - t0,
        "part_s8a_burgers_1d_t2": res_a,
        "part_s8b_burgers_2d": res_b,
    }
    out_path = out_dir / args.out_name
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"=== Saved {out_path} ({summary['total_wall_s']:.1f} s) ===", flush=True)


if __name__ == "__main__":
    main()
