"""Milestone S13 (v30): 3-Seed Allen-Cahn DWR & Risk-Averse OUU Verification.

Eliminates seed-42 reliance across Table 6 Part B (12-IC Allen-Cahn DWR audit at
Nx=Nt=64) and Table 8 Parts B & C (60-query d_a=3 and 20-query d_a=6 OUU campaigns).

Trains Allen-Cahn (5,1) and (5,2) for seeds [42, 43, 44] using configs/allencahn_enriched.yaml,
reusing deterministic AD-WCE and FD-WCE baselines across all 3 seeds to save GPU time.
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
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.diagnostics import sample_periodic_initial_conditions
from src.diagnostics.dwr_allencahn import (
    estimate_3way_dwr_allencahn,
    estimate_ouu_risk_dwr_allencahn,
    solve_classical_wce_allencahn,
)
from src.diagnostics.dwr_wce import (
    compute_qois,
    compute_top20_grad_mask,
    fast_wick_triple_product,
)
from src.models.transport_aligned_deeponet import TransportAlignedPIWCEDeepONet
from src.training.allencahn_adaptive_loss import compute_allencahn_wce_loss
from src.training.burgers_energy_loss import compute_spectral_derivatives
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


def _agg(vals: List[float]) -> Dict[str, float]:
    clean = [float(v) for v in vals if math.isfinite(float(v))]
    if not clean:
        return {"mean": float("nan"), "std": float("nan")}
    return {
        "mean": float(statistics.mean(clean)),
        "std": 0.0 if len(clean) <= 1 else float(statistics.stdev(clean)),
    }


def _normalize_ac_theta(
    eps: torch.Tensor,
    sigma: torch.Tensor,
    eps_range: tuple[float, float] = (0.04, 0.12),
    sig_range: tuple[float, float] = (0.05, 0.25),
) -> torch.Tensor:
    return torch.stack(
        [
            (eps - 0.5 * (eps_range[0] + eps_range[1])) / (0.5 * (eps_range[1] - eps_range[0])),
            (sigma - 0.5 * (sig_range[0] + sig_range[1])) / (0.5 * (sig_range[1] - sig_range[0])),
        ],
        dim=-1,
    )


def _build_ac_model(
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
        exact_mass_conservation=False,
    ).to(device)


def _solve_wce_ac_batched(
    u0_all: torch.Tensor,
    eps: float,
    sigma: float,
    idx_set: MultiIndexSet,
    tp: WickTripleProduct,
    kx: int,
    kt: int,
    dt: float,
    t_rec: torch.Tensor,
    chunk: int = 4,
) -> torch.Tensor:
    outs = []
    for s in range(0, u0_all.shape[0], chunk):
        outs.append(
            solve_classical_wce_allencahn(
                u0_all[s : s + chunk], eps=eps, sigma=sigma, index_set=idx_set,
                triple_product=tp, kx=kx, kt=kt, dt=dt, t_record=t_rec,
            )
        )
    return torch.cat(outs, dim=0)


def _train_ac_model(
    cfg: Dict[str, object],
    kt: int,
    p_ord: int,
    seed: int,
    device: torch.device,
    smoke: bool,
) -> tuple[torch.nn.Module, float]:
    wcfg = cfg["wce"]  # type: ignore[index]
    tcfg = cfg["training"]  # type: ignore[index]
    kx = 2 if smoke else int(wcfg["num_spatial_modes_Kx"])  # type: ignore[index]
    nx = 32 if smoke else int(tcfg["collocation_x"])  # type: ignore[index]
    nt = 17 if smoke else int(tcfg["collocation_t"])  # type: ignore[index]
    epochs = 4 if smoke else int(tcfg["epochs"])  # type: ignore[index]
    bs = 2 if smoke else int(tcfg["batch_size_functions"])  # type: ignore[index]
    lr = float(tcfg["learning_rate"])  # type: ignore[index]
    ema_d = float(tcfg["ema_decay"])  # type: ignore[index]

    idx_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=p_ord)
    tri = WickTripleProduct(idx_set).to(device)
    feats = idx_set.features(device=device)
    orders = idx_set.orders.to(device)
    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt, device=device)

    _set_seed(seed)
    model = _build_ac_model(cfg, feats.shape[-1], device, smoke=smoke)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.05)
    gen = torch.Generator(device=device).manual_seed(seed * 200 + 7)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        u0_b = sample_periodic_initial_conditions(bs, x_grid, generator=gen)
        eps_b = torch.empty(bs, device=device).uniform_(0.04, 0.12, generator=gen)
        sig_b = torch.empty(bs, device=device).uniform_(0.05, 0.25, generator=gen)
        th_b = _normalize_ac_theta(eps_b, sig_b)
        u_p = model(u0_b, th_b, x_grid, t_grid, feats, orders, sig_b, shift_t=None)["u"]
        derivs = compute_spectral_derivatives(u_p, t_grid)
        loss_d = compute_allencahn_wce_loss(
            u=u_p, u_t=derivs["u_t"], u_xx=derivs["u_xx"], u0_col=u0_b,
            eps=eps_b, sigma=sig_b, x_grid=x_grid, t_grid=t_grid,
            index_set=idx_set, triple_product=tri, num_modes_kx=kx, num_modes_kt=kt,
            active_order=p_ord, lambda_ic=10.0, parseval_loss=True, causal_eps=1.0,
            order0_weight=10.0, order1_weight=2.0, order2_weight=1.0,
            use_triangular_stopgrad=True,
        )
        loss_d["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        _update_ema(ema, model, min(ema_d, (1.0 + ep) / (10.0 + ep)))
    if device.type == "cuda":
        torch.cuda.synchronize()
    tr_s = time.perf_counter() - t0
    ema.eval()
    return ema, float(tr_s)


def _eval_per_ic_nn_eff(
    u_hat: torch.Tensor,
    res_act: torch.Tensor,
    u_ex: torch.Tensor,
    u0_all: torch.Tensor,
    idx_c: MultiIndexSet,
    tri_c: WickTripleProduct,
    idx_ref: MultiIndexSet,
    tri_ref: WickTripleProduct,
    kx: int,
    kt_c: int,
    kt_ref: int,
    p_c: int,
    t_grid: torch.Tensor,
    ev: float,
    sv: float,
    qname: str,
    lm_d: torch.Tensor,
    dt_wce: float,
) -> Dict[str, float]:
    q_hat = compute_qois(u_hat, t_grid, loc_mask=lm_d)[qname]
    q_ex = compute_qois(u_ex, t_grid, loc_mask=lm_d)[qname]
    eta_l, dq_l = [], []
    for i in range(u_hat.shape[0]):
        d_i = estimate_3way_dwr_allencahn(
            u_act=u_hat[i : i + 1], res_act=res_act[i : i + 1], u0_col=u0_all[i : i + 1],
            idx_act=idx_c, idx_ref=idx_ref, kx=kx, kt_act=kt_c, kt_ref=kt_ref,
            p_act=p_c, t_rec=t_grid, eps=ev, sigma=sv, qname=qname,
            loc_mask=lm_d[i : i + 1], dt=dt_wce, triple_act=tri_c, triple_ref=tri_ref,
        )
        eta_l.append(float(d_i["eta_NN_net"]))  # type: ignore[arg-type]
        dq_l.append(float((q_ex[i] - q_hat[i]).item()))
    ea = np.asarray(eta_l, dtype=np.float64)
    da = np.asarray(dq_l, dtype=np.float64)
    valid = np.abs(da) > 1.0e-10
    return {
        "I_NN_v2_per_ic_median_abs": float(np.median(np.abs(ea[valid]) / np.abs(da[valid]))) if valid.any() else float("nan"),
        "per_ic_sign_agree": float(np.mean(np.sign(ea[valid]) == np.sign(da[valid]))) if valid.any() else float("nan"),
        "I_NN_v2_signed_mean": float(ea.mean() / da.mean()) if abs(da.mean()) > 1e-12 else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="S13 3-Seed Allen-Cahn DWR & OUU Suite")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", type=str, default="results/s13_multiseed_ouu_dwr")
    parser.add_argument("--config", type=str, default="configs/allencahn_enriched.yaml")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with Path(args.config).open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    device = torch.device("cpu" if args.smoke else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[S13] device={device}, smoke={args.smoke}", flush=True)

    if args.smoke:
        seeds = [42]
        kx, kt_p1, kt_p2, kt_ref = 2, 2, 2, 3
        nx_dwr, nt_dwr, n_ic_dwr, bs_wce, dt_wce = 32, 17, 2, 2, 1.0e-2
        nx_ouu, nt_ouu, max_it = 32, 11, 4
        n_t3, betas3 = 2, [0.0, 0.5]
        n_t6, betas6 = 1, [0.0, 1.0]
    else:
        seeds = [42, 43, 44]
        kx, kt_p1, kt_p2, kt_ref = 3, 5, 5, 7
        nx_dwr, nt_dwr, n_ic_dwr, bs_wce, dt_wce = 64, 64, 12, 4, 4.0e-3
        nx_ouu, nt_ouu, max_it = 64, 32, 25
        n_t3, betas3 = 12, [0.0, 0.25, 0.5, 1.0, 2.0]
        n_t6, betas6 = 4, [0.0, 0.5, 1.0, 2.0, 4.0]

    # 1) Train (5,1) and (5,2) across all 3 seeds
    models_p1: Dict[int, torch.nn.Module] = {}
    models_p2: Dict[int, torch.nn.Module] = {}
    train_s_p1: Dict[int, float] = {}
    train_s_p2: Dict[int, float] = {}
    for seed in seeds:
        m1, ts1 = _train_ac_model(cfg, kt_p1, 1, seed, device, smoke=args.smoke)
        m2, ts2 = _train_ac_model(cfg, kt_p2, 2, seed, device, smoke=args.smoke)
        models_p1[seed], train_s_p1[seed] = m1, ts1
        models_p2[seed], train_s_p2[seed] = m2, ts2
        print(f"[S13 Train s{seed}] P1={ts1:.1f}s | P2={ts2:.1f}s", flush=True)

    mean_train_s_p2 = float(statistics.mean(train_s_p2.values()))
    mean_train_s_p1 = float(statistics.mean(train_s_p1.values()))

    # 2) Part S13-A: 3-Seed Full-Resolution Allen-Cahn DWR Audit (Nx=Nt=64, 12 ICs)
    x_d = torch.linspace(0.0, 1.0, nx_dwr + 1, device=device)[:-1]
    t_d = torch.linspace(0.0, 1.0, nt_dwr, device=device)
    u0_d = sample_periodic_initial_conditions(
        n_ic_dwr, torch.linspace(0.0, 1.0, nx_dwr + 1)[:-1], num_harmonics=3,
        generator=torch.Generator().manual_seed(2027),
    ).to(device)
    idx_ref = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=2)
    tri_ref = WickTripleProduct(idx_ref).to(device)
    idx_kt7_p1 = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=1)
    tri_kt7_p1 = WickTripleProduct(idx_kt7_p1).to(device)
    idx_p1 = MultiIndexSet(num_modes_k=kx * kt_p1, max_order_p=1)
    tri_p1 = WickTripleProduct(idx_p1).to(device)
    idx_p2 = MultiIndexSet(num_modes_k=kx * kt_p2, max_order_p=2)
    tri_p2 = WickTripleProduct(idx_p2).to(device)
    feats_p1, orders_p1 = idx_p1.features(device=device), idx_p1.orders.to(device)
    feats_p2, orders_p2 = idx_p2.features(device=device), idx_p2.orders.to(device)

    regimes_dwr = [("Int_eps0.08_sig0.15", 0.08, 0.15), ("Bnd_eps0.04_sig0.25", 0.04, 0.25)]
    part_a: Dict[str, object] = {"nx": nx_dwr, "nt": nt_dwr, "n_ic": n_ic_dwr, "regimes": {}}
    for rname, ev, sv in regimes_dwr:
        u_ref = _solve_wce_ac_batched(u0_d, ev, sv, idx_ref, tri_ref, kx, kt_ref, dt_wce, t_d, bs_wce)
        lm_d = compute_top20_grad_mask(u_ref[:, 0])
        u_kt7_p1 = _solve_wce_ac_batched(u0_d, ev, sv, idx_kt7_p1, tri_kt7_p1, kx, kt_ref, dt_wce, t_d, bs_wce)
        u_w_p1 = _solve_wce_ac_batched(u0_d, ev, sv, idx_p1, tri_p1, kx, kt_p1, dt_wce, t_d, bs_wce)
        u_w_p2 = _solve_wce_ac_batched(u0_d, ev, sv, idx_p2, tri_p2, kx, kt_p2, dt_wce, t_d, bs_wce)
        q_ref = compute_qois(u_ref, t_d, lm_d)
        q_kt7_p1 = compute_qois(u_kt7_p1, t_d, lm_d)
        q_wp1 = compute_qois(u_w_p1, t_d, lm_d)
        q_wp2 = compute_qois(u_w_p2, t_d, lm_d)

        eps_t = torch.full((n_ic_dwr,), ev, device=device)
        sig_t = torch.full((n_ic_dwr,), sv, device=device)
        th_t = _normalize_ac_theta(eps_t, sig_t)

        part_a["regimes"][rname] = {}  # type: ignore[index]
        for cname, mdls, idx_c, tri_c, feats_c, ord_c, kt_c, p_c, u_ex, q_ex in [
            ("Kt5_P1", models_p1, idx_p1, tri_p1, feats_p1, orders_p1, kt_p1, 1, u_w_p1, q_wp1),
            ("Kt5_P2", models_p2, idx_p2, tri_p2, feats_p2, orders_p2, kt_p2, 2, u_w_p2, q_wp2),
        ]:
            per_seed_q: Dict[str, List[Dict[str, float]]] = {q: [] for q in ("Q_st", "Q_T", "Q_loc")}
            for seed in seeds:
                mdl = mdls[seed]
                with torch.no_grad():
                    u_hat = mdl(u0_d, th_t, x_d, t_d, feats_c, ord_c, sig_t, shift_t=None)["u"]
                e_mean_s = float(
                    (
                        (u_hat[:, 0] - u_ex[:, 0]).flatten(1).norm(dim=1)
                        / u_ex[:, 0].flatten(1).norm(dim=1).clamp_min(1.0e-12)
                    ).mean().item()
                )
                print(f"[S13-A {cname} s{seed} {rname[:3]}] e_mean={e_mean_s:.4f}", flush=True)
                derivs = compute_spectral_derivatives(u_hat, t_d)
                res_act = compute_allencahn_wce_loss(
                    u=u_hat, u_t=derivs["u_t"], u_xx=derivs["u_xx"], u0_col=u0_d,
                    eps=eps_t, sigma=sig_t, x_grid=x_d, t_grid=t_d,
                    index_set=idx_c, triple_product=tri_c, num_modes_kx=kx, num_modes_kt=kt_c,
                    active_order=p_c, use_triangular_stopgrad=False,
                )["residual"]
                q_hat = compute_qois(u_hat, t_d, lm_d)
                for qname in ("Q_st", "Q_T", "Q_loc"):
                    dc_l, ws = [], []
                    for s in range(0, n_ic_dwr, bs_wce):
                        sl = slice(s, s + bs_wce)
                        dc_l.append(
                            estimate_3way_dwr_allencahn(
                                u_act=u_hat[sl], res_act=res_act[sl], u0_col=u0_d[sl],
                                idx_act=idx_c, idx_ref=idx_ref, kx=kx, kt_act=kt_c, kt_ref=kt_ref,
                                p_act=p_c, t_rec=t_d, eps=ev, sigma=sv, qname=qname,
                                loc_mask=lm_d[sl], dt=dt_wce, triple_act=tri_c, triple_ref=tri_ref,
                            )
                        )
                        ws.append(min(bs_wce, n_ic_dwr - s))
                    eta_kt = float(np.average([float(d["eta_Kt_net"]) for d in dc_l], weights=ws))
                    eta_p = float(np.average([float(d["eta_P_net"]) for d in dc_l], weights=ws))
                    eta_tot = float(np.average([float(d["eta_total_net_v2"]) for d in dc_l], weights=ws))
                    dq_kt = float((q_kt7_p1[qname] - q_ex[qname]).mean().item()) if p_c == 1 else float((q_ref[qname] - q_ex[qname]).mean().item())
                    dq_p = float((q_wp2[qname] - q_ex[qname]).mean().item()) if p_c == 1 else 0.0
                    dq_tot = float((q_ref[qname] - q_hat[qname]).mean().item())
                    ic_eff = _eval_per_ic_nn_eff(
                        u_hat, res_act, u_ex, u0_d, idx_c, tri_c, idx_ref, tri_ref,
                        kx, kt_c, kt_ref, p_c, t_d, ev, sv, qname, lm_d, dt_wce,
                    )
                    row = {
                        "seed": float(seed),
                        "e_mean": e_mean_s,
                        "I_Kt": eta_kt / dq_kt if abs(dq_kt) > 1e-12 else float("nan"),
                        "I_P": (eta_p / dq_p) if (p_c == 1 and abs(dq_p) > 1e-12) else float("nan"),
                        "I_tot": eta_tot / dq_tot if abs(dq_tot) > 1e-12 else float("nan"),
                        **ic_eff,
                    }
                    per_seed_q[qname].append(row)
                    print(
                        f"[S13-A {cname} s{seed} {rname[:3]} {qname:5s}] I_Kt={row['I_Kt']:.3f} "
                        f"I_P={row['I_P']:.3f} med|I2|={row['I_NN_v2_per_ic_median_abs']:.3f} "
                        f"sg={row['per_ic_sign_agree']:.2f} I_tot={row['I_tot']:.3f}",
                        flush=True,
                    )
            part_a["regimes"][rname][cname] = {  # type: ignore[index]
                q: {
                    "per_seed": per_seed_q[q],
                    "summary": {
                        k: _agg([r[k] for r in per_seed_q[q]])
                        for k in ("e_mean", "I_Kt", "I_P", "I_tot", "I_NN_v2_per_ic_median_abs", "per_ic_sign_agree")
                    },
                }
                for q in ("Q_st", "Q_T", "Q_loc")
            }

    # Common OUU helpers
    x_o = torch.linspace(0.0, 1.0, nx_ouu + 1, device=device)[:-1]
    t_o = torch.linspace(0.0, 1.0, nt_ouu, device=device)
    t_last = t_o[-1:]
    c0_base, eps_ouu, sig_ouu, eps_sd, fd_eps = 0.90, 0.08, 0.22, 1.0e-12, 1.0e-3
    eps_to = torch.tensor([eps_ouu], device=device)
    sig_to = torch.tensor([sig_ouu], device=device)
    th_to = _normalize_ac_theta(eps_to, sig_to)

    def _risk(u_T: torch.Tensor, tp: WickTripleProduct, beta: float, a_v: torch.Tensor, u_tar: torch.Tensor) -> torch.Tensor:
        e_q1 = ((u_T[0] - u_tar) ** 2).mean() + (u_T[1:] ** 2).sum(dim=0).mean()
        y_m = fast_wick_triple_product(u_T.unsqueeze(0), u_T.unsqueeze(0), tp)[0].mean(dim=-1)
        var_q2 = y_m[1:].pow(2).sum()
        return e_q1 + beta * torch.sqrt(var_q2 + eps_sd) + 0.02 * (a_v ** 2).sum()

    def _run_ouu_campaign(
        tag: str,
        bounds: List[tuple[float, float]],
        a0_np: np.ndarray,
        a_targets: List[List[float]],
        betas: List[float],
        u0_fn,
        run_fd: bool,
        run_p1: bool,
    ) -> Dict[str, object]:
        # 1) Deterministic AD-WCE (5,2) (and FD-WCE if requested) computed ONCE and reused across all seeds!
        ref_cache = []
        tot_ad_s = 0.0
        tot_fd_s = 0.0
        for ti, a_tar_l in enumerate(a_targets):
            with torch.no_grad():
                u_tar = solve_classical_wce_allencahn(
                    u0_fn(torch.tensor(a_tar_l, dtype=torch.float32, device=device)),
                    eps=eps_ouu, sigma=sig_ouu, index_set=idx_ref, triple_product=tri_ref,
                    kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_last,
                )[0, 0, :, 0].detach()
            for beta in betas:
                def _ad_vg(a_np: np.ndarray) -> tuple[float, np.ndarray]:
                    at = torch.tensor(a_np, dtype=torch.float32, device=device, requires_grad=True)
                    uw = solve_classical_wce_allencahn(
                        u0_fn(at), eps=eps_ouu, sigma=sig_ouu, index_set=idx_p2,
                        triple_product=tri_p2, kx=kx, kt=kt_p2, dt=dt_wce, t_record=t_last,
                    )[0, :, :, 0]
                    ro = _risk(uw, tri_p2, beta, at, u_tar)
                    ro.backward()
                    return float(ro.item()), at.grad.detach().cpu().numpy().astype(np.float64)

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                res_ad = minimize(_ad_vg, a0_np, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": max_it})
                if device.type == "cuda":
                    torch.cuda.synchronize()
                tot_ad_s += time.perf_counter() - t0

                t_fd_q = 0.0
                if run_fd:
                    def _fd_vg(a_np: np.ndarray) -> tuple[float, np.ndarray]:
                        with torch.no_grad():
                            def _ev(vec: np.ndarray) -> float:
                                at = torch.tensor(vec, dtype=torch.float32, device=device)
                                uw = solve_classical_wce_allencahn(
                                    u0_fn(at), eps=eps_ouu, sigma=sig_ouu, index_set=idx_p2,
                                    triple_product=tri_p2, kx=kx, kt=kt_p2, dt=dt_wce, t_record=t_last,
                                )[0, :, :, 0]
                                return float(_risk(uw, tri_p2, beta, at, u_tar).item())
                            f0 = _ev(a_np)
                            grad = np.zeros_like(a_np)
                            for k in range(a_np.size):
                                ap = a_np.copy()
                                step = fd_eps if (ap[k] + fd_eps <= bounds[k][1]) else -fd_eps
                                ap[k] += step
                                grad[k] = (_ev(ap) - f0) / step
                        return f0, grad

                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    minimize(_fd_vg, a0_np, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": max_it})
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t_fd_q = time.perf_counter() - t0
                    tot_fd_s += t_fd_q

                a_ad_t = torch.tensor(res_ad.x, dtype=torch.float32, device=device)
                with torch.no_grad():
                    u_ref_ad = solve_classical_wce_allencahn(
                        u0_fn(a_ad_t), eps=eps_ouu, sigma=sig_ouu, index_set=idx_ref,
                        triple_product=tri_ref, kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_last,
                    )[0, :, :, 0]
                    r_ref_ad = float(_risk(u_ref_ad, tri_ref, beta, a_ad_t, u_tar).item())
                ref_cache.append({
                    "ti": ti, "beta": beta, "u_tar": u_tar, "a_ad": res_ad.x.copy(),
                    "r_ref_ad": r_ref_ad, "t_fd_q": t_fd_q,
                })
        n_q = len(ref_cache)
        print(f"[{tag} Ref] n_q={n_q} AD_total={tot_ad_s:.2f}s FD_total={tot_fd_s:.2f}s", flush=True)

        # 2) Per-seed surrogate sweep + certificates + quartic DWR
        seed_summaries = []
        for seed in seeds:
            m2 = models_p2[seed]
            m1 = models_p1[seed]
            tot_s2 = 0.0
            tot_s1 = 0.0
            sub2, sub1, rel_errs = [], [], []
            ok_2pt, ok_loc = 0, 0
            dwr_preds, dwr_trues, dwr_effs = [], [], []

            for q_item in ref_cache:
                beta = float(q_item["beta"])
                u_tar = q_item["u_tar"]
                a_ad_t = torch.tensor(q_item["a_ad"], dtype=torch.float32, device=device)
                r_ref_ad = float(q_item["r_ref_ad"])

                def _s2_vg(a_np: np.ndarray) -> tuple[float, np.ndarray]:
                    at = torch.tensor(a_np, dtype=torch.float32, device=device, requires_grad=True)
                    up = m2(u0_fn(at), th_to, x_o, t_last, feats_p2, orders_p2, sig_to, shift_t=None)["u"][0, :, :, 0]
                    ro = _risk(up, tri_p2, beta, at, u_tar)
                    ro.backward()
                    return float(ro.item()), at.grad.detach().cpu().numpy().astype(np.float64)

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                res_s2 = minimize(_s2_vg, a0_np, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": max_it})
                if device.type == "cuda":
                    torch.cuda.synchronize()
                tot_s2 += time.perf_counter() - t0

                if run_p1:
                    def _s1_vg(a_np: np.ndarray) -> tuple[float, np.ndarray]:
                        at = torch.tensor(a_np, dtype=torch.float32, device=device, requires_grad=True)
                        up = m1(u0_fn(at), th_to, x_o, t_last, feats_p1, orders_p1, sig_to, shift_t=None)["u"][0, :, :, 0]
                        ro = _risk(up, tri_p1, beta, at, u_tar)
                        ro.backward()
                        return float(ro.item()), at.grad.detach().cpu().numpy().astype(np.float64)

                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    res_s1 = minimize(_s1_vg, a0_np, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": max_it})
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    tot_s1 += time.perf_counter() - t0
                    a_s1_t = torch.tensor(res_s1.x, dtype=torch.float32, device=device)
                    with torch.no_grad():
                        u_ref_s1 = solve_classical_wce_allencahn(
                            u0_fn(a_s1_t), eps=eps_ouu, sigma=sig_ouu, index_set=idx_ref,
                            triple_product=tri_ref, kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_last,
                        )[0, :, :, 0]
                        sub1.append(max(0.0, float(_risk(u_ref_s1, tri_ref, beta, a_s1_t, u_tar).item()) - r_ref_ad))

                a_s2_t = torch.tensor(res_s2.x, dtype=torch.float32, device=device)
                u0_s2 = u0_fn(a_s2_t)
                with torch.no_grad():
                    u_s2_full = m2(u0_s2, th_to, x_o, t_o, feats_p2, orders_p2, sig_to, shift_t=None)["u"]
                    u_s2_ad = m2(u0_fn(a_ad_t), th_to, x_o, t_last, feats_p2, orders_p2, sig_to, shift_t=None)["u"][0, :, :, 0]
                    u_w52_s2 = solve_classical_wce_allencahn(
                        u0_s2, eps=eps_ouu, sigma=sig_ouu, index_set=idx_p2, triple_product=tri_p2,
                        kx=kx, kt=kt_p2, dt=dt_wce, t_record=t_last,
                    )[0, :, :, 0]
                    u_ref_s2 = solve_classical_wce_allencahn(
                        u0_s2, eps=eps_ouu, sigma=sig_ouu, index_set=idx_ref, triple_product=tri_ref,
                        kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_last,
                    )[0, :, :, 0]
                    r_sur_s2 = float(_risk(u_s2_full[0, :, :, -1], tri_p2, beta, a_s2_t, u_tar).item())
                    r_sur_ad = float(_risk(u_s2_ad, tri_p2, beta, a_ad_t, u_tar).item())
                    r_w52_s2 = float(_risk(u_w52_s2, tri_p2, beta, a_s2_t, u_tar).item())
                    r_ref_s2 = float(_risk(u_ref_s2, tri_ref, beta, a_s2_t, u_tar).item())

                gap = max(0.0, r_ref_s2 - r_ref_ad)
                sub2.append(gap)
                rel_errs.append(abs(r_sur_s2 - r_ref_s2) / max(abs(r_ref_s2), 1e-12))
                delta_2pt = max(abs(r_ref_s2 - r_sur_s2), abs(r_ref_ad - r_sur_ad))
                if gap <= 2.0 * delta_2pt + 1e-9:
                    ok_2pt += 1
                if gap <= 2.0 * abs(r_ref_s2 - r_sur_s2) + 1e-9:
                    ok_loc += 1

                # Quartic-variance OUU risk DWR
                dv = compute_spectral_derivatives(u_s2_full, t_o)
                res_s2_full = compute_allencahn_wce_loss(
                    u=u_s2_full, u_t=dv["u_t"], u_xx=dv["u_xx"], u0_col=u0_s2,
                    eps=eps_to, sigma=sig_to, x_grid=x_o, t_grid=t_o,
                    index_set=idx_p2, triple_product=tri_p2, num_modes_kx=kx, num_modes_kt=kt_p2,
                    active_order=2, use_triangular_stopgrad=False,
                )["residual"]
                dwr_r = estimate_ouu_risk_dwr_allencahn(
                    u_act=u_s2_full, res_act=res_s2_full, u0_col=u0_s2, u_tar=u_tar,
                    idx_act=idx_p2, kx=kx, kt_act=kt_p2, t_rec=t_o,
                    eps=eps_ouu, sigma=sig_ouu, beta_risk=beta,
                    triple_act=tri_p2, eps_sd=eps_sd, dt=dt_wce,
                )
                pred_g = float(dwr_r["eta_risk_NN"][0].item())
                true_g = r_w52_s2 - r_sur_s2
                dwr_preds.append(pred_g)
                dwr_trues.append(true_g)
                if abs(true_g) > 1e-9:
                    dwr_effs.append(pred_g / true_g)

            pa, ta = np.asarray(dwr_preds), np.asarray(dwr_trues)
            pearson_r = float(np.corrcoef(pa, ta)[0, 1]) if (pa.std() > 1e-12 and ta.std() > 1e-12) else float("nan")
            ad_pq = tot_ad_s / n_q
            s2_pq = tot_s2 / n_q
            be_ad = train_s_p2[seed] / max(ad_pq - s2_pq, 1e-9)
            be_fd = (train_s_p2[seed] / max((tot_fd_s / n_q) - s2_pq, 1e-9)) if run_fd else float("nan")
            row_s = {
                "seed": float(seed),
                "online_s_p2": float(tot_s2),
                "end_to_end_s_p2": float(tot_s2 + train_s_p2[seed]),
                "online_speedup_ad": float(tot_ad_s / max(tot_s2, 1e-9)),
                "online_speedup_fd": float(tot_fd_s / max(tot_s2, 1e-9)) if run_fd else float("nan"),
                "break_even_ad": float(be_ad),
                "break_even_fd": float(be_fd),
                "surr_rel_err_mean": float(np.mean(rel_errs)),
                "subopt_p2_mean": float(np.mean(sub2)),
                "subopt_p2_max": float(np.max(sub2)),
                "subopt_p1_mean": float(np.mean(sub1)) if run_p1 else float("nan"),
                "subopt_p1_max": float(np.max(sub1)) if run_p1 else float("nan"),
                "cov_2pt": float(ok_2pt / n_q),
                "cov_loc": float(ok_loc / n_q),
                "dwr_pearson_r": pearson_r,
                "dwr_median_eff": float(np.median(dwr_effs)) if dwr_effs else float("nan"),
                "dwr_sign_agree": float(np.mean(np.sign(pa) == np.sign(ta))),
            }
            seed_summaries.append(row_s)
            print(
                f"[{tag} s{seed}] spd_AD={row_s['online_speedup_ad']:.2f}x BE_AD={be_ad:.1f} "
                f"sub2={row_s['subopt_p2_mean']:.5f}/{row_s['subopt_p2_max']:.5f} "
                f"2pt={ok_2pt}/{n_q} loc={ok_loc}/{n_q} r={pearson_r:.4f} med_eff={row_s['dwr_median_eff']:.3f}",
                flush=True,
            )

        agg_keys = [
            "online_s_p2", "end_to_end_s_p2", "online_speedup_ad", "online_speedup_fd",
            "break_even_ad", "break_even_fd", "surr_rel_err_mean",
            "subopt_p2_mean", "subopt_p2_max", "subopt_p1_mean", "subopt_p1_max",
            "cov_2pt", "cov_loc", "dwr_pearson_r", "dwr_median_eff", "dwr_sign_agree",
        ]
        return {
            "n_queries": n_q,
            "ad_total_s": float(tot_ad_s),
            "fd_total_s": float(tot_fd_s) if run_fd else None,
            "per_seed": seed_summaries,
            "summary": {k: _agg([r[k] for r in seed_summaries]) for k in agg_keys},
        }

    # 3) Part S13-B: 3-Seed 60-Query d_a=3 OUU Campaign
    gen3 = torch.Generator(device="cpu").manual_seed(4041)
    tars3 = [
        [
            float(torch.empty(1).uniform_(-0.35, 0.35, generator=gen3).item()),
            float(torch.empty(1).uniform_(-0.35, 0.35, generator=gen3).item()),
            float(torch.empty(1).uniform_(-0.15, 0.15, generator=gen3).item()),
        ]
        for _ in range(n_t3)
    ]
    def _u0_d3(a_v: torch.Tensor) -> torch.Tensor:
        return (
            c0_base
            + a_v[0] * torch.cos(2.0 * math.pi * x_o)
            + a_v[1] * torch.sin(2.0 * math.pi * x_o)
            + a_v[2] * torch.cos(4.0 * math.pi * x_o)
        ).unsqueeze(0)

    part_b = _run_ouu_campaign(
        "S13-B d3", [(-0.5, 0.5), (-0.5, 0.5), (-0.25, 0.25)],
        np.array([-0.15, 0.12, -0.05], dtype=np.float64),
        tars3, betas3, _u0_d3, run_fd=False, run_p1=True,
    )

    # 4) Part S13-C: 3-Seed 20-Query d_a=6 OUU Stress Test
    gen6 = torch.Generator(device="cpu").manual_seed(6061)
    tars6 = [
        [
            float(torch.empty(1).uniform_(-0.34, 0.34, generator=gen6).item()),
            float(torch.empty(1).uniform_(-0.34, 0.34, generator=gen6).item()),
            float(torch.empty(1).uniform_(-0.16, 0.16, generator=gen6).item()),
            float(torch.empty(1).uniform_(-0.16, 0.16, generator=gen6).item()),
            float(torch.empty(1).uniform_(-0.10, 0.10, generator=gen6).item()),
            float(torch.empty(1).uniform_(-0.10, 0.10, generator=gen6).item()),
        ]
        for _ in range(n_t6)
    ]
    def _u0_d6(a_v: torch.Tensor) -> torch.Tensor:
        return (
            c0_base
            + a_v[0] * torch.cos(2.0 * math.pi * x_o)
            + a_v[1] * torch.sin(2.0 * math.pi * x_o)
            + a_v[2] * torch.cos(4.0 * math.pi * x_o)
            + a_v[3] * torch.sin(4.0 * math.pi * x_o)
            + a_v[4] * torch.cos(6.0 * math.pi * x_o)
            + a_v[5] * torch.sin(6.0 * math.pi * x_o)
        ).unsqueeze(0)

    part_c = _run_ouu_campaign(
        "S13-C d6", [(-0.48, 0.48), (-0.48, 0.48), (-0.24, 0.24), (-0.24, 0.24), (-0.15, 0.15), (-0.15, 0.15)],
        np.array([-0.08, 0.06, -0.04, 0.03, -0.02, 0.02], dtype=np.float64),
        tars6, betas6, _u0_d6, run_fd=True, run_p1=False,
    )

    summary = {
        "device": str(device),
        "smoke": args.smoke,
        "seeds": seeds,
        "train_s_p1": {str(k): v for k, v in train_s_p1.items()},
        "train_s_p2": {str(k): v for k, v in train_s_p2.items()},
        "train_s_p1_mean": mean_train_s_p1,
        "train_s_p2_mean": mean_train_s_p2,
        "part_s13a_dwr_3seed": part_a,
        "part_s13b_ouu_d3_3seed": part_b,
        "part_s13c_ouu_d6_3seed": part_c,
    }
    out_json = out_dir / "summary_s13_multiseed_ouu_dwr.json"
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[S13] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
