"""Milestone S17 (v31): Step-4 Latched Closure C_{2,3} Fix & Low-Opt-Floor 1D Neural Test.

Parts:
  - S17-A (2D Allen-Cahn, 3 seeds 42, 43, 44): Exact S9 setup comparing
      1. ``fixed_Q2``: fixed C_{2,2} contraction.
      2. ``latched_step4_C23``: Algorithm 1 Step 4 compliant — train with q=2 for first 70%
         of epochs, evaluate D_{2,2} once at 70%, and latch q=3 permanently (ZERO flip-flopping).
      Computes exact optimization-vs-closure variance decomposition against C_{2,4}:
      e_opt = ||var(NN) - var(C_{2,q})|| / ||var(C_{2,4})|| and
      e_closure = ||var(C_{2,q}) - var(C_{2,4})|| / ||var(C_{2,4})||.
  - S17-B (Low-Opt-Floor 1D Cubic-Flux at nu=0.020, sig=0.35, 3 seeds 42, 43, 44):
      Compact high-accuracy surrogate (kx=2, kt=3, P=2, J=28, where classical C_{2,2}
      variance error vs C_{2,4} is ~4.9% vs ~1.6% for C_{2,3}!) trained with Adam +
      L-BFGS polish to push optimization error down, comparing:
        1. ``fixed_C22``
        2. ``latched_step4_C23`` (latch to q=3 after 65% Adam epochs when D_{2,2} > tau_cl)
        3. ``fixed_C23``
      evaluated against classical C_{2,4} and 4000-sample Ito MC.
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

from experiments.run_s9_allencahn_2d_gpu import (
    _agg,
    _eval_moments_metrics,
    _norm_ac_coeffs,
    _norm_ac_params,
    _rel_l2_per_sample,
    update_ema,
)
from src.diagnostics.dwr_cubic_flux import (
    compute_top20_grad_mask,
    solve_classical_wce_cubic_flux,
    solve_mc_cubic_flux,
)
from src.diagnostics.dwr_wce import compute_qois
from src.models.allencahn_2d_wce import (
    SeparableWCE2DAllenCahnDeepONet,
    compute_2d_allencahn_wce_loss,
    sample_2d_allencahn_ics,
    solve_classical_wce_allencahn_2d,
    solve_mc_allencahn_2d,
)
from src.models.burgers_2d_wce import eval_2d_spacetime_basis
from src.models.transport_aligned_deeponet import TransportAlignedPIWCEDeepONet
from src.training.burgers_energy_loss import compute_spectral_derivatives
from src.training.cubic_flux_loss import (
    _dealiased_cubic_flux_dx,
    sample_sign_changing_periodic_ics,
)
from src.wce.spacetime_basis import eval_spacetime_basis
from src.wce.enriched_cubic import EnrichedCubicContraction
from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import WickTripleProduct


def _cubic_closure_loss(
    u: torch.Tensor,
    u_t: torch.Tensor,
    u_xx: torch.Tensor,
    nu: float,
    sigma: float,
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    idx_set: MultiIndexSet,
    ec: EnrichedCubicContraction,
    closure_q: int,
    kx: int,
    kt: int,
) -> torch.Tensor:
    """Exact 1/2-rule dealiased cubic-flux strong-form loss with C_{2, q} closure."""
    device = u.device
    j_act = u.shape[1]
    n_x = u.shape[2]
    u_d, omega_masked = _dealiased_cubic_flux_dx(u, domain_length=1.0, dealias_half=True)
    # Apply C_{2,q}: u^3 = Pi_{2}(u * Pi_{q}(u^2)) using EnrichedCubicContraction
    # Reshape (B, J, Nx, Nt) -> (B*Nt, J, Nx)
    bs, _, _, nt = u_d.shape
    u_flat = u_d.permute(0, 3, 1, 2).reshape(bs * nt, j_act, n_x)
    u3_flat = ec.eval_cubic(u_flat, q_order=closure_q)
    u3 = u3_flat.reshape(bs, nt, j_act, n_x).permute(0, 2, 3, 1).contiguous()
    flux_dx = torch.fft.irfft(1j * omega_masked * torch.fft.rfft(u3 / 3.0, dim=2), n=n_x, dim=2)

    psi = eval_spacetime_basis(x_grid, t_grid, num_modes_kx=kx, num_modes_kt=kt, domain_length=1.0, t_max=1.0)
    forcing = torch.zeros_like(u)
    if idx_set.coupling_target.numel() > 0:
        mask = idx_set.coupling_target < j_act
        if mask.any():
            tgt = idx_set.coupling_target[mask].to(device)
            src = idx_set.coupling_source[mask].to(device)
            mode = idx_set.coupling_mode[mask].to(device)
            weight = idx_set.coupling_weight[mask].to(device)
            terms = u[:, src] * (weight.view(1, -1, 1, 1) * psi[mode].unsqueeze(0))
            forcing.index_add_(1, tgt, terms)
            forcing = forcing * sigma

    res = u_t + flux_dx - nu * u_xx - forcing
    orders_act = idx_set.orders[:j_act].to(device)
    s_scale = (sigma ** orders_act.float()).view(1, j_act, 1, 1).clamp_min(1.0e-6)
    r2 = (res / s_scale).pow(2)
    w_ord = torch.where(orders_act == 0, 10.0, torch.where(orders_act == 1, 2.0, 1.0)).view(1, j_act, 1, 1)
    return (r2 * w_ord).mean()


def _run_s17a_2d_ac_latched(device: torch.device, smoke: bool) -> Dict[str, object]:
    if smoke:
        nx = ny = 8
        nt, kx, kt, epochs, bs, n_test, n_mc, dt_ref = 5, 2, 2, 6, 2, 2, 64, 2.0e-2
        seeds, latent_dim, hdims, chunk_size, mc_chunk = [42], 16, (32, 32), 64, 64
    else:
        nx = ny = 24
        nt, kx, kt, epochs, bs, n_test, n_mc, dt_ref = 21, 3, 3, 1800, 8, 8, 1024, 5.0e-3
        seeds, latent_dim, hdims, chunk_size, mc_chunk = [42, 43, 44], 96, (128, 128), 256, 128

    eps_range, sig_range, tau_cl = (0.06, 0.14), (0.25, 0.55), 1.0e-4
    regimes = [("Int_eps0.10_sig0.30", 0.10, 0.30), ("Bnd_eps0.08_sig0.50", 0.08, 0.50)]
    latch_ep = int(0.70 * epochs)

    idx_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=2)
    tp = WickTripleProduct(idx_set).to(device)
    ec = EnrichedCubicContraction(idx_set).to(device)
    feats, orders = idx_set.features(device=device), idx_set.orders.to(device)
    x_g = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    y_g = torch.linspace(0.0, 1.0, ny + 1, device=device)[:-1]
    t_g = torch.linspace(0.0, 1.0, nt, device=device)
    psi_all = eval_2d_spacetime_basis(x_g, y_g, t_g, kx=kx, kt=kt)
    u0_test, coeffs_test = sample_2d_allencahn_ics(
        n_test, x_g, y_g, generator=torch.Generator(device="cpu").manual_seed(4099)
    )

    ref_tensors = {}
    closure_budget = {}
    for rname, ev, sv in regimes:
        u_q4 = solve_classical_wce_allencahn_2d(
            u0_test, eps=ev, sigma=sv, kx=kx, kt=kt, max_order_p=2,
            closure_q_order=4, dt=dt_ref, t_max=1.0, t_record=t_g, chunk_size=chunk_size,
        )
        u_q3 = solve_classical_wce_allencahn_2d(
            u0_test, eps=ev, sigma=sv, kx=kx, kt=kt, max_order_p=2,
            closure_q_order=3, dt=dt_ref, t_max=1.0, t_record=t_g, chunk_size=chunk_size,
        )
        u_q2 = solve_classical_wce_allencahn_2d(
            u0_test, eps=ev, sigma=sv, kx=kx, kt=kt, max_order_p=2,
            closure_q_order=2, dt=dt_ref, t_max=1.0, t_record=t_g, chunk_size=chunk_size,
        )
        mc_m, mc_v = [], []
        for i in range(n_test):
            mo = solve_mc_allencahn_2d(
                u0_test[i], eps=ev, sigma=sv, n_mc=n_mc, kx=kx,
                dt=dt_ref, t_max=1.0, seed=1200 + i, t_record=t_g, batch_chunk=mc_chunk,
            )
            mc_m.append(mo["u_mean"])
            mc_v.append(mo["u_var"])
        v_q4 = (u_q4[:, 1:] ** 2).sum(dim=1)
        v_q3 = (u_q3[:, 1:] ** 2).sum(dim=1)
        v_q2 = (u_q2[:, 1:] ** 2).sum(dim=1)
        ref_tensors[rname] = {
            "m_q4": u_q4[:, 0], "v_q4": v_q4, "v_q3": v_q3, "v_q2": v_q2,
            "m_mc": torch.stack(mc_m, dim=0), "v_mc": torch.stack(mc_v, dim=0),
        }
        closure_budget[rname] = {
            "e_closure_C22_vs_C24": _rel_l2_per_sample(v_q2, v_q4),
            "e_closure_C23_vs_C24": _rel_l2_per_sample(v_q3, v_q4),
        }

    out_variants: Dict[str, object] = {}
    for vname, is_latched in (("fixed_Q2", False), ("latched_step4_C23", True)):
        per_reg: Dict[str, List[Dict[str, float]]] = {r: [] for r, _, _ in regimes}
        tr_times, latched_flags = [], []
        for seed in seeds:
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            model = SeparableWCE2DAllenCahnDeepONet(
                branch_in_dim=8, chaos_feat_dim=feats.shape[-1], latent_dim=latent_dim, hidden_dims=hdims
            ).to(device)
            ema_model = copy.deepcopy(model).eval()
            opt = torch.optim.Adam(model.parameters(), lr=2.0e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=5.0e-5)
            gen_ic = torch.Generator(device="cpu").manual_seed(seed * 300 + 7)
            gen_p = torch.Generator(device=device).manual_seed(seed * 300 + 19)
            q_cur = 2
            did_latch = False
            d2_at_latch = 0.0

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for ep in range(epochs):
                u0_b, c_b = sample_2d_allencahn_ics(bs, x_g, y_g, generator=gen_ic)
                eps_b = torch.empty(bs, device=device).uniform_(eps_range[0], eps_range[1], generator=gen_p)
                sig_b = torch.empty(bs, device=device).uniform_(sig_range[0], sig_range[1], generator=gen_p)
                b_in = torch.cat([_norm_ac_coeffs(c_b), _norm_ac_params(eps_b, sig_b, eps_range, sig_range)], dim=-1)
                u_pred = model(b_in, u0_b, feats, orders, x_g, y_g, t_g, sig_b)

                if is_latched and (not did_latch) and ep == latch_ep:
                    with torch.no_grad():
                        d2_at_latch = float(ec.closure_indicator_dp(u_pred.detach(), q_order=2, chunk_size=chunk_size).mean().item())
                    did_latch = True
                    q_cur = 3 if d2_at_latch > tau_cl else 2

                losses = compute_2d_allencahn_wce_loss(
                    u_pred=u_pred, eps=eps_b, sigma=sig_b, psi_all=psi_all, t_grid=t_g,
                    index_set=idx_set, triple_product=tp,
                    enriched_cubic=ec if q_cur >= 3 else None, closure_q_order=q_cur,
                    parseval_loss=True, causal_eps=1.0,
                    order0_weight=10.0, order1_weight=2.0, order2_weight=1.0,
                    use_triangular_stopgrad=True, chunk_size=chunk_size,
                )
                opt.zero_grad()
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                update_ema(ema_model, model, decay=min(0.999, (1.0 + ep) / (10.0 + ep)))
            if device.type == "cuda":
                torch.cuda.synchronize()
            tr_s = time.perf_counter() - t0
            tr_times.append(tr_s)
            latched_flags.append(1.0 if q_cur == 3 else 0.0)
            ema_model.eval()
            for rname, ev, sv in regimes:
                eps_t = torch.full((n_test,), ev, device=device)
                sig_t = torch.full((n_test,), sv, device=device)
                b_in_t = torch.cat([_norm_ac_coeffs(coeffs_test), _norm_ac_params(eps_t, sig_t, eps_range, sig_range)], dim=-1)
                with torch.no_grad():
                    u_hat = ema_model(b_in_t, u0_test, feats, orders, x_g, y_g, t_g, sig_t)
                pv = (u_hat[:, 1:] ** 2).sum(dim=1)
                rt = ref_tensors[rname]
                m = _eval_moments_metrics(u_hat[:, 0], pv, rt["m_q4"], rt["v_q4"], rt["m_mc"], rt["v_mc"])
                v_q_ref = rt["v_q3"] if q_cur == 3 else rt["v_q2"]
                m["e_opt_vs_Cq"] = _rel_l2_per_sample(pv, v_q_ref)
                m["d22_at_latch"] = d2_at_latch
                m["final_q"] = float(q_cur)
                per_reg[rname].append({"seed": float(seed), **m})
                print(
                    f"[S17-A {vname:18s} s{seed} {rname[:3]}] t={tr_s:.1f}s q={q_cur} "
                    f"evQ4={m['e_var_vs_Q4']:.4f} e_opt={m['e_opt_vs_Cq']:.4f} QT_Q4={m['rel_err_Q_T_vs_Q4']:.4f}",
                    flush=True,
                )

        mkeys = ["e_mean_vs_Q4", "e_var_vs_Q4", "e_opt_vs_Cq", "rel_err_Q_st_vs_Q4", "rel_err_Q_T_vs_Q4", "rel_err_Q_T_vs_MC"]
        out_variants[vname] = {
            "train_s_mean": float(statistics.mean(tr_times)),
            "latched_to_q3_frac": float(statistics.mean(latched_flags)),
            "regimes": {
                rname: {"summary": {k: _agg(per_reg[rname], k) for k in mkeys}, "runs": per_reg[rname]}
                for rname, _, _ in regimes
            },
        }
    return {"closure_budget": closure_budget, "variants": out_variants}


def _run_s17b_1d_low_opt_floor(device: torch.device, smoke: bool) -> Dict[str, object]:
    """Compact 1D cubic-flux (nu=0.020, sig=0.35, kx=2, kt=3, P=2, J=28) with Adam + L-BFGS."""
    if smoke:
        nx, nt, kx, kt, ep_adam, ep_lbfgs, n_ic, dt_wce, n_mc, mc_chunk = 32, 13, 2, 2, 6, 3, 2, 5.0e-3, 128, 64
        seeds, hidden, r_dim = [42], (32, 32), 24
    else:
        nx, nt, kx, kt, ep_adam, ep_lbfgs, n_ic, dt_wce, n_mc, mc_chunk = 32, 21, 2, 3, 2500, 120, 4, 2.0e-3, 4000, 1000
        seeds, hidden, r_dim = [42, 43, 44], (64, 64), 48

    nu_v, sig_v, tau_cl = 0.020, 0.35, 1.0e-4
    x_g = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_g = torch.linspace(0.0, 1.0, nt, device=device)
    u0_fixed = sample_sign_changing_periodic_ics(
        n_ic, torch.linspace(0.0, 1.0, nx + 1)[:-1], generator=torch.Generator().manual_seed(4041)
    ).to(device)

    idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=2)
    tp = WickTripleProduct(idx).to(device)
    ec = EnrichedCubicContraction(idx).to(device)
    feats, orders = idx.features(device=device), idx.orders.to(device)
    th_fixed = torch.zeros((n_ic, 2), device=device)
    sig_fixed = torch.full((n_ic,), sig_v, device=device)

    c_sols = {
        q: solve_classical_wce_cubic_flux(
            u0_fixed, nu=nu_v, sigma=sig_v, index_set=idx, triple_product=tp,
            enriched_cubic=ec, closure_q=q, kx=kx, kt=kt, dt=dt_wce, t_record=t_g,
        )
        for q in (2, 3, 4)
    }
    v_c = {q: (c_sols[q][:, 1:] ** 2).sum(dim=1) for q in (2, 3, 4)}
    lm = compute_top20_grad_mask(c_sols[4][:, 0])
    mc_list = [
        solve_mc_cubic_flux(
            u0_fixed[i], nu=nu_v, sigma=sig_v, n_mc=n_mc, kx=kx, dt=dt_wce,
            seed=7000 + i, t_record=t_g, batch_chunk=mc_chunk, loc_mask=lm[i],
        )
        for i in range(n_ic)
    ]
    qt_mc = torch.tensor([float(m["Q_T"].item()) for m in mc_list], device=device)

    classical = {
        f"C_2_{q}": {
            "e_var_vs_C24": _rel_l2_per_sample(v_c[q], v_c[4]),
            "err_Q_T_vs_C24": float(((compute_qois(c_sols[q], t_g, lm)["Q_T"] - compute_qois(c_sols[4], t_g, lm)["Q_T"]).abs() / compute_qois(c_sols[4], t_g, lm)["Q_T"].abs().clamp_min(1e-12)).mean().item()),
            "err_Q_T_vs_MC": float(((compute_qois(c_sols[q], t_g, lm)["Q_T"] - qt_mc).abs() / qt_mc.abs().clamp_min(1e-12)).mean().item()),
        }
        for q in (2, 3, 4)
    }

    latch_ep = int(0.65 * ep_adam)
    variants = {}
    for vname, mode in (("fixed_C22", "c22"), ("latched_step4_C23", "latch"), ("fixed_C23", "c23")):
        runs = []
        for s in seeds:
            torch.manual_seed(s)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(s)
            model = TransportAlignedPIWCEDeepONet(
                branch_sensors=nx, param_dim=2, chaos_feat_dim=feats.shape[-1],
                branch_hidden_dims=hidden, trunk_hidden_dims=hidden, chaos_embed_dims=(r_dim // 2, r_dim // 2),
                latent_dim_r=r_dim, mean_latent_dim_r=r_dim // 2, order1_latent_dim_r=r_dim // 2,
                exact_mass_conservation=True,
            ).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=3.0e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(ep_adam, 1), eta_min=1.0e-4)
            q_cur = 3 if mode == "c23" else 2
            did_latch = False
            d2_val = 0.0
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for ep in range(ep_adam):
                u_p = model(u0_fixed, th_fixed, x_g, t_g, feats, orders, sig_fixed, shift_t=None)["u"]
                if mode == "latch" and (not did_latch) and ep == latch_ep:
                    with torch.no_grad():
                        uf = u_p.detach().permute(0, 3, 1, 2).reshape(-1, idx.num_indices, nx)
                        d2_val = float(ec.closure_indicator_dp(uf, q_order=2).mean().item())
                    did_latch = True
                    q_cur = 3 if d2_val > tau_cl else 2
                dv = compute_spectral_derivatives(u_p, t_g)
                loss = _cubic_closure_loss(u_p, dv["u_t"], dv["u_xx"], nu_v, sig_v, x_g, t_g, idx, ec, q_cur, kx, kt)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()

            # L-BFGS polish to drive e_opt well below the 4.9% C_{2,2} closure gap!
            lbfgs = torch.optim.LBFGS(model.parameters(), lr=0.5, max_iter=ep_lbfgs, line_search_fn="strong_wolfe")
            def _closure() -> torch.Tensor:
                lbfgs.zero_grad()
                u_p = model(u0_fixed, th_fixed, x_g, t_g, feats, orders, sig_fixed, shift_t=None)["u"]
                dv = compute_spectral_derivatives(u_p, t_g)
                ls = _cubic_closure_loss(u_p, dv["u_t"], dv["u_xx"], nu_v, sig_v, x_g, t_g, idx, ec, q_cur, kx, kt)
                ls.backward()
                return ls
            lbfgs.step(_closure)
            if device.type == "cuda":
                torch.cuda.synchronize()
            tr_s = time.perf_counter() - t0

            model.eval()
            with torch.no_grad():
                u_hat = model(u0_fixed, th_fixed, x_g, t_g, feats, orders, sig_fixed, shift_t=None)["u"]
            v_hat = (u_hat[:, 1:] ** 2).sum(dim=1)
            q_hat = compute_qois(u_hat, t_g, lm)["Q_T"]
            q_c4 = compute_qois(c_sols[4], t_g, lm)["Q_T"]
            row = {
                "seed": float(s), "train_s": float(tr_s), "final_q": float(q_cur), "d22_at_latch": d2_val,
                "e_var_vs_C24": _rel_l2_per_sample(v_hat, v_c[4]),
                "e_opt_vs_Cq": _rel_l2_per_sample(v_hat, v_c[q_cur]),
                "e_mean_vs_C24": _rel_l2_per_sample(u_hat[:, 0], c_sols[4][:, 0]),
                "err_Q_T_vs_C24": float(((q_hat - q_c4).abs() / q_c4.abs().clamp_min(1e-12)).mean().item()),
                "err_Q_T_vs_MC": float(((q_hat - qt_mc).abs() / qt_mc.abs().clamp_min(1e-12)).mean().item()),
            }
            runs.append(row)
            print(
                f"[S17-B {vname:18s} s{s}] t={tr_s:.1f}s q={q_cur} "
                f"em={row['e_mean_vs_C24']:.4f} ev_C24={row['e_var_vs_C24']:.4f} "
                f"e_opt={row['e_opt_vs_Cq']:.4f} QT_C24={row['err_Q_T_vs_C24']:.4f}",
                flush=True,
            )
        mkeys = ["train_s", "e_mean_vs_C24", "e_var_vs_C24", "e_opt_vs_Cq", "err_Q_T_vs_C24", "err_Q_T_vs_MC"]
        variants[vname] = {"summary": {k: _agg(runs, k) for k in mkeys}, "runs": runs}
    return {"classical": classical, "variants": variants}


def main() -> None:
    parser = argparse.ArgumentParser(description="S17 Step-4 Latched C_{2,3} & Low-Opt-Floor 1D Neural Test")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", type=str, default="results/s17_closure_neural")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if args.smoke else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[S17] device={device}, smoke={args.smoke}", flush=True)

    part_a = _run_s17a_2d_ac_latched(device, smoke=args.smoke)
    part_b = _run_s17b_1d_low_opt_floor(device, smoke=args.smoke)

    summary = {
        "experiment": "S17 Step-4 latched C_{2,3} fix & low-opt-floor 1D neural closure (v31)",
        "device": str(device),
        "smoke": args.smoke,
        "part_s17a_2d_ac_latched": part_a,
        "part_s17b_1d_low_opt_floor": part_b,
    }
    out_json = out_dir / "summary_s17_closure_neural.json"
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[S17] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
