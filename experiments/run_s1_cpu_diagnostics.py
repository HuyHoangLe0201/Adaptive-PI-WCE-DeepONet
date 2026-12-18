"""Phase 2 (Goi S1) CPU Strengthening Diagnostics (zero GPU retraining).

Runs three CPU-only diagnostics and saves results to
`results/s1_cpu_diagnostics/summary_s1_cpu.json`:
  1. 12-IC, Nx=64 (and 4-IC, Nx=32) second-order Burgers DWR audit on saved
     Milestone 2 seed-42 checkpoints (`uniform_seed42.pt`, `signed_comp_energy_seed42.pt`),
     evaluating eta_NN^(1), eta_NN_quad, eta_NN^(2), rho_lin, I_fb, and axis accuracy.
  2. Pure-temporal (Kt=7, P=1) vs (Kt=5, P=1) classical WCE reference for Allen-Cahn
     Table 4, fixing the P=1 I_Kt column to match the pure-temporal P=2 definition.
  3. Classical WCE vs high-N MC reference convergence and accuracy-matched Pareto
     sweep across (Kt, P, Nx, dt) and N_MC in {64, 128, 256, 500, 1000, 4000}.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Dict, List

import torch

from experiments.run_milestone2_burgers_gpu import normalize_burgers_theta
from src.diagnostics import (
    compute_qois,
    compute_top20_grad_mask,
    estimate_3way_dwr_burgers,
    sample_periodic_initial_conditions,
    solve_classical_wce_allencahn,
    solve_classical_wce_burgers,
    solve_mc_allencahn,
)
from src.models import TransportAlignedPIWCEDeepONet
from src.training import compute_burgers_wce_energy_loss, compute_spectral_derivatives
from src.wce import MultiIndexSet, WickTripleProduct

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "results" / "kaggle_m2_download" / "results" / "kaggle_m2"
OUT_DIR = ROOT / "results" / "s1_cpu_diagnostics"


def _load_m2_model(ckpt_path: Path, idx_set: MultiIndexSet, nx: int = 64) -> TransportAlignedPIWCEDeepONet:
    feats = idx_set.features()
    model = TransportAlignedPIWCEDeepONet(
        branch_sensors=nx,
        param_dim=2,
        chaos_feat_dim=feats.shape[-1],
        branch_hidden_dims=(256, 256, 256),
        trunk_hidden_dims=(256, 256, 256),
        chaos_embed_dims=(128, 128),
        latent_dim_r=256,
        mean_latent_dim_r=128,
        order1_latent_dim_r=128,
        exact_mass_conservation=True,
    )
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def _mean_std(vals: List[float]) -> Dict[str, float]:
    clean = [v for v in vals if v == v and abs(v) < 1.0e12]
    if not clean:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    return {
        "mean": statistics.mean(clean),
        "std": 0.0 if len(clean) <= 1 else statistics.stdev(clean),
        "n": len(clean),
    }


def _true_axis(err_nn: float, err_kt: float) -> str:
    return "NN" if abs(err_nn) >= abs(err_kt) else "Kt"


def run_burgers_dwr_audit(
    models: Dict[str, TransportAlignedPIWCEDeepONet],
    idx_act: MultiIndexSet,
    idx_ref: MultiIndexSet,
    tri_act: WickTripleProduct,
    tri_ref: WickTripleProduct,
    u0_full: torch.Tensor,
    t_grid: torch.Tensor,
    nx_dwr: int,
    n_ic: int,
    dt_wce: float = 4.0e-3,
) -> Dict[str, object]:
    kx, kt_act, kt_ref, p_ord = 3, 5, 7, 2
    stride = max(1, u0_full.shape[1] // nx_dwr)
    x_dwr = torch.linspace(0.0, 1.0, nx_dwr + 1)[:-1]
    u0_b = u0_full[:n_ic]
    u0_c = u0_b[:, ::stride].contiguous()
    regimes = [("ID_nu0.04_sig0.15", 0.04, 0.15), ("OOD_nu0.02_sig0.20", 0.02, 0.20)]

    feats = idx_act.features()
    orders = idx_act.orders
    out: Dict[str, object] = {}
    for rname, nu_v, sig_v in regimes:
        print(f"[DWR Burgers nx={nx_dwr} n={n_ic}] {rname}...", flush=True)
        u_act_ex = solve_classical_wce_burgers(
            u0_c, nu=nu_v, sigma=sig_v, index_set=idx_act, triple_product=tri_act,
            kx=kx, kt=kt_act, dt=dt_wce, t_record=t_grid,
        )
        u_ref_ex = solve_classical_wce_burgers(
            u0_c, nu=nu_v, sigma=sig_v, index_set=idx_ref, triple_product=tri_ref,
            kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_grid,
        )
        loc_mask = compute_top20_grad_mask(u_ref_ex[:, 0])
        q_act_ex = compute_qois(u_act_ex, t_grid, loc_mask=loc_mask)
        q_ref_ex = compute_qois(u_ref_ex, t_grid, loc_mask=loc_mask)

        nu_t = torch.full((n_ic,), nu_v)
        sig_t = torch.full((n_ic,), sig_v)
        theta = normalize_burgers_theta(nu_t, sig_t)
        out[rname] = {}

        for sc_name, mdl in models.items():
            with torch.no_grad():
                u_hat = mdl(u0_b, theta, x_dwr, t_grid, feats, orders, sig_t, shift_t=None)["u"]
            derivs = compute_spectral_derivatives(u_hat, t_grid)
            res_act = compute_burgers_wce_energy_loss(
                u=u_hat, u_t=derivs["u_t"], u_x=derivs["u_x"], u_xx=derivs["u_xx"],
                u0_col=u0_c, nu=nu_t, sigma=sig_t, x_grid=x_dwr, t_grid=t_grid,
                index_set=idx_act, triple_product=tri_act, num_modes_kx=kx, num_modes_kt=kt_act,
                active_order=p_ord, lambda_eng=0.0, use_triangular_stopgrad=False,
            )["residual"]
            q_hat = compute_qois(u_hat, t_grid, loc_mask=loc_mask)
            out[rname][sc_name] = {}
            for qname in ("Q_st", "Q_T", "Q_loc"):
                t0 = time.perf_counter()
                # Run batched aggregate + per-IC stats
                dwr = estimate_3way_dwr_burgers(
                    u_act=u_hat, res_act=res_act, u0_col=u0_c, idx_act=idx_act, idx_ref=idx_ref,
                    kx=kx, kt_act=kt_act, kt_ref=kt_ref, p_act=p_ord, t_rec=t_grid,
                    nu=nu_v, sigma=sig_v, qname=qname, loc_mask=loc_mask, dt=dt_wce,
                    triple_act=tri_act, triple_ref=tri_ref,
                )
                wall_s = time.perf_counter() - t0
                err_nn_v = (q_act_ex[qname] - q_hat[qname])
                err_kt_v = (q_ref_ex[qname] - q_act_ex[qname])
                err_nn = float(err_nn_v.mean().item())
                err_kt = float(err_kt_v.mean().item())
                v_e = ((u_act_ex[:, 1:] - u_hat[:, 1:]) ** 2).sum(dim=1)
                if qname == "Q_st":
                    q_quad = float(torch.trapezoid(v_e.mean(dim=1), t_grid, dim=1).mean().item())
                elif qname == "Q_T":
                    q_quad = float(v_e[:, :, -1].mean(dim=1).mean().item())
                else:
                    q_quad = float(torch.trapezoid((v_e * loc_mask).mean(dim=1), t_grid, dim=1).mean().item())
                lin_err = err_nn - q_quad
                tax = _true_axis(err_nn, err_kt)
                out[rname][sc_name][qname] = {
                    **dwr,
                    "wall_s": wall_s,
                    "err_NN_true": err_nn,
                    "Q_quad_eNN": q_quad,
                    "err_Kt_true": err_kt,
                    "true_axis": tax,
                    "correct_v1": dwr["recommended_axis_v1"] == tax,
                    "correct_v2": dwr["recommended_axis"] == tax,
                    "I_eff_NN_lin": dwr["eta_NN_adj"] / lin_err if abs(lin_err) > 1e-12 else float("nan"),
                    "I_eff_NN_v1": dwr["eta_NN_adj"] / err_nn if abs(err_nn) > 1e-12 else float("nan"),
                    "I_eff_NN_v2": dwr["eta_NN_net"] / err_nn if abs(err_nn) > 1e-12 else float("nan"),
                    "I_eff_Kt_dir": dwr["eta_Kt_direct"] / err_kt if abs(err_kt) > 1e-12 else float("nan"),
                    "I_eff_Kt_net": dwr["eta_Kt_net"] / err_kt if abs(err_kt) > 1e-12 else float("nan"),
                }
                row = out[rname][sc_name][qname]
                print(
                    f"  {sc_name:18s} {qname:5s}: true={tax} | v1={dwr['recommended_axis_v1']} "
                    f"(I1={row['I_eff_NN_v1']:.3f}) | v2={dwr['recommended_axis']} "
                    f"(I2={row['I_eff_NN_v2']:.3f}, rho={dwr['rho_lin']:.3f}) | "
                    f"I_fb={row['I_eff_Kt_net']:.3f} ({wall_s:.2f}s)",
                    flush=True,
                )
    return out


def run_allencahn_pure_temporal_p1(
    u0_test: torch.Tensor,
    t_grid: torch.Tensor,
    dt_wce: float = 4.0e-3,
) -> Dict[str, object]:
    """Compute pure-temporal (Kt=7, P=1) vs (Kt=5, P=1) reference for Allen-Cahn Table 4."""
    kx = 3
    idx_51 = MultiIndexSet(num_modes_k=kx * 5, max_order_p=1)
    idx_71 = MultiIndexSet(num_modes_k=kx * 7, max_order_p=1)
    idx_72 = MultiIndexSet(num_modes_k=kx * 7, max_order_p=2)
    tri_72 = WickTripleProduct(idx_72)

    n_dwr = 4
    nx_dwr = 32
    stride = max(1, u0_test.shape[1] // nx_dwr)
    u0_dwr = u0_test[:n_dwr, ::stride].contiguous()
    regimes = [("ID_eps0.08_sig0.12", 0.08, 0.12), ("OOD_eps0.08_sig0.25", 0.08, 0.25)]
    out: Dict[str, object] = {}

    for rname, eps_v, sig_v in regimes:
        print(f"[AC Pure-Temporal P=1] {rname}...", flush=True)
        u_51 = solve_classical_wce_allencahn(u0_dwr, eps_v, sig_v, idx_51, kx=kx, kt=5, dt=dt_wce, t_record=t_grid)
        u_71 = solve_classical_wce_allencahn(u0_dwr, eps_v, sig_v, idx_71, kx=kx, kt=7, dt=dt_wce, t_record=t_grid)
        u_72 = solve_classical_wce_allencahn(u0_dwr, eps_v, sig_v, idx_72, tri_72, kx=kx, kt=7, dt=dt_wce, t_record=t_grid)
        lm = compute_top20_grad_mask(u_72[:, 0])
        q51 = compute_qois(u_51, t_grid, loc_mask=lm)
        q71 = compute_qois(u_71, t_grid, loc_mask=lm)
        q72 = compute_qois(u_72, t_grid, loc_mask=lm)
        out[rname] = {}
        for qname in ("Q_st", "Q_T", "Q_loc"):
            dq_kt_p1 = float((q71[qname] - q51[qname]).mean().item())
            dq_p_at_kt7 = float((q72[qname] - q71[qname]).mean().item())
            dq_joint = float((q72[qname] - q51[qname]).mean().item())
            out[rname][qname] = {
                "Q_5_1": float(q51[qname].mean().item()),
                "Q_7_1": float(q71[qname].mean().item()),
                "Q_7_2": float(q72[qname].mean().item()),
                "dQ_Kt_pure_P1": dq_kt_p1,
                "dQ_P_at_Kt7": dq_p_at_kt7,
                "dQ_joint_5_1_to_7_2": dq_joint,
            }
            print(
                f"  {qname:5s}: dQ_Kt(P=1)={dq_kt_p1:.4e} | dQ_P(Kt=7)={dq_p_at_kt7:.4e} | "
                f"dQ_joint={dq_joint:.4e}",
                flush=True,
            )
    return out


def run_wce_mc_convergence_and_pareto(
    u0_test: torch.Tensor,
    t_grid: torch.Tensor,
) -> Dict[str, object]:
    """Compare WCE resolution sweep and MC sample sweep against high-N MC truth (Allen-Cahn & Burgers)."""
    kx = 3
    nx_full = u0_test.shape[1]
    n_ic = 4
    u0_sub = u0_test[:n_ic]

    # Allen-Cahn boundary regime (eps=0.08, sig=0.25)
    eps_ac, sig_ac = 0.08, 0.25
    print("[Pareto AC] Computing N_mc=4000 reference on 4 ICs...", flush=True)
    ref_mc_means, ref_mc_vars = [], []
    t0 = time.perf_counter()
    for i in range(n_ic):
        s_mc = solve_mc_allencahn(u0_sub[i], eps_ac, sig_ac, n_mc=4000, kx=kx, dt=2.0e-3, t_max=1.0, seed=1000 + i)
        ref_mc_means.append(s_mc.mean(dim=0))
        ref_mc_vars.append(s_mc.var(dim=0, unbiased=False))
    ref_mc_s = time.perf_counter() - t0
    ref_mean = torch.stack(ref_mc_means)
    ref_var = torch.stack(ref_mc_vars)
    ref_qt = ref_var.mean(dim=1)

    ac_wce_sweep = []
    for kt, p, nx_s, dt_s in [
        (3, 1, 32, 8.0e-3),
        (5, 1, 32, 8.0e-3),
        (5, 1, 64, 4.0e-3),
        (3, 2, 32, 8.0e-3),
        (3, 2, 64, 4.0e-3),
        (5, 2, 32, 8.0e-3),
        (5, 2, 64, 4.0e-3),
        (7, 2, 64, 4.0e-3),
    ]:
        stride = nx_full // nx_s
        u0_s = u0_sub[:, ::stride].contiguous()
        idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=p)
        tri = WickTripleProduct(idx) if p >= 2 else None
        t0 = time.perf_counter()
        u_w = solve_classical_wce_allencahn(u0_s, eps_ac, sig_ac, idx, tri, kx=kx, kt=kt, dt=dt_s, t_record=t_grid[-1:])
        ws = time.perf_counter() - t0
        var_w = (u_w[:, 1:, :, -1] ** 2).sum(dim=1)
        m_w = u_w[:, 0, :, -1]
        if stride > 1:
            m_ref = ref_mean[:, ::stride]
            v_ref = ref_var[:, ::stride]
        else:
            m_ref, v_ref = ref_mean, ref_var
        e_m = float(((m_w - m_ref).pow(2).sum(dim=1).sqrt() / (m_ref.pow(2).sum(dim=1).sqrt() + 1e-12)).mean().item())
        e_v = float(((var_w - v_ref).pow(2).sum(dim=1).sqrt() / (v_ref.pow(2).sum(dim=1).sqrt() + 1e-12)).mean().item())
        e_qt = float(((var_w.mean(dim=1) - ref_qt).abs() / (ref_qt.abs() + 1e-12)).mean().item())
        row = {"Kt": kt, "P": p, "J": idx.num_indices, "Nx": nx_s, "dt": dt_s, "time_s": ws, "e_mean_T": e_m, "e_var_T": e_v, "rel_err_Q_T": e_qt}
        ac_wce_sweep.append(row)
        print(f"  AC WCE ({kt},{p}) Nx={nx_s} dt={dt_s}: {ws:.2f}s | e_var_T={e_v:.4f} | err_Q_T={e_qt:.4f}", flush=True)

    ac_mc_sweep = []
    for n_mc in [64, 128, 256, 500, 1000]:
        t0 = time.perf_counter()
        ms, vs = [], []
        for i in range(n_ic):
            s_mc = solve_mc_allencahn(u0_sub[i], eps_ac, sig_ac, n_mc=n_mc, kx=kx, dt=4.0e-3, t_max=1.0, seed=500 + i)
            ms.append(s_mc.mean(dim=0))
            vs.append(s_mc.var(dim=0, unbiased=False))
        ws = time.perf_counter() - t0
        m_mc = torch.stack(ms)
        v_mc = torch.stack(vs)
        e_m = float(((m_mc - ref_mean).pow(2).sum(dim=1).sqrt() / (ref_mean.pow(2).sum(dim=1).sqrt() + 1e-12)).mean().item())
        e_v = float(((v_mc - ref_var).pow(2).sum(dim=1).sqrt() / (ref_var.pow(2).sum(dim=1).sqrt() + 1e-12)).mean().item())
        e_qt = float(((v_mc.mean(dim=1) - ref_qt).abs() / (ref_qt.abs() + 1e-12)).mean().item())
        row = {"n_mc": n_mc, "Nx": nx_full, "dt": 4.0e-3, "time_s": ws, "e_mean_T": e_m, "e_var_T": e_v, "rel_err_Q_T": e_qt}
        ac_mc_sweep.append(row)
        print(f"  AC MC N={n_mc:4d}: {ws:.2f}s | e_var_T={e_v:.4f} | err_Q_T={e_qt:.4f}", flush=True)

    # Burgers accuracy-matched WCE Pareto sweep (OOD nu=0.02, sig=0.20) vs (7,2,Nx=64,dt=2e-3)
    nu_b, sig_b = 0.02, 0.20
    idx_b72 = MultiIndexSet(num_modes_k=kx * 7, max_order_p=2)
    tri_b72 = WickTripleProduct(idx_b72)
    print("[Pareto Burgers] Computing (7,2,Nx=64,dt=2e-3) reference on 4 ICs...", flush=True)
    t0 = time.perf_counter()
    u_bref = solve_classical_wce_burgers(u0_sub, nu_b, sig_b, idx_b72, tri_b72, kx=kx, kt=7, dt=2.0e-3, t_record=t_grid)
    bref_s = time.perf_counter() - t0
    v_bref = (u_bref[:, 1:] ** 2).sum(dim=1)

    b_wce_sweep = []
    for kt, p, nx_s, dt_s in [
        (3, 1, 32, 8.0e-3),
        (5, 1, 32, 8.0e-3),
        (5, 1, 64, 4.0e-3),
        (3, 2, 32, 8.0e-3),
        (3, 2, 64, 4.0e-3),
        (5, 2, 32, 8.0e-3),
        (5, 2, 64, 4.0e-3),
        (5, 2, 64, 2.0e-3),
    ]:
        stride = nx_full // nx_s
        u0_s = u0_sub[:, ::stride].contiguous()
        idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=p)
        tri = WickTripleProduct(idx)
        t0 = time.perf_counter()
        u_w = solve_classical_wce_burgers(u0_s, nu_b, sig_b, idx, tri, kx=kx, kt=kt, dt=dt_s, t_record=t_grid)
        ws = time.perf_counter() - t0
        v_w = (u_w[:, 1:] ** 2).sum(dim=1)
        v_r = v_bref[:, ::stride] if stride > 1 else v_bref
        m_r = u_bref[:, 0, ::stride] if stride > 1 else u_bref[:, 0]
        e_m = float(((u_w[:, 0] - m_r).pow(2).sum(dim=(1, 2)).sqrt() / (m_r.pow(2).sum(dim=(1, 2)).sqrt() + 1e-12)).mean().item())
        e_v = float(((v_w - v_r).pow(2).sum(dim=(1, 2)).sqrt() / (v_r.pow(2).sum(dim=(1, 2)).sqrt() + 1e-12)).mean().item())
        row = {"Kt": kt, "P": p, "J": idx.num_indices, "Nx": nx_s, "dt": dt_s, "time_s": ws, "e_mean": e_m, "e_var": e_v}
        b_wce_sweep.append(row)
        print(f"  Burgers WCE ({kt},{p}) Nx={nx_s} dt={dt_s}: {ws:.2f}s | e_mean={e_m:.4f} | e_var={e_v:.4f}", flush=True)

    return {
        "n_ic": n_ic,
        "allencahn_ref_mc4000_s": ref_mc_s,
        "allencahn_wce_sweep": ac_wce_sweep,
        "allencahn_mc_sweep": ac_mc_sweep,
        "burgers_ref_Kt7_P2_s": bref_s,
        "burgers_wce_sweep": b_wce_sweep,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nx, nt, kx, kt_act, kt_ref, p_ord = 64, 32, 3, 5, 7, 2
    x_grid = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt)
    gen_te = torch.Generator().manual_seed(2026)
    u0_test = sample_periodic_initial_conditions(12, x_grid, generator=gen_te)

    idx_act = MultiIndexSet(num_modes_k=kx * kt_act, max_order_p=p_ord)
    idx_ref = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=p_ord)
    tri_act = WickTripleProduct(idx_act)
    tri_ref = WickTripleProduct(idx_ref)

    models = {
        "uniform": _load_m2_model(CKPT_DIR / "uniform_seed42.pt", idx_act, nx=nx),
        "signed_comp_energy": _load_m2_model(CKPT_DIR / "signed_comp_energy_seed42.pt", idx_act, nx=nx),
    }

    result = {
        "note": "Phase 2 (Goi S1) CPU diagnostics on Milestone 2 seed-42 checkpoints (2000 epochs, weight_mode0=True) and classical WCE/MC convergence sweeps.",
        "burgers_dwr_4ic_nx32": run_burgers_dwr_audit(
            models, idx_act, idx_ref, tri_act, tri_ref, u0_test, t_grid, nx_dwr=32, n_ic=4, dt_wce=4.0e-3
        ),
        "burgers_dwr_12ic_nx64": run_burgers_dwr_audit(
            models, idx_act, idx_ref, tri_act, tri_ref, u0_test, t_grid, nx_dwr=64, n_ic=12, dt_wce=4.0e-3
        ),
        "allencahn_pure_temporal_p1": run_allencahn_pure_temporal_p1(u0_test, t_grid, dt_wce=4.0e-3),
        "wce_mc_convergence_pareto": run_wce_mc_convergence_and_pareto(u0_test, t_grid),
    }

    out_path = OUT_DIR / "summary_s1_cpu.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
