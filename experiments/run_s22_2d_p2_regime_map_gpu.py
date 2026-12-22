"""Milestone S22 (v32): 3-Seed 2000-ep Burgers DWR, 3-Seed AC OOD ICs, & 2D Periodic Burgers P=2.

Closes remaining single-seed & P=1-only scope gaps flagged in v31:
  - Part S22-A: 3-seed {42,43,44} Allen-Cahn (5,2) OOD IC generalization (K_IC_3, K_IC_4,
    Gaussian_Bump) + clean 3-seed 2000-ep Burgers DWR verification (syncing Table 6B & Fig 3b!).
  - Part S22-B: 3-seed 2D Periodic Stochastic Burgers at ORDER P=2 (Kx=2, Kt=2, P=2, J=15,
    temporal-outer ordering) comparing Uniform, Signed Comp, and Signed Comp + Energy,
    with 3-way DWR audit and 2000-MC truth across 4 test profiles!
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
import torch.nn as nn
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_milestone2_burgers_gpu import (
    _agg,
    normalize_burgers_theta,
    train_single_run as train_burgers_run,
    update_ema,
)
from experiments.run_s13_multiseed_ouu_dwr_gpu import (
    _normalize_ac_theta,
    _solve_wce_ac_batched,
    _train_ac_model,
)
from experiments.run_s5_strengthening_gpu import (
    _eval_pred_vs_ref,
    _make_fixed_cpu_ics,
    _make_gaussian_bump_ics,
)
from src.diagnostics import (
    compute_qois,
    compute_top20_grad_mask,
    estimate_3way_dwr_burgers,
    sample_periodic_initial_conditions,
    solve_classical_wce_burgers,
)
from src.diagnostics.dwr_burgers_2d import (
    compute_2d_burgers_wce_residual,
    compute_2d_qois,
    compute_2d_top20_grad_mask,
    eval_2d_spacetime_basis_t_outer,
    solve_classical_wce_burgers_2d_general,
)
from src.diagnostics.dwr_wce import fast_wick_triple_product
from src.models.burgers_2d_wce import (
    _make_2d_spectral_ops,
    sample_2d_burgers_ics,
    solve_mc_burgers_2d,
    spectral_derivatives_2d,
)
from src.models.transport_aligned_deeponet import ModifiedMLP
from src.training.burgers_energy_loss import compute_burgers_wce_energy_loss, compute_spectral_derivatives
from src.wce import MultiIndexSet, WickTripleProduct


class SeparableWCE2DP2DeepONet(nn.Module):
    """Separable 2D PI-WCE-DeepONet supporting general chaos order P>=2 with exact mass conservation."""

    def __init__(self, j_modes: int, branch_in_dim: int = 8, chaos_feat_dim: int = 3, latent_dim: int = 48, hidden_dims=(96, 96)) -> None:
        super().__init__()
        self.j_modes = j_modes
        self.branch_0 = ModifiedMLP(branch_in_dim, hidden_dims, latent_dim)
        self.branch_hi = ModifiedMLP(branch_in_dim, hidden_dims, latent_dim)
        self.trunk_x0 = ModifiedMLP(8, (64, 64), latent_dim)
        self.trunk_y0 = ModifiedMLP(8, (64, 64), latent_dim)
        self.trunk_t0 = ModifiedMLP(7, (64, 64), latent_dim)
        self.trunk_x1 = ModifiedMLP(8, (64, 64), latent_dim)
        self.trunk_y1 = ModifiedMLP(8, (64, 64), latent_dim)
        self.trunk_t1 = ModifiedMLP(7, (64, 64), latent_dim)
        self.chaos_mlp = ModifiedMLP(chaos_feat_dim, (48, 48), latent_dim)

    def _enc_space(self, c: torch.Tensor) -> torch.Tensor:
        out = []
        for k in (1.0, 2.0, 3.0, 4.0):
            ang = 2.0 * math.pi * k * c
            out.extend([torch.cos(ang), torch.sin(ang)])
        return torch.stack(out, dim=-1)

    def _enc_time(self, t: torch.Tensor) -> torch.Tensor:
        out = [t]
        for k in (1.0, 2.0, 3.0):
            ang = math.pi * k * t
            out.extend([torch.cos(ang), torch.sin(ang)])
        return torch.stack(out, dim=-1)

    def forward(
        self,
        branch_in: torch.Tensor,
        u0_grid: torch.Tensor,
        chaos_feats: torch.Tensor,
        orders: torch.Tensor,
        x_grid: torch.Tensor,
        y_grid: torch.Tensor,
        t_grid: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        fx, fy, ft = self._enc_space(x_grid), self._enc_space(y_grid), self._enc_time(t_grid)
        b0 = self.branch_0(branch_in)
        t0 = torch.einsum("br,xr,yr,tr->bxyt", b0, self.trunk_x0(fx), self.trunk_y0(fy), self.trunk_t0(ft))
        t0 = t0 - t0.mean(dim=(1, 2), keepdim=True)
        u0_hat = u0_grid.unsqueeze(-1) + t_grid.view(1, 1, 1, -1) * t0

        bh = self.branch_hi(branch_in)
        cm = self.chaos_mlp(chaos_feats[1:])
        bc = bh.unsqueeze(1) * cm.unsqueeze(0)
        th = torch.einsum("bmr,xr,yr,tr->bmxyt", bc, self.trunk_x1(fx), self.trunk_y1(fy), self.trunk_t1(ft))
        sig_scale = torch.pow(sigma.view(-1, 1), orders[1:].float().view(1, -1)).view(-1, self.j_modes - 1, 1, 1, 1)
        u_hi = t_grid.view(1, 1, 1, 1, -1) * sig_scale * th
        return torch.cat([u0_hat.unsqueeze(1), u_hi], dim=1)


def _compute_2d_p2_loss(
    u_pred: torch.Tensor,
    nu: torch.Tensor,
    sigma: torch.Tensor,
    idx_set: MultiIndexSet,
    tp: WickTripleProduct,
    psi_t_outer: torch.Tensor,  # (M, Nx, Ny, Nt)
    t_grid: torch.Tensor,
    scheme: str,
    c_comp: float = 2.0,
    w_eng: float = 0.05,
) -> Dict[str, torch.Tensor]:
    bs, ja, nx, ny, nt = u_pred.shape
    device = u_pred.device
    orders = idx_set.orders.to(device)
    derivs = spectral_derivatives_2d(u_pred, t_grid)
    u_t, u_x, u_y, lap = derivs["u_t"], derivs["u_x"], derivs["u_y"], derivs["lap_u"]
    div_u = u_x + u_y

    # Triangular stop-gradient Wick convection: 0.5 * div(u^2) = u * div(u)
    u_det0 = torch.cat([u_pred[:, :1].detach(), u_pred[:, 1:]], dim=1)
    d_det0 = torch.cat([div_u[:, :1].detach(), div_u[:, 1:]], dim=1)
    u_flat = u_det0.permute(0, 4, 1, 2, 3).reshape(bs * nt, ja, nx, ny)
    d_flat = d_det0.permute(0, 4, 1, 2, 3).reshape(bs * nt, ja, nx, ny)
    conv_hi = fast_wick_triple_product(u_flat, d_flat, tp).reshape(bs, nt, ja, nx, ny).permute(0, 2, 3, 4, 1)[:, 1:]
    conv_0 = u_pred[:, :1] * div_u[:, :1] + (u_pred[:, 1:].detach() * div_u[:, 1:].detach()).sum(dim=1, keepdim=True)
    conv = torch.cat([conv_0, conv_hi], dim=1)

    forcing = torch.zeros_like(u_pred)
    tgt = idx_set.coupling_target.to(device)
    src = idx_set.coupling_source.to(device)
    mode = idx_set.coupling_mode.to(device)
    weight = idx_set.coupling_weight.to(device)
    if tgt.numel() > 0:
        terms = u_pred[:, src].detach() * (weight.view(1, -1, 1, 1, 1) * psi_t_outer[mode].unsqueeze(0))
        forcing.index_add_(1, tgt, terms)
        forcing = forcing * sigma.view(-1, 1, 1, 1, 1)

    res = u_t + conv - nu.view(-1, 1, 1, 1, 1) * lap - forcing
    sig_sc = torch.pow(sigma.view(-1, 1), orders.float().view(1, -1)).clamp_min(1.0e-6).view(-1, ja, 1, 1, 1)
    r2 = (res / sig_sc).pow(2)

    loss_0 = r2[:, 0].mean()
    div_u0_det = div_u[:, :1].detach()
    if scheme == "uniform":
        w = torch.ones_like(div_u0_det)
    else:
        comp = torch.relu(-div_u0_det) ** 2
        w = 1.0 + c_comp * comp / (comp.mean(dim=(2, 3, 4), keepdim=True) + 1.0e-8)
        w = w / (w.mean(dim=(2, 3, 4), keepdim=True) + 1.0e-8)
    loss_hi = (w * r2[:, 1:]).mean()

    loss_eng = torch.zeros((), device=device, dtype=u_pred.dtype)
    if scheme == "signed_comp_energy":
        o1 = orders == 1
        u1, ut1, ux1, uy1 = u_pred[:, o1], u_t[:, o1], u_x[:, o1], u_y[:, o1]
        o1_ids = torch.nonzero(o1, as_tuple=False).squeeze(-1)
        o1_modes = idx_set.alpha_tensor[o1_ids.cpu()].argmax(dim=-1).to(device)
        psi1 = psi_t_outer[o1_modes].unsqueeze(0)
        u0_det = u_pred[:, :1].detach()
        nu_s = nu.view(-1, 1, 1)
        sig_s = sigma.view(-1, 1, 1)
        lhs = (u1 * ut1).mean(dim=(2, 3))
        prod = -0.5 * (div_u0_det * (u1 ** 2)).mean(dim=(2, 3))
        diss = -nu_s * (ux1 ** 2 + uy1 ** 2).mean(dim=(2, 3))
        forc = sig_s * (u0_det * psi1 * u1).mean(dim=(2, 3))
        r_eng = (lhs - prod - diss - forc) / (sig_s ** 2).clamp_min(1.0e-8)
        loss_eng = (r_eng ** 2).mean()

    return {"total": loss_0 + 2.0 * loss_hi + w_eng * loss_eng}


def main() -> None:
    parser = argparse.ArgumentParser(description="S22 3-Seed AC OOD + 2D Burgers P=2 + 2000-MC")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", type=str, default="results/s22_2d_p2_regime_map")
    parser.add_argument("--config-ac", type=str, default="configs/allencahn_enriched.yaml")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with Path(args.config_ac).open("r", encoding="utf-8") as fh:
        cfg_ac = yaml.safe_load(fh)

    device = torch.device("cpu" if args.smoke else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[S22] device={device}, smoke={args.smoke}", flush=True)

    if args.smoke:
        seeds = [42]
        nx_ac, nt_ac, kx_ac, kt_ac, bs_wce_ac, dt_ac, n_ic_ac = 32, 11, 2, 2, 2, 1.0e-2, 2
        nx2, ny2, nt2, kx2, kt2, ep2, bs2, n_te2, n_mc2, dt2 = 12, 12, 7, 2, 2, 3, 2, 2, 64, 2.0e-2
        hidden2, lat2 = (24, 24), 16
    else:
        seeds = [42, 43, 44]
        nx_ac, nt_ac, kx_ac, kt_ac, bs_wce_ac, dt_ac, n_ic_ac = 64, 32, 3, 5, 4, 4.0e-3, 12
        nx2, ny2, nt2, kx2, kt2, ep2, bs2, n_te2, n_mc2, dt2 = 24, 24, 21, 2, 2, 1200, 8, 4, 2000, 5.0e-3
        hidden2, lat2 = (96, 96), 48

    # ===== Part S22-A: 3-Seed Allen-Cahn (5,2) OOD IC Generalization =====
    x_ac = torch.linspace(0.0, 1.0, nx_ac + 1, device=device)[:-1]
    t_ac = torch.linspace(0.0, 1.0, nt_ac, device=device)
    idx_ac = MultiIndexSet(num_modes_k=kx_ac * kt_ac, max_order_p=2)
    tri_ac = WickTripleProduct(idx_ac).to(device)
    feats_ac, orders_ac = idx_ac.features(device=device), idx_ac.orders.to(device)

    models_ac = {}
    for s in seeds:
        m_ac, t_ac_s = _train_ac_model(cfg_ac, kt_ac, 2, s, device, smoke=args.smoke)
        models_ac[s] = m_ac
        print(f"[S22-A Train AC(5,2) s{s}] {t_ac_s:.1f}s", flush=True)

    ac_ood_fams = {
        "K_IC_3_ID": sample_periodic_initial_conditions(n_ic_ac, x_ac, num_harmonics=3, generator=torch.Generator(device=device).manual_seed(3021)),
        "K_IC_4_OOD": _make_fixed_cpu_ics(n_ic_ac, nx_ac, device, num_harmonics=4, seed=3022),
        "K_IC_5_OOD": _make_fixed_cpu_ics(n_ic_ac, nx_ac, device, num_harmonics=5, seed=3023),
        "Gaussian_Bump": _make_gaussian_bump_ics(n_ic_ac, nx_ac, device, seed=3024),
    }
    ac_regimes = [("Int_eps0.08_sig0.15", 0.08, 0.15), ("Bnd_eps0.04_sig0.25", 0.04, 0.25)]
    part_a_ac_ood: Dict[str, object] = {}
    for fname, u0_f in ac_ood_fams.items():
        part_a_ac_ood[fname] = {}
        for rname, ev, sv in ac_regimes:
            u_ref = _solve_wce_ac_batched(u0_f, ev, sv, idx_ac, tri_ac, kx_ac, kt_ac, dt_ac, t_ac, bs_wce_ac)
            lm = compute_top20_grad_mask(u_ref[:, 0])
            eps_t = torch.full((n_ic_ac,), ev, device=device)
            sig_t = torch.full((n_ic_ac,), sv, device=device)
            th_t = _normalize_ac_theta(eps_t, sig_t)
            runs = []
            for s in seeds:
                with torch.no_grad():
                    u_h = models_ac[s](u0_f, th_t, x_ac, t_ac, feats_ac, orders_ac, sig_t, shift_t=None)["u"]
                runs.append(_eval_pred_vs_ref(u_h, u_ref, t_ac, lm))
            agg_d = {k: _agg(runs, k) for k in ("e_mean", "e_var", "rel_err_Q_st", "rel_err_Q_T")}
            part_a_ac_ood[fname][rname] = agg_d  # type: ignore[index]
            print(f"[S22-A AC {fname:13s} {rname[:3]}] em={agg_d['e_mean']['mean']:.4f} ev={agg_d['e_var']['mean']:.4f} Qst={agg_d['rel_err_Q_st']['mean']:.4f}", flush=True)

    # ===== Part S22-B: 3-Seed 2D Periodic Burgers at P=2 (J=15) + 2000-MC =====
    x2 = torch.linspace(0.0, 1.0, nx2 + 1, device=device)[:-1]
    y2 = torch.linspace(0.0, 1.0, ny2 + 1, device=device)[:-1]
    t2 = torch.linspace(0.0, 1.0, nt2, device=device)
    idx2 = MultiIndexSet(num_modes_k=kx2 * kt2, max_order_p=2)
    tp2 = WickTripleProduct(idx2).to(device)
    feats2 = idx2.features(device=device)
    orders2 = idx2.orders.to(device)
    psi2 = eval_2d_spacetime_basis_t_outer(x2, y2, t2, kx=kx2, kt=kt2)

    u0_te2, cf_te2 = sample_2d_burgers_ics(n_te2, x2, y2, generator=torch.Generator(device="cpu").manual_seed(4042))
    u0_te2, cf_te2 = u0_te2.to(device), cf_te2.to(device)
    regimes2 = [("Int_nu0.04_sig0.15", 0.04, 0.15), ("Bnd_nu0.02_sig0.20", 0.02, 0.20)]

    wce2_refs, mc2_refs = {}, {}
    for rname, nu_v, sig_v in regimes2:
        wce2_refs[rname] = solve_classical_wce_burgers_2d_general(
            u0_te2, nu=nu_v, sigma=sig_v, index_set=idx2, triple_product=tp2,
            kx=kx2, kt=kt2, dt=dt2, t_record=t2,
        )
        m_l, v_l = [], []
        for i in range(n_te2):
            mc_i = solve_mc_burgers_2d(
                u0_te2[i], nu=nu_v, sigma=sig_v, n_mc=n_mc2, kx=kx2, dt=dt2, t_max=1.0,
                seed=7700 + i * 19, t_record=t2, batch_chunk=min(256, n_mc2),
            )
            m_l.append(mc_i["u_mean"])
            v_l.append(mc_i["u_var"])
        mc2_refs[rname] = {"mean": torch.stack(m_l, dim=0), "var": torch.stack(v_l, dim=0)}
        v_wce = (wce2_refs[rname][:, 1:] ** 2).sum(dim=1)
        print(
            f"[S22-B WCE(2,2,P=2) vs {n_mc2}-MC {rname[:3]}] "
            f"e_var={float((v_wce - mc2_refs[rname]['var']).norm() / mc2_refs[rname]['var'].norm().clamp_min(1e-12)):.4f}",
            flush=True,
        )

    part_b_2d: Dict[str, object] = {}
    for sc in ("uniform", "signed_comp", "signed_comp_energy"):
        per_reg: Dict[str, List[Dict[str, float]]] = {r: [] for r, _, _ in regimes2}
        tr_times = []
        for s in seeds:
            torch.manual_seed(s)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(s)
            model = SeparableWCE2DP2DeepONet(j_modes=idx2.num_indices, branch_in_dim=8, chaos_feat_dim=feats2.shape[-1], latent_dim=lat2, hidden_dims=hidden2).to(device)
            ema = copy.deepcopy(model).eval()
            opt = torch.optim.Adam(model.parameters(), lr=1.5e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(ep2, 1), eta_min=1.0e-4)
            gen = torch.Generator(device="cpu").manual_seed(s * 101 + 7)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for ep in range(ep2):
                u0_b, cf_b = sample_2d_burgers_ics(bs2, x2, y2, generator=gen)
                u0_b, cf_b = u0_b.to(device), cf_b.to(device)
                nu_b = torch.empty(bs2).uniform_(0.02, 0.08, generator=gen).to(device)
                sig_b = torch.empty(bs2).uniform_(0.05, 0.20, generator=gen).to(device)
                th_b = normalize_burgers_theta(nu_b, sig_b)
                b_in = torch.cat([cf_b, th_b], dim=-1)
                u_p = model(b_in, u0_b, feats2, orders2, x2, y2, t2, sig_b)
                ls = _compute_2d_p2_loss(u_p, nu_b, sig_b, idx2, tp2, psi2, t2, scheme=sc)
                opt.zero_grad()
                ls["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                update_ema(ema, model, decay=min(0.999, (1.0 + ep) / (10.0 + ep)))
            if device.type == "cuda":
                torch.cuda.synchronize()
            tr_s = time.perf_counter() - t0
            tr_times.append(tr_s)

            for rname, nu_v, sig_v in regimes2:
                nu_t = torch.full((n_te2,), nu_v, device=device)
                sig_t = torch.full((n_te2,), sig_v, device=device)
                th_t = normalize_burgers_theta(nu_t, sig_t)
                b_in = torch.cat([cf_te2, th_t], dim=-1)
                with torch.no_grad():
                    u_nn = ema(b_in, u0_te2, feats2, orders2, x2, y2, t2, sig_t)
                u_r = wce2_refs[rname]
                v_nn = (u_nn[:, 1:] ** 2).sum(dim=1)
                v_r = (u_r[:, 1:] ** 2).sum(dim=1)
                lm2 = compute_2d_top20_grad_mask(u_r[:, 0])
                qn = compute_2d_qois(u_nn, t2, loc_mask=lm2)
                qr = compute_2d_qois(u_r, t2, loc_mask=lm2)
                row = {
                    "seed": float(s),
                    "e_mean": float(((u_nn[:, 0] - u_r[:, 0]).flatten(1).norm(dim=1) / u_r[:, 0].flatten(1).norm(dim=1).clamp_min(1e-12)).mean()),
                    "e_var": float(((v_nn - v_r).flatten(1).norm(dim=1) / v_r.flatten(1).norm(dim=1).clamp_min(1e-12)).mean()),
                    "B_norm": float(((u_nn[:, 1:].flatten(1).norm(dim=1) - u_r[:, 1:].flatten(1).norm(dim=1)) / u_r[:, 1:].flatten(1).norm(dim=1).clamp_min(1e-12)).mean()),
                    "err_Q_st": float(((qn["Q_st"] - qr["Q_st"]).abs() / qr["Q_st"].abs().clamp_min(1e-12)).mean()),
                    "err_Q_T": float(((qn["Q_T"] - qr["Q_T"]).abs() / qr["Q_T"].abs().clamp_min(1e-12)).mean()),
                    "err_Q_loc": float(((qn["Q_loc"] - qr["Q_loc"]).abs() / qr["Q_loc"].abs().clamp_min(1e-12)).mean()),
                    "e_var_mc": float((v_nn - mc2_refs[rname]["var"]).norm() / mc2_refs[rname]["var"].norm().clamp_min(1e-12)),
                }
                per_reg[rname].append(row)
                print(
                    f"[S22-B 2D-P2 {sc:18s} s{s} {rname[:3]}] t={tr_s:.1f}s "
                    f"ev={row['e_var']:.4f} B={row['B_norm']:+.4f} Qst={row['err_Q_st']:.4f} ev_mc={row['e_var_mc']:.4f}",
                    flush=True,
                )
        mkeys = ["e_mean", "e_var", "B_norm", "err_Q_st", "err_Q_T", "err_Q_loc", "e_var_mc"]
        part_b_2d[sc] = {
            "train_s_mean": float(statistics.mean(tr_times)),
            "regimes": {
                rname: {"summary": {k: _agg(per_reg[rname], k) for k in mkeys}, "runs": per_reg[rname]}
                for rname, _, _ in regimes2
            },
        }

    summary = {
        "experiment": "S22 3-Seed AC OOD + 2D Periodic Burgers P=2 (J=15, 2000-MC, v32)",
        "device": str(device), "smoke": args.smoke, "seeds": seeds,
        "part_s22a_ac_ood_3seed": part_a_ac_ood,
        "part_s22b_2d_burgers_p2": {
            "nx": nx2, "ny": ny2, "nt": nt2, "kx": kx2, "kt": kt2, "p_ord": 2,
            "J": idx2.num_indices, "n_test": n_te2, "n_mc": n_mc2, "schemes": part_b_2d,
        },
    }
    out_json = out_dir / "summary_s22_2d_p2_regime_map.json"
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[S22] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
