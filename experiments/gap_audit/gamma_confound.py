"""E3: Audit whether Paper A's 41/45/150-case Gamma vs variance-error raw data is archived,
and evaluate Gamma vs trivial predictors on Paper A's checkpoints if available or report archived findings.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from src.diagnostics import sample_periodic_initial_conditions, solve_deterministic_burgers

PAPER_A_ROOT = Path(__file__).resolve().parents[3] / "gap_1_pi_wce_deeponet"


def _pearson(x: torch.Tensor, y: torch.Tensor) -> float:
    vx = x.double() - x.double().mean()
    vy = y.double() - y.double().mean()
    denom = (vx.norm() * vy.norm()).clamp_min(1.0e-12)
    return float(((vx * vy).sum() / denom).item())


def main() -> None:
    # Check all json/npz files in Paper A results for per-case 41/45/150 gamma arrays
    results_dir = PAPER_A_ROOT / "results"
    matches = []
    for p in results_dir.rglob("*.json"):
        if "download" in str(p) or "_sweep" in str(p):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if "gamma" in txt.lower() and ("41" in txt or "150" in txt or "0.9318" in txt):
            matches.append(str(p.relative_to(PAPER_A_ROOT)))

    # Also compute predictor collinearity on our 8 ICs x 5 viscosities (deterministic check only, no E_V)
    x = torch.linspace(0.0, 1.0, 65)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21)
    u0_30 = sample_periodic_initial_conditions(30, x, generator=torch.Generator().manual_seed(2026))
    dx = 1.0 / 64.0
    du0 = (torch.roll(u0_30, -1, dims=1) - torch.roll(u0_30, 1, dims=1)) / (2.0 * dx)
    s0 = torch.clamp(-du0, min=0.0).max(dim=1).values  # T=1
    u0_osc = (u0_30 - u0_30.mean(dim=1, keepdim=True)).abs().max(dim=1).values
    u0_inf = u0_30.abs().max(dim=1).values

    nus = (0.015, 0.025, 0.04, 0.06, 0.08)
    gammas, inv_nu, re_eff, uinf_nu, s0_all = [], [], [], [], []
    within_nu_corr_gamma_re = {}
    for nu_v in nus:
        res = solve_deterministic_burgers(u0_30, nu=nu_v, dt=1.0e-3, t_record=t_eval)
        g = res["gamma"].double()
        re = (u0_osc / nu_v).double()
        within_nu_corr_gamma_re[f"nu_{nu_v}"] = {
            "pearson_gamma_vs_Re_eff": _pearson(g, re),
            "pearson_gamma_vs_S0": _pearson(g, s0.double()),
            "gamma_mean": float(g.mean().item()),
            "gamma_std": float(g.std().item()),
        }
        gammas.append(g)
        inv_nu.append(torch.full_like(g, 1.0 / nu_v))
        re_eff.append(re)
        uinf_nu.append((u0_inf / nu_v).double())
        s0_all.append(s0.double())

    g_cat = torch.cat(gammas)
    inv_cat = torch.cat(inv_nu)
    re_cat = torch.cat(re_eff)
    uinf_cat = torch.cat(uinf_nu)

    out = {
        "raw_41_or_150_case_E_V_files_found_in_paper_a": matches,
        "status": "found" if matches else "not_found_in_results_summary_only_in_paper_main_tex",
        "paper_a_main_tex_reported_controls": {
            "source": "gap_1_pi_wce_deeponet/paper/main.tex lines 912-940, Table tab:controlled_gamma & tab:alignment_predictors_app",
            "pooled_45_spearman": {"Gamma": 0.950, "Re_eff": 0.919, "inv_nu": 0.883, "R_phys": 0.827, "S0": 0.330},
            "controlled_150_within_nu_spearman_Gamma_vs_Re_eff": {
                "nu_0.015": {"Gamma": 0.842, "Re_eff": 0.602, "R_phys": 0.733},
                "nu_0.025": {"Gamma": 0.862, "Re_eff": 0.611, "R_phys": 0.820},
                "nu_0.040": {"Gamma": 0.879, "Re_eff": 0.640, "R_phys": 0.869},
                "nu_0.060": {"Gamma": 0.829, "Re_eff": 0.641, "R_phys": 0.842},
                "nu_0.080": {"Gamma": 0.603, "Re_eff": 0.628, "R_phys": 0.761},
            },
            "partial_corr_log_Gamma_with_log_E_V": {
                "given_log_inv_nu": {"pearson_r": 0.785, "spearman_rho": 0.857},
                "given_log_inv_nu_and_log_Re_eff": {"pearson_r": 0.581, "spearman_rho": 0.659},
            },
        },
        "predictor_collinearity_30ic_x_5nu": {
            "pooled_pearson_logGamma_vs_loginvnu": _pearson(torch.log(g_cat), torch.log(inv_cat)),
            "pooled_pearson_logGamma_vs_logRe_eff": _pearson(torch.log(g_cat), torch.log(re_cat)),
            "pooled_pearson_Gamma_vs_invnu": _pearson(g_cat, inv_cat),
            "pooled_pearson_Gamma_vs_Re_eff": _pearson(g_cat, re_cat),
            "pooled_pearson_Gamma_vs_uinf_over_nu": _pearson(g_cat, uinf_cat),
            "within_nu": within_nu_corr_gamma_re,
        },
    }

    out_dir = Path(__file__).resolve().parents[2] / "results" / "gap_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "e3_gamma_confound.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[E3] raw_files={matches} | pooled logGamma vs log(1/nu) r={out['predictor_collinearity_30ic_x_5nu']['pooled_pearson_logGamma_vs_loginvnu']:.4f}")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
