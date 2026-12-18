"""E1: Test whether Paper B's periodic front trajectory s(t; a) reduces to Galilean shift c*t.

Compares unwrapped tracked front_shift(t) - front_shift(0) against c * t where
c = mean_x(u_0) on L = 1 for the 8 unseen ICs (seed 2026) at nu in {0.04, 0.015}.
Also checks whether the compressive circular-mean tracker exhibits front-jumping
(|Delta s| > 0.1 per dt_rec = 0.05 step).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from src.diagnostics import sample_periodic_initial_conditions, solve_deterministic_burgers


def main() -> None:
    torch.manual_seed(2026)
    x = torch.linspace(0.0, 1.0, 65)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21)
    u0_8 = sample_periodic_initial_conditions(8, x, generator=torch.Generator().manual_seed(2026))
    c_means = u0_8.mean(dim=1)  # (8,)

    results = {
        "seed": 2026,
        "num_ics": 8,
        "n_x": 64,
        "n_t": 21,
        "domain_length": 1.0,
        "ic_spatial_means": [float(v) for v in c_means.tolist()],
        "regimes": {},
    }

    for nu_v in (0.04, 0.015):
        res = solve_deterministic_burgers(u0_8, nu=nu_v, dt=1.0e-3, t_record=t_eval)
        s = res["front_shift"].double()  # (8, 21)
        s_rel = s - s[:, :1]  # relative displacement from t=0
        galilean = c_means.double().unsqueeze(1) * t_eval.double().unsqueeze(0)  # (8, 21)
        diff = s_rel - galilean

        max_dev_per_ic = diff.abs().max(dim=1).values
        rms_dev_per_ic = torch.sqrt((diff ** 2).mean(dim=1))
        step_ds = (s[:, 1:] - s[:, :-1]).abs()
        max_step_ds_per_ic = step_ds.max(dim=1).values
        jump_flags = (step_ds > 0.1).any(dim=1)

        # Also check unwrapped periodic wrap-aware difference in case unwrap had a branch jump
        # Compare |s_rel(T) - c*T| mod 1 signed
        end_err_mod1 = torch.remainder(s_rel[:, -1] - galilean[:, -1] + 0.5, 1.0) - 0.5

        regime_out = {
            "nu": nu_v,
            "gammas": [float(v) for v in res["gamma"].tolist()],
            "s_t0": [float(v) for v in s[:, 0].tolist()],
            "s_rel_T": [float(v) for v in s_rel[:, -1].tolist()],
            "galilean_cT": [float(v) for v in galilean[:, -1].tolist()],
            "max_abs_dev_per_ic": [float(v) for v in max_dev_per_ic.tolist()],
            "rms_dev_per_ic": [float(v) for v in rms_dev_per_ic.tolist()],
            "end_err_mod1_per_ic": [float(v) for v in end_err_mod1.tolist()],
            "max_step_abs_ds_per_ic": [float(v) for v in max_step_ds_per_ic.tolist()],
            "has_step_jump_gt_0p1": [bool(v) for v in jump_flags.tolist()],
            "num_ics_with_jump_gt_0p1": int(jump_flags.sum().item()),
            "median_max_abs_dev": float(max_dev_per_ic.median().item()),
            "median_rms_dev": float(rms_dev_per_ic.median().item()),
            "median_abs_end_err_mod1": float(end_err_mod1.abs().median().item()),
        }
        results["regimes"][f"nu_{nu_v}"] = regime_out
        print(
            f"[E1 nu={nu_v}] median max|s_rel - c*t| = {regime_out['median_max_abs_dev']:.4f}, "
            f"median RMS = {regime_out['median_rms_dev']:.4f}, "
            f"median |end_err mod 1| = {regime_out['median_abs_end_err_mod1']:.4f}, "
            f"jumps(|ds|>0.1) = {regime_out['num_ics_with_jump_gt_0p1']}/8"
        )

    out_dir = Path(__file__).resolve().parents[2] / "results" / "gap_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "e1_galilean_front.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
