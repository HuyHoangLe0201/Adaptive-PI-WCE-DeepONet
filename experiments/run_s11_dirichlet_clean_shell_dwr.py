"""Deterministic clean-shell (3,1)->(5,2) Dirichlet Burgers DWR audit (v28).

Re-runs both Part A (interior-shock, seed 5051) and Part B (wall-impinging, seed 4041)
clean-shell classical WCE truncation audits with ``zero_active_residual=True`` and
signed batch-mean effectivity ``I_tot_2 = eta_tot_2 / dQ_true`` (matching Eq. (13) /
``dwr_wce.py`` / ``dwr_allencahn.py``), eliminating the spurious coarse-grid
``eta_NN_1`` contamination present in pre-v28 Dirichlet clean-shell JSON logs.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.burgers_dirichlet_wce import (
    compute_top20_grad_mask_dirichlet,
    estimate_3way_dwr_burgers_dirichlet,
    sample_dirichlet_burgers_ics,
    sample_dirichlet_burgers_interior_shock_ics,
    solve_classical_wce_burgers_dirichlet,
)
from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import WickTripleProduct


def _run_family(
    name: str,
    sampler,
    seed: int,
    n_test: int = 12,
    n_dwr: int = 4,
    nx: int = 65,
    nt: int = 21,
    kx: int = 3,
    kt_lo: int = 3,
    p_lo: int = 1,
    kt_ref: int = 5,
    p_ref: int = 2,
    dt_wce: float = 2.0e-3,
    dt_adj: float = 4.0e-3,
) -> Dict[str, object]:
    x_grid = torch.linspace(0.0, 1.0, nx, dtype=torch.float32)
    t_grid = torch.linspace(0.0, 1.0, nt, dtype=torch.float32)
    u0_test, _ = sampler(n_test, x_grid, generator=torch.Generator(device="cpu").manual_seed(seed))
    u0_dwr = u0_test[:n_dwr]

    idx_lo = MultiIndexSet(num_modes_k=kx * kt_lo, max_order_p=p_lo)
    idx_ref = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=p_ref)
    tri_lo = WickTripleProduct(idx_lo)
    tri_ref = WickTripleProduct(idx_ref)

    regimes = [
        ("Int_nu0.018_sig0.12", 0.018, 0.12),
        ("Bnd_nu0.008_sig0.20", 0.008, 0.20),
    ]
    fam_out: Dict[str, object] = {
        "seed": seed,
        "n_test": n_test,
        "n_dwr": n_dwr,
        "regimes": {},
    }
    for rname, nu_v, sig_v in regimes:
        t0 = time.perf_counter()
        u_ref = solve_classical_wce_burgers_dirichlet(
            u0_dwr.double(), nu=nu_v, sigma=sig_v,
            index_set=idx_ref, triple_product=tri_ref,
            kx=kx, kt=kt_ref, dt=dt_wce, t_record=t_grid.double(),
        ).float()
        u_lo = solve_classical_wce_burgers_dirichlet(
            u0_dwr.double(), nu=nu_v, sigma=sig_v,
            index_set=idx_lo, triple_product=tri_lo,
            kx=kx, kt=kt_lo, dt=dt_wce, t_record=t_grid.double(),
        ).float()
        loc_mask = compute_top20_grad_mask_dirichlet(u_ref[:, 0])
        dwr = estimate_3way_dwr_burgers_dirichlet(
            u_act=u_lo, u_ref=u_ref, u0_col=u0_dwr,
            idx_act=idx_lo, idx_ref=idx_ref, triple_act=tri_lo, triple_ref=tri_ref,
            kx=kx, kt_act=kt_lo, kt_ref=kt_ref, t_rec=t_grid, loc_mask=loc_mask,
            nu=nu_v, sigma=sig_v, dt_adj=dt_adj,
            compute_nn_second_order=False,
            zero_active_residual=True,
        )
        # Add cancellation diagnostics: |dQ_true| / |dQ_shell_true| and |eta_tot_2| / |dQ_shell_true|
        for qname, rec in dwr.items():
            dq_sh = abs(rec["dQ_shell_true"])
            eps = 1.0e-12
            rec["active_shell_cancel_ratio"] = float(abs(rec["dQ_true"]) / (dq_sh + eps))
            rec["eta_vs_shell_ratio"] = float(abs(rec["eta_tot_2"]) / (dq_sh + eps))
        elapsed = time.perf_counter() - t0
        fam_out["regimes"][rname] = {"elapsed_s": round(elapsed, 2), "qois": dwr}  # type: ignore[index]
        print(f"[{name} | {rname}] ({elapsed:.1f}s)")
        for qname, rec in dwr.items():
            print(
                f"  {qname:5s}: dQ_true={rec['dQ_true']:+.3e} dQ_sh={rec['dQ_shell_true']:+.3e} "
                f"eta_tot={rec['eta_tot_2']:+.3e} eta_NN1={rec['eta_NN_1']:+.1e} "
                f"I_signed={rec['I_tot_2']:+.3f} I_uns={rec['I_tot_2_unsigned']:.3f} "
                f"|dQ|/|dQ_sh|={rec['active_shell_cancel_ratio']:.3f}"
            )
    return fam_out


def main() -> None:
    t_start = time.perf_counter()
    results = {
        "protocol": {
            "Nx": 65,
            "Nt": 21,
            "kx": 3,
            "active_config": [3, 1],
            "ref_config": [5, 2],
            "dt_wce": 2.0e-3,
            "dt_adj": 4.0e-3,
            "zero_active_residual": True,
            "compute_nn_second_order": False,
        },
        "part_a_interior_shock": _run_family(
            "PartA_IntShock", sample_dirichlet_burgers_interior_shock_ics, seed=5051
        ),
        "part_b_wall_impinging": _run_family(
            "PartB_WallImp", sample_dirichlet_burgers_ics, seed=4041
        ),
        "total_elapsed_s": 0.0,
    }
    results["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    out_path = ROOT / "results" / "s11_dirichlet_clean_shell_dwr_v28.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {results['total_elapsed_s']:.2f}s")


if __name__ == "__main__":
    main()
