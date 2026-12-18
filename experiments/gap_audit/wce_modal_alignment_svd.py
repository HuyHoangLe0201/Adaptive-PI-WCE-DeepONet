"""E2: Decisive test for Gap 1.1A — does transport alignment reduce multi-IC WCE modal SVD rank?

Reproduces Paper A's modal SVD layout (rescaled Classical WCE fields v = u / sigma^{|alpha|}
reshaped as (J, B * Nx * Nt)) on 8 unseen periodic Burgers ICs (seed 2026, nu=0.04, sigma=0.15)
and checks whether Fourier-shifting every mode field into (a) Galilean frame c*t or
(b) tracked circular-mean front frame s(t; a) reduces r_99 by >= 30% (<= 0.7 * Eulerian r_99).
Also reports spatial trunk layout (Nx, B*J*Nt) and space-time trunk layout (Nx*Nt, B*J),
plus nu = 0.015.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch

from src.diagnostics import sample_periodic_initial_conditions, solve_deterministic_burgers
from src.wce import MultiIndexSet, WickTripleProduct, eval_spacetime_basis


def _fast_triple_product(
    u_state: torch.Tensor, v_state: torch.Tensor, triple_product: WickTripleProduct, chunk: int = 2048
) -> torch.Tensor:
    out = torch.zeros_like(u_state)
    idx_a, idx_b, idx_c, vals = (
        triple_product.idx_a,
        triple_product.idx_b,
        triple_product.idx_c,
        triple_product.values,
    )
    n_nnz = idx_a.numel()
    view_shape = (1, -1) + (1,) * (u_state.ndim - 2)
    for start in range(0, n_nnz, chunk):
        end = min(start + chunk, n_nnz)
        terms = (
            u_state[:, idx_a[start:end]]
            * v_state[:, idx_b[start:end]]
            * vals[start:end].view(view_shape).to(dtype=u_state.dtype)
        )
        out.index_add_(1, idx_c[start:end], terms)
    return out


def solve_classical_wce_burgers_local(
    u0_batch: torch.Tensor,
    nu: float,
    sigma: float,
    index_set: MultiIndexSet,
    triple_product: WickTripleProduct,
    kx: int,
    kt: int,
    dt: float = 1.0e-3,
    t_max: float = 1.0,
    t_record: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact replica of Paper A's vectorized Heun + spectral diffusion Classical WCE Burgers solver."""
    bs, n_x = u0_batch.shape
    device = u0_batch.device
    j_modes = index_set.num_indices
    n_steps = int(round(t_max / dt))

    x_grid = torch.linspace(0.0, 1.0, n_x + 1, device=device)[:-1]
    t_all = torch.linspace(0.0, t_max, n_steps + 1, device=device)
    psi_all = eval_spacetime_basis(x_grid, t_all, kx, kt, t_max=t_max)

    freqs = torch.fft.rfftfreq(n_x, d=1.0 / n_x, device=device)
    omega = 2.0 * math.pi * freqs
    dealias_mask = (freqs.abs() <= (n_x // 3)).to(torch.complex64)
    exp_full = torch.exp(-nu * (omega ** 2) * dt)

    tgt = index_set.coupling_target.to(device)
    src = index_set.coupling_source.to(device)
    mode = index_set.coupling_mode.to(device)
    weight = index_set.coupling_weight.to(device).view(1, -1, 1, 1)
    psi_weighted = sigma * weight * psi_all[mode].unsqueeze(0)

    u = torch.zeros((bs, j_modes, n_x), device=device, dtype=u0_batch.dtype)
    u[:, 0, :] = u0_batch

    rec_map: dict[int, list[int]] = {}
    u_rec: torch.Tensor | None = None
    if t_record is not None:
        u_rec = torch.zeros((bs, j_modes, n_x, int(t_record.numel())), device=device, dtype=u.dtype)
        for out_idx, tv in enumerate(t_record.detach().cpu().tolist()):
            st = int(round(float(tv) / dt))
            rec_map.setdefault(st, []).append(out_idx)
        for out_idx in rec_map.get(0, []):
            u_rec[:, :, :, out_idx] = u

    for step in range(n_steps):
        u_hat1 = torch.fft.rfft(u, dim=-1) * dealias_mask
        ux1 = torch.fft.irfft(1j * omega * u_hat1, n=n_x, dim=-1)
        k1 = -_fast_triple_product(u, ux1, triple_product)
        if tgt.numel() > 0:
            k1.index_add_(1, tgt, u[:, src] * psi_weighted[:, :, :, step])

        u_stage = torch.fft.irfft(
            torch.fft.rfft(u + dt * k1, dim=-1) * exp_full, n=n_x, dim=-1
        )
        u_hat2 = torch.fft.rfft(u_stage, dim=-1) * dealias_mask
        ux2 = torch.fft.irfft(1j * omega * u_hat2, n=n_x, dim=-1)
        k2 = -_fast_triple_product(u_stage, ux2, triple_product)
        if tgt.numel() > 0:
            k2.index_add_(1, tgt, u_stage[:, src] * psi_weighted[:, :, :, step + 1])

        u_det_diff = torch.fft.irfft(
            torch.fft.rfft(u + 0.5 * dt * k1, dim=-1) * exp_full, n=n_x, dim=-1
        )
        u = u_det_diff + 0.5 * dt * k2

        if u_rec is not None:
            for out_idx in rec_map.get(step + 1, []):
                u_rec[:, :, :, out_idx] = u

    return u_rec if u_rec is not None else u


def fourier_shift_periodic_modes(
    field: torch.Tensor, shift_t: torch.Tensor, domain_length: float = 1.0
) -> torch.Tensor:
    """Shift periodic field (B, J, Nx, Nt) to co-moving frame f(x + s(b, t) mod L, t)."""
    bs, j_modes, n_x, n_t = field.shape
    freqs = torch.fft.rfftfreq(n_x, d=domain_length / n_x, device=field.device)
    omega = (2.0 * math.pi * freqs).view(1, 1, -1, 1)
    f_hat = torch.fft.rfft(field, dim=2)
    phase = omega * shift_t.view(bs, 1, 1, n_t)
    rot = torch.complex(torch.cos(phase), torch.sin(phase))
    return torch.fft.irfft(f_hat * rot, n=n_x, dim=2)


def svd_rank_metrics(mat: torch.Tensor) -> dict:
    s = torch.linalg.svdvals(mat.double())
    total_sq = float((s ** 2).sum().item())
    cum = torch.sqrt(
        torch.clamp(torch.flip(torch.cumsum(torch.flip(s ** 2, [0]), 0), [0]), min=0.0)
        / max(total_sq, 1.0e-30)
    )
    r99 = int(s.numel())
    r999 = int(s.numel())
    for r in range(1, s.numel()):
        val = float(cum[r].item())
        if val <= 1.0e-2 and r99 == s.numel():
            r99 = r
        if val <= 1.0e-3 and r999 == s.numel():
            r999 = r
    tail_err = {}
    for r in (4, 8, 16, 32, 48, 64):
        tail_err[f"e_{r}"] = float(cum[r].item()) if r < s.numel() else 0.0
    return {
        "shape": list(mat.shape),
        "r_99": r99,
        "r_99_9": r999,
        **tail_err,
        "top8_sv": [float(v) for v in s[:8].tolist()],
    }


def eval_all_layouts(v_wce: torch.Tensor) -> dict:
    bs, j_m, n_x, n_t = v_wce.shape
    return {
        "modal_J_BXT": svd_rank_metrics(v_wce.permute(1, 0, 2, 3).reshape(j_m, -1)),
        "spatial_X_BJT": svd_rank_metrics(v_wce.permute(2, 0, 1, 3).reshape(n_x, -1)),
        "spacetime_XT_BJ": svd_rank_metrics(v_wce.permute(2, 3, 0, 1).reshape(n_x * n_t, -1)),
    }


def main() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(2026)
    torch.set_num_threads(4)

    idx = MultiIndexSet(num_modes_k=15, max_order_p=2)
    tri = WickTripleProduct(idx)
    x = torch.linspace(0.0, 1.0, 65)[:-1]
    t_eval = torch.linspace(0.0, 1.0, 21)
    u0_8 = sample_periodic_initial_conditions(8, x, generator=torch.Generator().manual_seed(2026))
    c_means = u0_8.mean(dim=1)
    galilean_shift = c_means.unsqueeze(1) * t_eval.unsqueeze(0)

    sigma = 0.15
    scale = (sigma ** idx.orders).view(1, -1, 1, 1)

    out = {
        "meta": {
            "M": 15,
            "P": 2,
            "J": idx.num_indices,
            "kx": 3,
            "kt": 5,
            "sigma": sigma,
            "seed": 2026,
            "n_x": 64,
            "n_t": 21,
            "dt": 1.0e-3,
        },
        "regimes": {},
    }

    for nu_v in (0.04, 0.015):
        u_wce = solve_classical_wce_burgers_local(
            u0_8, nu_v, sigma, idx, tri, 3, 5, dt=1.0e-3, t_record=t_eval
        )
        v_eu = u_wce / scale

        det = solve_deterministic_burgers(u0_8, nu=nu_v, dt=1.0e-3, t_record=t_eval)
        s_tracked = det["front_shift"]

        v_gal = fourier_shift_periodic_modes(v_eu, galilean_shift)
        v_trk = fourier_shift_periodic_modes(v_eu, s_tracked)

        single_eu_r99 = [
            svd_rank_metrics(v_eu[b : b + 1].permute(1, 0, 2, 3).reshape(idx.num_indices, -1))["r_99"]
            for b in range(8)
        ]

        res_eu = eval_all_layouts(v_eu)
        res_gal = eval_all_layouts(v_gal)
        res_trk = eval_all_layouts(v_trk)

        o1_mask = idx.orders == 1
        o0_mask = idx.orders == 0
        spatial_by_order = {
            "order0_eulerian_X_BT": svd_rank_metrics(v_eu[:, o0_mask].permute(2, 0, 1, 3).reshape(64, -1)),
            "order0_galilean_X_BT": svd_rank_metrics(v_gal[:, o0_mask].permute(2, 0, 1, 3).reshape(64, -1)),
            "order0_tracked_X_BT": svd_rank_metrics(v_trk[:, o0_mask].permute(2, 0, 1, 3).reshape(64, -1)),
            "order1_eulerian_X_BJT": svd_rank_metrics(v_eu[:, o1_mask].permute(2, 0, 1, 3).reshape(64, -1)),
            "order1_galilean_X_BJT": svd_rank_metrics(v_gal[:, o1_mask].permute(2, 0, 1, 3).reshape(64, -1)),
            "order1_tracked_X_BJT": svd_rank_metrics(v_trk[:, o1_mask].permute(2, 0, 1, 3).reshape(64, -1)),
        }

        r99_eu = res_eu["modal_J_BXT"]["r_99"]
        r99_gal = res_gal["modal_J_BXT"]["r_99"]
        r99_trk = res_trk["modal_J_BXT"]["r_99"]

        out["regimes"][f"nu_{nu_v}"] = {
            "nu": nu_v,
            "single_ic_modal_r99_list": single_eu_r99,
            "single_ic_modal_r99_ic0": single_eu_r99[0],
            "eulerian": res_eu,
            "galilean": res_gal,
            "tracked": res_trk,
            "spatial_by_order": spatial_by_order,
            "ratio_modal_r99_gal_over_eu": r99_gal / max(r99_eu, 1),
            "ratio_modal_r99_trk_over_eu": r99_trk / max(r99_eu, 1),
            "ratio_spatial_r99_gal_over_eu": res_gal["spatial_X_BJT"]["r_99"] / max(res_eu["spatial_X_BJT"]["r_99"], 1),
            "ratio_spatial_r99_trk_over_eu": res_trk["spatial_X_BJT"]["r_99"] / max(res_eu["spatial_X_BJT"]["r_99"], 1),
        }
        print(
            f"[E2 nu={nu_v}] Modal (J, BXT) r99: Eu={r99_eu} -> Gal={r99_gal} ({r99_gal/r99_eu:.3f}x), "
            f"Trk={r99_trk} ({r99_trk/r99_eu:.3f}x) | single ICs={single_eu_r99} | "
            f"Spatial (X, BJT) r99: Eu={res_eu['spatial_X_BJT']['r_99']} -> "
            f"Gal={res_gal['spatial_X_BJT']['r_99']}, Trk={res_trk['spatial_X_BJT']['r_99']}"
        )

    out["elapsed_s"] = time.perf_counter() - t0
    out_dir = Path(__file__).resolve().parents[2] / "results" / "gap_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "e2_wce_modal_alignment_svd.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {out['elapsed_s']:.2f}s")


if __name__ == "__main__":
    main()
