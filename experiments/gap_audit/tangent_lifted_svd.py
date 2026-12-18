"""E7: Test whether deterministic base-flow tangent/amplitude envelopes compress Burgers WCE SVD rank.

Compares multi-IC SVD rank r_99 on layouts (Nx, B*J*Nt) and (Nx*Nt, B*J) across:
- raw Eulerian stochastic modes v_{1:}
- front-shifted modes s(t; a)
- global Gamma-envelope normalization: exp(alpha * int_0^t ||(-d_x u_bar)_+||_inf ds)
- base-flow amplitude normalization: sqrt(u_bar^2 + eps^2)
- deterministic scalar tangent-envelope PDE solution e(x,t;a) solving
  d_t e + d_x(u_bar e) - nu d_xx e = |u_bar| (captures both transport & compressive growth!)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict

import torch

from experiments.gap_audit.wce_modal_alignment_svd import solve_classical_wce_burgers_local
from src.diagnostics import sample_periodic_initial_conditions, solve_deterministic_burgers
from src.wce import MultiIndexSet, WickTripleProduct

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "results" / "gap_audit" / "e7_tangent_lifted_svd.json"


def _solve_scalar_tangent_envelope(
    u_bar: torch.Tensor,
    nu: float,
    t_grid: torch.Tensor,
) -> torch.Tensor:
    """Solve 1D deterministic linear tangent envelope e(x, t; a) on (B, Nx, Nt).

    d_t e + d_x(u_bar * e) - nu * d_xx e = |u_bar|,  e(x, 0) = 0.
    Uses sub-stepped semi-implicit Fourier diffusion + Heun advection on the recorded u_bar.
    """
    bs, nx, nt = u_bar.shape
    device = u_bar.device
    freqs = torch.fft.rfftfreq(nx, d=1.0 / nx, device=device)
    omega = 2.0 * math.pi * freqs
    ik = 1j * omega
    dealias = (freqs.abs() <= (nx // 3)).to(torch.complex64)

    e_out = torch.zeros_like(u_bar)
    e = torch.zeros((bs, nx), device=device, dtype=u_bar.dtype)
    n_sub = 20

    def rhs(e_cur: torch.Tensor, u_cur: torch.Tensor) -> torch.Tensor:
        flux = u_cur * e_cur
        flux_hat = torch.fft.rfft(flux, dim=-1) * dealias
        dflux = torch.fft.irfft(ik * flux_hat, n=nx, dim=-1)
        return -dflux + torch.abs(u_cur)

    for it in range(nt - 1):
        dt_macro = float(t_grid[it + 1] - t_grid[it])
        dt_sub = dt_macro / n_sub
        exp_half = torch.exp(-nu * (omega ** 2) * (0.5 * dt_sub))
        exp_full = torch.exp(-nu * (omega ** 2) * dt_sub)
        u0 = u_bar[:, :, it]
        u1 = u_bar[:, :, it + 1]
        for s in range(n_sub):
            frac0 = s / n_sub
            frac1 = (s + 1) / n_sub
            ua = (1.0 - frac0) * u0 + frac0 * u1
            ub = (1.0 - frac1) * u0 + frac1 * u1
            k1 = rhs(e, ua)
            e_hat = torch.fft.rfft(e, dim=-1)
            k1_hat = torch.fft.rfft(k1, dim=-1)
            e_pred = torch.fft.irfft((e_hat + dt_sub * k1_hat) * exp_full, n=nx, dim=-1)
            k2 = rhs(e_pred, ub)
            e = torch.fft.irfft(
                (e_hat + 0.5 * dt_sub * k1_hat) * exp_full
                + 0.5 * dt_sub * torch.fft.rfft(k2, dim=-1),
                n=nx,
                dim=-1,
            )
        e_out[:, :, it + 1] = e
    return e_out


def _shift_field_fourier(field: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
    """Shift field (B, J, Nx, Nt) by +shifts (B, Nt) -> f(x + s, t)."""
    nx = field.shape[2]
    freqs = torch.fft.rfftfreq(nx, d=1.0 / nx, device=field.device)
    phase = torch.exp(1j * 2.0 * math.pi * freqs.view(1, 1, -1, 1) * shifts.unsqueeze(1).unsqueeze(2))
    f_hat = torch.fft.rfft(field, dim=2)
    return torch.fft.irfft(f_hat * phase, n=nx, dim=2)


def _svd_ranks(mat: torch.Tensor) -> Dict[str, float]:
    s = torch.linalg.svdvals(mat.to(torch.float64))
    e = s ** 2
    cum = torch.cumsum(e, dim=0) / (e.sum() + 1e-18)
    r90 = int((cum < 0.90).sum().item()) + 1
    r99 = int((cum < 0.99).sum().item()) + 1
    r999 = int((cum < 0.999).sum().item()) + 1
    return {"r90": r90, "r99": r99, "r999": r999}


def main() -> None:
    torch.manual_seed(2026)
    device = torch.device("cpu")
    nx = 64
    nt = 21
    n_ic = 8
    kx, kt, p_ord = 3, 5, 2
    sigma = 0.15

    x_grid = torch.linspace(0.0, 1.0, nx + 1, device=device)[:-1]
    t_rec = torch.linspace(0.0, 1.0, nt, device=device)
    gen = torch.Generator(device=device).manual_seed(2026)
    u0 = sample_periodic_initial_conditions(n_ic, x_grid, generator=gen)

    idx_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=p_ord)
    triple = WickTripleProduct(idx_set)

    # Rescale factor sigma^{|alpha|}
    scale = torch.tensor(
        [sigma ** int(o) for o in idx_set.orders], device=device, dtype=torch.float32
    ).view(1, -1, 1, 1)

    results = {}
    for nu in (0.04, 0.015):
        u_wce = solve_classical_wce_burgers_local(
            u0_batch=u0,
            nu=nu,
            sigma=sigma,
            index_set=idx_set,
            triple_product=triple,
            kx=kx,
            kt=kt,
            dt=1.0e-3,
            t_record=t_rec,
        )
        det = solve_deterministic_burgers(u0, nu=nu, dt=1.0e-3, t_record=t_rec)
        u_bar = det["u_bar"]  # (B, Nx, Nt)
        du_dx = det["du_dx"]
        shifts = det["front_shift"]  # (B, Nt)

        v_st = (u_wce / scale)[:, 1:]  # (B, J-1, Nx, Nt)
        # Focus on t > 0 to avoid trivial 0/0 at t=0
        v_nz = v_st[:, :, :, 1:]  # (B, J-1, Nx, Nt-1)
        u_bar_nz = u_bar[:, :, 1:]
        comp_nz = torch.clamp(-du_dx[:, :, 1:], min=0.0)
        shifts_nz = shifts[:, 1:]

        # Cumulative Gamma(t; a)
        comp_max = torch.clamp(-du_dx, min=0.0).amax(dim=1)  # (B, Nt)
        gamma_t = torch.cumulative_trapezoid(comp_max, t_rec, dim=1)  # (B, Nt-1)
        env_gamma = torch.exp(0.5 * gamma_t).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, Nt-1)

        # Scalar tangent envelope PDE e(x,t;a)
        e_tan = _solve_scalar_tangent_envelope(u_bar, nu=nu, t_grid=t_rec)[:, :, 1:]
        e_floor = e_tan.mean(dim=1, keepdim=True).clamp(min=1e-3) * 0.25
        env_tan = (e_tan + e_floor).unsqueeze(1)  # (B, 1, Nx, Nt-1)

        # Base-flow amplitude
        env_ubar = torch.sqrt(u_bar_nz ** 2 + 0.1).unsqueeze(1)

        # Front-shifted
        v_shift = _shift_field_fourier(v_nz, shifts_nz)
        env_tan_shift = _shift_field_fourier(env_tan, shifts_nz)

        reps = {
            "eulerian": v_nz,
            "front_shifted": v_shift,
            "gamma_exp0.5_norm": v_nz / env_gamma,
            "ubar_amp_norm": v_nz / env_ubar,
            "tangent_pde_norm": v_nz / env_tan,
            "tangent_pde_norm_shifted": v_shift / env_tan_shift,
        }

        nu_res = {}
        for rname, tensor in reps.items():
            bs, jm, nxx, ntt = tensor.shape
            m_space = tensor.permute(2, 0, 1, 3).reshape(nxx, bs * jm * ntt)
            m_st = tensor.permute(2, 3, 0, 1).reshape(nxx * ntt, bs * jm)
            nu_res[rname] = {
                "layout_Nx": _svd_ranks(m_space),
                "layout_NxNt": _svd_ranks(m_st),
            }
        results[f"nu_{nu}"] = nu_res

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PATH}")
    for nu_k, d in results.items():
        print(f"=== {nu_k} ===")
        for rname, r in d.items():
            print(
                f"  {rname:26s} | Nx r99={r['layout_Nx']['r99']:2d} | "
                f"NxNt r99={r['layout_NxNt']['r99']:3d} (r90={r['layout_NxNt']['r90']:2d})"
            )


if __name__ == "__main__":
    main()
