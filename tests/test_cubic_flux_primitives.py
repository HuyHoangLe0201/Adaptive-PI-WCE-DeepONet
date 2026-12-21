"""Unit tests verifying algebraic, energy, adjoint, and DWR invariants for cubic-flux SPDE."""

from __future__ import annotations

import math

import torch

from src.diagnostics.dwr_cubic_flux import (
    _cubic_flux_spectral_ops,
    apply_dealias_half,
    apply_dx_dealiased,
    cubic_flux_hess_half,
    cubic_flux_jvp,
    cubic_flux_nl_op,
    cubic_flux_vjp,
    estimate_3way_dwr_cubic_flux,
    solve_classical_wce_cubic_flux,
)
from src.diagnostics.dwr_wce import compute_qois, compute_top20_grad_mask
from src.training.cubic_flux_loss import (
    compute_cubic_flux_collocation_weights,
    sample_sign_changing_periodic_ics,
)
from src.wce.enriched_cubic import EnrichedCubicContraction
from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import WickTripleProduct


def test_cubic_flux_prop1_energy_identity() -> None:
    torch.manual_seed(0)
    nx = 64
    x = torch.linspace(0.0, 1.0, nx + 1, dtype=torch.float64)[:-1]
    omega, dealias_mask, omega_masked = _cubic_flux_spectral_ops(nx, torch.device("cpu"), torch.float64)
    nu, sigma, dt, n_steps = 0.02, 0.20, 1.0e-3, 500
    exp_full = torch.exp(-nu * (omega ** 2) * dt)

    u0 = -0.35 + 0.95 * torch.sin(2 * math.pi * x) - 0.45 * torch.cos(2 * math.pi * x)
    psi_x = math.sqrt(2.0) * torch.cos(2 * math.pi * x)
    ub = u0.clone()
    um = torch.zeros_like(u0)

    lhs = pump = noise = e_prev = 0.0
    for _ in range(n_steps):
        ub_d = apply_dealias_half(ub, dealias_mask)
        um_d = apply_dealias_half(um, dealias_mask)
        r_ub1 = -apply_dx_dealiased((ub_d ** 3) / 3.0, omega_masked)
        r_um1 = -apply_dx_dealiased((ub_d ** 2) * um_d, omega_masked) + sigma * psi_x * ub

        ub_p = torch.fft.irfft(torch.fft.rfft(ub + dt * r_ub1) * exp_full, n=nx)
        um_p = torch.fft.irfft(torch.fft.rfft(um + dt * r_um1) * exp_full, n=nx)

        ub_pd = apply_dealias_half(ub_p, dealias_mask)
        um_pd = apply_dealias_half(um_p, dealias_mask)
        r_ub2 = -apply_dx_dealiased((ub_pd ** 3) / 3.0, omega_masked)
        r_um2 = -apply_dx_dealiased((ub_pd ** 2) * um_pd, omega_masked) + sigma * psi_x * ub_p

        ub_n = torch.fft.irfft(torch.fft.rfft(ub + 0.5 * dt * r_ub1) * exp_full, n=nx) + 0.5 * dt * r_ub2
        um_n = torch.fft.irfft(torch.fft.rfft(um + 0.5 * dt * r_um1) * exp_full, n=nx) + 0.5 * dt * r_um2

        ub_m = 0.5 * (ub + ub_n)
        um_m = 0.5 * (um + um_n)
        e_next = 0.5 * (um_n ** 2).mean().item()
        um_x = torch.fft.irfft(1j * omega * torch.fft.rfft(um_m), n=nx)
        ub_x = torch.fft.irfft(1j * omega * torch.fft.rfft(ub_m), n=nx)
        lhs += (e_next - e_prev) + nu * (um_x ** 2).mean().item() * dt
        pump += ((-ub_m * ub_x) * (um_m ** 2)).mean().item() * dt
        noise += (sigma * psi_x * ub_m * um_m).mean().item() * dt
        e_prev = e_next
        ub, um = ub_n, um_n

    rel_err = abs(lhs - (pump + noise)) / max(abs(lhs), 1.0e-12)
    assert rel_err < 2.0e-3, f"Prop 1 cubic-flux energy identity mismatch: {rel_err:.3e}"


def test_cubic_flux_discrete_adjoint_and_hessian_taylor() -> None:
    torch.manual_seed(7)
    nx = 32
    omega, dealias_mask, omega_masked = _cubic_flux_spectral_ops(nx, torch.device("cpu"), torch.float64)
    for p in (1, 2):
        idx = MultiIndexSet(num_modes_k=2, max_order_p=p)
        tp = WickTripleProduct(idx)
        u = torch.randn((2, idx.num_indices, nx), dtype=torch.float64) * 0.4
        v = torch.randn_like(u) * 0.3
        z = torch.randn_like(u) * 0.3

        jv = cubic_flux_jvp(u, v, idx, omega_masked, dealias_mask, tp)
        jtz = cubic_flux_vjp(u, z, idx, omega_masked, dealias_mask, tp)
        lhs = (jv * z).sum().item()
        rhs = (v * jtz).sum().item()
        assert abs(lhs - rhs) < 1.0e-10, f"Adjointness failed for P={p}: {abs(lhs - rhs):.3e}"

        eps = 1.0e-4
        nl_p = cubic_flux_nl_op(u + eps * v, idx, omega_masked, dealias_mask, tp)
        nl_m = cubic_flux_nl_op(u - eps * v, idx, omega_masked, dealias_mask, tp)
        nl_0 = cubic_flux_nl_op(u, idx, omega_masked, dealias_mask, tp)
        fd_hess = (nl_p - 2.0 * nl_0 + nl_m) / (2.0 * eps ** 2)
        an_hess = cubic_flux_hess_half(u, v, idx, omega_masked, dealias_mask, tp)
        err = (fd_hess - an_hess).norm().item() / an_hess.norm().clamp_min(1.0e-12).item()
        assert err < 1.0e-6, f"Hessian Taylor failed for P={p}: {err:.3e}"


def test_cubic_flux_mass_conservation_and_c23_order1_exactness() -> None:
    torch.manual_seed(11)
    nx = 32
    x = torch.linspace(0.0, 1.0, nx + 1, dtype=torch.float64)[:-1]
    u0 = sample_sign_changing_periodic_ics(3, x, generator=torch.Generator().manual_seed(11))
    assert (u0.amax(dim=1) > 0.2).all() and (u0.amin(dim=1) < -0.2).all()
    assert u0.abs().amax().item() <= 1.35 + 1.0e-12

    idx = MultiIndexSet(num_modes_k=2, max_order_p=2)
    tp = WickTripleProduct(idx)
    ec = EnrichedCubicContraction(idx)
    t_rec = torch.linspace(0.0, 0.5, 11, dtype=torch.float64)
    sol = solve_classical_wce_cubic_flux(
        u0, nu=0.03, sigma=0.15, index_set=idx, triple_product=tp, kx=2, kt=1, dt=5.0e-3, t_max=0.5, t_record=t_rec
    )
    mass_drift = (sol[:, 0].mean(dim=1) - u0.mean(dim=1, keepdim=True)).abs().max().item()
    assert mass_drift < 1.0e-12, f"Mass drift too large: {mass_drift:.3e}"

    omega, dealias_mask, omega_masked = _cubic_flux_spectral_ops(nx, torch.device("cpu"), torch.float64)
    u_rand = torch.randn((2, idx.num_indices, nx), dtype=torch.float64) * 0.5
    nl_23 = cubic_flux_nl_op(u_rand, idx, omega_masked, dealias_mask, enriched_cubic=ec, closure_q=3)
    nl_24 = cubic_flux_nl_op(u_rand, idx, omega_masked, dealias_mask, enriched_cubic=ec, closure_q=4)
    o1_mask = idx.orders <= 1
    diff_01 = (nl_23[:, o1_mask] - nl_24[:, o1_mask]).abs().max().item()
    assert diff_01 < 1.0e-12, f"C_2,3 must match C_2,4 on orders 0,1: {diff_01:.3e}"

    # Verify naive_slope and prop1_flux_comp produce distinct unit-mean weights on sign-changing IC
    u_b = u0.unsqueeze(-1).expand(-1, -1, 4)
    ux_b = torch.fft.irfft(1j * omega * torch.fft.rfft(u0, dim=-1), n=nx).unsqueeze(-1).expand(-1, -1, 4)
    t_g = torch.linspace(0.0, 1.0, 4, dtype=torch.float64)
    nu_b = torch.full((3,), 0.03, dtype=torch.float64)
    w_naive = compute_cubic_flux_collocation_weights("naive_slope", u_b, ux_b, nu=nu_b, t_grid=t_g)
    w_prop1 = compute_cubic_flux_collocation_weights("prop1_flux_comp", u_b, ux_b, nu=nu_b, t_grid=t_g)
    w_icpe = compute_cubic_flux_collocation_weights("prop1_flux_comp_energy", u_b, ux_b, nu=nu_b, t_grid=t_g)
    for w in (w_naive, w_prop1, w_icpe):
        assert abs(w.mean().item() - 1.0) < 1.0e-6
    assert (w_naive - w_prop1).abs().mean().item() > 0.15


def test_cubic_flux_saturated_weights_bounded() -> None:
    nx = 64
    x = torch.linspace(0.0, 1.0, nx + 1, dtype=torch.float64)[:-1]
    omega, _, _ = _cubic_flux_spectral_ops(nx, torch.device("cpu"), torch.float64)
    u0 = sample_sign_changing_periodic_ics(4, x, generator=torch.Generator().manual_seed(21))
    u_b = u0.unsqueeze(-1).expand(-1, -1, 8)
    ux_b = torch.fft.irfft(1j * omega * torch.fft.rfft(u0, dim=-1), n=nx).unsqueeze(-1).expand(-1, -1, 8)
    t_g = torch.linspace(0.0, 1.0, 8, dtype=torch.float64)
    nu_b = torch.full((4,), 0.015, dtype=torch.float64)

    w_unb = compute_cubic_flux_collocation_weights("prop1_unbounded", u_b, ux_b, c_comp=2.0, nu=nu_b, t_grid=t_g)
    w_nsat = compute_cubic_flux_collocation_weights("naive_slope_sat", u_b, ux_b, c_comp=2.0, nu=nu_b, t_grid=t_g)
    w_usat = compute_cubic_flux_collocation_weights("unsigned_flux_sat", u_b, ux_b, c_comp=2.0, nu=nu_b, t_grid=t_g)
    w_psat = compute_cubic_flux_collocation_weights("prop1_sat_energy", u_b, ux_b, c_comp=2.0, nu=nu_b, t_grid=t_g)

    for w in (w_nsat, w_usat, w_psat):
        assert abs(w.mean().item() - 1.0) < 1.0e-6
        assert w.max().item() <= 3.1, f"Saturated weight exceeded bound 3.1: {w.max().item():.4f}"
    assert w_psat.max().item() < w_unb.max().item(), "Expected prop1_sat_energy peak < prop1_unbounded peak"


def test_cubic_flux_clean_shell_dwr_smoke() -> None:
    nx = 32
    x = torch.linspace(0.0, 1.0, nx + 1, dtype=torch.float64)[:-1]
    u0 = sample_sign_changing_periodic_ics(2, x, generator=torch.Generator().manual_seed(99))
    t_rec = torch.linspace(0.0, 1.0, 21, dtype=torch.float64)
    idx_act = MultiIndexSet(num_modes_k=2, max_order_p=2)   # kx=2, kt=1
    idx_ref = MultiIndexSet(num_modes_k=4, max_order_p=2)   # kx=2, kt=2
    tp_act = WickTripleProduct(idx_act)
    tp_ref = WickTripleProduct(idx_ref)

    u_act = solve_classical_wce_cubic_flux(
        u0, nu=0.03, sigma=0.15, index_set=idx_act, triple_product=tp_act, kx=2, kt=1, dt=5.0e-3, t_record=t_rec
    )
    u_ref = solve_classical_wce_cubic_flux(
        u0, nu=0.03, sigma=0.15, index_set=idx_ref, triple_product=tp_ref, kx=2, kt=2, dt=5.0e-3, t_record=t_rec
    )
    lm = compute_top20_grad_mask(u_ref[:, 0])
    dq_true = float((compute_qois(u_ref, t_rec, lm)["Q_st"] - compute_qois(u_act, t_rec, lm)["Q_st"]).mean().item())
    dwr = estimate_3way_dwr_cubic_flux(
        u_act=u_act, res_act=None, u0_col=u0,
        idx_act=idx_act, idx_ref=idx_ref,
        kx=2, kt_act=1, kt_ref=2, p_act=2,
        t_rec=t_rec, nu=0.03, sigma=0.15,
        qname="Q_st", loc_mask=lm, dt=5.0e-3,
        triple_act=tp_act, triple_ref=tp_ref,
    )
    i_fb = float(dwr["eta_total_net"]) / dq_true
    assert 0.80 <= i_fb <= 1.25, f"Clean-shell DWR I_fb out of range: {i_fb:.4f} (dq={dq_true:.3e})"
