"""Unit tests for Paper B (Gap 1.1) mathematical and algorithmic primitives."""

from __future__ import annotations

import math

import pytest
import torch

from src.diagnostics import (
    sample_front_aware_collocation,
    sample_periodic_initial_conditions,
    solve_deterministic_burgers,
)
from src.models import TransportAlignedPIWCEDeepONet
from src.wce import EnrichedCubicContraction, MultiIndexSet, eval_wick_hermite_basis


def test_zero_mode_mass_conservation_and_ic_variance() -> None:
    torch.manual_seed(42)
    idx = MultiIndexSet(num_modes_k=6, max_order_p=2)
    x = torch.linspace(0.0, 1.0, 65)[:-1]
    t = torch.linspace(0.0, 1.0, 11)
    u0 = sample_periodic_initial_conditions(3, x, generator=torch.Generator().manual_seed(7))
    theta = torch.randn(3, 2)
    sig = torch.tensor([0.10, 0.15, 0.25])
    shift_t = 0.2 * t.unsqueeze(0).expand(3, -1)

    model = TransportAlignedPIWCEDeepONet(
        branch_sensors=64,
        param_dim=2,
        chaos_feat_dim=idx.features().shape[-1],
        branch_hidden_dims=(32, 32),
        trunk_hidden_dims=(32, 32),
        chaos_embed_dims=(32, 32),
        latent_dim_r=32,
        mean_latent_dim_r=16,
        order1_latent_dim_r=16,
        exact_mass_conservation=True,
    )
    out = model(
        u0,
        theta,
        x,
        t,
        idx.features(),
        idx.orders,
        sig,
        shift_t=shift_t,
    )["u"]  # (B, J, Nx, Nt)

    # Exact initial condition & zero initial variance
    assert torch.allclose(out[:, 0, :, 0], u0, atol=1.0e-5)
    init_var = (out[:, 1:, :, 0] ** 2).sum(dim=1)
    assert float(init_var.abs().max().item()) == 0.0

    # Exact periodic mean conservation across all t
    mass_t0 = out[:, 0, :, :1].mean(dim=1)  # (B, 1)
    mass_all = out[:, 0, :, :].mean(dim=1)  # (B, Nt)
    max_drift = float((mass_all - mass_t0).abs().max().item())
    assert max_drift < 1.0e-6


def test_transport_aligned_periodicity_and_autograd() -> None:
    torch.manual_seed(11)
    idx = MultiIndexSet(num_modes_k=4, max_order_p=2)
    x_eval = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], requires_grad=True)
    t_eval = torch.tensor([0.0, 0.5, 1.0], requires_grad=True)

    u0 = sample_periodic_initial_conditions(
        2, torch.linspace(0.0, 1.0, 65)[:-1], generator=torch.Generator().manual_seed(99)
    )
    theta = torch.zeros(2, 2)
    sig = torch.tensor([0.12, 0.20])
    shift_t = torch.tensor([[0.1, 0.3, 0.7], [0.2, 0.6, 1.1]])

    model = TransportAlignedPIWCEDeepONet(
        branch_sensors=64,
        param_dim=2,
        chaos_feat_dim=idx.features().shape[-1],
        branch_hidden_dims=(24, 24),
        trunk_hidden_dims=(24, 24),
        chaos_embed_dims=(24, 24),
        latent_dim_r=24,
        mean_latent_dim_r=16,
        order1_latent_dim_r=16,
        exact_mass_conservation=False,
    )
    # Test both shift_t=None and shift_t != None paths
    u_eu = model(u0, theta, x_eval, t_eval, idx.features(), idx.orders, sig, shift_t=None)["u"]
    u_al = model(u0, theta, x_eval, t_eval, idx.features(), idx.orders, sig, shift_t=shift_t)["u"]
    assert torch.allclose(u_eu[:, :, 0, :], u_eu[:, :, -1, :], atol=1.0e-5)
    assert torch.allclose(u_al[:, :, 0, :], u_al[:, :, -1, :], atol=1.0e-5)

    loss = (u_al ** 2).sum()
    gx, gt = torch.autograd.grad(loss, (x_eval, t_eval))
    assert torch.isfinite(gx).all()
    assert torch.isfinite(gt).all()


def test_enriched_cubic_exact_mc_and_monotonic_dp() -> None:
    torch.manual_seed(123)
    idx = MultiIndexSet(num_modes_k=6, max_order_p=2)
    cubic = EnrichedCubicContraction(idx)
    u_modes = torch.randn(2, idx.num_indices, 12, dtype=torch.float64) * 0.25
    u_modes[:, 0, :] += 0.8

    c22 = cubic.eval_cubic(u_modes, q_order=2)
    c23 = cubic.eval_cubic(u_modes, q_order=3)
    c24 = cubic.eval_cubic(u_modes, q_order=4)

    # Order-0 & Order-1 cubic must be identically exact already at Q = 3
    o01 = idx.orders <= 1
    assert torch.allclose(c23[:, o01], c24[:, o01], atol=1.0e-12)
    assert torch.allclose(c22[:, 0], c24[:, 0], atol=1.0e-12)

    # Compare C_{2,4} against Gauss-Hermite / dense quadrature via exact 5-pt Gauss-Hermite?
    # Better: high-order tensor Monte Carlo with antithetic variance check or exact known single-mode u = a*H_0 + b*H_1
    u_1d = torch.zeros(1, idx.num_indices, 4, dtype=torch.float64)
    a = torch.tensor([0.5, -0.3, 1.1, 0.2], dtype=torch.float64)
    b = torch.tensor([0.4, 0.6, -0.2, 0.7], dtype=torch.float64)
    m_id = idx.index_to_id[(1, 0, 0, 0, 0, 0)]
    u_1d[0, 0] = a
    u_1d[0, m_id] = b
    # Exact projection of (a + b * xi)^3 onto H_0 = 1, H_1 = xi, H_2 = (xi^2 - 1)/sqrt(2):
    # (a + b xi)^3 = (a^3 + 3 a b^2) H_0 + (3 a^2 b + 3 b^3) H_1 + (3 sqrt(2) a b^2) H_2 + b^3 sqrt(6) H_3
    exact_0 = a**3 + 3.0 * a * (b**2)
    exact_1 = 3.0 * (a**2) * b + 3.0 * (b**3)
    exact_2 = 3.0 * math.sqrt(2.0) * a * (b**2)
    m2_id = idx.index_to_id[(2, 0, 0, 0, 0, 0)]
    pred_24 = cubic.eval_cubic(u_1d, q_order=4)
    assert torch.allclose(pred_24[0, 0], exact_0, atol=1.0e-12)
    assert torch.allclose(pred_24[0, m_id], exact_1, atol=1.0e-12)
    assert torch.allclose(pred_24[0, m2_id], exact_2, atol=1.0e-12)

    # Monotonic D_{2, Q} and threshold selection
    d2 = cubic.closure_indicator_dp(u_modes, q_order=2)
    d3 = cubic.closure_indicator_dp(u_modes, q_order=3)
    d4 = cubic.closure_indicator_dp(u_modes, q_order=4)
    assert float(d4.abs().max().item()) == 0.0
    assert (d2 >= d3 - 1.0e-14).all()
    assert (d3 >= -1.0e-14).all()
    assert cubic.select_q_order(u_modes, tol_dp=1.0e-12) in (3, 4)
    assert cubic.select_q_order(u_modes, tol_dp=10.0) == 2


def test_gamma_viscosity_monotonicity_and_collocation_weights() -> None:
    x = torch.linspace(0.0, 1.0, 65)[:-1]
    t_rec = torch.linspace(0.0, 1.0, 21)
    u0 = sample_periodic_initial_conditions(1, x, generator=torch.Generator().manual_seed(2026)).squeeze(0)

    g_high = float(solve_deterministic_burgers(u0, 0.08, dt=1.0e-3, t_record=t_rec)["gamma"].item())
    g_mid = float(solve_deterministic_burgers(u0, 0.04, dt=1.0e-3, t_record=t_rec)["gamma"].item())
    res_low = solve_deterministic_burgers(u0, 0.02, dt=1.0e-3, t_record=t_rec)
    g_low = float(res_low["gamma"].item())
    assert g_high < g_mid < g_low

    col = sample_front_aware_collocation(
        res_low["du_dx"].unsqueeze(0),
        num_samples=128,
        alpha=0.65,
        uniform_mix=0.35,
        generator=torch.Generator().manual_seed(5),
    )
    assert torch.allclose(col["probs"].sum(dim=-1), torch.ones(1), atol=1.0e-5)
    assert (col["probs"] > 0).all()
    assert torch.allclose(col["weights"].mean(dim=-1), torch.ones(1), atol=1.0e-5)


def test_exact_allencahn_frechet_adjoint_identity() -> None:
    from src.diagnostics.dwr_wce import fast_wick_triple_product
    from src.wce import WickTripleProduct

    torch.manual_seed(77)
    idx = MultiIndexSet(num_modes_k=6, max_order_p=2)
    triple = WickTripleProduct(idx)
    bs, nx = 2, 16
    u = torch.randn(bs, idx.num_indices, nx, dtype=torch.float64) * 0.25
    u[:, 0] += 0.6
    v = torch.randn_like(u)
    z = torch.randn_like(u)

    # Forward Frechet derivative DC_{P,P}(u)[v] = Pi(v * Pi(u^2)) + 2 Pi(u * Pi(u * v))
    u2 = fast_wick_triple_product(u, u, triple)
    uv = fast_wick_triple_product(u, v, triple)
    d_fwd = fast_wick_triple_product(v, u2, triple) + 2.0 * fast_wick_triple_product(u, uv, triple)

    # Exact adjoint (DC_{P,P}(u))*[z] = Pi(Pi(u^2) * z) + 2 Pi(u * Pi(u * z))
    uz = fast_wick_triple_product(u, z, triple)
    d_adj = fast_wick_triple_product(u2, z, triple) + 2.0 * fast_wick_triple_product(u, uz, triple)

    lhs = (d_fwd * z).sum()
    rhs = (v * d_adj).sum()
    assert torch.allclose(lhs, rhs, rtol=1.0e-10, atol=1.0e-10)

    # Finite-difference check on C_{P,P}(u + eps * v)
    eps = 1.0e-6
    up = u + eps * v
    um = u - eps * v
    cp = fast_wick_triple_product(up, fast_wick_triple_product(up, up, triple), triple)
    cm = fast_wick_triple_product(um, fast_wick_triple_product(um, um, triple), triple)
    d_fd = (cp - cm) / (2.0 * eps)
    assert torch.allclose(d_fwd, d_fd, rtol=1.0e-6, atol=1.0e-6)


def test_active_tangent_eta_nn_net_and_rba_weights() -> None:
    from src.diagnostics.dwr_allencahn import (
        solve_active_tangent_allencahn,
        solve_classical_wce_allencahn,
    )
    from src.diagnostics.dwr_wce import (
        compute_qois,
        solve_active_tangent_burgers,
        solve_classical_wce_burgers,
    )
    from src.training.burgers_energy_loss import (
        compute_collocation_weights,
        compute_spectral_derivatives,
    )
    from src.wce import WickTripleProduct, eval_spacetime_basis

    # 1. RBA weights are positive and unit-mean
    du = torch.randn(2, 16, 8)
    rsq = torch.rand(2, 16, 8) + 1.0e-3
    w_rba = compute_collocation_weights("rba", du, res_sq=rsq, c_comp=2.0)
    assert (w_rba > 0).all()
    assert torch.allclose(w_rba.mean(), torch.tensor(1.0), atol=1.0e-5)

    # 2. Burgers active tangent recovers QoI error on a small PDE residual perturbation
    kx, kt = 2, 2
    idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=1)
    triple = WickTripleProduct(idx)
    nx, nt = 16, 21
    x = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    t = torch.linspace(0.0, 1.0, nt)
    u0 = sample_periodic_initial_conditions(1, x, generator=torch.Generator().manual_seed(3))
    nu, sig = 0.06, 0.12
    u_ref = solve_classical_wce_burgers(u0, nu, sig, idx, triple, kx=kx, kt=kt, dt=5.0e-3, t_record=t)
    # Perturb stochastic modes slightly so residual is non-zero
    u_pert = u_ref.clone()
    u_pert[:, 1:] = 0.85 * u_ref[:, 1:]
    derivs = compute_spectral_derivatives(u_pert, t)
    psi = eval_spacetime_basis(x, t, kx, kt, t_max=1.0)
    forcing = torch.zeros_like(u_pert)
    tgt, src, mode, wt = (
        idx.coupling_target,
        idx.coupling_source,
        idx.coupling_mode,
        idx.coupling_weight.view(1, -1, 1, 1),
    )
    forcing.index_add_(1, tgt, u_pert[:, src] * (sig * wt * psi[mode].unsqueeze(0)))
    from src.diagnostics.dwr_wce import fast_wick_triple_product
    bs, ja = u_pert.shape[0], u_pert.shape[1]
    conv = fast_wick_triple_product(
        u_pert.permute(0, 3, 1, 2).reshape(bs * nt, ja, nx),
        derivs["u_x"].permute(0, 3, 1, 2).reshape(bs * nt, ja, nx),
        triple,
    ).reshape(bs, nt, ja, nx).permute(0, 2, 3, 1)
    res_act = derivs["u_t"] + conv - nu * derivs["u_xx"] - forcing
    e_tan = solve_active_tangent_burgers(
        u_pert, res_act, u0, idx, triple, kx=kx, kt_act=kt, t_rec=t, nu=nu, sigma=sig, dt=5.0e-3
    )
    err_true = float((u_ref[:, 1:] - u_pert[:, 1:]).norm().item())
    err_tan_diff = float(((u_ref[:, 1:] - u_pert[:, 1:]) - e_tan[:, 1:]).norm().item())
    assert err_tan_diff < 0.35 * err_true

    # 3. Allen-Cahn active tangent runs cleanly and tracks perturbed stochastic error
    idx_ac = MultiIndexSet(num_modes_k=kx * kt, max_order_p=2)
    triple_ac = WickTripleProduct(idx_ac)
    eps_ac = 0.08
    u_ac_ref = solve_classical_wce_allencahn(
        u0, eps_ac, sig, idx_ac, triple_ac, kx=kx, kt=kt, dt=5.0e-3, t_record=t
    )
    u_ac_pert = u_ac_ref.clone()
    u_ac_pert[:, 1:] = 0.9 * u_ac_ref[:, 1:]
    d_ac = compute_spectral_derivatives(u_ac_pert, t)
    f_ac = torch.zeros_like(u_ac_pert)
    t2, s2, m2, w2 = (
        idx_ac.coupling_target,
        idx_ac.coupling_source,
        idx_ac.coupling_mode,
        idx_ac.coupling_weight.view(1, -1, 1, 1),
    )
    f_ac.index_add_(1, t2, u_ac_pert[:, s2] * (sig * w2 * psi[m2].unsqueeze(0)))
    flat_ac = u_ac_pert.permute(0, 3, 1, 2).reshape(bs * nt, idx_ac.num_indices, nx)
    c2 = fast_wick_triple_product(flat_ac, flat_ac, triple_ac)
    c3 = fast_wick_triple_product(flat_ac, c2, triple_ac).reshape(
        bs, nt, idx_ac.num_indices, nx
    ).permute(0, 2, 3, 1)
    res_ac = d_ac["u_t"] - (eps_ac ** 2) * d_ac["u_xx"] - u_ac_pert + c3 - f_ac
    e_ac_tan = solve_active_tangent_allencahn(
        u_ac_pert, res_ac, u0, idx_ac, triple_ac, kx=kx, kt_act=kt, t_rec=t, eps=eps_ac, sigma=sig, dt=5.0e-3
    )
    err_ac_true = float((u_ac_ref[:, 1:] - u_ac_pert[:, 1:]).norm().item())
    err_ac_diff = float(((u_ac_ref[:, 1:] - u_ac_pert[:, 1:]) - e_ac_tan[:, 1:]).norm().item())
    assert err_ac_diff < 0.40 * err_ac_true
    q_ref = compute_qois(u_ac_ref, t)["Q_st"].item()
    assert q_ref > 0.0


def test_mc_allencahn_even_kx_ito_drift() -> None:
    from src.diagnostics.dwr_allencahn import solve_mc_allencahn
    from src.wce.spacetime_basis import eval_spatial_fourier_basis

    nx = 32
    x = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    u0 = torch.full((nx,), 0.05)
    # With kx=2, e_x = [1, sqrt(2)*cos(2*pi*x)], so sum_k e_k(x)^2 = 1 + 2*cos^2(2*pi*x) != 2.
    e_x = eval_spatial_fourier_basis(x, 2, domain_length=1.0)
    var_rate = (e_x ** 2).sum(dim=-1)
    assert not torch.allclose(var_rate, torch.full_like(var_rate, 2.0))
    # Small u0 makes u^3 negligible, so exact Ito mean is u0 * exp(t_max) independent of var_rate(x).
    u_mc = solve_mc_allencahn(u0, eps=0.0, sigma=0.50, n_mc=4000, kx=2, dt=1.0e-2, t_max=0.5, seed=99)
    exact_mean = 0.05 * math.exp(0.5)
    rel_mean_err = float(((u_mc.mean(dim=0) - exact_mean).abs() / exact_mean).max().item())
    assert rel_mean_err < 0.04


def test_allencahn_p1_exact_frechet_adjoint_and_hessian() -> None:
    from src.diagnostics.dwr_allencahn import _allencahn_p1_hess, _allencahn_p1_jvp
    from src.diagnostics.dwr_wce import fast_wick_triple_product
    from src.wce.multi_index import MultiIndexSet
    from src.wce.wick_hermite import WickTripleProduct

    torch.manual_seed(123)
    bs, nx = 2, 16

    # P=1 exact Taylor check & self-adjointness
    idx1 = MultiIndexSet(num_modes_k=4, max_order_p=1)
    j1 = idx1.num_indices
    u1 = torch.randn(bs, j1, nx, dtype=torch.float64) * 0.4
    v1 = torch.randn(bs, j1, nx, dtype=torch.float64) * 0.4
    z1 = torch.randn(bs, j1, nx, dtype=torch.float64) * 0.4

    def _c_p1(x: torch.Tensor) -> torch.Tensor:
        x0, xk = x[:, :1], x[:, 1:]
        c0 = x0 ** 3 + 3.0 * x0 * (xk ** 2).sum(dim=1, keepdim=True)
        c1 = 3.0 * (x0 ** 2) * xk
        return torch.cat([c0, c1], dim=1)

    jvp_v = _allencahn_p1_jvp(u1, v1)
    jvp_z = _allencahn_p1_jvp(u1, z1)
    assert torch.allclose((jvp_v * z1).sum(), (v1 * jvp_z).sum(), atol=1e-12)

    eps = 1.0e-3
    hess_v = _allencahn_p1_hess(u1, v1)
    rem_lin = (_c_p1(u1 + eps * v1) - _c_p1(u1) - eps * jvp_v).abs().max().item()
    rem_quad = (_c_p1(u1 + eps * v1) - _c_p1(u1) - eps * jvp_v - (eps ** 2) * hess_v).abs().max().item()
    assert rem_lin < 5.0 * (eps ** 2) * 10.0
    assert rem_quad < 1.0e-2 * rem_lin

    # P=2 exact Taylor check & self-adjointness
    idx2 = MultiIndexSet(num_modes_k=3, max_order_p=2)
    tri2 = WickTripleProduct(idx2)
    tri2.values = tri2.values.double()
    j2 = idx2.num_indices
    u2 = torch.randn(bs, j2, nx, dtype=torch.float64) * 0.3
    v2 = torch.randn(bs, j2, nx, dtype=torch.float64) * 0.3
    z2 = torch.randn(bs, j2, nx, dtype=torch.float64) * 0.3

    def _c_p2(x: torch.Tensor) -> torch.Tensor:
        x2 = fast_wick_triple_product(x, x, tri2)
        return fast_wick_triple_product(x, x2, tri2)

    def _jvp_p2(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        x2 = fast_wick_triple_product(x, x, tri2)
        xv = fast_wick_triple_product(x, v, tri2)
        return fast_wick_triple_product(x2, v, tri2) + 2.0 * fast_wick_triple_product(x, xv, tri2)

    def _hess_p2(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        vv = fast_wick_triple_product(v, v, tri2)
        xv = fast_wick_triple_product(x, v, tri2)
        return fast_wick_triple_product(x, vv, tri2) + 2.0 * fast_wick_triple_product(v, xv, tri2)

    assert torch.allclose((_jvp_p2(u2, v2) * z2).sum(), (v2 * _jvp_p2(u2, z2)).sum(), atol=1e-12)
    r2_lin = (_c_p2(u2 + eps * v2) - _c_p2(u2) - eps * _jvp_p2(u2, v2)).abs().max().item()
    r2_quad = (_c_p2(u2 + eps * v2) - _c_p2(u2) - eps * _jvp_p2(u2, v2) - (eps ** 2) * _hess_p2(u2, v2)).abs().max().item()
    assert r2_quad < 1.0e-2 * r2_lin


def test_burgers_second_order_dwr_hessian_improves_effectivity() -> None:
    from src.diagnostics.dwr_wce import (
        compute_qois,
        estimate_3way_dwr_burgers,
        fast_wick_triple_product,
        solve_classical_wce_burgers,
    )
    from src.training.burgers_energy_loss import compute_spectral_derivatives
    from src.wce.multi_index import MultiIndexSet
    from src.wce.spacetime_basis import eval_spacetime_basis
    from src.wce.wick_hermite import WickTripleProduct

    kx, kt, nx, nt, bs = 2, 2, 32, 21, 2
    nu, sig = 0.05, 0.20
    x = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    t = torch.linspace(0.0, 1.0, nt)
    u0 = torch.stack([torch.sin(2 * math.pi * x), 0.7 * torch.cos(2 * math.pi * x)], dim=0)

    idx_act = MultiIndexSet(num_modes_k=kx * kt, max_order_p=2)
    tri_act = WickTripleProduct(idx_act)
    u_ref = solve_classical_wce_burgers(u0, nu, sig, idx_act, tri_act, kx=kx, kt=kt, dt=5.0e-3, t_record=t)

    # Perturb stochastic modes significantly to make quadratic Hessian term nonzero
    u_pert = u_ref.clone()
    u_pert[:, 1:] = 0.6 * u_ref[:, 1:]
    derivs = compute_spectral_derivatives(u_pert, t)
    psi = eval_spacetime_basis(x, t, kx, kt, t_max=1.0)
    forcing = torch.zeros_like(u_pert)
    forcing.index_add_(
        1,
        idx_act.coupling_target,
        u_pert[:, idx_act.coupling_source] * (sig * idx_act.coupling_weight.view(1, -1, 1, 1) * psi[idx_act.coupling_mode].unsqueeze(0)),
    )
    ja = idx_act.num_indices
    conv = fast_wick_triple_product(
        u_pert.permute(0, 3, 1, 2).reshape(bs * nt, ja, nx),
        derivs["u_x"].permute(0, 3, 1, 2).reshape(bs * nt, ja, nx),
        tri_act,
    ).reshape(bs, nt, ja, nx).permute(0, 2, 3, 1)
    res_act = derivs["u_t"] + conv - nu * derivs["u_xx"] - forcing

    out = estimate_3way_dwr_burgers(
        u_pert, res_act, u0, idx_act, idx_act, kx=kx, kt_act=kt, kt_ref=kt, p_act=2,
        t_rec=t, nu=nu, sigma=sig, qname="Q_st", dt=5.0e-3, triple_act=tri_act, triple_ref=tri_act,
    )
    for k in ("eta_NN_hess", "eta_NN_net", "eta_NN_net_abs_mean", "rho_lin_ic_mean"):
        assert k in out
    assert math.isclose(
        out["eta_NN_net"],
        out["eta_NN_adj"] + out["eta_NN_quad"] + out["eta_NN_hess"],
        rel_tol=1e-6,
        abs_tol=1e-9,
    )
    dq_true = float((compute_qois(u_ref, t)["Q_st"] - compute_qois(u_pert, t)["Q_st"]).mean().item())
    assert abs(out["eta_NN_net"] - dq_true) < 0.25 * abs(dq_true)
    # Also verify exact PDE-Hessian Taylor identity on nonlinear Burgers operator
    v_tan = torch.randn(bs, ja, nx, nt, dtype=torch.float64) * 0.05
    u_d = u_pert.double()
    tri_d = WickTripleProduct(idx_act)
    tri_d.values = tri_d.values.double()
    freqs = torch.fft.rfftfreq(nx, d=1.0 / nx, dtype=torch.float64)
    omega = 2.0 * math.pi * freqs
    mask = (freqs.abs() <= (nx // 3)).to(torch.complex128)
    def _n_burgers(state: torch.Tensor) -> torch.Tensor:
        sf = state.permute(0, 3, 1, 2).reshape(bs * nt, ja, nx)
        s2 = fast_wick_triple_product(sf, sf, tri_d).reshape(bs, nt, ja, nx).permute(0, 2, 3, 1)
        return 0.5 * torch.fft.irfft(1j * omega.view(1, 1, -1, 1) * (torch.fft.rfft(s2, dim=2) * mask.view(1, 1, -1, 1)), n=nx, dim=2)
    eps = 1.0e-3
    uv_f = fast_wick_triple_product(
        u_d.permute(0, 3, 1, 2).reshape(bs * nt, ja, nx),
        v_tan.permute(0, 3, 1, 2).reshape(bs * nt, ja, nx),
        tri_d,
    ).reshape(bs, nt, ja, nx).permute(0, 2, 3, 1)
    d1 = torch.fft.irfft(1j * omega.view(1, 1, -1, 1) * (torch.fft.rfft(uv_f, dim=2) * mask.view(1, 1, -1, 1)), n=nx, dim=2)
    d2 = _n_burgers(v_tan)
    rem = (_n_burgers(u_d + eps * v_tan) - _n_burgers(u_d) - eps * d1 - (eps ** 2) * d2).abs().max().item()
    assert rem < 1.0e-12


def test_allencahn_p1_dwr_order_feedback_sharpness() -> None:
    from src.diagnostics.dwr_allencahn import (
        estimate_3way_dwr_allencahn,
        solve_classical_wce_allencahn,
    )
    from src.diagnostics.dwr_wce import compute_qois
    from src.wce.multi_index import MultiIndexSet
    from src.wce.wick_hermite import WickTripleProduct

    kx, kt, nx, nt = 3, 3, 32, 21
    eps_ac, sig, dt = 0.08, 0.25, 8.0e-3
    x = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    t = torch.linspace(0.0, 1.0, nt)
    u0 = sample_periodic_initial_conditions(2, x, generator=torch.Generator().manual_seed(2026))

    idx_act = MultiIndexSet(num_modes_k=kx * kt, max_order_p=1)
    idx_ref = MultiIndexSet(num_modes_k=kx * kt, max_order_p=2)
    tri_act = WickTripleProduct(idx_act)
    tri_ref = WickTripleProduct(idx_ref)

    u_act = solve_classical_wce_allencahn(u0, eps_ac, sig, idx_act, tri_act, kx=kx, kt=kt, dt=dt, t_record=t)
    u_ref = solve_classical_wce_allencahn(u0, eps_ac, sig, idx_ref, tri_ref, kx=kx, kt=kt, dt=dt, t_record=t)
    dq_true = float((compute_qois(u_ref, t)["Q_st"] - compute_qois(u_act, t)["Q_st"]).mean().item())
    assert abs(dq_true) > 1.0e-5

    dwr = estimate_3way_dwr_allencahn(
        u_act=u_act, res_act=None, u0_col=u0, idx_act=idx_act, idx_ref=idx_ref,
        kx=kx, kt_act=kt, kt_ref=kt, p_act=1, t_rec=t, eps=eps_ac, sigma=sig,
        qname="Q_st", dt=dt, triple_act=tri_act, triple_ref=tri_ref,
    )
    i_p = float(dwr["eta_P_net"]) / dq_true
    assert 0.85 <= i_p <= 1.25, f"Expected I_P in [0.85, 1.25], got {i_p:.4f}"


def test_mc_burgers_matches_wce_moments() -> None:
    from src.diagnostics.dwr_wce import solve_classical_wce_burgers, solve_mc_burgers
    from src.wce.multi_index import MultiIndexSet
    from src.wce.wick_hermite import WickTripleProduct

    kx, kt, nx, nt = 3, 5, 32, 21
    nu, sig, dt = 0.04, 0.15, 4.0e-3
    x = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    t = torch.linspace(0.0, 1.0, nt)
    u0 = sample_periodic_initial_conditions(1, x, generator=torch.Generator().manual_seed(17)).squeeze(0)

    idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=2)
    tri = WickTripleProduct(idx)
    u_wce = solve_classical_wce_burgers(u0.unsqueeze(0), nu, sig, idx, tri, kx=kx, kt=kt, dt=dt, t_record=t)[0]
    wce_mean = u_wce[0]
    wce_var = (u_wce[1:] ** 2).sum(dim=0)

    mc = solve_mc_burgers(u0, nu=nu, sigma=sig, n_mc=512, kx=kx, dt=dt, t_max=1.0, seed=42, t_record=t, batch_chunk=128)
    rel_mean = float(((mc["u_mean"] - wce_mean).norm() / (wce_mean.norm() + 1e-12)).item())
    rel_var = float(((mc["u_var"] - wce_var).norm() / (wce_var.norm() + 1e-12)).item())
    assert rel_mean < 0.05, f"Burgers MC mean mismatch: {rel_mean:.4f}"
    assert (mc["u_var"] >= 0.0).all()
    assert float(mc["u_var"][:, -1].mean().item()) > 0.0
    assert rel_var < 0.30, f"Burgers MC variance mismatch: {rel_var:.4f}"
    assert float(mc["Q_st_se"].item()) > 0.0


def test_algorithm1_programmatic_loop_terminates() -> None:
    from src.diagnostics.dwr_allencahn import run_algorithm1_loop, solve_classical_wce_allencahn
    from src.wce.multi_index import MultiIndexSet
    from src.wce.wick_hermite import WickTripleProduct

    kx, nx, nt = 2, 16, 11
    eps_ac, sig, dt = 0.08, 0.20, 1.0e-2
    x = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    t = torch.linspace(0.0, 1.0, nt)
    u0 = sample_periodic_initial_conditions(1, x, generator=torch.Generator().manual_seed(5))

    nodes = [(2, 1), (3, 1), (2, 2), (3, 2)]
    states = {}
    for kt_c, p_c in nodes:
        idx_c = MultiIndexSet(num_modes_k=kx * kt_c, max_order_p=p_c)
        tri_c = WickTripleProduct(idx_c)
        states[(kt_c, p_c)] = solve_classical_wce_allencahn(
            u0, eps_ac, sig, idx_c, tri_c, kx=kx, kt=kt_c, dt=dt, t_record=t
        )
    idx_ref = MultiIndexSet(num_modes_k=kx * 3, max_order_p=2)
    tri_ref = WickTripleProduct(idx_ref)
    u_ref = states[(3, 2)]

    # Very loose tolerance stops immediately at start_node
    res_stop = run_algorithm1_loop(
        states_by_node=states, u_ref=u_ref, idx_ref=idx_ref, u0_col=u0,
        eps=eps_ac, sigma=sig, kx=kx, kt_ref=3, t_rec=t, qname="Q_st",
        tau_qoi=1.0, start_node=(2, 1), kt_ladder=(2, 3), p_ladder=(1, 2),
        max_iters=4, dt=dt, triple_ref=tri_ref,
    )
    assert res_stop["converged"] is True
    assert res_stop["steps_taken"] == 1
    assert res_stop["final_node"] == [2, 1]

    # Tight tolerance advances along dominant axis and terminates cleanly
    res_adv = run_algorithm1_loop(
        states_by_node=states, u_ref=u_ref, idx_ref=idx_ref, u0_col=u0,
        eps=eps_ac, sigma=sig, kx=kx, kt_ref=3, t_rec=t, qname="Q_st",
        tau_qoi=1.0e-4, start_node=(2, 1), kt_ladder=(2, 3), p_ladder=(1, 2),
        max_iters=4, dt=dt, triple_ref=tri_ref,
    )
    assert res_adv["steps_taken"] >= 2
    assert res_adv["final_node"] != [2, 1]


def test_algorithm1_uses_sum_of_abs_and_nn_callback(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.diagnostics.dwr_allencahn as dwr_ac
    from src.wce.multi_index import MultiIndexSet
    from src.wce.wick_hermite import WickTripleProduct

    kx, nx, nt = 2, 8, 5
    x = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    t = torch.linspace(0.0, 1.0, nt)
    u0 = torch.full((1, nx), 0.5)
    idx_ref = MultiIndexSet(num_modes_k=kx * 2, max_order_p=1)
    tri_ref = WickTripleProduct(idx_ref)
    u_dummy = torch.zeros((1, idx_ref.num_indices, nx, nt))
    r_dummy = torch.zeros_like(u_dummy)
    states = {(2, 1): u_dummy.clone()}
    res_map = {(2, 1): r_dummy.clone()}
    calls = {"n": 0}

    def _fake_dwr(**kwargs):
        # First call has exact sign cancellation: |sum| = 0.0 <= 1e-3, sum|.| = 2.0e-3 > 1e-3
        if calls["n"] == 0:
            return {
                "eta_NN_net": -1.0e-3,
                "eta_Kt_net": 1.0e-3,
                "eta_P_net": 0.0,
                "eta_corner_net": 0.0,
                "eta_total_net_v2": 0.0,
                "recommended_axis": "NN",
            }
        # After live NN refinement callback runs, all components drop below tolerance
        return {
            "eta_NN_net": -2.0e-4,
            "eta_Kt_net": 2.0e-4,
            "eta_P_net": 0.0,
            "eta_corner_net": 0.0,
            "eta_total_net_v2": 0.0,
            "recommended_axis": "NN",
        }

    def _on_nn(node, step):
        calls["n"] += 1
        return u_dummy.clone(), r_dummy.clone()

    monkeypatch.setattr(dwr_ac, "estimate_3way_dwr_allencahn", _fake_dwr)
    out = dwr_ac.run_algorithm1_loop(
        states_by_node=states, u_ref=u_dummy, idx_ref=idx_ref, u0_col=u0,
        eps=0.08, sigma=0.20, kx=kx, kt_ref=2, t_rec=t, qname="Q_st",
        tau_qoi=1.0e-3, res_by_node=res_map, start_node=(2, 1),
        kt_ladder=(2,), p_ladder=(1,), max_iters=4, dt=0.05,
        triple_ref=tri_ref, on_refine_nn=_on_nn,
    )
    assert calls["n"] == 1
    assert out["converged"] is True
    assert out["trace"][0]["action"] == "refine_NN_live"
    assert abs(out["trace"][0]["eta_abs_sum"] - 2.0e-3) < 1.0e-12
    assert out["trace"][1]["action"] == "STOP"


def test_burgers_2d_mass_conservation_and_mc_parity() -> None:
    from src.models.burgers_2d_wce import (
        SeparableWCE2DDeepONet,
        compute_2d_burgers_loss,
        eval_2d_spacetime_basis,
        sample_2d_burgers_ics,
        solve_classical_wce_burgers_2d,
        solve_mc_burgers_2d,
    )

    torch.manual_seed(7)
    nx, ny, nt, kx, kt = 16, 16, 11, 3, 3
    nu, sig, dt = 0.05, 0.15, 5.0e-3
    x = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    y = torch.linspace(0.0, 1.0, ny + 1)[:-1]
    t = torch.linspace(0.0, 1.0, nt)
    u0, coeffs = sample_2d_burgers_ics(2, x, y, generator=torch.Generator().manual_seed(11))

    # 1. Classical 2D WCE exact periodic mass conservation on mode 0
    u_wce = solve_classical_wce_burgers_2d(u0, nu=nu, sigma=sig, kx=kx, kt=kt, dt=dt, t_record=t)
    mass_init = u0.mean(dim=(1, 2))
    mass_t = u_wce[:, 0].mean(dim=(1, 2))
    assert (mass_t - mass_init.unsqueeze(-1)).abs().max().item() < 1.0e-5

    # 2. Sanity agreement with 2D Ito MC on sample 0
    mc = solve_mc_burgers_2d(u0[0], nu=nu, sigma=sig, n_mc=256, kx=kx, dt=dt, seed=42, t_record=t, batch_chunk=64)
    wce_mean = u_wce[0, 0]
    wce_var = (u_wce[0, 1:] ** 2).sum(dim=0)
    rel_mean = float(((mc["u_mean"] - wce_mean).norm() / (wce_mean.norm() + 1e-12)).item())
    rel_var = float(((mc["u_var"] - wce_var).norm() / (wce_var.norm() + 1e-12)).item())
    assert rel_mean < 0.06, f"2D Burgers MC mean mismatch: {rel_mean:.4f}"
    assert rel_var < 0.45, f"2D Burgers MC variance mismatch: {rel_var:.4f}"

    # 3. Separable 2D DeepONet exact mass conservation + all 4 loss schemes differentiable
    net = SeparableWCE2DDeepONet(branch_in_dim=8, chaos_feat_dim=2, latent_dim=16, hidden_dims=(32, 32))
    params = torch.tensor([[nu, sig], [nu, sig]], dtype=torch.float32)
    b_in = torch.cat([coeffs, params], dim=-1)
    c_feats = torch.tensor([[ix / float(kx), it / float(kt)] for ix in range(kx) for it in range(kt)], dtype=torch.float32)
    u_pred = net(b_in, u0, c_feats, x, y, t, params[:, 1])
    pred_mass_err = (u_pred[:, 0].mean(dim=(1, 2)) - mass_init.unsqueeze(-1)).abs().max().item()
    assert pred_mass_err < 1.0e-6

    psi = eval_2d_spacetime_basis(x, y, t, kx=kx, kt=kt)
    for scheme in ("uniform", "unsigned_grad", "signed_comp", "signed_comp_energy"):
        out_l = compute_2d_burgers_loss(u_pred, params[:, 0], params[:, 1], psi, t, scheme=scheme)
        assert torch.isfinite(out_l["total"])


def test_quartic_var_dwr_gradient_consistency() -> None:
    from src.diagnostics.dwr_allencahn import estimate_ouu_risk_dwr_allencahn
    from src.diagnostics.dwr_wce import fast_wick_triple_product
    from src.wce.multi_index import MultiIndexSet
    from src.wce.wick_hermite import WickTripleProduct

    torch.manual_seed(23)
    kx, kt, nx, nt = 2, 2, 16, 11
    idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=2)
    tri = WickTripleProduct(idx)
    tri.values = tri.values.double()
    u_act = torch.randn((1, idx.num_indices, nx, nt), dtype=torch.float64) * 0.25
    u_act[:, 0] += 0.8
    res_act = torch.randn_like(u_act) * 1.0e-3
    u0 = u_act[:, 0, :, 0].clone()
    u_tar = torch.full((nx,), 0.7, dtype=torch.float64)
    t_rec = torch.linspace(0.0, 1.0, nt, dtype=torch.float64)
    beta_risk = 1.5
    eps_sd = 1.0e-12

    def _risk_scalar(u_T_in: torch.Tensor) -> torch.Tensor:
        e_q1 = ((u_T_in[:, 0] - u_tar.unsqueeze(0)) ** 2).mean(dim=-1)
        e_q1 = e_q1 + (u_T_in[:, 1:] ** 2).sum(dim=1).mean(dim=-1)
        u2 = fast_wick_triple_product(u_T_in, u_T_in, tri)
        q2m = u2.mean(dim=-1)
        vq2 = (q2m[:, 1:] ** 2).sum(dim=-1)
        return (e_q1 + beta_risk * torch.sqrt(vq2 + eps_sd))[0]

    # Verify autograd terminal derivative matches central finite difference
    u_T_var = u_act[:, :, :, -1].detach().clone().requires_grad_(True)
    r_val = _risk_scalar(u_T_var)
    grad_ad = torch.autograd.grad(r_val, u_T_var)[0]
    direction = torch.randn_like(u_T_var)
    direction = direction / direction.norm()
    h = 1.0e-6
    fd_dir = ((_risk_scalar(u_T_var.detach() + h * direction) - _risk_scalar(u_T_var.detach() - h * direction)) / (2.0 * h)).item()
    ad_dir = (grad_ad * direction).sum().item()
    assert abs(ad_dir - fd_dir) / (abs(fd_dir) + 1.0e-12) < 1.0e-6

    out = estimate_ouu_risk_dwr_allencahn(
        u_act=u_act, res_act=res_act, u0_col=u0, u_tar=u_tar,
        idx_act=idx, kx=kx, kt_act=kt, t_rec=t_rec,
        eps=0.08, sigma=0.20, beta_risk=beta_risk, triple_act=tri, dt=1.0e-2,
    )
    assert torch.isfinite(out["eta_risk_NN"]).all()
    assert out["z_T_norm"] > 0.0
