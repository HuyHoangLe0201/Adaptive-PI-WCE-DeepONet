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
