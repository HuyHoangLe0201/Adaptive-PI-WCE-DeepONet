"""CPU verification tests for 2D periodic stochastic Allen-Cahn WCE and D_P-gated closure."""

from __future__ import annotations

import torch

from src.models.allencahn_2d_wce import (
    SeparableWCE2DAllenCahnDeepONet,
    compute_2d_allencahn_wce_loss,
    sample_2d_allencahn_ics,
    solve_classical_wce_allencahn_2d,
    solve_mc_allencahn_2d,
)
from src.models.burgers_2d_wce import eval_2d_spacetime_basis
from src.wce.enriched_cubic import EnrichedCubicContraction
from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import WickTripleProduct


def test_2d_allencahn_exact_ic_and_no_mean_projection() -> None:
    torch.manual_seed(0)
    kx, kt = 2, 2
    idx_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=2)
    feats = idx_set.features()
    orders = idx_set.orders

    nx, ny, nt = 8, 8, 5
    x_grid = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    y_grid = torch.linspace(0.0, 1.0, ny + 1)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt)

    u0, coeffs = sample_2d_allencahn_ics(2, x_grid, y_grid, generator=torch.Generator().manual_seed(1))
    assert float(u0.abs().max().item()) <= 0.95 + 1e-6
    eps_n = torch.zeros(2, 1)
    sig_n = torch.zeros(2, 1)
    branch_in = torch.cat([coeffs, eps_n, sig_n], dim=-1)
    sigma = torch.tensor([0.30, 0.50])

    model = SeparableWCE2DAllenCahnDeepONet(
        branch_in_dim=branch_in.shape[-1],
        chaos_feat_dim=feats.shape[-1],
        latent_dim=16,
        hidden_dims=(32, 32),
    )
    u = model(branch_in, u0, feats, orders, x_grid, y_grid, t_grid, sigma)
    assert u.shape == (2, idx_set.num_indices, nx, ny, nt)
    assert torch.allclose(u[:, 0, :, :, 0], u0, atol=1e-6)
    assert torch.allclose(u[:, 1:, :, :, 0], torch.zeros_like(u[:, 1:, :, :, 0]), atol=1e-6)
    # Allen-Cahn is non-conservative: spatial mean of mode 0 changes with t
    mean_diff = (u[:, 0, :, :, -1].mean(dim=(1, 2)) - u0.mean(dim=(1, 2))).abs().max().item()
    assert mean_diff > 1e-5


def test_2d_dp_monotonicity_and_chunk_equivalence() -> None:
    torch.manual_seed(2)
    idx_set = MultiIndexSet(num_modes_k=4, max_order_p=2)
    ec = EnrichedCubicContraction(idx_set)

    # Shape (B, J, Nx, Ny, Nt)
    u = 0.2 * torch.randn(2, idx_set.num_indices, 6, 6, 3)
    d2_big = ec.closure_indicator_dp(u, q_order=2, chunk_size=2048)
    d2_small = ec.closure_indicator_dp(u, q_order=2, chunk_size=64)
    d3_big = ec.closure_indicator_dp(u, q_order=3, chunk_size=2048)
    d3_small = ec.closure_indicator_dp(u, q_order=3, chunk_size=64)
    d4 = ec.closure_indicator_dp(u, q_order=4, chunk_size=64)

    assert torch.allclose(d2_big, d2_small, atol=1e-6)
    assert torch.allclose(d3_big, d3_small, atol=1e-6)
    assert torch.allclose(d4, torch.zeros_like(d4), atol=1e-7)
    assert bool((d3_big >= -1e-7).all())
    assert bool((d2_big >= d3_big - 1e-7).all())
    assert float((d2_big - d3_big).mean().item()) > 0.0


def test_2d_enriched_cubic_order01_exact_agreement() -> None:
    torch.manual_seed(3)
    idx_set = MultiIndexSet(num_modes_k=4, max_order_p=2)
    ec = EnrichedCubicContraction(idx_set)

    u = 0.25 * torch.randn(2, idx_set.num_indices, 6, 6, 3)
    c3 = ec.eval_cubic(u, q_order=3, chunk_size=64)
    c4 = ec.eval_cubic(u, q_order=4, chunk_size=64)
    c3_ref = ec.eval_cubic(u, q_order=3, chunk_size=2048)
    assert torch.allclose(c3, c3_ref, atol=1e-5)

    m01 = idx_set.orders <= 1
    max_diff_01 = (c3[:, m01] - c4[:, m01]).abs().max().item()
    assert max_diff_01 < 1e-5


def test_2d_allencahn_wce_matches_mc() -> None:
    torch.manual_seed(4)
    nx = ny = 12
    kx, kt = 2, 3
    eps, sigma = 0.10, 0.30
    x_grid = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    y_grid = torch.linspace(0.0, 1.0, ny + 1)[:-1]
    t_rec = torch.tensor([0.5, 1.0])

    u0, _ = sample_2d_allencahn_ics(1, x_grid, y_grid, generator=torch.Generator().manual_seed(7))
    wce = solve_classical_wce_allencahn_2d(
        u0,
        eps=eps,
        sigma=sigma,
        kx=kx,
        kt=kt,
        max_order_p=2,
        closure_q_order=4,
        dt=1.0e-2,
        t_max=1.0,
        t_record=t_rec,
        chunk_size=128,
    )
    assert torch.isfinite(wce).all()
    mc = solve_mc_allencahn_2d(
        u0[0],
        eps=eps,
        sigma=sigma,
        n_mc=256,
        kx=kx,
        dt=1.0e-2,
        t_max=1.0,
        seed=42,
        t_record=t_rec,
        batch_chunk=128,
    )
    wce_mean = wce[0, 0]
    wce_var = (wce[0, 1:] ** 2).sum(dim=0)

    rel_mean = (
        (wce_mean[..., -1] - mc["u_mean"][..., -1]).norm()
        / mc["u_mean"][..., -1].norm().clamp_min(1e-8)
    ).item()
    rel_qt = (
        (wce_var[..., -1].mean() - mc["u_var"][..., -1].mean()).abs()
        / mc["u_var"][..., -1].mean().clamp_min(1e-8)
    ).item()
    assert rel_mean < 0.08
    assert rel_qt < 0.35


def test_2d_allencahn_loss_finite_and_grads() -> None:
    torch.manual_seed(5)
    kx, kt = 2, 2
    idx_set = MultiIndexSet(num_modes_k=kx * kt, max_order_p=2)
    tp = WickTripleProduct(idx_set)
    ec = EnrichedCubicContraction(idx_set)
    feats = idx_set.features()
    orders = idx_set.orders

    nx, ny, nt = 8, 8, 5
    x_grid = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    y_grid = torch.linspace(0.0, 1.0, ny + 1)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt)
    psi_all = eval_2d_spacetime_basis(x_grid, y_grid, t_grid, kx=kx, kt=kt)

    u0, coeffs = sample_2d_allencahn_ics(2, x_grid, y_grid, generator=torch.Generator().manual_seed(9))
    eps = torch.tensor([0.08, 0.12])
    sigma = torch.tensor([0.30, 0.50])
    branch_in = torch.cat([coeffs, eps[:, None], sigma[:, None]], dim=-1)

    for q_order in (2, 3):
        model = SeparableWCE2DAllenCahnDeepONet(
            branch_in_dim=branch_in.shape[-1],
            chaos_feat_dim=feats.shape[-1],
            latent_dim=12,
            hidden_dims=(24, 24),
        )
        u_pred = model(branch_in, u0, feats, orders, x_grid, y_grid, t_grid, sigma)
        losses = compute_2d_allencahn_wce_loss(
            u_pred=u_pred,
            eps=eps,
            sigma=sigma,
            psi_all=psi_all,
            t_grid=t_grid,
            index_set=idx_set,
            triple_product=tp,
            enriched_cubic=ec if q_order >= 3 else None,
            closure_q_order=q_order,
            chunk_size=64,
        )
        assert torch.isfinite(losses["total"]).item()
        losses["total"].backward()
        grad_norm = sum(
            p.grad.norm().item() for p in model.parameters() if p.grad is not None
        )
        assert grad_norm > 0.0
