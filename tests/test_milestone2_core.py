"""CPU unit tests for Milestone 2 core modules (Theorem 1 energy loss & Theorem 2 DWR)."""

from __future__ import annotations

import torch

from src.diagnostics import (
    compute_qois,
    compute_top20_grad_mask,
    estimate_3way_dwr_burgers,
    sample_periodic_initial_conditions,
    solve_classical_wce_burgers,
)
from src.models import TransportAlignedPIWCEDeepONet
from src.training import (
    compute_burgers_wce_energy_loss,
    compute_collocation_weights,
    compute_spectral_derivatives,
)
from src.wce import MultiIndexSet, WickTripleProduct, eval_spacetime_basis


def test_energy_balance_identity_on_classical_wce() -> None:
    torch.manual_seed(7)
    nx, nt = 32, 41
    kx, kt = 3, 2
    nu, sigma = 0.04, 0.15
    x_grid = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt)

    u0 = sample_periodic_initial_conditions(2, x_grid, generator=torch.Generator().manual_seed(11))
    idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=1)
    tp = WickTripleProduct(idx)
    u_wce = solve_classical_wce_burgers(
        u0, nu=nu, sigma=sigma, index_set=idx, triple_product=tp, kx=kx, kt=kt, dt=1.0e-3, t_record=t_grid
    )

    derivs = compute_spectral_derivatives(u_wce, t_grid)
    psi = eval_spacetime_basis(x_grid, t_grid, num_modes_kx=kx, num_modes_kt=kt, t_max=1.0)
    u0_f = u_wce[:, 0]
    du0_dx = derivs["u_x"][:, 0]
    u1 = u_wce[:, 1:]
    u1_t = derivs["u_t"][:, 1:]
    u1_x = derivs["u_x"][:, 1:]

    r_eng = (
        u1 * u1_t
        + nu * (u1_x ** 2)
        + 0.5 * du0_dx.unsqueeze(1) * (u1 ** 2)
        - sigma * psi.unsqueeze(0) * u0_f.unsqueeze(1) * u1
    )[:, :, :, 2:-2].mean(dim=2)
    rms = float((r_eng / (sigma ** 2)).pow(2).mean().sqrt().item())
    assert rms < 5.0e-2


def test_signed_comp_zeros_rarefaction_and_normalizes() -> None:
    x = torch.linspace(0.0, 1.0, 65)[:-1]
    du_dx = torch.sin(2.0 * torch.pi * x).view(1, 64, 1).expand(2, 64, 5)
    w = compute_collocation_weights("signed_comp", du_dx=du_dx, c_comp=2.0)

    assert w.shape == du_dx.shape
    assert abs(float(w.mean().item()) - 1.0) < 1.0e-5
    comp_mask = du_dx < -0.5
    rare_mask = du_dx > 0.5
    assert float(w[comp_mask].mean().item()) > 2.0 * float(w[rare_mask].mean().item())


def test_burgers_energy_loss_differentiable() -> None:
    torch.manual_seed(21)
    nx, nt = 32, 11
    kx, kt, p_ord = 2, 2, 2
    idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=p_ord)
    tp = WickTripleProduct(idx)

    x = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    t = torch.linspace(0.0, 1.0, nt)
    u0 = sample_periodic_initial_conditions(2, x, generator=torch.Generator().manual_seed(5))
    theta = torch.tensor([[0.0, 0.0], [-0.5, 0.5]])
    nu = torch.tensor([0.04, 0.03])
    sig = torch.tensor([0.15, 0.18])

    model = TransportAlignedPIWCEDeepONet(
        branch_sensors=nx,
        param_dim=2,
        chaos_feat_dim=idx.features().shape[-1],
        branch_hidden_dims=(24, 24),
        trunk_hidden_dims=(24, 24),
        chaos_embed_dims=(24, 24),
        latent_dim_r=24,
        mean_latent_dim_r=16,
        order1_latent_dim_r=16,
        exact_mass_conservation=True,
    )
    out = model(u0, theta, x, t, idx.features(), idx.orders, sig, shift_t=None)
    u = out["u"]
    derivs = compute_spectral_derivatives(u, t)
    losses = compute_burgers_wce_energy_loss(
        u=u,
        u_t=derivs["u_t"],
        u_x=derivs["u_x"],
        u_xx=derivs["u_xx"],
        u0_col=u0,
        nu=nu,
        sigma=sig,
        x_grid=x,
        t_grid=t,
        index_set=idx,
        triple_product=tp,
        num_modes_kx=kx,
        num_modes_kt=kt,
        active_order=p_ord,
        collocation_scheme="signed_comp_energy",
        c_comp=2.0,
        lambda_eng=0.5,
    )
    assert torch.isfinite(losses["total"])
    assert float(losses["energy"].item()) > 0.0
    losses["total"].backward()
    grad_norm = sum(float(p.grad.abs().sum().item()) for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0


def test_3way_dwr_effectivity_and_axis_selection() -> None:
    torch.manual_seed(9)
    nx, nt = 24, 21
    kx = 2
    kt_c, p_c = 3, 2
    kt_r, p_r = 5, 2
    nu, sigma = 0.04, 0.15
    x_grid = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    t_rec = torch.linspace(0.0, 1.0, nt)
    u0 = sample_periodic_initial_conditions(2, x_grid, generator=torch.Generator().manual_seed(3))

    idx_c = MultiIndexSet(num_modes_k=kx * kt_c, max_order_p=p_c)
    tri_c = WickTripleProduct(idx_c)
    idx_r = MultiIndexSet(num_modes_k=kx * kt_r, max_order_p=p_r)
    tri_r = WickTripleProduct(idx_r)

    u_c = solve_classical_wce_burgers(
        u0, nu=nu, sigma=sigma, index_set=idx_c, triple_product=tri_c, kx=kx, kt=kt_c, dt=5.0e-3, t_record=t_rec
    )
    u_r = solve_classical_wce_burgers(
        u0, nu=nu, sigma=sigma, index_set=idx_r, triple_product=tri_r, kx=kx, kt=kt_r, dt=5.0e-3, t_record=t_rec
    )
    loc_mask = compute_top20_grad_mask(u_r[:, 0])
    q_c = compute_qois(u_c, t_rec, loc_mask=loc_mask)["Q_st"]
    q_r = compute_qois(u_r, t_rec, loc_mask=loc_mask)["Q_st"]
    err_true = float((q_r - q_c).mean().item())

    dwr = estimate_3way_dwr_burgers(
        u_act=u_c,
        res_act=None,
        u0_col=u0,
        idx_act=idx_c,
        idx_ref=idx_r,
        kx=kx,
        kt_act=kt_c,
        kt_ref=kt_r,
        p_act=p_c,
        t_rec=t_rec,
        nu=nu,
        sigma=sigma,
        qname="Q_st",
        loc_mask=loc_mask,
        dt=5.0e-3,
        triple_act=tri_c,
        triple_ref=tri_r,
    )
    i_eff = dwr["eta_total_net"] / err_true
    assert 0.75 <= i_eff <= 1.25
    assert dwr["recommended_axis"] == "Kt"
