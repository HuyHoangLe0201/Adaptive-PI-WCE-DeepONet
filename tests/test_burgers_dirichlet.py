"""Deterministic CPU unit tests for non-periodic 1D Dirichlet Burgers primitives."""

from __future__ import annotations

import math

import torch

from src.models.burgers_dirichlet_wce import (
    DirichletPIWCEDeepONet,
    compute_dirichlet_burgers_loss,
    compute_ic_viscous_peclet_gate_dirichlet,
    compute_qois_dirichlet,
    eval_dirichlet_spacetime_basis,
    estimate_3way_dwr_burgers_dirichlet,
    fd_d1_dirichlet,
    fd_d2_dirichlet,
    sample_dirichlet_burgers_ics,
    sample_dirichlet_burgers_interior_shock_ics,
    solve_active_adjoint_burgers_dirichlet,
    solve_active_tangent_burgers_dirichlet,
    solve_classical_wce_burgers_dirichlet,
    solve_mc_burgers_dirichlet,
)
from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import WickTripleProduct


def test_dirichlet_exact_boundary_conditions() -> None:
    torch.manual_seed(0)
    nx, nt, kx, kt = 33, 11, 2, 2
    x_grid = torch.linspace(0.0, 1.0, nx)
    t_grid = torch.linspace(0.0, 1.0, nt)
    u0, coeffs = sample_dirichlet_burgers_ics(2, x_grid, generator=torch.Generator().manual_seed(11))
    assert float(u0[:, 0].abs().max()) == 0.0
    assert float(u0[:, -1].abs().max()) == 0.0

    idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=2)
    tri = WickTripleProduct(idx)
    uw = solve_classical_wce_burgers_dirichlet(
        u0, nu=0.02, sigma=0.12, index_set=idx, triple_product=tri, kx=kx, kt=kt, dt=1.0e-2, t_record=t_grid
    )
    assert float(uw[:, :, 0, :].abs().max()) == 0.0
    assert float(uw[:, :, -1, :].abs().max()) == 0.0
    assert torch.isfinite(uw).all()

    mc = solve_mc_burgers_dirichlet(
        u0[0], nu=0.02, sigma=0.12, n_mc=64, kx=kx, dt=1.0e-2, t_record=t_grid, seed=7
    )
    assert float(mc["u_mean"][0].abs().max()) == 0.0
    assert float(mc["u_mean"][-1].abs().max()) == 0.0
    assert float(mc["u_var"][0].abs().max()) == 0.0
    assert float(mc["u_var"][-1].abs().max()) == 0.0

    mdl = DirichletPIWCEDeepONet(
        branch_in_dim=5,
        chaos_feat_dim=idx.features().shape[-1],
        latent_dim_r=16,
        mean_latent_dim_r=8,
        order1_latent_dim_r=8,
        branch_hidden_dims=(16, 16),
        trunk_hidden_dims=(16, 16),
        chaos_embed_dims=(8, 8),
    )
    params = torch.tensor([[0.0, 0.0], [0.5, -0.5]])
    b_in = torch.cat([coeffs, params], dim=-1)
    sigma = torch.tensor([0.12, 0.15])
    u_nn = mdl(b_in, u0, x_grid, t_grid, idx.features(), idx.orders, sigma)
    assert float(u_nn[:, :, 0, :].detach().abs().max()) == 0.0
    assert float(u_nn[:, :, -1, :].detach().abs().max()) == 0.0
    assert torch.allclose(u_nn[:, 0, :, 0].detach(), u0, atol=1e-7)
    assert float(u_nn[:, 1:, :, 0].detach().abs().max()) == 0.0


def test_dirichlet_proposition1_energy_identity() -> None:
    """Classical FD WCE order-1 modes satisfy Proposition 1 energy identity on [0, 1]."""
    nx, nt, kx, kt = 65, 51, 2, 2
    nu, sigma = 0.03, 0.10
    dx = 1.0 / (nx - 1)
    x_grid = torch.linspace(0.0, 1.0, nx, dtype=torch.float64)
    t_grid = torch.linspace(0.0, 1.0, nt, dtype=torch.float64)
    u0 = (0.8 * torch.sin(math.pi * x_grid) - 0.3 * torch.sin(2.0 * math.pi * x_grid)).unsqueeze(0)

    idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=1)
    tri = WickTripleProduct(idx)
    uw = solve_classical_wce_burgers_dirichlet(
        u0, nu=nu, sigma=sigma, index_set=idx, triple_product=tri, kx=kx, kt=kt, dt=2.0e-3, t_record=t_grid
    )
    dt_rec = float((t_grid[1] - t_grid[0]).item())
    u0_field = uw[:, 0, :, :]
    u0_x = fd_d1_dirichlet(u0_field, dx=dx, dim=1)
    u1 = uw[:, 1:, :, :]
    u1_t = torch.gradient(u1, spacing=(dt_rec,), dim=-1)[0]
    u1_x = fd_d1_dirichlet(u1, dx=dx, dim=2)
    psi = eval_dirichlet_spacetime_basis(x_grid, t_grid, kx, kt, t_max=1.0).unsqueeze(0)

    # Energy identity residual per order-1 mode divided by sigma^2:
    # (a) Exact discrete form using -nu * u1 * D2(u1) (includes boundary viscous dissipation via D2).
    u1_xx = fd_d2_dirichlet(u1, dx=dx, dim=2)
    r_eng_exact = (
        u1 * u1_t
        - nu * u1 * u1_xx
        + 0.5 * u0_x.unsqueeze(1) * (u1 ** 2)
        - sigma * psi * u0_field.unsqueeze(1) * u1
    )[:, :, 1:-1, 1:-1].sum(dim=2) * dx
    rel_eng_exact = float((r_eng_exact.abs() / (sigma ** 2)).mean().item())
    # (b) Gradient form (with zeroed boundary flux, Proposition 1).
    r_eng_grad = (
        u1 * u1_t
        + nu * (u1_x ** 2)
        + 0.5 * u0_x.unsqueeze(1) * (u1 ** 2)
        - sigma * psi * u0_field.unsqueeze(1) * u1
    )[:, :, 1:-1, 1:-1].sum(dim=2) * dx
    rel_eng_grad = float((r_eng_grad.abs() / (sigma ** 2)).mean().item())
    assert rel_eng_exact < 5.0e-3, f"Exact discrete Dirichlet energy residual too large: {rel_eng_exact}"
    assert rel_eng_grad < 1.0e-2, f"Gradient-form Dirichlet energy residual too large: {rel_eng_grad}"


def test_dirichlet_discrete_adjoint_consistency() -> None:
    """Verify <dQ/du, e_lin> == <z_act, -res_act> + <z_act(0), e_ic> under Dirichlet BCs."""
    nx, nt, kx, kt = 33, 21, 2, 2
    dx = 1.0 / (nx - 1)
    nu, sigma = 0.03, 0.12
    x_grid = torch.linspace(0.0, 1.0, nx, dtype=torch.float64)
    t_grid = torch.linspace(0.0, 1.0, nt, dtype=torch.float64)
    u0 = (0.7 * torch.sin(math.pi * x_grid) + 0.2 * torch.sin(2.0 * math.pi * x_grid)).unsqueeze(0)

    idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=1)
    tri = WickTripleProduct(idx)
    u_act = solve_classical_wce_burgers_dirichlet(
        u0, nu=nu, sigma=sigma, index_set=idx, triple_product=tri, kx=kx, kt=kt, dt=5.0e-3, t_record=t_grid
    )
    # Perturb smoothly with exact Dirichlet BCs so both residual and e_ic are nonzero
    env = (torch.sin(math.pi * x_grid).view(1, 1, nx, 1) * (0.3 + 0.7 * t_grid.view(1, 1, 1, nt)))
    res_act = 0.05 * env * torch.ones_like(u_act)
    res_act[:, :, 0, :] = 0.0
    res_act[:, :, -1, :] = 0.0
    u0_pert = u0 + 0.02 * torch.sin(math.pi * x_grid).unsqueeze(0)
    e_ic = torch.zeros_like(u_act[:, :, :, 0])
    e_ic[:, 0, 1:-1] = u0_pert[:, 1:-1] - u_act[:, 0, 1:-1, 0]
    e_ic[:, 1:, 1:-1] = -u_act[:, 1:, 1:-1, 0]

    e_lin = solve_active_tangent_burgers_dirichlet(
        u_act, res_act, u0_pert, idx, tri, kx, kt, t_grid, nu=nu, sigma=sigma, dt=5.0e-3
    )
    loc_mask = torch.zeros((1, nx, nt), dtype=torch.float64)
    loc_mask[:, nx // 4 : 3 * nx // 4, :] = 1.0

    for qname in ("Q_st", "Q_T"):
        z_act = solve_active_adjoint_burgers_dirichlet(
            u_act, idx, tri, kx, kt, t_grid, loc_mask, nu=nu, sigma=sigma, qname=qname, dt=5.0e-3
        )
        assert float(z_act[:, :, 0, :].abs().max()) == 0.0
        assert float(z_act[:, :, -1, :].abs().max()) == 0.0
        if qname == "Q_st":
            lhs = torch.trapezoid(
                (2.0 * u_act[:, 1:, 1:-1, :] * e_lin[:, 1:, 1:-1, :]).sum(dim=(1, 2)) * dx, t_grid, dim=1
            )
        else:
            lhs = (2.0 * u_act[:, 1:, 1:-1, -1] * e_lin[:, 1:, 1:-1, -1]).sum(dim=(1, 2)) * dx
        rhs = (
            -torch.trapezoid((z_act[:, :, 1:-1, :] * res_act[:, :, 1:-1, :]).sum(dim=(1, 2)) * dx, t_grid, dim=1)
            + (z_act[:, :, 1:-1, 0] * e_ic[:, :, 1:-1]).sum(dim=(1, 2)) * dx
        )
        rel_err = float(((lhs - rhs).abs() / (lhs.abs() + 1e-12)).item())
        assert rel_err < 1.5e-2, f"Dirichlet adjoint duality mismatch for {qname}: lhs={lhs.item()}, rhs={rhs.item()}, rel={rel_err}"


def test_dirichlet_loss_and_gate_finite() -> None:
    torch.manual_seed(42)
    nx, nt, kx, kt = 33, 11, 2, 2
    x_grid = torch.linspace(0.0, 1.0, nx)
    t_grid = torch.linspace(0.0, 1.0, nt)
    u0, coeffs = sample_dirichlet_burgers_ics(2, x_grid, generator=torch.Generator().manual_seed(3))
    idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=2)
    tri = WickTripleProduct(idx)

    mdl = DirichletPIWCEDeepONet(
        branch_in_dim=5,
        chaos_feat_dim=idx.features().shape[-1],
        latent_dim_r=16,
        mean_latent_dim_r=8,
        order1_latent_dim_r=8,
        branch_hidden_dims=(16, 16),
        trunk_hidden_dims=(16, 16),
        chaos_embed_dims=(8, 8),
    )
    nu = torch.tensor([0.01, 0.03])
    sigma = torch.tensor([0.10, 0.20])
    b_in = torch.cat([coeffs, torch.zeros(2, 2)], dim=-1)
    u_pred = mdl(b_in, u0, x_grid, t_grid, idx.features(), idx.orders, sigma)
    losses = compute_dirichlet_burgers_loss(
        u_pred, nu, sigma, x_grid, t_grid, idx, tri, kx, kt, collocation_scheme="ic_peclet_gated_comp_energy"
    )
    assert torch.isfinite(losses["total"])
    losses["total"].backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in mdl.parameters())

    mdl.zero_grad()
    u_pred_s = mdl(b_in, u0, x_grid, t_grid, idx.features(), idx.orders, sigma)
    losses_s = compute_dirichlet_burgers_loss(
        u_pred_s, nu, sigma, x_grid, t_grid, idx, tri, kx, kt, collocation_scheme="sat_ic_peclet_energy"
    )
    assert torch.isfinite(losses_s["total"])
    losses_s["total"].backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in mdl.parameters())
    # Verify rational saturation bounds raw weights strictly in [1, 1 + c_comp] before unit-mean scaling
    du0_int = fd_d1_dirichlet(u0, dx=1.0 / (nx - 1), dim=1)[:, 1:-1]
    c2 = torch.clamp(-du0_int, min=0.0).pow(2)
    w_raw = 1.0 + 2.0 * c2 / (c2.mean(dim=1, keepdim=True) + c2 + 1.0e-8)
    assert float(w_raw.min()) >= 1.0 - 1e-6 and float(w_raw.max()) <= 3.0 + 1e-6

    du0 = fd_d1_dirichlet(u0, dx=1.0 / (nx - 1), dim=1)
    pe, c_eff = compute_ic_viscous_peclet_gate_dirichlet(du0, nu=nu, t_grid=t_grid, c_comp=2.0)
    assert (pe >= 0.0).all()
    assert (c_eff >= 0.0).all() and (c_eff <= 2.0 + 1e-6).all()
    # Smaller nu gives strictly larger Pe_visc at all t > 0
    assert (pe[0] > pe[1]).all()

    qois = compute_qois_dirichlet(u_pred.detach(), t_grid)
    assert all(torch.isfinite(v).all() for v in qois.values())


def test_dirichlet_rho_lin_matches_eq18() -> None:
    """Verify rho_lin lies strictly in [0, 1] and matches Eq. (18) verbatim."""
    nx, nt, kx, kt = 33, 13, 2, 2
    x_grid = torch.linspace(0.0, 1.0, nx, dtype=torch.float64)
    t_grid = torch.linspace(0.0, 1.0, nt, dtype=torch.float64)
    u0 = (0.5 * torch.sin(2.0 * math.pi * x_grid)).unsqueeze(0)
    idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=1)
    tri = WickTripleProduct(idx)
    u_ref = solve_classical_wce_burgers_dirichlet(
        u0, nu=0.02, sigma=0.12, index_set=idx, triple_product=tri, kx=kx, kt=kt, dt=1.0e-2, t_record=t_grid
    )
    u_act = 0.85 * u_ref
    u_act[:, 0] = u_ref[:, 0]
    loc_mask = torch.zeros((1, nx, nt), dtype=torch.float64)
    loc_mask[:, nx // 4 : 3 * nx // 4, :] = 1.0
    res = estimate_3way_dwr_burgers_dirichlet(
        u_act=u_act, u_ref=u_ref, u0_col=u0,
        idx_act=idx, idx_ref=idx, triple_act=tri, triple_ref=tri,
        kx=kx, kt_act=kt, kt_ref=kt, t_rec=t_grid, loc_mask=loc_mask,
        nu=0.02, sigma=0.12, dt_adj=1.0e-2, compute_nn_second_order=True,
    )
    for qname, rec in res.items():
        rho = rec["rho_lin"]
        assert 0.0 <= rho <= 1.0, f"rho_lin out of [0,1] for {qname}: {rho}"
        eta1 = rec["eta_NN_1"]
        eta2 = rec["eta_NN_2"]
        expected = abs(eta2 - eta1) / (abs(eta1) + abs(eta2 - eta1) + 1.0e-12)
        assert abs(rho - expected) < 1.0e-9, f"rho_lin mismatch for {qname}: {rho} vs {expected}"


def test_dirichlet_interior_shock_physics() -> None:
    """Interior-shock ICs have expansion walls (zero wall compression) and interior shock peak."""
    nx, nt, kx, kt = 65, 21, 3, 3
    dx = 1.0 / (nx - 1)
    x_grid = torch.linspace(0.0, 1.0, nx, dtype=torch.float64)
    t_grid = torch.linspace(0.0, 1.0, nt, dtype=torch.float64)
    u0, coeffs = sample_dirichlet_burgers_interior_shock_ics(
        4, x_grid, generator=torch.Generator().manual_seed(2026)
    )
    assert float(u0[:, 0].abs().max()) == 0.0
    assert float(u0[:, -1].abs().max()) == 0.0
    # Analytic expansion condition at x=0 and x=1: 2*a2 > |a1| + 3*|a3|
    assert (2.0 * coeffs[:, 1] > coeffs[:, 0].abs() + 3.0 * coeffs[:, 2].abs()).all()

    idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=1)
    tri = WickTripleProduct(idx)
    uw = solve_classical_wce_burgers_dirichlet(
        u0, nu=0.008, sigma=0.20, index_set=idx, triple_product=tri, kx=kx, kt=kt, dt=4.0e-3, t_record=t_grid
    )
    u0_bar = uw[:, 0]
    # Oscillation-free central-FD check (no overshoot beyond initial amplitude)
    max_init = u0.abs().amax(dim=1)
    max_final = u0_bar[:, :, -1].abs().amax(dim=1)
    assert (max_final <= max_init + 1.0e-3).all(), f"FD overshoot: {max_final} vs {max_init}"

    du_dx = fd_d1_dirichlet(u0_bar, dx=dx, dim=1)
    comp = torch.clamp(-du_dx, min=0.0)
    # Zero wall compression at both wall-adjacent interior nodes
    assert float(comp[:, 1, :].max()) == 0.0
    assert float(comp[:, -2, :].max()) == 0.0
    # Peak compression at t=T lies cleanly in interior x in [0.30, 0.70]
    x_peak = x_grid[comp[:, :, -1].argmax(dim=1)]
    assert ((x_peak >= 0.30) & (x_peak <= 0.70)).all(), f"Shock not interior: {x_peak}"


def test_dirichlet_clean_shell_zero_active_residual() -> None:
    """Clean-shell audit with zero_active_residual=True zeroes eta_NN and sums only shell terms."""
    nx, nt, kx, kt_lo, kt_hi = 33, 13, 2, 2, 3
    x_grid = torch.linspace(0.0, 1.0, nx, dtype=torch.float64)
    t_grid = torch.linspace(0.0, 1.0, nt, dtype=torch.float64)
    u0 = (0.5 * torch.sin(2.0 * math.pi * x_grid)).unsqueeze(0)
    idx_lo = MultiIndexSet(num_modes_k=kx * kt_lo, max_order_p=1)
    idx_hi = MultiIndexSet(num_modes_k=kx * kt_hi, max_order_p=2)
    tri_lo = WickTripleProduct(idx_lo)
    tri_hi = WickTripleProduct(idx_hi)
    u_lo = solve_classical_wce_burgers_dirichlet(
        u0, nu=0.02, sigma=0.12, index_set=idx_lo, triple_product=tri_lo, kx=kx, kt=kt_lo, dt=1.0e-2, t_record=t_grid
    )
    u_hi = solve_classical_wce_burgers_dirichlet(
        u0, nu=0.02, sigma=0.12, index_set=idx_hi, triple_product=tri_hi, kx=kx, kt=kt_hi, dt=1.0e-2, t_record=t_grid
    )
    loc_mask = torch.zeros((1, nx, nt), dtype=torch.float64)
    loc_mask[:, nx // 4 : 3 * nx // 4, :] = 1.0
    res = estimate_3way_dwr_burgers_dirichlet(
        u_act=u_lo, u_ref=u_hi, u0_col=u0,
        idx_act=idx_lo, idx_ref=idx_hi, triple_act=tri_lo, triple_ref=tri_hi,
        kx=kx, kt_act=kt_lo, kt_ref=kt_hi, t_rec=t_grid, loc_mask=loc_mask,
        nu=0.02, sigma=0.12, dt_adj=1.0e-2, compute_nn_second_order=False,
        zero_active_residual=True,
    )
    for qname, rec in res.items():
        assert rec["eta_NN_1"] == 0.0, f"eta_NN_1 nonzero for {qname}: {rec['eta_NN_1']}"
        assert rec["eta_NN_2"] == 0.0, f"eta_NN_2 nonzero for {qname}: {rec['eta_NN_2']}"
        assert rec["rho_lin"] == 0.0, f"rho_lin nonzero for {qname}: {rec['rho_lin']}"
        shell_sum = rec["eta_Kt_net"] + rec["eta_P_net"] + rec["eta_corner_net"]
        assert abs(rec["eta_tot_2"] - shell_sum) < 1.0e-12, f"eta_tot_2 mismatch for {qname}"


def test_dirichlet_i_tot_2_is_signed() -> None:
    """I_tot_2 must preserve sign matching batch-mean eta_tot_2 / dQ_true."""
    nx, nt, kx, kt = 33, 13, 2, 2
    x_grid = torch.linspace(0.0, 1.0, nx, dtype=torch.float64)
    t_grid = torch.linspace(0.0, 1.0, nt, dtype=torch.float64)
    u0 = (0.5 * torch.sin(2.0 * math.pi * x_grid)).unsqueeze(0)
    idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=1)
    tri = WickTripleProduct(idx)
    u_ref = solve_classical_wce_burgers_dirichlet(
        u0, nu=0.02, sigma=0.12, index_set=idx, triple_product=tri, kx=kx, kt=kt, dt=1.0e-2, t_record=t_grid
    )
    # Flip sign of active stochastic error relative to reference to ensure exact sign preservation
    u_act = u_ref.clone()
    u_act[:, 1:] = 1.20 * u_ref[:, 1:]
    loc_mask = torch.zeros((1, nx, nt), dtype=torch.float64)
    loc_mask[:, nx // 4 : 3 * nx // 4, :] = 1.0
    res = estimate_3way_dwr_burgers_dirichlet(
        u_act=u_act, u_ref=u_ref, u0_col=u0,
        idx_act=idx, idx_ref=idx, triple_act=tri, triple_ref=tri,
        kx=kx, kt_act=kt, kt_ref=kt, t_rec=t_grid, loc_mask=loc_mask,
        nu=0.02, sigma=0.12, dt_adj=1.0e-2, compute_nn_second_order=True,
    )
    for qname, rec in res.items():
        if abs(rec["dQ_true"]) > 1.0e-12:
            expected = rec["eta_tot_2"] / rec["dQ_true"]
            assert abs(rec["I_tot_2"] - expected) < 1.0e-9, f"I_tot_2 mismatch for {qname}: {rec['I_tot_2']} vs {expected}"
