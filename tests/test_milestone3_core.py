"""CPU unit tests for Milestone 3 (Burgers mode-0 fix, Allen-Cahn P=1/P=2 & DWR)."""

from __future__ import annotations

import torch

from src.diagnostics import (
    compute_qois,
    compute_top20_grad_mask,
    estimate_3way_dwr_allencahn,
    sample_periodic_initial_conditions,
    solve_classical_wce_allencahn,
)
from src.models import TransportAlignedPIWCEDeepONet
from src.training import (
    compute_allencahn_wce_loss,
    compute_burgers_wce_energy_loss,
    compute_spectral_derivatives,
)
from src.wce import MultiIndexSet, WickTripleProduct


def test_burgers_mode0_unweighted_gradient_invariance() -> None:
    torch.manual_seed(5)
    nx, nt = 32, 11
    kx, kt, p_ord = 2, 2, 2
    idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=p_ord)
    tp = WickTripleProduct(idx)
    x = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    t = torch.linspace(0.0, 1.0, nt)
    u0 = sample_periodic_initial_conditions(2, x, generator=torch.Generator().manual_seed(1))

    # Fixed u tensor with distinct mode 0 gradient test
    base_u = torch.randn(2, idx.num_indices, nx, nt) * 0.1
    base_u[:, 0] = u0.unsqueeze(-1) + 0.2 * torch.sin(2.0 * torch.pi * x).view(1, nx, 1)
    nu = torch.tensor([0.04, 0.03])
    sig = torch.tensor([0.15, 0.18])

    grads = {}
    for sc in ("uniform", "signed_comp_energy"):
        u = base_u.clone().detach().requires_grad_(True)
        d = compute_spectral_derivatives(u, t)
        loss = compute_burgers_wce_energy_loss(
            u=u,
            u_t=d["u_t"],
            u_x=d["u_x"],
            u_xx=d["u_xx"],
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
            collocation_scheme=sc,
            c_comp=2.0,
            lambda_eng=0.5 if sc == "signed_comp_energy" else 0.0,
            causal_eps=0.0,
            use_triangular_stopgrad=True,
        )["total"]
        loss.backward()
        grads[sc] = u.grad[:, 0].detach().clone()

    # Mode-0 receives identical gradients under uniform and signed_comp_energy
    assert torch.allclose(grads["uniform"], grads["signed_comp_energy"], atol=1.0e-5)


def test_allencahn_p1_and_p2_loss_differentiable() -> None:
    torch.manual_seed(17)
    nx, nt = 32, 11
    x = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    t = torch.linspace(0.0, 1.0, nt)
    u0 = sample_periodic_initial_conditions(2, x, generator=torch.Generator().manual_seed(4))
    theta = torch.tensor([[0.0, 0.0], [-0.4, 0.3]])
    eps = torch.tensor([0.08, 0.06])
    sig = torch.tensor([0.12, 0.20])

    for kt, p_ord in [(5, 1), (3, 2)]:
        kx = 2
        idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=p_ord)
        tp = WickTripleProduct(idx) if p_ord >= 2 else None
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
        u = model(u0, theta, x, t, idx.features(), idx.orders, sig, shift_t=None)["u"]
        d = compute_spectral_derivatives(u, t)
        losses = compute_allencahn_wce_loss(
            u=u,
            u_t=d["u_t"],
            u_xx=d["u_xx"],
            u0_col=u0,
            eps=eps,
            sigma=sig,
            x_grid=x,
            t_grid=t,
            index_set=idx,
            triple_product=tp,
            num_modes_kx=kx,
            num_modes_kt=kt,
            active_order=p_ord,
        )
        assert torch.isfinite(losses["total"])
        losses["total"].backward()
        gn = sum(float(p.grad.abs().sum().item()) for p in model.parameters() if p.grad is not None)
        assert gn > 0.0


def test_allencahn_3way_dwr_effectivity() -> None:
    torch.manual_seed(29)
    nx, nt = 24, 21
    kx = 2
    kt_c, p_c = 3, 2
    kt_r, p_r = 5, 2
    eps, sigma = 0.08, 0.25
    x_grid = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    t_rec = torch.linspace(0.0, 1.0, nt)
    u0 = sample_periodic_initial_conditions(2, x_grid, generator=torch.Generator().manual_seed(8))

    idx_c = MultiIndexSet(num_modes_k=kx * kt_c, max_order_p=p_c)
    tri_c = WickTripleProduct(idx_c)
    idx_r = MultiIndexSet(num_modes_k=kx * kt_r, max_order_p=p_r)
    tri_r = WickTripleProduct(idx_r)

    u_c = solve_classical_wce_allencahn(
        u0, eps=eps, sigma=sigma, index_set=idx_c, triple_product=tri_c, kx=kx, kt=kt_c, dt=5.0e-3, t_record=t_rec
    )
    u_r = solve_classical_wce_allencahn(
        u0, eps=eps, sigma=sigma, index_set=idx_r, triple_product=tri_r, kx=kx, kt=kt_r, dt=5.0e-3, t_record=t_rec
    )
    loc_mask = compute_top20_grad_mask(u_r[:, 0])
    q_c = compute_qois(u_c, t_rec, loc_mask=loc_mask)["Q_st"]
    q_r = compute_qois(u_r, t_rec, loc_mask=loc_mask)["Q_st"]
    err_true = float((q_r - q_c).mean().item())

    dwr = estimate_3way_dwr_allencahn(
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
        eps=eps,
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
