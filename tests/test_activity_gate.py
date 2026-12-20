"""Unit tests for Proposition-1 compressive Peclet activity-gated weighting (1D & 2D)."""

from __future__ import annotations

import math

import pytest
import torch

from src.models.burgers_2d_wce import (
    SeparableWCE2DDeepONet,
    compute_2d_burgers_loss,
    eval_2d_spacetime_basis,
    sample_2d_burgers_ics,
)
from src.training.burgers_energy_loss import (
    compute_burgers_wce_energy_loss,
    compute_collocation_weights,
    compute_compressive_peclet_gate,
    compute_ic_viscous_peclet_gate,
    compute_spectral_derivatives,
)
from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import WickTripleProduct


def test_peclet_gate_bounds_and_monotonicity() -> None:
    torch.manual_seed(0)
    bs, nx, nt = 3, 16, 5
    # Construct increasing compressive slopes along time for each sample
    slopes = torch.tensor([0.1, 1.0, 5.0, 20.0, 100.0])
    div_u0 = -slopes.view(1, 1, nt).expand(bs, nx, nt).clone()
    div_u0.requires_grad_(True)
    nu = torch.tensor([0.02, 0.05, 0.10], requires_grad=True)
    c_comp = 2.0

    pe, c_eff = compute_compressive_peclet_gate(
        div_u0, nu=nu, domain_length=1.0, c_comp=c_comp, spatial_dims=(1,)
    )
    assert pe.shape == (bs, nt)
    assert c_eff.shape == (bs, nt)
    assert not pe.requires_grad
    assert not c_eff.requires_grad
    assert torch.all(c_eff >= 0.0) and torch.all(c_eff < c_comp)
    # Strictly increasing along t as compressive slope grows
    assert torch.all(pe[:, 1:] > pe[:, :-1])
    assert torch.all(c_eff[:, 1:] > c_eff[:, :-1])
    # Strictly decreasing with viscosity nu at fixed slope
    assert torch.all(pe[1:] < pe[:-1])
    assert torch.all(c_eff[1:] < c_eff[:-1])


def test_peclet_gate_viscous_shutoff_and_steep_saturation() -> None:
    bs, nx, nt = 2, 16, 4
    c_comp = 2.0
    # Purely expansive or zero compression -> c_eff == 0 and w == 1 everywhere
    div_exp = torch.ones((bs, nx, nt)) * 3.0
    nu = torch.tensor([0.02, 0.05])
    pe_exp, c_exp = compute_compressive_peclet_gate(div_exp, nu=nu, c_comp=c_comp, spatial_dims=(1,))
    assert torch.all(pe_exp == 0.0)
    assert torch.all(c_exp == 0.0)
    w_exp = compute_collocation_weights(
        "activity_gated_comp_energy", du_dx=div_exp, c_comp=c_comp, nu=nu
    )
    assert torch.allclose(w_exp, torch.ones_like(w_exp), atol=1.0e-6)

    # Very large viscosity -> viscous shutoff c_eff -> 0 and w -> 1
    div_mild = torch.full((bs, nx, nt), -1.0)
    div_mild[:, : nx // 2, :] = 1.0
    nu_huge = torch.tensor([1.0e4, 1.0e5])
    _, c_huge = compute_compressive_peclet_gate(div_mild, nu=nu_huge, c_comp=c_comp, spatial_dims=(1,))
    assert float(c_huge.max().item()) < 1.0e-8
    w_huge = compute_collocation_weights(
        "activity_gated_comp", du_dx=div_mild, c_comp=c_comp, nu=nu_huge
    )
    assert torch.allclose(w_huge, torch.ones_like(w_huge), atol=1.0e-6)

    # Very steep compressive front -> c_eff -> c_comp
    div_steep = torch.full((bs, nx, nt), -1.0e4)
    _, c_steep = compute_compressive_peclet_gate(div_steep, nu=nu, c_comp=c_comp, spatial_dims=(1,))
    assert torch.allclose(c_steep, torch.full_like(c_steep, c_comp), atol=1.0e-5)


def test_1d_activity_gate_unit_spatial_mean_and_missing_nu() -> None:
    torch.manual_seed(123)
    bs, nx, nt = 4, 32, 8
    x = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    t = torch.linspace(0.0, 2.0, nt)
    du_dx = (-5.0 * torch.exp(-2.0 * t.view(1, 1, nt))) * torch.sin(2.0 * math.pi * x.view(1, nx, 1))
    du_dx = du_dx.expand(bs, nx, nt).clone().requires_grad_(True)
    nu = torch.tensor([0.02, 0.04, 0.05, 0.08])

    with pytest.raises(ValueError):
        compute_collocation_weights("activity_gated_comp_energy", du_dx=du_dx, nu=None)

    w = compute_collocation_weights(
        "activity_gated_comp_energy", du_dx=du_dx, c_comp=2.0, nu=nu, domain_length=1.0
    )
    assert not w.requires_grad
    assert torch.all(w > 0.0)
    # Exact per-(sample, time) unit spatial mean
    spatial_means = w.mean(dim=1)
    assert torch.allclose(spatial_means, torch.ones_like(spatial_means), atol=1.0e-6)


def test_1d_loss_backward_activity_gated() -> None:
    torch.manual_seed(7)
    bs, nx, nt, kx, kt = 2, 16, 8, 2, 2
    idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=2)
    tri = WickTripleProduct(idx)
    j = idx.num_indices
    x = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    t = torch.linspace(0.0, 2.0, nt)

    u = (0.5 * torch.randn(bs, j, nx, nt)).requires_grad_(True)
    u0 = torch.sin(2.0 * math.pi * x).unsqueeze(0).expand(bs, nx)
    nu = torch.tensor([0.02, 0.05])
    sigma = torch.tensor([0.20, 0.10])

    derivs = compute_spectral_derivatives(u, t)
    out = compute_burgers_wce_energy_loss(
        u=u,
        u_t=derivs["u_t"],
        u_x=derivs["u_x"],
        u_xx=derivs["u_xx"],
        u0_col=u0,
        nu=nu,
        sigma=sigma,
        x_grid=x,
        t_grid=t,
        index_set=idx,
        triple_product=tri,
        num_modes_kx=kx,
        num_modes_kt=kt,
        active_order=2,
        collocation_scheme="activity_gated_comp_energy",
        c_comp=2.0,
        lambda_eng=0.5,
        t_max=2.0,
        weight_mode0=False,
    )
    assert torch.isfinite(out["total"])
    assert torch.isfinite(out["energy"])
    assert float(out["energy"].item()) > 0.0
    out["total"].backward()
    assert u.grad is not None and torch.isfinite(u.grad).all()


def test_2d_activity_gate_loss_and_backward() -> None:
    torch.manual_seed(11)
    bs, nx, ny, nt, kx, kt = 2, 12, 12, 7, 3, 2
    x = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    y = torch.linspace(0.0, 1.0, ny + 1)[:-1]
    t = torch.linspace(0.0, 1.0, nt)
    psi = eval_2d_spacetime_basis(x, y, t, kx=kx, kt=kt)
    u0, coeffs = sample_2d_burgers_ics(bs, x, y, generator=torch.Generator().manual_seed(1))
    nu = torch.tensor([0.02, 0.04])
    sig = torch.tensor([0.20, 0.15])
    c_feats = torch.tensor(
        [[ix / float(kx), it / float(kt)] for ix in range(kx) for it in range(kt)],
        dtype=torch.float32,
    )
    b_in = torch.cat([coeffs, torch.stack([nu, sig], dim=-1)], dim=-1)

    mdl = SeparableWCE2DDeepONet(branch_in_dim=8, chaos_feat_dim=2, latent_dim=16, hidden_dims=(32, 32))
    u_pred = mdl(b_in, u0, c_feats, x, y, t, sig)

    out_gated = compute_2d_burgers_loss(
        u_pred, nu, sig, psi, t, scheme="activity_gated_comp", comp_strength=2.0, w_eng=0.05
    )
    assert float(out_gated["loss_eng"].item()) == 0.0
    assert torch.isfinite(out_gated["total"])

    out_eng = compute_2d_burgers_loss(
        u_pred, nu, sig, psi, t, scheme="activity_gated_comp_energy", comp_strength=2.0, w_eng=0.05
    )
    assert torch.isfinite(out_eng["total"])
    assert float(out_eng["loss_eng"].item()) > 0.0
    out_eng["total"].backward()
    grads = [p.grad for p in mdl.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)

    # Check 2D per-(a, t) unit spatial mean & zero-compression shutoff explicitly
    div0 = torch.zeros((bs, nx, ny, nt))
    pe0, c0 = compute_compressive_peclet_gate(div0, nu=nu, domain_length=1.0, c_comp=2.0, spatial_dims=(1, 2))
    assert torch.all(pe0 == 0.0) and torch.all(c0 == 0.0)


def test_ic_viscous_peclet_gate_properties_and_invariance() -> None:
    torch.manual_seed(99)
    bs, nx, nt = 3, 16, 6
    x = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    t = torch.linspace(0.0, 2.0, nt)
    nu = torch.tensor([0.02, 0.05, 0.08], requires_grad=True)
    div_init = (-4.0 * torch.sin(2.0 * math.pi * x)).unsqueeze(0).expand(bs, nx).clone().requires_grad_(True)

    pe_v, c_eff = compute_ic_viscous_peclet_gate(
        div_init, nu=nu, t_grid=t, domain_length=1.0, c_comp=2.0, spatial_dims=(1,)
    )
    assert pe_v.shape == (bs, nt) and c_eff.shape == (bs, nt)
    assert not pe_v.requires_grad and not c_eff.requires_grad
    assert torch.all(c_eff >= 0.0) and torch.all(c_eff < 2.0)

    # Exact exponential viscous decay ratio
    gamma = nu.detach().view(-1, 1) * (2.0 * math.pi) ** 2
    expected_pe = pe_v[:, :1] * torch.exp(-gamma * t.view(1, -1))
    assert torch.allclose(pe_v, expected_pe, rtol=1.0e-5, atol=1.0e-6)
    assert torch.all(c_eff[:, 1:] < c_eff[:, :-1])

    # Invariance of c_eff to arbitrary interior surrogate smoothing (t > 0)
    du_dx_sharp = div_init.detach().unsqueeze(-1).expand(bs, nx, nt).clone()
    du_dx_smooth = du_dx_sharp.clone()
    du_dx_smooth[..., 1:] = du_dx_sharp[..., 1:] * 0.1
    _, c_sharp = compute_ic_viscous_peclet_gate(du_dx_sharp[..., 0], nu=nu, t_grid=t, c_comp=2.0, spatial_dims=(1,))
    _, c_smooth = compute_ic_viscous_peclet_gate(du_dx_smooth[..., 0], nu=nu, t_grid=t, c_comp=2.0, spatial_dims=(1,))
    assert torch.allclose(c_sharp, c_smooth, atol=1.0e-7)

    # Per-sample space-time unit mean & missing t_grid check
    with pytest.raises(ValueError):
        compute_collocation_weights("ic_peclet_gated_comp_energy", du_dx=du_dx_sharp, nu=nu, t_grid=None)
    w = compute_collocation_weights(
        "ic_peclet_gated_comp_energy", du_dx=du_dx_sharp, c_comp=2.0, nu=nu, t_grid=t
    )
    assert not w.requires_grad
    st_means = w.mean(dim=(1, 2))
    assert torch.allclose(st_means, torch.ones_like(st_means), atol=1.0e-6)


def test_ic_peclet_gated_1d_and_2d_backward() -> None:
    torch.manual_seed(21)
    # 1D
    bs, nx, nt, kx, kt = 2, 16, 8, 2, 2
    idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=2)
    tri = WickTripleProduct(idx)
    x = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    t = torch.linspace(0.0, 2.0, nt)
    u = (0.5 * torch.randn(bs, idx.num_indices, nx, nt)).requires_grad_(True)
    u0 = torch.sin(2.0 * math.pi * x).unsqueeze(0).expand(bs, nx)
    nu = torch.tensor([0.02, 0.05])
    sigma = torch.tensor([0.20, 0.10])
    d = compute_spectral_derivatives(u, t)
    out = compute_burgers_wce_energy_loss(
        u=u, u_t=d["u_t"], u_x=d["u_x"], u_xx=d["u_xx"], u0_col=u0,
        nu=nu, sigma=sigma, x_grid=x, t_grid=t, index_set=idx, triple_product=tri,
        num_modes_kx=kx, num_modes_kt=kt, active_order=2,
        collocation_scheme="ic_peclet_gated_comp_energy", c_comp=2.0, lambda_eng=0.5, t_max=2.0,
    )
    assert torch.isfinite(out["total"]) and float(out["energy"].item()) > 0.0
    out["total"].backward()
    assert u.grad is not None and torch.isfinite(u.grad).all()

    # 2D
    ny, nt2, kx2, kt2 = 12, 7, 3, 2
    x2 = torch.linspace(0.0, 1.0, ny + 1)[:-1]
    t2 = torch.linspace(0.0, 1.0, nt2)
    psi2 = eval_2d_spacetime_basis(x2, x2, t2, kx=kx2, kt=kt2)
    u0_2, coeffs2 = sample_2d_burgers_ics(bs, x2, x2, generator=torch.Generator().manual_seed(2))
    c_feats2 = torch.tensor([[ix / float(kx2), it / float(kt2)] for ix in range(kx2) for it in range(kt2)])
    b_in2 = torch.cat([coeffs2, torch.stack([nu, sigma], dim=-1)], dim=-1)
    mdl2 = SeparableWCE2DDeepONet(branch_in_dim=8, chaos_feat_dim=2, latent_dim=16, hidden_dims=(32, 32))
    u_p2 = mdl2(b_in2, u0_2, c_feats2, x2, x2, t2, sigma)
    out2 = compute_2d_burgers_loss(
        u_p2, nu, sigma, psi2, t2, scheme="ic_peclet_gated_comp_energy", comp_strength=2.0, w_eng=0.05
    )
    assert torch.isfinite(out2["total"]) and float(out2["loss_eng"].item()) > 0.0
    out2["total"].backward()
    grads2 = [p.grad for p in mdl2.parameters() if p.grad is not None]
    assert len(grads2) > 0 and all(torch.isfinite(g).all() for g in grads2)
