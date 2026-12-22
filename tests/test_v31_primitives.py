"""Unit tests for v31 primitives: S14 de-confounded cubic-flux weights, stateful RBA/RAD, and PIWCEFNO1D."""

from __future__ import annotations

import math

import torch

from src.models.wce_fno import PIWCEFNO1D
from src.training.burgers_energy_loss import compute_rad_resample_weights, update_rba_weights
from src.training.cubic_flux_loss import compute_cubic_flux_collocation_weights


def test_cubic_deconfound_weights_bounded_and_unit_mean() -> None:
    torch.manual_seed(0)
    bs, nx, nt = 4, 32, 16
    x = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    t = torch.linspace(0.0, 1.0, nt)
    u_bar = (torch.sin(2.0 * math.pi * x).view(1, nx, 1) * torch.ones(bs, 1, nt)) * 1.2
    du_dx = (2.0 * math.pi * torch.cos(2.0 * math.pi * x).view(1, nx, 1) * torch.ones(bs, 1, nt)) * 1.2
    nu = torch.tensor([0.008, 0.02, 0.04, 0.05])

    w_p1_sat = compute_cubic_flux_collocation_weights(
        "prop1_sat", u_bar, du_dx, c_comp=2.0
    )
    w_uns_sat = compute_cubic_flux_collocation_weights(
        "unsigned_flux_sat", u_bar, du_dx, c_comp=2.0
    )
    w_uns_pe = compute_cubic_flux_collocation_weights(
        "unsigned_flux_ic_pe_sat_energy", u_bar, du_dx, c_comp=2.0, nu=nu, t_grid=t
    )
    w_p1_pe = compute_cubic_flux_collocation_weights(
        "prop1_sat_energy", u_bar, du_dx, c_comp=2.0, nu=nu, t_grid=t
    )

    for name, w in [
        ("prop1_sat", w_p1_sat),
        ("unsigned_flux_sat", w_uns_sat),
        ("unsigned_flux_ic_pe_sat_energy", w_uns_pe),
        ("prop1_sat_energy", w_p1_pe),
    ]:
        assert torch.isfinite(w).all(), f"Non-finite weights in {name}"
        assert (w > 0).all(), f"Non-positive weights in {name}"
        assert torch.allclose(w.mean(dim=(1, 2)), torch.ones(bs), atol=1.0e-5), (
            f"Mean != 1 in {name}"
        )
        # Rational saturation strictly bounds raw weight ratio <= 1 + c_comp
        assert w.max().item() <= 3.0 + 1.0e-4, f"Weight exceeded rational cap in {name}: {w.max()}"

    # Péclet-gated unsigned should decay more strongly over time for high nu than low nu
    ratio_low = w_uns_pe[0, :, -1].std() / w_uns_pe[0, :, 0].std().clamp_min(1e-8)
    ratio_high = w_uns_pe[3, :, -1].std() / w_uns_pe[3, :, 0].std().clamp_min(1e-8)
    assert ratio_high < ratio_low


def test_stateful_rba_accumulates_memory_and_rad_unit_mean() -> None:
    torch.manual_seed(1)
    bs, nx, nt = 3, 16, 12
    state = torch.ones(bs, nx, nt)
    r1 = torch.zeros(bs, nx, nt)
    r1[:, 3, 4] = 9.0
    r2 = torch.zeros(bs, nx, nt)
    r2[:, 10, 8] = 9.0

    state, w1 = update_rba_weights(state, r1, gamma=0.95, eta=0.1)
    state, w2 = update_rba_weights(state, r2, gamma=0.95, eta=0.1)

    assert torch.isfinite(w2).all() and (w2 > 0).all()
    assert torch.allclose(w2.mean(dim=(1, 2)), torch.ones(bs), atol=1.0e-5)
    # Peak from step 1 MUST still retain elevated weight after step 2 (unlike memoryless RBA)
    assert w2[:, 3, 4].mean() > w2[:, 0, 0].mean()
    assert w2[:, 10, 8].mean() > w2[:, 3, 4].mean()

    gen = torch.Generator().manual_seed(42)
    w_rad = compute_rad_resample_weights(r1 + 0.1, k=1.0, c=1.0, generator=gen)
    assert torch.allclose(w_rad.mean(dim=(1, 2)), torch.ones(bs), atol=1.0e-5)
    assert (w_rad >= 0).all()


def test_piwce_fno_lifting_mass_conservation_and_grad() -> None:
    torch.manual_seed(2)
    bs, j_modes, nx, nt = 3, 10, 32, 16
    x = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    t = torch.linspace(0.0, 1.0, nt)
    orders = torch.tensor([0] + [1] * 3 + [2] * 6)
    u0 = 0.2 + 0.5 * torch.sin(2.0 * math.pi * x).unsqueeze(0).expand(bs, -1)
    theta = torch.zeros(bs, 2)
    sigma = torch.full((bs,), 0.2)

    model = PIWCEFNO1D(num_modes_j=j_modes, modes_x=6, modes_t=4, width=24, n_layers=3)
    n_params = sum(p.numel() for p in model.parameters())
    assert 10_000 < n_params < 1_000_000, f"Unexpected param count: {n_params}"

    out = model(u0, theta, x, t, orders, sigma)
    u = out["u"]
    assert u.shape == (bs, j_modes, nx, nt)
    assert torch.isfinite(u).all()
    assert (u[:, 0, :, 0] - u0).abs().max().item() < 1.0e-5
    assert u[:, 1:, :, 0].abs().max().item() == 0.0
    mass_err = (u[:, 0].mean(dim=1) - u0.mean(dim=1, keepdim=True)).abs().max().item()
    assert mass_err < 1.0e-5

    loss = u.pow(2).mean()
    loss.backward()
    grads = [p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0 and sum(grads) > 0.0
