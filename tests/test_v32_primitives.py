"""Unit tests for v32 primitives: exact discrete adjoint, goal-oriented closure, FNO parity, P=2 energy bias."""

from __future__ import annotations

import math

import torch

from src.diagnostics.dwr_allencahn import (
    compute_goal_oriented_closure_indicator,
    solve_adjoint_risk_grad_allencahn,
    solve_active_adjoint_allencahn,
    solve_classical_wce_allencahn,
)
from src.diagnostics.dwr_wce import fast_wick_triple_product
from src.models.wce_fno import PIWCEFNO1D
from src.training.burgers_energy_loss import (
    compute_sapinn_positive_weights,
    init_sapinn_weights,
    sapinn_ascent_step,
)
from src.wce.enriched_cubic import EnrichedCubicContraction
from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import WickTripleProduct


def _u0_and_jac(a_vec: torch.Tensor, x: torch.Tensor, c0: float = 0.9) -> tuple[torch.Tensor, torch.Tensor]:
    modes = []
    for k in range(a_vec.numel()):
        freq = (k // 2) + 1
        basis = torch.cos(2.0 * math.pi * freq * x) if k % 2 == 0 else torch.sin(2.0 * math.pi * freq * x)
        modes.append(basis)
    jac = torch.stack(modes, dim=0)  # (d_a, Nx)
    u0 = c0 * torch.ones_like(x) + (a_vec @ jac)
    return u0, jac


def test_hand_coded_adjoint_matches_autograd_d3_and_d6() -> None:
    torch.manual_seed(0)
    nx = 16
    x = torch.linspace(0.0, 1.0, nx + 1, dtype=torch.float64)[:-1]
    eps, sigma, beta, reg_lam = 0.08, 0.25, 1.5, 0.02
    kx, kt, dt = 2, 2, 1.0e-2
    idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=2)
    tp = WickTripleProduct(idx)
    u_tar = 0.85 + 0.1 * torch.cos(2.0 * math.pi * x)
    t_last = torch.tensor([1.0], dtype=torch.float64)

    for a_init in [
        torch.tensor([0.12, -0.08, 0.05], dtype=torch.float64),
        torch.tensor([0.10, -0.07, 0.04, -0.03, 0.02, -0.015], dtype=torch.float64),
    ]:
        # Eager autograd reference
        a_ad = a_init.clone().requires_grad_(True)
        u0_ad, _ = _u0_and_jac(a_ad, x)
        u_T = solve_classical_wce_allencahn(
            u0_ad.unsqueeze(0), eps=eps, sigma=sigma, index_set=idx,
            triple_product=tp, kx=kx, kt=kt, dt=dt, t_record=t_last,
        )[0, :, :, 0]
        e_q1 = ((u_T[0] - u_tar) ** 2).mean() + (u_T[1:] ** 2).sum(dim=0).mean()
        y_m = fast_wick_triple_product(u_T.unsqueeze(0), u_T.unsqueeze(0), tp)[0].mean(dim=-1)
        risk_ad = e_q1 + beta * torch.sqrt(y_m[1:].pow(2).sum() + 1.0e-12) + reg_lam * (a_ad ** 2).sum()
        risk_ad.backward()
        g_ad = a_ad.grad.detach()

        # Hand-coded exact discrete backward adjoint
        u0_v, jac = _u0_and_jac(a_init, x)
        r_adj, g_adj = solve_adjoint_risk_grad_allencahn(
            u0_v, jac, u_tar, a_init, eps=eps, sigma=sigma, beta=beta, reg_lam=reg_lam,
            idx_act=idx, triple_act=tp, kx=kx, kt=kt, dt=dt, t_max=1.0, eps_sd=1.0e-12,
        )
        assert abs(r_adj - float(risk_ad.item())) < 1.0e-7
        rel_err = float((g_adj - g_ad).norm().item() / g_ad.norm().clamp_min(1e-12).item())
        assert rel_err < 1.0e-5, f"Adjoint mismatch for d_a={a_init.numel()}: rel_err={rel_err}"


def test_goal_oriented_closure_indicator_properties() -> None:
    torch.manual_seed(1)
    kx, kt, nx, nt = 2, 2, 16, 6
    idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=2)
    tp = WickTripleProduct(idx)
    enr = EnrichedCubicContraction(idx)
    t_grid = torch.linspace(0.0, 1.0, nt)
    x = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    u0 = (0.7 + 0.2 * torch.cos(2.0 * math.pi * x)).unsqueeze(0)
    u_act = solve_classical_wce_allencahn(
        u0, eps=0.08, sigma=0.45, index_set=idx, triple_product=tp,
        kx=kx, kt=kt, dt=2.0e-2, t_record=t_grid,
    )
    loc_mask = torch.ones((1, nx, nt))
    z_act = solve_active_adjoint_allencahn(
        u_act, idx, tp, kx, kt, t_grid, loc_mask, eps=0.08, sigma=0.45, qname="Q_T", dt=2.0e-2
    )
    res = compute_goal_oriented_closure_indicator(u_act, z_act, enr, t_grid, eta_nn2=1.0e-3)
    assert abs(res["eta_cl"]) <= res["exact_cs_bound"] + 1.0e-10
    assert res["d22_minus_d23_mean"] >= 0.0
    assert res["crossover_ratio"] > 0.0

    # Linearity in z_act
    res_2z = compute_goal_oriented_closure_indicator(u_act, 2.0 * z_act, enr, t_grid)
    assert abs(res_2z["eta_cl"] - 2.0 * res["eta_cl"]) < 1.0e-7

    # Vanishes identically when u_{(1)} == 0 (for P=2, sq3 only couples order-1 with order-2)
    u_no_ord1 = u_act.clone()
    u_no_ord1[:, idx.orders == 1] = 0.0
    res_zero = compute_goal_oriented_closure_indicator(u_no_ord1, z_act, enr, t_grid)
    assert abs(res_zero["eta_cl"]) < 1.0e-12
    assert res_zero["d22_minus_d23_mean"] < 1.0e-12

    # M=1 exact sharpness check for Prop. S1: u = u0 + u1 H_1 + u2 H_2
    # E[H_1 H_2 H_3] = sqrt(3), so u^2 tail on H_3 is 2*sqrt(3)*u1*u2 and
    # D_{2,2}-D_{2,3} = 0.25 * (2*sqrt(3)*u1*u2)^2 = 3 * u1^2 * u2^2 > 0
    idx1 = MultiIndexSet(num_modes_k=1, max_order_p=2)
    enr1 = EnrichedCubicContraction(idx1)
    u1_t = torch.tensor([[[1.0], [0.5], [0.2]]])  # (1, 3, 1) -> u0=1, u1=0.5, u2=0.2
    c22 = enr1.eval_cubic(u1_t, q_order=2)
    c23 = enr1.eval_cubic(u1_t, q_order=3)
    d22 = float(enr1.closure_indicator_dp(u1_t, q_order=2).item())
    d23 = float(enr1.closure_indicator_dp(u1_t, q_order=3).item())
    assert abs((d22 - d23) - 3.0 * (0.5 ** 2) * (0.2 ** 2)) < 1.0e-7
    # Order-0 residual zero; order-1 gain = 6 * u1 * u2^2; order-2 gain = 6 * u1^2 * u2
    assert abs(float((c23[0, 0, 0] - c22[0, 0, 0]).item())) < 1.0e-7
    assert abs(float((c23[0, 1, 0] - c22[0, 1, 0]).item()) - 6.0 * 0.5 * (0.2 ** 2)) < 1.0e-6
    assert abs(float((c23[0, 2, 0] - c22[0, 2, 0]).item()) - 6.0 * (0.5 ** 2) * 0.2) < 1.0e-6


def test_capacity_matched_fno_and_sapinn_weights() -> None:
    model = PIWCEFNO1D(num_modes_j=136, modes_x=12, modes_t=6, width=68, n_layers=3)
    n_params = sum(p.numel() for p in model.parameters())
    assert 1_900_000 <= n_params <= 2_200_000, f"Expected ~2.04M params, got {n_params}"

    raw_w = init_sapinn_weights(num_modes=4, n_x=8, n_t=6, device=torch.device("cpu"))
    w = compute_sapinn_positive_weights(raw_w)
    assert torch.allclose(w.mean(), torch.tensor(1.0), atol=1.0e-5)
    target = torch.zeros_like(w)
    target[:, :, 2, 3] = 5.0
    loss = (w * target).mean()
    loss.backward()
    sapinn_ascent_step(raw_w, lr_sa=0.2)
    w_after = compute_sapinn_positive_weights(raw_w)
    assert w_after[0, 0, 2, 3].item() > w_after[0, 0, 0, 0].item()
    assert torch.isfinite(w_after).all() and (w_after > 0).all()


def test_p2_order1_energy_bias_scales_as_sigma_sq() -> None:
    # Exact P=2 order-1 Burgers triple-product coupling omitted by linearized L_eng
    # scales as O(sigma^2) when u_1 ~ sigma and u_2 ~ sigma^2.
    idx = MultiIndexSet(num_modes_k=2, max_order_p=2)
    tp = WickTripleProduct(idx)
    nx = 32
    x = torch.linspace(0.0, 1.0, nx + 1, dtype=torch.float64)[:-1]
    u0 = 0.5 + 0.3 * torch.sin(2.0 * math.pi * x)
    ratios = []
    for sig in [0.1, 0.2]:
        u = torch.zeros((1, idx.num_indices, nx), dtype=torch.float64)
        u[0, 0] = u0
        u[0, idx.orders == 1] = sig * torch.cos(2.0 * math.pi * x)
        u[0, idx.orders == 2] = (sig ** 2) * torch.sin(4.0 * math.pi * x)
        ux = torch.zeros_like(u)
        ux[0, 0] = 0.6 * math.pi * torch.cos(2.0 * math.pi * x)
        ux[0, idx.orders == 1] = -sig * 2.0 * math.pi * torch.sin(2.0 * math.pi * x)
        ux[0, idx.orders == 2] = (sig ** 2) * 4.0 * math.pi * torch.cos(4.0 * math.pi * x)
        conv_full = tp.product(u, ux)
        # Linearized convection on mode 1: u0*u1_x + u1*u0_x
        o1 = idx.orders == 1
        conv_lin = u[:, :1] * ux[:, o1] + u[:, o1] * ux[:, :1]
        omitted = conv_full[:, o1] - conv_lin
        # Normalized by sigma^2 inside L_eng (after multiplying by u1 ~ sigma)
        bias = (u[:, o1] * omitted).mean(dim=-1).abs().mean().item() / (sig ** 2)
        ratios.append(bias)
    # Expect bias / sigma^2 ~ (sigma^2) -> factor of 4 when sigma doubles
    assert 3.8 <= (ratios[1] / ratios[0]) <= 4.2, f"Unexpected scaling ratio: {ratios}"
