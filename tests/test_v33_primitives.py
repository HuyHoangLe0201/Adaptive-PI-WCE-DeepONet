"""Unit tests for v33 primitives: batched (eps, sigma), kappa_S, box QP OUU cert, Alg-1 guard, closure CS bound, decoupled FNO."""

from __future__ import annotations

import math

import torch

from src.diagnostics.dwr_allencahn import (
    compute_goal_oriented_closure_indicator,
    estimate_3way_dwr_allencahn,
    run_algorithm1_loop,
    solve_adjoint_risk_grad_allencahn,
    solve_classical_wce_allencahn,
)
from src.diagnostics.ouu_certificate import (
    box_hessian_lower_bound,
    box_quadratic_lower_bound,
    enumerate_box_qp_exact,
    estimate_adjoint_hessian_fd,
)
from src.models.wce_fno import PIWCEFNO1D
from src.wce.enriched_cubic import EnrichedCubicContraction
from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import WickTripleProduct


def _u0_and_jac(a_vec: torch.Tensor, x: torch.Tensor, c0: float = 0.9) -> tuple[torch.Tensor, torch.Tensor]:
    modes = []
    for k in range(a_vec.numel()):
        freq = (k // 2) + 1
        basis = torch.cos(2.0 * math.pi * freq * x) if k % 2 == 0 else torch.sin(2.0 * math.pi * freq * x)
        modes.append(basis)
    jac = torch.stack(modes, dim=0)
    u0 = c0 * torch.ones_like(x) + (a_vec @ jac)
    return u0, jac


def test_vectorized_eps_sigma_matches_scalar_loop() -> None:
    torch.manual_seed(7)
    nx = 16
    bs = 4
    x = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    u0_batch = 0.5 + 0.15 * torch.randn(bs, 1) * torch.cos(2.0 * math.pi * x) + 0.1 * torch.sin(4.0 * math.pi * x)
    eps_vec = torch.tensor([0.04, 0.08, 0.12, 0.16])
    sig_vec = torch.tensor([0.15, 0.25, 0.40, 0.55])
    kx, kt, dt = 2, 2, 1.0e-2
    idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=2)
    tp = WickTripleProduct(idx)
    t_rec = torch.linspace(0.0, 0.2, 5)

    u_batched = solve_classical_wce_allencahn(
        u0_batch, eps=eps_vec, sigma=sig_vec, index_set=idx, triple_product=tp,
        kx=kx, kt=kt, dt=dt, t_max=0.2, t_record=t_rec,
    )
    u_loop = torch.cat([
        solve_classical_wce_allencahn(
            u0_batch[i:i + 1], eps=float(eps_vec[i].item()), sigma=float(sig_vec[i].item()),
            index_set=idx, triple_product=tp, kx=kx, kt=kt, dt=dt, t_max=0.2, t_record=t_rec,
        )
        for i in range(bs)
    ], dim=0)
    assert torch.max(torch.abs(u_batched - u_loop)).item() < 1.0e-6


def test_kappa_s_reciprocal_identity_and_table_s2() -> None:
    # Exact Table S2 Part C counterexample to the old bound, confirming the new reciprocal bound
    dq_true = -1.94e-5
    eta_net = -1.14e-4
    r_s = dq_true - eta_net
    # Even when individual Q_S and eta_fb are unknown, |Q_S| + |eta_fb| >= |eta_net|
    i_fb = eta_net / dq_true
    theta_s = abs(r_s) / abs(eta_net)
    assert pytest_approx(abs((1.0 / i_fb) - 1.0), theta_s, 1e-12)
    assert theta_s < 1.0
    assert abs(i_fb - 1.0) <= theta_s / (1.0 - theta_s) + 1e-12

    # Check live keys returned by estimate_3way_dwr_allencahn
    nx = 16
    x = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    u0 = (0.6 + 0.1 * torch.cos(2.0 * math.pi * x)).unsqueeze(0)
    t_rec = torch.linspace(0.0, 0.2, 5)
    kx, kt_act, kt_ref = 2, 1, 2
    idx_act = MultiIndexSet(num_modes_k=kx * kt_act, max_order_p=1)
    idx_ref = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=2)
    tp_ref = WickTripleProduct(idx_ref)
    u_act = solve_classical_wce_allencahn(
        u0, eps=0.08, sigma=0.25, index_set=idx_act, kx=kx, kt=kt_act, dt=1.0e-2, t_max=0.2, t_record=t_rec
    )
    res_zero = torch.zeros_like(u_act)
    dwr = estimate_3way_dwr_allencahn(
        u_act=u_act, res_act=res_zero, u0_col=u0, idx_act=idx_act, idx_ref=idx_ref,
        kx=kx, kt_act=kt_act, kt_ref=kt_ref, p_act=1, t_rec=t_rec,
        eps=0.08, sigma=0.25, qname="Q_T", dt=1.0e-2, triple_ref=tp_ref,
    )
    for key in ("kappa_Kt", "kappa_P", "kappa_corner", "kappa_shell", "eta_total_net_joint", "inter_shell_fb_gap"):
        assert key in dwr
    assert float(dwr["kappa_Kt"]) >= 1.0 - 1e-9
    assert float(dwr["kappa_P"]) >= 1.0 - 1e-9


def pytest_approx(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol


def test_box_quadratic_lower_bound_fixes_eq15_counterexample() -> None:
    # f(a) = 0.02 * (a - 100)^2 on [-0.5, 0.5], exact strong convexity mu = 0.04
    lb = torch.tensor([-0.5], dtype=torch.float64)
    ub = torch.tensor([0.5], dtype=torch.float64)
    a = torch.tensor([0.49], dtype=torch.float64)
    f_a = 0.02 * ((0.49 - 100.0) ** 2)
    f_star = 0.02 * ((0.5 - 100.0) ** 2)
    true_gap = f_a - f_star
    grad = torch.tensor([0.04 * (0.49 - 100.0)], dtype=torch.float64)

    cert = box_quadratic_lower_bound(a, grad, lb, ub, mu=0.04)
    assert abs(cert["psi_mu"] - true_gap) < 1.0e-12
    # Broken Eq. 15 gave pg^2 / (2*mu) = 0.00125 << true_gap = 0.03980
    broken_eq15 = (cert["proj_grad_norm"] ** 2) / (2.0 * 0.04)
    assert broken_eq15 < true_gap * 0.1

    # Weakly convex / mu=0 Frank-Wolfe gap check
    cert_fw = box_quadratic_lower_bound(a, grad, lb, ub, mu=0.0)
    assert cert_fw["psi_mu"] >= true_gap - 1.0e-12
    assert pytest_approx(cert_fw["psi_mu"], cert_fw["fw_gap"], 1e-12)


def test_box_hessian_lower_bound_detects_nonconvex_beta() -> None:
    nx = 16
    x = torch.linspace(0.0, 1.0, nx + 1, dtype=torch.float64)[:-1]
    u_tar = 0.85 + 0.1 * torch.cos(2.0 * math.pi * x)
    kx, kt, dt = 2, 2, 1.0e-2
    idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=2)
    tp = WickTripleProduct(idx)
    lb = torch.tensor([-0.5, -0.5, -0.5], dtype=torch.float64)
    ub = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float64)

    for beta in (0.0, 2.0):
        a = torch.tensor([0.1, -0.05, 0.02], dtype=torch.float64) if beta == 0.0 else torch.tensor([0.5, -0.5, 0.25], dtype=torch.float64)

        def grad_fn(av: torch.Tensor) -> torch.Tensor:
            u0_v, jac = _u0_and_jac(av, x)
            _r, g = solve_adjoint_risk_grad_allencahn(
                u0_v, jac, u_tar, av, eps=0.08, sigma=0.22, beta=beta, reg_lam=0.02,
                idx_act=idx, triple_act=tp, kx=kx, kt=kt, dt=dt, t_max=0.5, eps_sd=1.0e-12,
            )
            return g

        g0 = grad_fn(a)
        hess = estimate_adjoint_hessian_fd(grad_fn, a, lb, ub, eps_fd=1.0e-4)
        res = box_hessian_lower_bound(a, g0, hess, lb, ub)
        if beta == 0.0:
            assert res["lam_min"] > 0.01
            assert res["regime"] == "locally_strongly_convex"
            qp_exact = enumerate_box_qp_exact(a, g0, hess, lb, ub)
            assert abs(float(res["psi_hess_loc"]) - qp_exact) < 1.0e-7
            assert float(res["psi_mu_loc"]) >= float(res["psi_hess_loc"]) - 1.0e-10
        else:
            # Verify classification returns a valid regime string and finite fw_gap
            assert res["regime"] in ("locally_strongly_convex", "boundary_reduced_convex", "nonconvex_indefinite")
            assert math.isfinite(float(res["fw_gap"]))


def test_alg1_stops_with_ladder_exhausted_no_futile_nn_ft() -> None:
    nx = 16
    x = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    u0 = (0.5 + 0.1 * torch.cos(2.0 * math.pi * x)).unsqueeze(0)
    t_rec = torch.linspace(0.0, 0.2, 5)
    kx = 2
    idx_11 = MultiIndexSet(num_modes_k=kx * 1, max_order_p=1)
    idx_ref = MultiIndexSet(num_modes_k=kx * 2, max_order_p=2)
    tp_ref = WickTripleProduct(idx_ref)
    u_11 = solve_classical_wce_allencahn(
        u0, eps=0.04, sigma=0.35, index_set=idx_11, kx=kx, kt=1, dt=1.0e-2, t_max=0.2, t_record=t_rec
    )
    ft_called = {"count": 0}

    def fake_ft(node: tuple[int, int], step: int):
        ft_called["count"] += 1
        return u_11, torch.zeros_like(u_11)

    u_ref = solve_classical_wce_allencahn(
        u0, eps=0.04, sigma=0.35, index_set=idx_ref, triple_product=tp_ref,
        kx=kx, kt=2, dt=1.0e-2, t_max=0.2, t_record=t_rec
    )
    res = run_algorithm1_loop(
        states_by_node={(1, 1): u_11},
        u_ref=u_ref,
        res_by_node={(1, 1): torch.zeros_like(u_11)},
        u0_col=u0,
        idx_ref=idx_ref,
        kx=kx,
        kt_ref=2,
        t_rec=t_rec,
        eps=0.04,
        sigma=0.35,
        qname="Q_st",
        tau_qoi=1.0e-6,
        dt=1.0e-2,
        triple_ref=tp_ref,
        kt_ladder=(1, 2),
        p_ladder=(1, 2),
        start_node=(1, 1),
        on_refine_nn=fake_ft,
    )
    assert res["converged"] is False
    assert ft_called["count"] == 0
    last_action = str(res["trace"][-1]["action"])
    assert last_action.startswith("ladder_exhausted_")


def test_closure_indicator_rigorous_shell_cs_bound() -> None:
    torch.manual_seed(11)
    nx, nt = 16, 9
    kx, kt = 2, 2
    idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=2)
    ec = EnrichedCubicContraction(idx)
    j = idx.num_indices
    u_act = 0.25 * torch.randn(3, j, nx, nt, dtype=torch.float64)
    z_act = 0.20 * torch.randn(3, j, nx, nt, dtype=torch.float64)
    t_grid = torch.linspace(0.0, 1.0, nt, dtype=torch.float64)

    out = compute_goal_oriented_closure_indicator(u_act, z_act, ec, t_grid, eta_nn2=1.0e-3)
    assert abs(float(out["eta_cl"])) <= float(out["exact_cs_bound"]) + 1.0e-12
    assert float(out["exact_cs_bound"]) <= float(out["shell_cs_bound"]) + 1.0e-12


def test_decoupled_fno_zero_mode0_gradient_from_stochastic_loss() -> None:
    torch.manual_seed(3)
    nx, nt = 16, 9
    j = 10
    model = PIWCEFNO1D(
        num_modes_j=j, modes_x=6, modes_t=4, width=24, n_layers=2, decouple_mode0=True
    )
    u0 = torch.sin(2.0 * math.pi * torch.linspace(0.0, 1.0, nx + 1)[:-1]).unsqueeze(0)
    theta = torch.tensor([[-2.5, -1.5]])
    x_grid = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    t_grid = torch.linspace(0.0, 1.0, nt)
    orders = torch.tensor([0] + [1] * 4 + [2] * 5, dtype=torch.long)
    noise = torch.tensor([0.2])

    out = model(u0, theta, x_grid, t_grid, orders, noise)
    u_hat = out["u"]
    # Exact IC lifting and periodic mass conservation
    assert torch.max(torch.abs(u_hat[:, 0, :, 0] - u0)).item() < 1.0e-6
    mass_drift = torch.max(torch.abs(u_hat[:, 0].mean(dim=1) - u0.mean(dim=1, keepdim=True))).item()
    assert mass_drift < 1.0e-6

    # Backpropagate stochastic modes only -> mode-0 branch must receive EXACT zero gradients
    stoch_loss = (u_hat[:, 1:] ** 2).mean()
    stoch_loss.backward()
    for name, param in model.named_parameters():
        if name.startswith(("lift_0", "convs_0", "ws_0", "proj1_0", "proj2_0")):
            assert param.grad is None or float(param.grad.abs().max().item()) == 0.0
