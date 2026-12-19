"""Unit tests for 2D periodic Burgers Three-Way Hybrid DWR estimator."""

from __future__ import annotations

import torch

from src.diagnostics.dwr_burgers_2d import (
    compute_2d_burgers_wce_residual,
    compute_2d_qois,
    compute_2d_top20_grad_mask,
    embed_active_state_into_ref_2d,
    estimate_3way_dwr_burgers_2d,
    permute_2d_p1_x_outer_to_t_outer,
    solve_classical_wce_burgers_2d_general,
)
from src.models.burgers_2d_wce import (
    sample_2d_burgers_ics,
    solve_classical_wce_burgers_2d,
)
from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import WickTripleProduct


def test_2d_general_solver_matches_p1_baseline_after_permutation() -> None:
    nx, ny, nt, kx, kt = 12, 12, 9, 2, 2
    x = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    y = torch.linspace(0.0, 1.0, ny + 1)[:-1]
    t = torch.linspace(0.0, 1.0, nt)
    u0, _ = sample_2d_burgers_ics(2, x, y, generator=torch.Generator().manual_seed(11))

    u_p1 = solve_classical_wce_burgers_2d(u0, nu=0.04, sigma=0.15, kx=kx, kt=kt, dt=5.0e-3, t_record=t)
    u_p1_to = permute_2d_p1_x_outer_to_t_outer(u_p1, kx=kx, kt=kt)

    idx = MultiIndexSet(num_modes_k=kx * kt, max_order_p=1)
    tri = WickTripleProduct(idx)
    u_gen = solve_classical_wce_burgers_2d_general(
        u0, nu=0.04, sigma=0.15, index_set=idx, triple_product=tri, kx=kx, kt=kt, dt=5.0e-3, t_record=t
    )

    rel_l2 = float((u_gen - u_p1_to).norm() / (u_p1_to.norm() + 1.0e-12))
    assert rel_l2 < 1.0e-4, f"Expected < 1e-4 rel L2 equivalence, got {rel_l2}"


def test_2d_dwr_clean_shell_effectivity() -> None:
    nx, ny, nt, kx = 12, 12, 9, 2
    kt_act, p_act = 2, 1
    kt_ref, p_ref = 3, 2
    dt = 1.0e-2
    x = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    y = torch.linspace(0.0, 1.0, ny + 1)[:-1]
    t = torch.linspace(0.0, 1.0, nt)
    u0, _ = sample_2d_burgers_ics(2, x, y, generator=torch.Generator().manual_seed(23))

    idx_act = MultiIndexSet(num_modes_k=kx * kt_act, max_order_p=p_act)
    idx_ref = MultiIndexSet(num_modes_k=kx * kt_ref, max_order_p=p_ref)
    tri_act = WickTripleProduct(idx_act)
    tri_ref = WickTripleProduct(idx_ref)

    u_act = solve_classical_wce_burgers_2d_general(
        u0, nu=0.04, sigma=0.15, index_set=idx_act, triple_product=tri_act,
        kx=kx, kt=kt_act, dt=dt, t_record=t,
    )
    u_ref = solve_classical_wce_burgers_2d_general(
        u0, nu=0.04, sigma=0.15, index_set=idx_ref, triple_product=tri_ref,
        kx=kx, kt=kt_ref, dt=dt, t_record=t,
    )

    loc_mask = compute_2d_top20_grad_mask(u_act[:, 0])
    q_act = compute_2d_qois(u_act, t, loc_mask)["Q_st"].mean().item()
    q_ref = compute_2d_qois(u_ref, t, loc_mask)["Q_st"].mean().item()
    dq_true = q_ref - q_act

    est = estimate_3way_dwr_burgers_2d(
        u_act=u_act, res_act=None, u0_col=u0,
        idx_act=idx_act, idx_ref=idx_ref,
        kx=kx, kt_act=kt_act, kt_ref=kt_ref, p_act=p_act,
        t_rec=t, nu=0.04, sigma=0.15, qname="Q_st",
        loc_mask=loc_mask, dt=dt, triple_act=tri_act, triple_ref=tri_ref,
    )
    assert est["eta_Kt_direct"] > 0.0
    assert est["eta_P_direct"] > 0.0
    eff = est["eta_total_net"] / dq_true
    assert 0.5 <= eff <= 1.5, f"Unexpected 2D clean-shell effectivity: {eff} (dq={dq_true}, eta={est['eta_total_net']})"

    # Sanity check embedding maps mode 0 identically
    u_emb = embed_active_state_into_ref_2d(u_act, idx_act, idx_ref, kx, kt_act, kt_ref)
    assert torch.allclose(u_emb[:, 0], u_act[:, 0])


def test_2d_active_adjoint_perturbation_accuracy() -> None:
    nx, ny, nt, kx, kt = 12, 12, 17, 2, 2
    dt = 1.0e-2
    x = torch.linspace(0.0, 1.0, nx + 1)[:-1]
    y = torch.linspace(0.0, 1.0, ny + 1)[:-1]
    t = torch.linspace(0.0, 1.0, nt)
    u0, _ = sample_2d_burgers_ics(2, x, y, generator=torch.Generator().manual_seed(37))

    idx_act = MultiIndexSet(num_modes_k=kx * kt, max_order_p=1)
    idx_ref = MultiIndexSet(num_modes_k=kx * kt, max_order_p=2)
    tri_act = WickTripleProduct(idx_act)
    tri_ref = WickTripleProduct(idx_ref)

    u_ex = solve_classical_wce_burgers_2d_general(
        u0, nu=0.04, sigma=0.15, index_set=idx_act, triple_product=tri_act,
        kx=kx, kt=kt, dt=dt, t_record=t,
    )
    # Smooth 5% radial contraction on stochastic modes (vanishing at t=0)
    u_pert = u_ex.clone()
    scale = 1.0 - 0.05 * t.view(1, 1, 1, 1, -1)
    u_pert[:, 1:] = u_pert[:, 1:] * scale

    loc_mask = compute_2d_top20_grad_mask(u_ex[:, 0])
    q_ex = compute_2d_qois(u_ex, t, loc_mask)["Q_st"].mean().item()
    q_pert = compute_2d_qois(u_pert, t, loc_mask)["Q_st"].mean().item()
    dq_true = q_ex - q_pert

    res_pert = compute_2d_burgers_wce_residual(
        u_pert, nu=0.04, sigma=0.15, idx_act=idx_act, triple_act=tri_act,
        kx=kx, kt=kt, t_grid=t,
    )
    est = estimate_3way_dwr_burgers_2d(
        u_act=u_pert, res_act=res_pert, u0_col=u0,
        idx_act=idx_act, idx_ref=idx_ref,
        kx=kx, kt_act=kt, kt_ref=kt, p_act=1,
        t_rec=t, nu=0.04, sigma=0.15, qname="Q_st",
        loc_mask=loc_mask, dt=dt, triple_act=tri_act, triple_ref=tri_ref,
    )
    rel_err = abs(est["eta_NN_adj"] - dq_true) / (abs(dq_true) + 1.0e-12)
    assert rel_err < 0.20, f"Adjoint mismatch: eta_NN_adj={est['eta_NN_adj']}, dq_true={dq_true}, rel_err={rel_err}"
