"""Unit tests for Wick-Malliavin (WM-Q) sparse product."""
from __future__ import annotations

import math

import torch

from src.wce.enriched_cubic import EnrichedCubicContraction
from src.wce.multi_index import MultiIndexSet
from src.wce.wick_hermite import WickTripleProduct
from src.wce.wick_malliavin import WickMalliavinProduct


def test_wm_p4_q2_cubic_matches_c24_exact_galerkin() -> None:
    torch.manual_seed(19)
    idx_p2 = MultiIndexSet(num_modes_k=5, max_order_p=2)
    idx_p4 = MultiIndexSet(num_modes_k=5, max_order_p=4)
    ec = EnrichedCubicContraction(idx_p2)
    wm_sq = WickMalliavinProduct(idx_p2, q_order=2, index_set_b=idx_p2, index_set_c=idx_p4)
    wm_cb = WickMalliavinProduct(idx_p2, q_order=2, index_set_b=idx_p4, index_set_c=idx_p2)

    u = torch.randn(2, idx_p2.num_indices, 8, dtype=torch.float64) * 0.3
    u[:, 0, :] += 0.7
    c24 = ec.eval_cubic(u, q_order=4)
    u2 = wm_sq.product(u, u)
    u3_wm = wm_cb.product(u, u2)
    assert torch.allclose(u3_wm, c24, atol=1.0e-6)


def test_wm_large_q_matches_exact_wick_triple_product() -> None:
    torch.manual_seed(7)
    idx = MultiIndexSet(num_modes_k=6, max_order_p=2)
    tri = WickTripleProduct(idx)
    wm_exact = WickMalliavinProduct(idx, q_order=idx.p)

    u = torch.randn(3, idx.num_indices, 10, dtype=torch.float64)
    v = torch.randn(3, idx.num_indices, 10, dtype=torch.float64)

    out_tri = tri.product(u, v)
    out_wm = wm_exact.product(u, v)
    assert torch.allclose(out_tri, out_wm, atol=1.0e-6)


def test_wm0_wick_product_hand_checked_1d() -> None:
    # 1D Hermite up to P=2: H_0=1, H_1=xi, H_2=(xi^2-1)/sqrt(2)
    # Ordinary product u*v where u = a0 H_0 + a1 H_1 + a2 H_2, v = b0 H_0 + b1 H_1 + b2 H_2:
    # Wick product keeps only g=0 (c = a+b <= 2):
    # c=0: a0*b0
    # c=1: a0*b1 + a1*b0
    # c=2: a0*b2 + a2*b0 + sqrt(2)*a1*b1  (since E[H_1 H_1 H_2] = sqrt(2), g=(1+1-2)/2=0)
    idx = MultiIndexSet(num_modes_k=1, max_order_p=2)
    wm0 = WickMalliavinProduct(idx, q_order=0)
    wm1 = WickMalliavinProduct(idx, q_order=1)

    u = torch.tensor([[[1.5], [-0.4], [0.7]]], dtype=torch.float64)
    v = torch.tensor([[[-0.8], [0.6], [0.3]]], dtype=torch.float64)
    a0, a1, a2 = 1.5, -0.4, 0.7
    b0, b1, b2 = -0.8, 0.6, 0.3

    out0 = wm0.product(u, v)[0, :, 0]
    exp0 = torch.tensor([
        a0 * b0,
        a0 * b1 + a1 * b0,
        a0 * b2 + a2 * b0 + math.sqrt(2.0) * a1 * b1,
    ], dtype=torch.float64)
    assert torch.allclose(out0, exp0, atol=1.0e-12)

    # WM-1 allows g=1: adds a1*b1 (g=1 to H_0), sqrt(2)*(a1*b2+a2*b1) (g=1 to H_1),
    # and 2*sqrt(2)*a2*b2 (g=(2+2-2)/2=1 to H_2). Only (2,2->0) has g=2 and is excluded!
    out1 = wm1.product(u, v)[0, :, 0]
    exp1 = exp0 + torch.tensor([
        a1 * b1,
        math.sqrt(2.0) * (a1 * b2 + a2 * b1),
        2.0 * math.sqrt(2.0) * a2 * b2,
    ], dtype=torch.float64)
    assert torch.allclose(out1, exp1, atol=1.0e-12)
