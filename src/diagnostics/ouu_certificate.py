"""Exact box-constrained quadratic lower-bound and local Hessian OUU certificates (v33)."""

from __future__ import annotations

import itertools
from typing import Callable, Dict

import torch


def box_quadratic_lower_bound(
    a: torch.Tensor,
    grad: torch.Tensor,
    lb: torch.Tensor,
    ub: torch.Tensor,
    mu: float,
) -> Dict[str, float]:
    """Exact closed-form coordinatewise box quadratic lower-bound certificate.

    For any mu in R such that Hess_a R_ref(y) >= mu * I on the box A = [lb, ub],
    every global minimizer a* in A obeys

        R_ref(a) - R_ref(a*) <= Psi_mu(a) := max_{y in A} { <g, a - y> - (mu/2) ||y - a||_2^2 }.

    Reduces to the exact convex Frank-Wolfe gap when mu == 0, handles active box
    boundaries tightly when mu > 0, and remains valid (worst-case box corners)
    under weak convexity mu < 0.
    """
    a_d = a.detach().to(dtype=torch.float64)
    g_d = grad.detach().to(dtype=torch.float64)
    lb_d = lb.detach().to(dtype=torch.float64)
    ub_d = ub.detach().to(dtype=torch.float64)

    mu_f = float(mu)
    if mu_f > 0.0:
        y_star = torch.clamp(a_d - g_d / mu_f, min=lb_d, max=ub_d)
        psi_vals = g_d * (a_d - y_star) - 0.5 * mu_f * ((y_star - a_d) ** 2)
    elif mu_f == 0.0:
        psi_vals = torch.maximum(g_d * (a_d - lb_d), g_d * (a_d - ub_d))
    else:
        v_lo = g_d * (a_d - lb_d) - 0.5 * mu_f * ((lb_d - a_d) ** 2)
        v_hi = g_d * (a_d - ub_d) - 0.5 * mu_f * ((ub_d - a_d) ** 2)
        psi_vals = torch.maximum(v_lo, v_hi)

    fw_gap = float(torch.maximum(g_d * (a_d - lb_d), g_d * (a_d - ub_d)).sum().item())
    pg_vec = a_d - torch.clamp(a_d - g_d, min=lb_d, max=ub_d)
    pg_norm = float(torch.linalg.norm(pg_vec).item())
    return {
        "psi_mu": float(torch.clamp(psi_vals.sum(), min=0.0).item()),
        "mu": mu_f,
        "fw_gap": max(0.0, fw_gap),
        "proj_grad_norm": pg_norm,
    }


def _solve_box_qp_max(
    a_d: torch.Tensor,
    g_d: torch.Tensor,
    hess_d: torch.Tensor,
    lb_d: torch.Tensor,
    ub_d: torch.Tensor,
    max_iter: int = 400,
    tol: float = 1.0e-12,
) -> float:
    """Maximize <g, a - y> - 0.5 (y - a)^T H (y - a) over y in [lb, ub] for PD H.

    Equivalently minimize 0.5 d^T H d + g^T d over d in [lb - a, ub - a].
    Uses spectral projected gradient (BB step + Armijo-free safeguarded projection)
    warm-started from the clipped Newton step.
    """
    d_lo = lb_d - a_d
    d_hi = ub_d - a_d
    # Fast exact check: unconstrained minimizer d = -H^{-1} g
    d_unc = -torch.linalg.solve(hess_d, g_d)
    if bool((d_unc >= d_lo).all().item() and (d_unc <= d_hi).all().item()):
        obj = -float((g_d @ d_unc + 0.5 * (d_unc @ (hess_d @ d_unc))).item())
        return max(0.0, obj)

    d = torch.clamp(d_unc, min=d_lo, max=d_hi)
    lip = float(torch.linalg.eigvalsh(hess_d)[-1].item())
    alpha = 1.0 / max(lip, 1.0e-8)

    grad_q = hess_d @ d + g_d
    obj_best = -float((g_d @ d + 0.5 * (d @ (hess_d @ d))).item())
    for _ in range(max_iter):
        d_new = torch.clamp(d - alpha * grad_q, min=d_lo, max=d_hi)
        s = d_new - d
        s_norm = float(torch.linalg.norm(s).item())
        if s_norm < tol:
            d = d_new
            break
        # Exact line search along feasible segment d + t * s
        hs = hess_d @ s
        denom = float((s @ hs).item())
        if denom > 1.0e-16:
            t_opt = -float((grad_q @ s).item()) / denom
            t_opt = max(0.0, min(1.0, t_opt))
            d = d + t_opt * s
        else:
            d = d_new
        grad_new = hess_d @ d + g_d
        y_vec = grad_new - grad_q
        sy = float(((d - (d_new - s)) @ y_vec).item())
        yy = float((y_vec @ y_vec).item())
        if sy > 1.0e-16 and yy > 1.0e-16:
            alpha = max(1.0e-6, min(1.0e6, sy / yy))
        else:
            alpha = 1.0 / max(lip, 1.0e-8)
        grad_q = grad_new
        cand = -float((g_d @ d + 0.5 * (d @ (hess_d @ d))).item())
        if cand > obj_best:
            obj_best = cand
    return max(0.0, obj_best)


def box_hessian_lower_bound(
    a: torch.Tensor,
    grad: torch.Tensor,
    hess: torch.Tensor,
    lb: torch.Tensor,
    ub: torch.Tensor,
    convex_tol: float = 1.0e-3,
    safety_factor: float = 0.8,
    boundary_tol: float = 1.0e-4,
) -> Dict[str, object]:
    """Classify local curvature at a on [lb, ub] and compute rigorous local certificates."""
    a_d = a.detach().to(dtype=torch.float64)
    g_d = grad.detach().to(dtype=torch.float64)
    lb_d = lb.detach().to(dtype=torch.float64)
    ub_d = ub.detach().to(dtype=torch.float64)
    h_sym = 0.5 * (hess.detach().to(dtype=torch.float64) + hess.detach().to(dtype=torch.float64).T)

    eigs = torch.linalg.eigvalsh(h_sym)
    lam_min = float(eigs[0].item())
    lam_max = float(eigs[-1].item())

    at_lo = a_d <= (lb_d + boundary_tol)
    at_hi = a_d >= (ub_d - boundary_tol)
    inactive = ~(at_lo | at_hi)
    n_inactive = int(inactive.sum().item())

    strict_comp = True
    if bool(at_lo.any().item()):
        strict_comp = strict_comp and bool((g_d[at_lo] > boundary_tol).all().item())
    if bool(at_hi.any().item()):
        strict_comp = strict_comp and bool((g_d[at_hi] < -boundary_tol).all().item())

    if n_inactive > 0:
        h_red = h_sym[inactive][:, inactive]
        lam_min_red = float(torch.linalg.eigvalsh(h_red)[0].item())
    else:
        lam_min_red = float("inf")

    fw_info = box_quadratic_lower_bound(a_d, g_d, lb_d, ub_d, mu=0.0)
    out: Dict[str, object] = {
        "lam_min": lam_min,
        "lam_max": lam_max,
        "lam_min_reduced": None if n_inactive == 0 else lam_min_red,
        "n_inactive": n_inactive,
        "n_active": int(a_d.numel()) - n_inactive,
        "strict_complementarity": strict_comp,
        "fw_gap": fw_info["fw_gap"],
        "proj_grad_norm": fw_info["proj_grad_norm"],
        "psi_mu_loc": None,
        "psi_hess_loc": None,
        "mu_loc": None,
        "sosc_satisfied": False,
    }

    if lam_min > convex_tol:
        mu_loc = safety_factor * lam_min
        psi_mu = box_quadratic_lower_bound(a_d, g_d, lb_d, ub_d, mu=mu_loc)["psi_mu"]
        psi_hess = _solve_box_qp_max(a_d, g_d, h_sym, lb_d, ub_d)
        out["regime"] = "locally_strongly_convex"
        out["mu_loc"] = mu_loc
        out["psi_mu_loc"] = psi_mu
        out["psi_hess_loc"] = psi_hess
        out["sosc_satisfied"] = True
    elif (n_inactive == 0 or lam_min_red > convex_tol) and strict_comp:
        out["regime"] = "boundary_reduced_convex"
        out["sosc_satisfied"] = True
        if n_inactive > 0:
            mu_red = safety_factor * lam_min_red
            sub_res = box_quadratic_lower_bound(
                a_d[inactive], g_d[inactive], lb_d[inactive], ub_d[inactive], mu=mu_red
            )
            out["mu_loc"] = mu_red
            out["psi_mu_loc"] = sub_res["psi_mu"]
            out["psi_hess_loc"] = _solve_box_qp_max(
                a_d[inactive], g_d[inactive], h_sym[inactive][:, inactive], lb_d[inactive], ub_d[inactive]
            )
        else:
            out["mu_loc"] = None
            out["psi_mu_loc"] = 0.0
            out["psi_hess_loc"] = 0.0
    else:
        out["regime"] = "nonconvex_indefinite"
        out["sosc_satisfied"] = False
    return out


def estimate_adjoint_hessian_fd(
    grad_fn: Callable[[torch.Tensor], torch.Tensor],
    a: torch.Tensor,
    lb: torch.Tensor,
    ub: torch.Tensor,
    eps_fd: float = 1.0e-4,
) -> torch.Tensor:
    """Symmetrized finite-difference Hessian from exact adjoint gradients on [lb, ub]."""
    a_d = a.detach().to(dtype=torch.float64)
    lb_d = lb.detach().to(dtype=torch.float64)
    ub_d = ub.detach().to(dtype=torch.float64)
    d = int(a_d.numel())
    hess = torch.zeros((d, d), dtype=torch.float64, device=a_d.device)

    for k in range(d):
        can_plus = float((a_d[k] + eps_fd).item()) <= float(ub_d[k].item())
        can_minus = float((a_d[k] - eps_fd).item()) >= float(lb_d[k].item())
        if can_plus and can_minus:
            ap = a_d.clone()
            am = a_d.clone()
            ap[k] += eps_fd
            am[k] -= eps_fd
            gp = grad_fn(ap).detach().to(dtype=torch.float64)
            gm = grad_fn(am).detach().to(dtype=torch.float64)
            hess[:, k] = (gp - gm) / (2.0 * eps_fd)
        elif can_plus:
            ap = a_d.clone()
            ap[k] += eps_fd
            g0 = grad_fn(a_d).detach().to(dtype=torch.float64)
            gp = grad_fn(ap).detach().to(dtype=torch.float64)
            hess[:, k] = (gp - g0) / eps_fd
        else:
            am = a_d.clone()
            am[k] -= eps_fd
            g0 = grad_fn(a_d).detach().to(dtype=torch.float64)
            gm = grad_fn(am).detach().to(dtype=torch.float64)
            hess[:, k] = (g0 - gm) / eps_fd

    return 0.5 * (hess + hess.T)


def enumerate_box_qp_exact(
    a: torch.Tensor,
    grad: torch.Tensor,
    hess: torch.Tensor,
    lb: torch.Tensor,
    ub: torch.Tensor,
) -> float:
    """Reference exact active-set solver for small-d tests (d <= 6)."""
    a_d = a.detach().to(dtype=torch.float64)
    g_d = grad.detach().to(dtype=torch.float64)
    h_d = 0.5 * (hess.detach().to(dtype=torch.float64) + hess.detach().to(dtype=torch.float64).T)
    d_lo = lb.detach().to(dtype=torch.float64) - a_d
    d_hi = ub.detach().to(dtype=torch.float64) - a_d
    dim = int(a_d.numel())
    best = 0.0
    for states in itertools.product((0, 1, 2), repeat=dim):
        y = torch.zeros(dim, dtype=torch.float64, device=a_d.device)
        free = []
        for idx, st in enumerate(states):
            if st == 0:
                free.append(idx)
            elif st == 1:
                y[idx] = d_lo[idx]
            else:
                y[idx] = d_hi[idx]
        if free:
            f_idx = torch.tensor(free, dtype=torch.long, device=a_d.device)
            b_idx = torch.tensor([i for i in range(dim) if i not in free], dtype=torch.long, device=a_d.device)
            rhs = -g_d[f_idx]
            if b_idx.numel() > 0:
                rhs = rhs - h_d[f_idx][:, b_idx] @ y[b_idx]
            yf = torch.linalg.solve(h_d[f_idx][:, f_idx], rhs)
            if not bool((yf >= d_lo[f_idx] - 1e-12).all().item() and (yf <= d_hi[f_idx] + 1e-12).all().item()):
                continue
            y[f_idx] = torch.clamp(yf, min=d_lo[f_idx], max=d_hi[f_idx])
        cand = -float((g_d @ y + 0.5 * (y @ (h_d @ y))).item())
        if cand > best:
            best = cand
    return max(0.0, best)
