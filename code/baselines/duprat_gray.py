"""B1 Duprat gray-box (analytic mixing-length + sign-aware cube-root).

Round-6 doc 02 §1.3 + Round-7 doc 03 §1 B1 row + Round-7 doc 05 §4
anchor-measurement procedure. Round-10 doc 02 added outer-Picard
under-relaxation with adaptive omega + Aitken-step plateau escape
to close the R4 DNS-drawn 117/200 non-convergence hole catalogued
in ``research/round_008/05_dns_drawn_sampler.md`` §3.3. Round-11
doc 02 layers a finite-difference **Newton-outer** on top of that
hardened Picard, addressing the residual 38/200 forward-flow hi-y+
slow-descent tail Round-10 disclosed. Picard is preserved as the
warm-start / fallback path when Newton overshoots or the Jacobian
degenerates.

Inner closure: algebraic mixing length

    l_m(y*) = kappa * y * [1 - exp(-y* / A_plus)]           (van Driest)
    nu_t(y) = l_m(y)**2 * |dU/dy|

applied to the reduced TBLE with convective source suppressed
(``S_conv = 0``) — this is the **equilibrium** gray-box, so B1 matches
B2 (Park-Moin) in structure and reduces to B0 when the pressure-
gradient scale ``u_p -> 0``.

Outer iteration on the sign-aware Duprat mixed scale

    u_tau_p^3 = u_tau^3 + alpha * u_p^3,        u_p = |(nu/rho) (dp/dx)|^{1/3}
    sign(u_tau_p) = sign(u_tau_p^3)

The fixed-point variable is scalar ``u_tau``. Residual

    R(u_tau) = u_tau - u_tau_G(u_tau),
    u_tau_G  = sign(dU/dy|_wall) * sqrt(nu * |dU/dy|_wall|)

with ``dU/dy|_wall`` read from the BVP solution under ``u_tau_p
= _duprat_mixed_scale(u_tau, u_p, alpha)``. A finite-difference
Jacobian ``J = 1 - dG/du_tau`` is built from one perturbed inner
BVP (``h = max(1e-4 * |u_tau|, 1e-8)``). Newton step
``Δ = -R / J`` is accepted when ``|Δ| <= 2 * max(|u_tau|, 1e-6)``
and ``|J| >= 1e-10``; otherwise we fall back to the Round-10
hardened Picard step (adaptive ``omega``, Aitken Δ² plateau
escape).

Inner fixed-point on ``nu_t(U_prev)`` followed by a Thomas sweep
on a sinh-graded grid of ``N = 32`` nodes. Expected 3-5 Newton
outer, 3-5 inner iters per face (Round-7 doc 04 §5) under attached
regimes; Picard + Aitken fallback engages for reattachment /
reverse-flow states when Newton stalls.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

KAPPA: float = 0.41
A_PLUS: float = 26.0  # van Driest damping constant


@dataclass(frozen=True)
class DupratResult:
    tau_w: float
    u_tau: float
    u_tau_p: float
    outer_iters: int
    inner_iters: int
    converged: bool
    # Round-10 doc 02 diagnostics (default 0 preserves legacy test-file
    # construction patterns).
    aitken_steps: int = 0
    final_omega: float = 1.0
    # Round-11 doc 02 Newton-outer diagnostics
    newton_steps: int = 0
    picard_steps: int = 0


def _sinh_grid(y_match: float, n: int) -> np.ndarray:
    """Sinh-graded grid with y[0]=0, y[-1]=y_match, first cell O(y+~1)."""
    s = np.linspace(0.0, 1.0, n)
    # stretch ~ 3 puts ~5 nodes in y+ < 30 for typical WMLES scales
    stretch = 3.0
    y = y_match * np.sinh(stretch * s) / math.sinh(stretch)
    y[0] = 0.0
    y[-1] = y_match
    return y


def _duprat_mixed_scale(u_tau: float, u_p: float, alpha: float) -> float:
    """Sign-aware cube-root composition: u_tau_p^3 = u_tau^3 + alpha u_p^3."""
    cube = (u_tau ** 3) + alpha * (u_p ** 3)
    sign = 1.0 if cube >= 0.0 else -1.0
    return sign * (abs(cube) ** (1.0 / 3.0))


def _assemble_tridiag(
    U: np.ndarray,
    y: np.ndarray,
    nu: float,
    u_tau_p: float,
    dp_dx: float,
    rho: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """FV tridiagonal on d/dy[(nu + nu_t) dU/dy] = (1/rho) dp/dx + S_conv.

    Returns (sub, diag, sup, rhs) for interior nodes 1..N-2.
    S_conv := 0 (B1 is equilibrium gray-box).
    """
    N = len(y)
    sub = np.zeros(N)
    diag = np.zeros(N)
    sup = np.zeros(N)
    rhs = np.zeros(N)

    # van Driest mixing length at each interior node, with nu_t from
    # current iterate (|dU/dy| from centred differences).
    nu_t = np.zeros(N)
    for i in range(1, N - 1):
        dy = y[i + 1] - y[i - 1]
        dUdy = (U[i + 1] - U[i - 1]) / dy
        y_star = y[i] * abs(u_tau_p) / nu
        lm = KAPPA * y[i] * (1.0 - math.exp(-y_star / A_PLUS))
        nu_t[i] = lm * lm * abs(dUdy)

    # Face diffusivities (nu + nu_t) by arithmetic mean at faces
    for i in range(1, N - 1):
        y_m = 0.5 * (y[i - 1] + y[i])
        y_p = 0.5 * (y[i] + y[i + 1])
        dy_m = y[i] - y[i - 1]
        dy_p = y[i + 1] - y[i]
        # face nu_t: mean of adjacent
        nut_face_m = 0.5 * (nu_t[i - 1] + nu_t[i])
        nut_face_p = 0.5 * (nu_t[i] + nu_t[i + 1])
        a_m = (nu + nut_face_m) / dy_m
        a_p = (nu + nut_face_p) / dy_p
        cv = 0.5 * (dy_m + dy_p)  # CV width
        sub[i] = a_m / cv
        sup[i] = a_p / cv
        diag[i] = -(sub[i] + sup[i])
        rhs[i] = (1.0 / rho) * dp_dx

    # BC rows (Dirichlet at i=0 and i=N-1)
    diag[0] = 1.0
    rhs[0] = 0.0
    diag[-1] = 1.0
    rhs[-1] = U[-1]  # will be set externally
    return sub, diag, sup, rhs


def _tdma(sub: np.ndarray, diag: np.ndarray, sup: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Thomas algorithm for tridiagonal system."""
    N = len(rhs)
    c = sup.copy()
    d = rhs.copy()
    c[0] = sup[0] / diag[0]
    d[0] = rhs[0] / diag[0]
    for i in range(1, N):
        m = diag[i] - sub[i] * c[i - 1]
        c[i] = sup[i] / m if i < N - 1 else 0.0
        d[i] = (rhs[i] - sub[i] * d[i - 1]) / m
    x = np.zeros(N)
    x[-1] = d[-1]
    for i in range(N - 2, -1, -1):
        x[i] = d[i] - c[i] * x[i + 1]
    return x


def _inner_bvp_sweep(
    U: np.ndarray,
    y: np.ndarray,
    nu: float,
    u_tau_p: float,
    dp_dx: float,
    rho: float,
    U_match: float,
    tol: float,
    max_iter: int = 30,
) -> tuple[np.ndarray, int]:
    """Fixed-point on nu_t(U_prev) → Thomas sweep until tol or max_iter.

    Round-11 doc 02 bumped the ceiling from the legacy 5-iter cap because
    Newton's FD Jacobian needs the BVP fully settled at both ``u_tau`` and
    ``u_tau + h`` — otherwise ``G(u_tau)`` is noisy and ``J`` jitters.
    """
    inner_iters = 0
    for k_in in range(1, max_iter + 1):
        inner_iters = k_in
        sub, diag, sup, rhs = _assemble_tridiag(U, y, nu, u_tau_p, dp_dx, rho)
        diag[0] = 1.0
        sub[0] = 0.0
        sup[0] = 0.0
        rhs[0] = 0.0
        diag[-1] = 1.0
        sub[-1] = 0.0
        sup[-1] = 0.0
        rhs[-1] = U_match
        U_new = _tdma(sub, diag, sup, rhs)
        if np.linalg.norm(U_new - U) < tol * max(1.0, abs(U_match)):
            return U_new, inner_iters
        U = U_new
    return U, inner_iters


def _u_tau_G_from_bvp(
    U: np.ndarray,
    y: np.ndarray,
    nu: float,
    u_tau: float,
    u_p: float,
    alpha: float,
    dp_dx: float,
    rho: float,
    U_match: float,
    inner_tol: float,
) -> tuple[float, np.ndarray, int]:
    """Run the inner BVP under u_tau_p(u_tau) and return u_tau_G = G(u_tau)."""
    u_tau_p_local = _duprat_mixed_scale(u_tau, u_p, alpha)
    if u_tau_p_local == 0.0:
        u_tau_p_local = (1.0 if u_tau >= 0.0 else -1.0) * 1e-6
    U_new, inner_iters = _inner_bvp_sweep(
        U.copy(), y, nu, u_tau_p_local, dp_dx, rho, U_match, inner_tol
    )
    dUdy_wall = (U_new[1] - U_new[0]) / (y[1] - y[0])
    sign = 1.0 if dUdy_wall >= 0.0 else -1.0
    u_tau_G = sign * math.sqrt(nu * abs(dUdy_wall))
    return u_tau_G, U_new, inner_iters


def solve_duprat_gray(
    U_match: float,
    y_match: float,
    dp_dx: float,
    nu: float,
    rho: float,
    *,
    alpha_duprat: float = 1.0,
    n_grid: int = 32,
    tol: float = 1e-6,
    max_iter: int = 60,
    omega_picard: float = 0.5,
    plateau_trigger: int = 3,
    plateau_factor: float = 0.9,
    newton_overshoot: float = 2.0,
    newton_jacobian_floor: float = 1e-10,
    newton_jacobian_ceiling: float = 3.0,
) -> DupratResult:
    """Newton-outer on u_tau (+ Round-10 hardened Picard fallback) + inner BVP.

    Round-11 doc 02 — layers a finite-difference Newton-outer on top of
    the Round-10 adaptive-Picard + Aitken Δ² scheme. The fixed-point
    variable is ``u_tau`` (scalar); ``u_tau_p`` is derived from the
    sign-aware cube-root composition at each iterate. Residual

        R(u_tau) = u_tau - u_tau_G(u_tau)

    with ``u_tau_G`` sourced from the inner BVP wall gradient under
    ``u_tau_p = _duprat_mixed_scale(u_tau, u_p, alpha)``. A
    forward-difference Jacobian ``J = 1 - dG/du_tau`` is built from one
    perturbed inner BVP sweep (``h = max(1e-4 * |u_tau|, 1e-8)``). The
    Newton step ``Δ = -R / J`` is accepted when

        |J| >= newton_jacobian_floor AND |Δ| <= newton_overshoot * max(|u_tau|, 1e-6)

    and otherwise the outer falls back to the Round-10 hardened Picard
    step (adaptive ``omega`` with halve-on-growth / restore-on-drop, plus
    Aitken Δ² plateau escape after ``plateau_trigger`` stalled iters).
    Every outer iterate is logged in ``u_tau_hist`` so Aitken always has
    three recent iterates on hand when the fallback path activates.

    Two additional FD-noise guards (Round-11 doc 02 §7 regression fix):
      * ``newton_jacobian_ceiling`` (default 3.0) — rejects Newton when
        ``|J| > ceiling``; large ``|J|`` on a smooth G indicates the
        inner BVP is landing in different regimes at u_tau vs. u_tau+h
        and the FD derivative is noise. Observed in R4 low-U small-dp
        regime where |J| spiked to 30-55 across successive iterates.
      * Plateau-gated Newton — if ``plateau_count >= plateau_trigger``
        the Newton attempt is skipped and the outer goes straight to
        Aitken / Picard. Protects against Newton-thrash where each step
        is individually accepted but the iterate doesn't descend.

    Per-draw diagnostics on ``DupratResult``:
      * ``newton_steps``  — accepted Newton updates
      * ``picard_steps``  — under-relaxed Picard updates taken as fallback
      * ``aitken_steps``  — Aitken Δ² escape updates
      * ``final_omega``   — last ``omega`` value used for Picard
    """

    if y_match <= 0.0 or nu <= 0.0 or rho <= 0.0:
        raise ValueError("y_match, nu, rho must be positive")

    sign_U = 1.0 if U_match >= 0.0 else -1.0
    U_abs = abs(U_match)

    u_p = (abs(nu * dp_dx / rho)) ** (1.0 / 3.0) if dp_dx != 0.0 else 0.0
    # Initial u_tau: log-law seed from y_match
    u_tau = max(U_abs / 20.0, math.sqrt(U_abs * nu / y_match))
    u_tau = sign_U * u_tau
    u_tau_p = _duprat_mixed_scale(u_tau, u_p, alpha_duprat)
    if u_tau_p == 0.0:
        u_tau_p = sign_U * 1e-6

    y = _sinh_grid(y_match, n_grid)
    # Linear initial profile 0 -> U_match
    U = np.linspace(0.0, U_match, n_grid)

    outer_iters = 0
    inner_iters_last = 0
    converged = False
    aitken_steps = 0
    newton_steps = 0
    picard_steps = 0

    omega = omega_picard
    omega_min = 0.05
    prev_res = float("inf")
    plateau_count = 0
    u_tau_hist: list[float] = []  # last 3 iterates for Aitken Δ²

    for k_out in range(1, max_iter + 1):
        outer_iters = k_out
        # Evaluate G(u_tau) and the BVP profile at the current iterate.
        u_tau_G, U, inner_iters_last = _u_tau_G_from_bvp(
            U, y, nu, u_tau, u_p, alpha_duprat, dp_dx, rho, U_match, tol
        )
        residual = u_tau - u_tau_G
        res_norm = abs(residual)
        if res_norm < tol * max(1.0, abs(u_tau_G)):
            converged = True
            u_tau = u_tau_G
            u_tau_p = _duprat_mixed_scale(u_tau, u_p, alpha_duprat)
            break

        # Adaptive-omega bookkeeping (shared with Picard fallback path)
        if k_out > 1:
            if res_norm >= prev_res:
                omega = max(omega_min, 0.5 * omega)
                plateau_count += 1
            elif res_norm < plateau_factor * prev_res:
                omega = min(omega_picard, omega * 1.25)
                plateau_count = 0
            else:
                plateau_count += 1

        # --- Newton step attempt (gated off on plateau) ------------------
        newton_accepted = False
        if plateau_count < plateau_trigger:
            h = max(1e-4 * abs(u_tau), 1e-8)
            u_tau_G_pert, _U_pert, _ = _u_tau_G_from_bvp(
                U, y, nu, u_tau + h, u_p, alpha_duprat, dp_dx, rho, U_match, tol
            )
            dG_du_tau = (u_tau_G_pert - u_tau_G) / h
            J = 1.0 - dG_du_tau
            if (newton_jacobian_floor <= abs(J) <= newton_jacobian_ceiling):
                delta = -residual / J
                overshoot_cap = newton_overshoot * max(abs(u_tau), 1e-6)
                if abs(delta) <= overshoot_cap:
                    u_tau_hist.append(u_tau)
                    if len(u_tau_hist) > 3:
                        u_tau_hist.pop(0)
                    u_tau = u_tau + delta
                    u_tau_p = _duprat_mixed_scale(u_tau, u_p, alpha_duprat)
                    newton_steps += 1
                    prev_res = res_norm
                    newton_accepted = True
        if newton_accepted:
            continue

        # --- Fallback: Aitken Δ² plateau escape ------------------------
        if plateau_count >= plateau_trigger and len(u_tau_hist) >= 2:
            x0, x1 = u_tau_hist[-2], u_tau_hist[-1]
            x2 = u_tau
            denom = x2 - 2.0 * x1 + x0
            if abs(denom) > 1e-14:
                u_tau_aitken = x0 - (x1 - x0) ** 2 / denom
                step_cap = 3.0 * max(abs(x2), abs(u_tau_G), 1e-6)
                if abs(u_tau_aitken - x2) <= step_cap:
                    u_tau = u_tau_aitken
                    u_tau_p = _duprat_mixed_scale(u_tau, u_p, alpha_duprat)
                    aitken_steps += 1
                    plateau_count = 0
                    u_tau_hist = [u_tau]
                    prev_res = res_norm
                    continue
            plateau_count = 0

        # --- Fallback: under-relaxed Picard step ------------------------
        u_tau_hist.append(u_tau)
        if len(u_tau_hist) > 3:
            u_tau_hist.pop(0)
        u_tau = (1.0 - omega) * u_tau + omega * u_tau_G
        u_tau_p = _duprat_mixed_scale(u_tau, u_p, alpha_duprat)
        picard_steps += 1
        prev_res = res_norm

    tau_w = rho * nu * (U[1] - U[0]) / (y[1] - y[0])
    return DupratResult(
        tau_w=tau_w,
        u_tau=u_tau,
        u_tau_p=u_tau_p,
        outer_iters=outer_iters,
        inner_iters=inner_iters_last,
        converged=converged,
        aitken_steps=aitken_steps,
        final_omega=omega,
        newton_steps=newton_steps,
        picard_steps=picard_steps,
    )
