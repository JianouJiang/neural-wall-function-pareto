"""B0 Spalding algebraic wall law — reference denominator for G5 cost.

Round-7 doc 03 §1 B0 row fixes ``B = 5.2``. Round-8 reconciliation
(2026-04-16): prior stub used ``B_CONST = 5.0`` — drift fixed here.

Spalding (1961), inverted in Newton form for ``u_tau``:

    y+ = u+ + exp(-kappa B) * [ exp(kappa u+) - 1 - kappa u+
          - (kappa u+)^2 / 2 - (kappa u+)^3 / 6 ]

with ``kappa = 0.41``, ``B = 5.2``. Given ``(U_match, y_match, nu, rho)``
Newton solves for ``u+``, hence ``u_tau = |U_match| / u+`` and
``tau_w = sign(U_match) * rho * u_tau**2``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

KAPPA: float = 0.41
B_CONST: float = 5.2


@dataclass(frozen=True)
class SpaldingResult:
    tau_w: float
    u_tau: float
    newton_iters: int
    converged: bool


def spalding_residual(u_plus: float, y_plus: float) -> float:
    """F(u+) = [Spalding RHS at u+] - y+(given).

    Zero-crossing at the matched state.
    """
    ku = KAPPA * u_plus
    # exp(ku) - 1 - ku - ku^2/2 - ku^3/6: cubic-subtracted expansion
    series = math.exp(ku) - 1.0 - ku - 0.5 * ku * ku - (ku * ku * ku) / 6.0
    return u_plus + math.exp(-KAPPA * B_CONST) * series - y_plus


def spalding_residual_derivative(u_plus: float) -> float:
    """dF/du+ at fixed y+; we also add d(-y+)/du+ downstream when the
    Newton variable is u+ and y+ is coupled to u+ via y+ = C / u+.
    """
    ku = KAPPA * u_plus
    dseries = KAPPA * math.exp(ku) - KAPPA - KAPPA * KAPPA * u_plus - 0.5 * KAPPA * KAPPA * KAPPA * u_plus * u_plus
    return 1.0 + math.exp(-KAPPA * B_CONST) * dseries


def solve_spalding(
    U_match: float,
    y_match: float,
    nu: float,
    rho: float,
    *,
    tol: float = 1e-10,
    max_iter: int = 20,
) -> SpaldingResult:
    """Newton solve of Spalding's implicit law.

    Round-7 doc 04 §5: expected 3-5 Newton iters from mid-range init.
    """

    if y_match <= 0.0 or nu <= 0.0 or rho <= 0.0:
        raise ValueError("y_match, nu, rho must be positive")

    sign = 1.0 if U_match >= 0.0 else -1.0
    U_abs = abs(U_match)
    if U_abs == 0.0:
        return SpaldingResult(tau_w=0.0, u_tau=0.0, newton_iters=0, converged=True)

    C = y_match * U_abs / nu  # y+ = C / u+

    # Initial guess: log-layer u+ ~ (1/kappa) ln(y+) + B. If C is very
    # small (viscous sublayer) use y+ = u+ <=> u+ = sqrt(C).
    if C < 11.225:
        u_plus = math.sqrt(C) if C > 0.0 else 1.0
    else:
        # One-pass self-consistent log-law guess
        u_plus_g = max(1.0, math.log(C) / KAPPA + B_CONST)
        y_plus_g = C / u_plus_g
        u_plus = math.log(max(y_plus_g, 1e-6)) / KAPPA + B_CONST
        if u_plus <= 0.0:
            u_plus = math.sqrt(max(C, 1.0))

    converged = False
    iters = 0
    for k in range(1, max_iter + 1):
        iters = k
        y_plus = C / u_plus
        F = spalding_residual(u_plus, y_plus)
        # dF/du+ with y+ = C/u+ coupling: add +C/u+^2 from d(-y+)/du+
        dF = spalding_residual_derivative(u_plus) + C / (u_plus * u_plus)
        if dF == 0.0:
            break
        delta = F / dF
        # Damped update to keep u+ > 0
        step = delta
        u_new = u_plus - step
        while u_new <= 0.0:
            step *= 0.5
            u_new = u_plus - step
        u_plus = u_new
        if abs(delta) < tol * max(1.0, abs(u_plus)):
            converged = True
            break

    u_tau = U_abs / u_plus
    tau_w = sign * rho * u_tau * u_tau
    return SpaldingResult(tau_w=tau_w, u_tau=u_tau, newton_iters=iters, converged=converged)
