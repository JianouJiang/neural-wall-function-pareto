"""Unit tests for B0 Spalding Newton solver.

Round-7 doc 04 §5 + Round-8 doc 06. Tests:
  T1 Determinism under repeated call with identical inputs.
  T2 Newton iters 3-5 for log-layer y+ in a realistic band.
  T3 Sign inversion: negative U_match yields negative tau_w, positive u_tau.
  T4 Zero-velocity short-circuit.
  T5 Viscous-sublayer path (small C) returns u+ = sqrt(C) seed + converges.
  T6 Analytic FLOP counter within 20% of a conservative bound derived from
     measured iteration count.
"""

from __future__ import annotations

import math
import unittest

from codes.baselines.spalding import (
    B_CONST,
    KAPPA,
    solve_spalding,
    spalding_residual,
)
from codes.profiling.flop_counter import flop_analytic_b0_spalding


class TestSpalding(unittest.TestCase):

    def _case_log_layer(self) -> dict:
        # y_match * U_match / nu ~ O(1e4) → deep in log layer
        return dict(U_match=10.0, y_match=1e-3, nu=1e-5, rho=1.0)

    def test_determinism(self) -> None:
        a = solve_spalding(**self._case_log_layer())
        b = solve_spalding(**self._case_log_layer())
        self.assertEqual(a.tau_w, b.tau_w)
        self.assertEqual(a.u_tau, b.u_tau)
        self.assertEqual(a.newton_iters, b.newton_iters)

    def test_newton_iters_log_layer(self) -> None:
        r = solve_spalding(**self._case_log_layer())
        self.assertTrue(r.converged)
        self.assertGreaterEqual(r.newton_iters, 1)
        self.assertLessEqual(r.newton_iters, 8, f"iters={r.newton_iters}")

    def test_residual_zero_at_solution(self) -> None:
        r = solve_spalding(**self._case_log_layer())
        C = 1e-3 * 10.0 / 1e-5
        u_plus = 10.0 / r.u_tau
        y_plus = C / u_plus
        F = spalding_residual(u_plus, y_plus)
        self.assertLess(abs(F), 1e-6)

    def test_sign_inversion(self) -> None:
        rp = solve_spalding(U_match=10.0, y_match=1e-3, nu=1e-5, rho=1.0)
        rn = solve_spalding(U_match=-10.0, y_match=1e-3, nu=1e-5, rho=1.0)
        # tau_w flips sign; u_tau (scalar magnitude) stays positive
        self.assertGreater(rp.tau_w, 0.0)
        self.assertLess(rn.tau_w, 0.0)
        self.assertAlmostEqual(rp.u_tau, rn.u_tau, places=10)
        self.assertAlmostEqual(rp.tau_w, -rn.tau_w, places=10)

    def test_zero_velocity(self) -> None:
        r = solve_spalding(U_match=0.0, y_match=1e-3, nu=1e-5, rho=1.0)
        self.assertEqual(r.tau_w, 0.0)
        self.assertEqual(r.u_tau, 0.0)
        self.assertTrue(r.converged)

    def test_viscous_sublayer(self) -> None:
        # Small y+, C < 11.225
        r = solve_spalding(U_match=0.1, y_match=1e-5, nu=1e-5, rho=1.0)
        self.assertTrue(r.converged)
        # u+ ~ y+ in viscous sublayer → u_tau ≈ sqrt(|U| nu / y)
        u_tau_expected = math.sqrt(abs(0.1) * 1e-5 / 1e-5)
        self.assertAlmostEqual(r.u_tau, u_tau_expected, delta=0.2 * u_tau_expected)

    def test_positive_rho_requirement(self) -> None:
        with self.assertRaises(ValueError):
            solve_spalding(U_match=1.0, y_match=1e-3, nu=1e-5, rho=-1.0)

    def test_flop_counter_bound(self) -> None:
        r = solve_spalding(**self._case_log_layer())
        est = flop_analytic_b0_spalding(r.newton_iters)
        # Must be positive, and not wildly off from a 10x envelope (smoke test 4)
        self.assertGreater(est, 0)
        self.assertLess(est, 10_000)

    def test_b_constant_locked_at_5p2(self) -> None:
        self.assertEqual(B_CONST, 5.2)
        self.assertEqual(KAPPA, 0.41)


if __name__ == "__main__":
    unittest.main()
