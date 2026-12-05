"""Tests of the new components: calibration, the universal collapse, the separatrix, exact escape probabilities (against Gillespie), and the
Gaussian finite-size theory.  Run: python -m unittest discover -s tests"""
import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cokill import literature as lit, calib, pdmp, branching
from cokill.closure import Collapse, GrowthCurve, holling_load
from cokill import stochastic as st

class TestCalibration(unittest.TestCase):
    def test_w_set_reproduces_isolated_lethality(self):
        p = lit.set_W(dD=0.5)
        self.assertAlmostEqual(calib.isolated_lethality(p), 0.05, places=4)
        self.assertAlmostEqual(p.rho, np.log(2) / 56.7, places=12)
        self.assertAlmostEqual(p.T, 15 / np.log(2), places=10)
    def test_lethality_decreases_with_threshold(self):
        p = lit.set_P().with_(dD=0.5)
        self.assertGreater(calib.isolated_lethality(p.with_(dh=30.0)), calib.isolated_lethality(p.with_(dh=60.0)))

class TestEulerLotka(unittest.TestCase):
    def test_critical_load_is_where_phi_equals_half_and_growth_vanishes(self):
        p = lit.set_P().with_(dD=0.5); Ls = branching.critical_load(p)
        self.assertAlmostEqual(pdmp.phi(Ls, p.r, p), 0.5, places=6)
        self.assertAlmostEqual(branching.lam_malthus(Ls, p), 0.0, places=8)
    def test_growth_rate_decreases_with_load(self):
        p = lit.set_P().with_(dD=0.5); lam = [branching.lam_malthus(L, p) for L in (0.004, 0.01, 0.02, 0.05)]
        self.assertTrue(all(np.diff(lam) < 0))

class TestCollapse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = lit.set_P().with_(dD=0.5); cls.col = Collapse(cls.p, GrowthCurve.build(cls.p, Lmin=1e-3, Lmax=0.5, n=30))
    def test_holling_load_collapses_onto_one_curve(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            E, a, T = rng.uniform(5, 200), rng.uniform(1e-3, 1.0), rng.uniform(1, 500)
            tau = self.p.T; nb = self.col.nbar; eps = nb / (a * tau * E); x = T * nb / E
            self.assertAlmostEqual(float(holling_load(T, E, a, tau)) / self.col.Ls, 1.0 / (eps + x), places=10)
    def test_separatrix_is_unstable_equilibrium(self):
        for eps in (0.0, 0.1, 0.4):
            self.assertAlmostEqual(float(self.col.rate(1 - eps, eps)), 0.0, places=7)
            self.assertGreater(self.col.unstable_rate(eps), 0.0)
    def test_critical_effector_number_formula(self):
        a, T = 0.02, 150.0; Ec = self.col.nbar * T + self.col.Ls / a          # E_c = nbar* T + Lambda*/a
        self.assertAlmostEqual(float(holling_load(T, Ec, a, self.p.T)), self.col.Ls, places=10)

class TestStochastic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = lit.set_P().with_(dD=0.5); cls.col = Collapse(cls.p, GrowthCurve.build(cls.p, Lmin=1e-3, Lmax=0.5, n=30))
    def test_exact_chain_matches_gillespie(self):
        Tc, eps, T0, up = 12, 0.1, 9, 3.0; b = self.p.r; Tup = int(np.ceil(up * Tc)); rng = np.random.default_rng(7)
        d = lambda T: b - float(self.col.rate(T / Tc, eps)); hit = 0; n = 4000
        for _ in range(n):
            T = T0
            while 0 < T < Tup:
                bi, di = b * T, d(T) * T; T += 1 if rng.random() < bi / (bi + di) else -1
            hit += T >= Tup
        pe = st.escape_probability(T0, Tc, eps, self.col, b, up); se = np.sqrt(pe * (1 - pe) / n)
        self.assertLess(abs(hit / n - pe), 4 * se + 1e-3)
    def test_escape_probability_increases_with_size(self):
        b = self.p.r; pe = [st.escape_probability(T0, 100, 0.1, self.col, b) for T0 in (60, 90, 120)]
        self.assertTrue(all(np.diff(pe) > 0))
    def test_gaussian_width_matches_exact_chain(self):
        b = self.p.r; x50, w = st.transition_width(200, 0.1, self.col, b); sig = st.gaussian_width(self.col, 0.1, 200, b)
        self.assertAlmostEqual(w / (2.5631 * sig), 1.0, delta=0.03); self.assertAlmostEqual(x50, 0.9, delta=0.01)
if __name__ == "__main__":
    unittest.main()
