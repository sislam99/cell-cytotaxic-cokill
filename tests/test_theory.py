import sys, os, unittest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from scipy.stats import kstat
from cokill import Params, pdmp, theory as th, exact_mc, engset
from cokill.branching import critical_load, lam_malthus, extinction_probability

P = Params()

class TestDamageLaw(unittest.TestCase):
    def test_cumulants_match_monte_carlo(self):
        D = exact_mc.stationary_damage(0.03, P, N=3000, tmax=2500, seed=1)
        for n, tol in [(1, 0.03), (2, 0.08), (3, 0.15)]:
            self.assertAlmostEqual(kstat(D, n) / th.cumulant(n, 0.03, P), 1.0, delta=tol)
    def test_gamma_is_small_rhoT_limit(self):
        p = Params(rho=1e-4)                       # rho*T = 1.5e-3
        for n in (2, 3, 4):
            self.assertAlmostEqual(th.cumulant(n, 0.03, p) / th.cumulant_gamma(n, 0.03, p), 1.0, delta=0.01)
        self.assertAlmostEqual(th.cumulant(2, 0.03, P) / th.cumulant_gamma(2, 0.03, P), 1 / (1 + P.q), places=12)
    def test_cgf_derivatives(self):
        h = 1e-4; k1 = (th.cgf(h, 0.03, P) - th.cgf(-h, 0.03, P)) / (2 * h)
        self.assertAlmostEqual(k1 / th.cumulant(1, 0.03, P), 1.0, delta=1e-4)

class TestKillLaw(unittest.TestCase):
    def test_bounds_and_monotonicity(self):
        Ls = [0.005, 0.01, 0.02, 0.04, 0.08]; ks = [pdmp.kappa(L, P) for L in Ls]
        self.assertTrue(all(np.diff(ks) > 0)); self.assertTrue(all(P.a0 <= k <= P.aM + 1e-9 for k in ks))
        for L, k in zip(Ls, ks): self.assertLessEqual(k, pdmp.annealed(L, P) * (1 + 1e-6))   # Jensen bound
    def test_chernoff_bound_dominates_annealed_step(self):
        ps = P.with_(step=True)
        for L in (0.01, 0.03): self.assertGreaterEqual(th.kappa_upper_chernoff(L, ps), pdmp.annealed(L, ps))
    def test_generator_vs_monte_carlo_phi(self):
        Lr = critical_load(P); self.assertAlmostEqual(pdmp.phi(Lr, P.r, P), 0.5, places=6)
        tau, _ = exact_mc.lifetimes(Lr, P, N=3000, dt=0.5, tmax=12000, seed=3)
        v = np.exp(-P.r * tau); self.assertAlmostEqual(v.mean(), 0.5, delta=4 * v.std() / np.sqrt(len(v)) + 0.01)
    def test_c1_closed_form(self):
        ps = P.with_(step=True); xs = np.array([2e-4, 4e-4, 8e-4])
        ks = np.array([pdmp.kappa(x, ps) for x in xs]) - P.a0
        c = np.linalg.lstsq(np.c_[xs, xs ** 2], ks, rcond=None)[0][0]
        self.assertAlmostEqual(c / th.c1_step(ps), 1.0, delta=0.15)
    def test_large_load_asymptote(self):
        ps = P.with_(step=True); self.assertAlmostEqual(pdmp.mean_life(4.0, ps) / th.lifetime_large_load(4.0, P), 1.0, delta=0.03)

class TestBranching(unittest.TestCase):
    def test_malthus_sign_and_limits(self):
        Lr = critical_load(P)
        self.assertAlmostEqual(lam_malthus(Lr, P), 0.0, places=7)
        self.assertGreater(lam_malthus(0.5 * Lr, P), 0); self.assertLess(lam_malthus(2 * Lr, P), 0)
        self.assertAlmostEqual(lam_malthus(1e-6, P), P.r - P.a0, delta=2e-6)
    def test_extinction_probability(self):
        self.assertEqual(extinction_probability(2 * critical_load(P), P), 1.0)
        q = extinction_probability(0.5 * critical_load(P), P); self.assertTrue(0 < q < 1)

class TestEngset(unittest.TestCase):
    def test_mminf_limit(self):
        Lam = 0.03; c = 80; k_e = engset.kappa_e(Lam / c, c, P); self.assertAlmostEqual(k_e / pdmp.kappa(Lam, P), 1.0, delta=0.08)
    def test_cooperativity_number(self):
        for rho in (0.03, 0.05, 0.08):                                                       # chi not an integer
            p = Params(rho=rho, step=True, a0=0.0); nc = th.cooperativity_number(p)
            self.assertLess(engset.kappa_e(0.05, nc - 1, p) if nc > 1 else 0.0, 1e-9)       # fewer than m_* attackers: no kill
            self.assertGreater(engset.kappa_e(0.05, nc, p), 1e-6)
    def test_cooperativity_number_at_integer_chi(self):
        """chi integer: k = chi attackers only approach the threshold from below, so m_* = chi + 1 (not ceil(chi) = chi)."""
        for rho, dh, chi in [(0.02, 50.0, 1), (0.04, 50.0, 2), (1 / 45, 45.0, 1), (2 / 45, 45.0, 2), (0.012, 250.0, 3)]:
            p = Params(rho=rho, dh=dh, step=True, a0=0.0)
            self.assertAlmostEqual(p.chi, chi, places=9); nc = th.cooperativity_number(p)
            self.assertEqual(nc, chi + 1)
            self.assertLess(engset.kappa_e(0.05, nc - 1, p), 1e-12)                        # k = chi: still no kill (numerical zero ~1e-17)
            self.assertGreater(engset.kappa_e(0.05, nc, p), 1e-9)                           # k = chi + 1: kill possible (slow but positive)
    def test_cooperativity_number_values(self):
        cases = [(0.012, 45.0, 1), (0.03, 45.0, 2), (0.05, 45.0, 3), (0.08, 45.0, 4), (0.2, 45.0, 10)]
        for rho, dh, m in cases: self.assertEqual(th.cooperativity_number(Params(rho=rho, dh=dh)), m)
    def test_small_load_bound_is_rigorous_and_has_order_m(self):
        for rho, dh in [(0.02, 50.0), (0.03, 45.0), (0.04, 50.0)]:                          # m_* = 2, 2, 3
            p = Params(rho=rho, dh=dh, step=True, a0=0.0); m = th.cooperativity_number(p)
            Ls = np.array([1e-3, 2e-3, 4e-3]); ks = np.array([pdmp.kappa(L, p) for L in Ls])
            self.assertTrue(np.all(ks <= np.array([th.kappa_small_load_bound(L, p) for L in Ls])))
            slope = np.log(ks[-1] / ks[0]) / np.log(Ls[-1] / Ls[0]); self.assertAlmostEqual(slope, m, delta=0.55)

if __name__ == "__main__":
    unittest.main()
