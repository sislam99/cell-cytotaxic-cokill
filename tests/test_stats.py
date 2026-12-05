import sys, os, unittest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from cokill import stats

class TestStats(unittest.TestCase):
    def test_wilson_matches_known_values(self):
        lo, hi = stats.wilson_ci(0, 30); self.assertAlmostEqual(float(lo), 0.0, places=9); self.assertAlmostEqual(float(hi), 0.1135, places=3)   # 0/30
        lo, hi = stats.wilson_ci(15, 30); self.assertAlmostEqual(float(lo), 0.3315, places=3); self.assertAlmostEqual(float(hi), 0.6685, places=3)
    def test_wilson_contains_estimate_and_is_inside_clopper_pearson(self):
        for k, n in [(0, 20), (3, 20), (10, 20), (20, 20)]:
            lo, hi = stats.wilson_ci(k, n); cl, ch = stats.clopper_pearson(k, n)
            self.assertLessEqual(lo - 1e-12, k / n); self.assertGreaterEqual(hi + 1e-12, k / n); self.assertLessEqual(cl, lo + 1e-9); self.assertGreaterEqual(ch, hi - 1e-9)
    def test_logistic_e50_recovers_a_known_curve(self):
        E = np.array([60, 70, 80, 90, 100, 110.0]); n = np.full(6, 4000); x0, b = np.log(85.0), 12.0
        k = np.round(n / (1 + np.exp(-b * (np.log(E) - x0)))).astype(int); r = stats.e50_logistic(E, k, n)
        self.assertAlmostEqual(r["E50"], 85.0, delta=0.3); self.assertLess(r["lo"], 85.0); self.assertGreater(r["hi"], 85.0); self.assertAlmostEqual(r["slope"], b, delta=0.5)
    def test_interpolated_e50(self):
        self.assertAlmostEqual(stats.e50_interpolated([70, 80, 90], [0.0, 2 / 3, 1.0]), 77.5, places=9)
    def test_profile_interval_coverage_is_nominal_in_simulation(self):
        rng = np.random.default_rng(5); E = np.array([70, 76, 82, 88, 94.0]); n = np.full(5, 30); x0, b = np.log(82.0), 14.0; p = 1 / (1 + np.exp(-b * (np.log(E) - x0))); hit = 0; N = 150
        for _ in range(N):
            k = rng.binomial(n, p); r = stats.e50_logistic(E, k, n)
            if np.isfinite(r["lo"]) and np.isfinite(r["hi"]) and r["lo"] <= 82.0 <= r["hi"]: hit += 1
        self.assertGreater(hit / N, 0.88)                      # nominal 95%; a loose bound keeps the test fast and stable
if __name__ == "__main__":
    unittest.main()
