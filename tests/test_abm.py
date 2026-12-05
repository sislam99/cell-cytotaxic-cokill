import sys, os, unittest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from cokill import Params, abm
P = Params()

class TestABM(unittest.TestCase):
    def test_logistic_equilibrium_without_effectors(self):
        fin = [abm.run(T0=(300, 0), classes=[], p=P, K=1500, tend=14000, seed=s)["final"] for s in range(4)]
        self.assertAlmostEqual(np.mean(fin) / (1500 * (1 - P.a0 / P.r)), 1.0, delta=0.05)
    def test_determinism(self):
        cls = [dict(n=50, a_base=(0.03, 0.03), a_max=(0.03, 0.03), lic=0)]
        a = abm.run(T0=(200, 0), classes=cls, tend=2000, seed=5)["T"]; b = abm.run(T0=(200, 0), classes=cls, tend=2000, seed=5)["T"]
        self.assertTrue(np.array_equal(a, b))
    def test_zero_attack_means_no_kill_beyond_baseline(self):
        cls = [dict(n=100, a_base=(0.0, 0.0), a_max=(0.0, 0.0), lic=0)]
        o = abm.run(T0=(300, 0), classes=cls, p=P.with_(r=0.0), tend=2000, seed=1)
        self.assertGreater(o["final"], 300 * np.exp(-P.a0 * 2000) * 0.9)
    def test_strong_attack_clears(self):
        cls = [dict(n=300, a_base=(0.1, 0.1), a_max=(0.1, 0.1), lic=0)]
        self.assertEqual(abm.run(T0=(200, 0), classes=cls, tend=6000, speed=10.0, seed=2)["final"], 0)
    def test_contacts_are_poisson_like(self):
        cls = [dict(n=100, a_base=(0.03, 0.03), a_max=(0.03, 0.03), lic=0)]
        h = abm.run(T0=(450, 0), classes=cls, tend=300, speed=10.0, seed=11)["contact_hist"]; k = np.arange(32)
        m = (h * k).sum(); v = (h * k * k).sum() - m * m; self.assertAlmostEqual(v / m, 1.0, delta=0.15)
    def test_pooled_cytokine_licensing_raises_kill(self):
        base = lambda mode, sM: abm.run(T0=(0, 200), p=P.with_(r=0.0), mode=mode, sM=sM, C0=50.0, tend=1500, speed=10.0, seed=4,
            classes=[dict(n=80, a_base=(0, 3.33e-4), a_max=(0, 0.1), lic=1, S=0.1)])["final"]
        self.assertLess(base(1, 200.0), base(1, 0.0))      # more cytokine => more licensed attack => fewer tumour cells
    def test_early_stop_leaves_the_trajectory_prefix_unchanged(self):
        cls = [dict(n=40, a_base=(0.03, 0.03), a_max=(0.03, 0.03), lic=0)]
        full = abm.run(T0=(300, 0), classes=cls, tend=8000, rec_every=20, speed=10.0, seed=3); stop = abm.run(T0=(300, 0), classes=cls, tend=8000, rec_every=20, speed=10.0, seed=3, tstop=900.0)
        i = int(np.argmax(full["T"][:, 0] >= 900)); self.assertTrue(full["T"][i, 0] >= 900)
        self.assertTrue(np.array_equal(full["T"][: i + 1, 0], stop["T"][: i + 1, 0])); self.assertGreaterEqual(stop["final"], 900)
if __name__ == "__main__":
    unittest.main()
