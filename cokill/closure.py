"""Well-mixed population closure with a conserved effector pool, and the tipping point it implies.

Per-cell attack load with instantaneous release of effectors at tumour-cell death and a per-pair attack-start rate a:
    Lambda(T) = a E / (1 + a tau_a T)                       (Holling type II; E effectors, T tumour cells)
Tumour growth follows the Malthusian rate of the damage-structured lineage at that load, dT/dt = T lambda(Lambda(T)).
With T_c = E / nbar* and eps = nbar* / (a tau_a E) one finds  Lambda / Lambda* = 1 / (eps + x), x = T / T_c   (universal collapse).
"""
import os
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.integrate import solve_ivp
from .branching import lam_malthus, critical_load

class GrowthCurve:
    """Malthusian growth rate lambda(Lambda) of a lineage whose cells all see the Poisson attack load Lambda (daughters born at rest)."""
    def __init__(self, p, L, lam):
        self.p = p; self.L = np.asarray(L); self.lam = np.asarray(lam)
        self._f = PchipInterpolator(np.r_[0.0, self.L], np.r_[p.r - p.a0, self.lam])
    @classmethod
    def build(cls, p, Lmin=5e-4, Lmax=0.8, n=56, cache=None):
        if cache and os.path.exists(cache):
            d = np.load(cache)
            return cls(p, d["L"], d["lam"])
        L = np.geomspace(Lmin, Lmax, n)
        lam = np.array([lam_malthus(x, p) for x in L])
        if cache:
            np.savez(cache, L=L, lam=lam)
        return cls(p, L, lam)
    def __call__(self, Lam):
        Lam = np.asarray(Lam, float)
        return self._f(np.clip(Lam, 0.0, self.L[-1]))

def holling_load(T, E, a, tau):
    return a * E / (1.0 + a * tau * np.asarray(T, float))

class Collapse:
    """Dimensionless dynamics dx/dt = x G(1/(eps+x)) with G(xi) = lambda(xi Lambda*), x = T nbar*/E, xi = Lambda/Lambda*."""
    def __init__(self, p, curve=None, cache=None):
        self.p = p
        self.Ls = critical_load(p)
        self.nbar = self.Ls * p.T
        self.curve = curve or GrowthCurve.build(p, cache=cache)
    def G(self, xi):
        return self.curve(np.asarray(xi, float) * self.Ls)
    def rate(self, x, eps):
        return self.G(1.0 / (eps + np.asarray(x, float)))
    def x_star(self, eps):
        return 1.0 - eps
    def unstable_rate(self, eps, h=1e-4):
        """Linear growth rate s_u of a perturbation of the separatrix: d/dx [x G(1/(eps+x))] at x* (G=0 there)."""
        xs = self.x_star(eps)
        return float(xs * (self.rate(xs + h, eps) - self.rate(xs - h, eps)) / (2 * h))
    def integrate(self, x0, eps, tend, xmin=1e-9, npts=400):
        f = lambda t, y: y * self.rate(np.maximum(y, xmin), eps)
        ts = np.linspace(0.0, tend, npts)
        sol = solve_ivp(f, [0, tend], [x0], t_eval=ts, rtol=1e-9, atol=1e-14, method="LSODA")
        return sol.t, sol.y[0]
    def time_to_reach(self, x0, x_end, eps, tmax=4e5):
        """Time for x to fall from x0 to x_end (< x0 < x*), by quadrature of dt = dx / (x rate)."""
        from scipy.integrate import quad
        g = lambda lx: 1.0 / (-self.rate(np.exp(lx), eps))     # dt = d(ln x) / (-rate)
        val, _ = quad(g, np.log(x_end), np.log(x0), limit=400)
        return float(val)
