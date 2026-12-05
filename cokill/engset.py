"""Finite-source (Engset) version of the damage process: a target cell has c effectors in contact; each idle effector
starts an attack at rate a (per effector-target pair), each attack lasts Exp(mean T). n in {0..c}.
The M/M/infinity model of pdmp.py is the limit c -> infinity, a*c -> Lambda."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from functools import lru_cache
from scipy.optimize import brentq
from scipy.stats import poisson
from .params import Params, DEFAULT
from .pdmp import hazard

@lru_cache(maxsize=512)
def _build_e(a: float, c: int, p: Params, killing: bool):
    Dmax = max(p.Dmax, 4 * p.dh); nD = int(Dmax / p.dD) + 1; Dg = np.arange(nD) * p.dD
    haz = hazard(Dg, p) if killing else np.zeros(nD); j = np.arange(nD)
    rows, cols, vals = [], [], []
    for n in range(c + 1):
        base = n * nD; diag = -haz.copy()
        if n < c:
            r_up = a * (c - n); diag -= r_up; rows.append(base + j); cols.append(base + nD + j); vals.append(np.full(nD, r_up))
        if n > 0:
            diag -= n / p.T; rows.append(base + j); cols.append(base - nD + j); vals.append(np.full(nD, n / p.T))
        v = p.rAD * n - p.rho * Dg; pos = (v > 0) & (j < nD - 1); neg = (v < 0) & (j > 0)
        rows.append(base + j[pos]); cols.append(base + j[pos] + 1); vals.append(v[pos] / p.dD); diag[pos] -= v[pos] / p.dD
        rows.append(base + j[neg]); cols.append(base + j[neg] - 1); vals.append(-v[neg] / p.dD); diag[neg] -= -v[neg] / p.dD
        rows.append(base + j); cols.append(base + j); vals.append(diag)
    N = (c + 1) * nD
    L = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
    return L, np.tile(hazard(Dg, p), c + 1)

def kappa_e(a, c, p=DEFAULT):
    if c == 0: return p.a0
    L, _ = _build_e(float(a), int(c), p, True)
    return float(-sla.eigs(L, k=1, sigma=0.0, which='LM', return_eigenvectors=False)[0].real) if L.shape[0] > 3 else None

def phi_e(a, c, s, p=DEFAULT):
    if c == 0: return p.a0 / (p.a0 + s)
    L, hz = _build_e(float(a), int(c), p, True); N = L.shape[0]
    return float(sla.spsolve((L - s * sp.identity(N, format='csc')).tocsc(), -hz)[0])

def mean_life_e(a, c, p=DEFAULT):
    if c == 0: return 1 / p.a0
    L, _ = _build_e(float(a), int(c), p, True)
    return float(sla.spsolve(L.tocsc(), -np.ones(L.shape[0]))[0])

def lam_malthus_e(a, c, p=DEFAULT):
    """Malthusian parameter of the Bellman-Harris process whose cells carry c idle/attacking effectors in contact."""
    r = p.r
    if c == 0: return r - p.a0
    ke = kappa_e(a, c, p)
    def f(s):
        if abs(s) < 1e-13: return 2 * r * mean_life_e(a, c, p) - 1
        return 2 * r * (1 - phi_e(a, c, s, p)) / s - 1
    return brentq(f, -0.999 * ke, 0.2, xtol=1e-13) - r

class KillTable:
    """k(a, c) = r - lambda_e(a, c) on a log-grid of a and c = 0..cmax; mixture over Poisson c gives the population kill law."""
    def __init__(self, a_grid, cmax, k, p):
        self.a = np.asarray(a_grid); self.cmax = cmax; self.k = np.asarray(k); self.p = p
    @classmethod
    def build(cls, p=DEFAULT, a_grid=None, cmax=14, cache=None):
        a_grid = np.logspace(np.log10(3e-4), np.log10(0.12), 14) if a_grid is None else np.asarray(a_grid)
        if cache:
            import os
            if os.path.exists(cache):
                d = np.load(cache); return cls(d['a'], int(d['cmax']), d['k'], p)
        k = np.zeros((len(a_grid), cmax + 1))
        for i, a in enumerate(a_grid):
            for c in range(cmax + 1): k[i, c] = p.r - lam_malthus_e(a, c, p)
        if cache: np.savez(cache, a=a_grid, cmax=cmax, k=k)
        return cls(a_grid, cmax, k, p)
    @classmethod
    def build_kappa(cls, p=DEFAULT, a_grid=None, cmax=14, cache=None):
        """Table of the *asymptotic* kill rate kappa(a, c) (c >= 1) and a0 (c = 0).  This is the b -> 0 limit of the
        Malthusian kill rate k = b - lambda, i.e. the correct closure for a population in which division is switched off."""
        a_grid = np.logspace(np.log10(3e-4), np.log10(0.12), 14) if a_grid is None else np.asarray(a_grid)
        if cache:
            import os
            if os.path.exists(cache):
                d = np.load(cache); return cls(d['a'], int(d['cmax']), d['k'], p)
        k = np.zeros((len(a_grid), cmax + 1))
        for i, a in enumerate(a_grid):
            for c in range(cmax + 1): k[i, c] = p.a0 if c == 0 else kappa_e(a, c, p)
        if cache: np.savez(cache, a=a_grid, cmax=cmax, k=k)
        return cls(a_grid, cmax, k, p)
    def k_ac(self, a, c):
        c = min(int(c), self.cmax)
        return float(np.exp(np.interp(np.log(a), np.log(self.a), np.log(self.k[:, c]))))
    def mixture(self, a, lam_c):
        """E_{c~Poisson(lam_c)} k(a,c) (tail beyond cmax assigned k(a,cmax))."""
        w = poisson.pmf(np.arange(self.cmax + 1), lam_c); w[-1] += max(0.0, 1 - w.sum())
        return float(sum(w[c] * self.k_ac(a, c) for c in range(self.cmax + 1)))
