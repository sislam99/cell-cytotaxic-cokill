"""Killed piecewise-deterministic Markov process (A_t, D_t): generator discretisation and exact linear-algebra
quantities: asymptotic kill rate kappa, annealed rate, Laplace transform phi_Lambda(s)=E exp(-s tau), mean lifetime.

State: n attackers (M/M/inf with arrival Lam, service rate 1/T) and damage D with flow dD/dt = rAD*n - rho*D.
Death hazard a(D). Discretisation: first-order upwind in D (see Appendix of the paper)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from functools import lru_cache
from .params import Params, DEFAULT

def hazard(D, p: Params = DEFAULT):
    D = np.asarray(D, float)
    if p.step:
        return np.where(D > p.dh, p.aM, p.a0)
    x = (D / p.dh) ** p.h
    return p.a0 + (p.aM - p.a0) * x / (1.0 + x)

def _nmax(Lam, p):
    m = Lam * p.T
    return int(m + 7 * np.sqrt(m) + 12)

@lru_cache(maxsize=256)
def _build(Lam: float, p: Params, killing: bool):
    nmax = _nmax(Lam, p); Dmax = max(p.Dmax, 4 * p.dh)
    nD = int(Dmax / p.dD) + 1; Dg = np.arange(nD) * p.dD
    haz = hazard(Dg, p) if killing else np.zeros(nD)
    j = np.arange(nD)
    rows, cols, vals = [], [], []
    for n in range(nmax + 1):
        base = n * nD
        diag = -haz.copy()
        if n < nmax:
            diag -= Lam; rows.append(base + j); cols.append(base + nD + j); vals.append(np.full(nD, Lam))
        if n > 0:
            diag -= n / p.T; rows.append(base + j); cols.append(base - nD + j); vals.append(np.full(nD, n / p.T))
        v = p.rAD * n - p.rho * Dg
        pos = (v > 0) & (j < nD - 1); neg = (v < 0) & (j > 0)
        rows.append(base + j[pos]); cols.append(base + j[pos] + 1); vals.append(v[pos] / p.dD); diag[pos] -= v[pos] / p.dD
        rows.append(base + j[neg]); cols.append(base + j[neg] - 1); vals.append(-v[neg] / p.dD); diag[neg] -= -v[neg] / p.dD
        rows.append(base + j); cols.append(base + j); vals.append(diag)
    N = (nmax + 1) * nD
    L = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
    return L, nmax, nD, Dg, np.tile(hazard(Dg, p), nmax + 1)

def kappa(Lam, p: Params = DEFAULT):
    """Asymptotic kill rate = -(principal eigenvalue) of the killed generator."""
    L, *_ = _build(float(Lam), p, True)
    return float(-sla.eigs(L, k=1, sigma=0.0, which='LM', return_eigenvectors=False)[0].real)

def annealed(Lam, p: Params = DEFAULT):
    """E_pi a(D): hazard averaged over the stationary law of the unkilled process (Jensen upper bound for kappa)."""
    L, nmax, nD, Dg, hz = _build(float(Lam), p, False)
    _, v = sla.eigs(L.T.tocsc(), k=1, sigma=1e-7, which='LM')
    pi = np.abs(v[:, 0].real); pi /= pi.sum()
    return float((pi * hz).sum())

def phi(Lam, s, p: Params = DEFAULT):
    """E_{(0,0)} exp(-s tau): Laplace transform of the commitment time from rest."""
    L, nmax, nD, Dg, hz = _build(float(Lam), p, True)
    N = L.shape[0]
    x = sla.spsolve((L - s * sp.identity(N, format='csc')).tocsc(), -hz)
    return float(x[0])

def mean_life(Lam, p: Params = DEFAULT):
    L, *_ = _build(float(Lam), p, True)
    return float(sla.spsolve(L.tocsc(), -np.ones(L.shape[0]))[0])
