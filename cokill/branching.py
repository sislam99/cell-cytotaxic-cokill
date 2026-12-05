"""Damage-structured Bellman-Harris process: Malthusian parameter, critical load, extinction probability, kill-law table."""
import numpy as np, os
from scipy.optimize import brentq
from .params import Params, DEFAULT
from .pdmp import phi, kappa, mean_life, hazard

def lam_malthus(Lam, p: Params = DEFAULT):
    """Root of Euler-Lotka 2 r S^(lam+r) = 1, S^(s)=(1-phi(s))/s, s>-kappa."""
    r = p.r; ke = kappa(Lam, p)
    def f(s):
        if abs(s) < 1e-13: return 2 * r * mean_life(Lam, p) - 1
        return 2 * r * (1 - phi(Lam, s, p)) / s - 1
    lo, hi = -0.999 * ke, 0.2
    return brentq(f, lo, hi, xtol=1e-13) - r

def critical_load(p: Params = DEFAULT, lo=0.002, hi=0.5):
    """Lambda_r: unique load with phi_Lambda(r)=1/2 (Theorem 3)."""
    return brentq(lambda L: phi(L, p.r, p) - 0.5, lo, hi, xtol=1e-9)

def extinction_probability(Lam, p: Params = DEFAULT):
    """Exact extinction probability of the lineage of one newborn cell at constant load (embedded Galton-Watson)."""
    ph = phi(Lam, p.r, p); return 1.0 if ph >= 0.5 else ph / (1 - ph)

class KillLaw:
    """Tabulated Malthusian kill law k(Lambda)=r-lambda(Lambda) (monotone, k(0)=a0)."""
    def __init__(self, Lgrid, k, p):
        self.L = np.asarray(Lgrid); self.k = np.asarray(k); self.p = p
    @classmethod
    def build(cls, p: Params = DEFAULT, Lmin=1e-3, Lmax=0.8, n=40, cache=None):
        if cache and os.path.exists(cache):
            d = np.load(cache); return cls(d['L'], d['k'], p)
        Lg = np.logspace(np.log10(Lmin), np.log10(Lmax), n)
        k = np.array([p.r - lam_malthus(L, p) for L in Lg])
        if cache: np.savez(cache, L=Lg, k=k)
        return cls(Lg, k, p)
    def __call__(self, Lam):
        Lam = np.asarray(Lam, float)
        lo = self.p.a0 + (self.k[0] - self.p.a0) * Lam / self.L[0]
        lg = np.exp(np.interp(np.log(np.maximum(Lam, 1e-300)), np.log(self.L), np.log(self.k)))
        out = np.where(Lam < self.L[0], lo, lg); out = np.where(Lam > self.L[-1], self.k[-1], out)
        return out

def simulate_bh(Lam, p: Params = DEFAULT, N0=2000, tmax=6000.0, dt=1.0, seed=0, inherit=False, cap=400000):
    """Exact (time-stepped) simulation of the damage-structured branching process at constant load Lam.
    Division replaces a cell by two newborns at rest (inherit=False) or with the parent's damage (inherit=True).
    Returns arrays t, N(t)."""
    rg = np.random.default_rng(seed)
    n = np.zeros(N0, np.int64); D = np.zeros(N0)
    e = np.exp(-p.rho * dt); pend = 1 - np.exp(-dt / p.T); pdiv = 1 - np.exp(-p.r * dt)
    t = [0.0]; N = [N0]
    for s in range(int(tmax / dt)):
        m = len(n)
        D = D * e + (p.rAD * n / p.rho) * (1 - e)
        n = n + rg.poisson(Lam * dt, m) - rg.binomial(n, pend)
        die = rg.random(m) < 1 - np.exp(-hazard(D, p) * dt)
        div = (~die) & (rg.random(m) < pdiv)
        keep = ~die & ~div
        Dd = D[div] if inherit else np.zeros(int(div.sum()))
        n = np.concatenate([n[keep], np.zeros(2 * len(Dd), np.int64)])
        D = np.concatenate([D[keep], Dd, Dd])
        t.append((s + 1) * dt); N.append(len(n))
        if len(n) == 0 or len(n) > cap: break
    return np.array(t), np.array(N)

def growth_rate(t, N, t0=1500.0):
    """Least-squares slope of log N after the transient t0 (damage distribution has equilibrated)."""
    m = (t >= t0) & (N > 0)
    if m.sum() < 10: return np.nan, np.nan
    A = np.c_[np.ones(m.sum()), t[m]]; y = np.log(N[m]); coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef; se = np.sqrt(res.var() / (((t[m] - t[m].mean()) ** 2).sum()))
    return coef[1], se

def lineage_survival(Lam, p: Params = DEFAULT, M=500, est=40, dt=0.5, tmax=40000.0, seed=0):
    """Fraction of M single-cell lineages that reach `est` cells (taken as established) before dying out."""
    rg = np.random.default_rng(seed)
    n = np.zeros(M, np.int64); D = np.zeros(M); lab = np.arange(M); established = np.zeros(M, bool)
    e = np.exp(-p.rho * dt); pend = 1 - np.exp(-dt / p.T); pdiv = 1 - np.exp(-p.r * dt)
    for s in range(int(tmax / dt)):
        m = len(n)
        if m == 0: break
        D = D * e + (p.rAD * n / p.rho) * (1 - e); n = n + rg.poisson(Lam * dt, m) - rg.binomial(n, pend)
        die = rg.random(m) < 1 - np.exp(-hazard(D, p) * dt); div = (~die) & (rg.random(m) < pdiv); keep = ~die & ~div; nd = int(div.sum())
        lab = np.concatenate([lab[keep], lab[div], lab[div]]); n = np.concatenate([n[keep], np.zeros(2 * nd, np.int64)]); D = np.concatenate([D[keep], np.zeros(2 * nd)])
        if s % 200 == 0:
            cnt = np.bincount(lab, minlength=M); established |= cnt >= est
            if (established | (cnt == 0)).all(): break
            keepc = ~established[lab]; lab, n, D = lab[keepc], n[keepc], D[keepc]
    return float(established.mean()), float(np.sqrt(established.mean() * (1 - established.mean()) / M))
