"""Direct Monte Carlo of the cell-level process (independent of the generator discretisation)."""
import numpy as np
from .params import Params, DEFAULT
from .pdmp import hazard

def lifetimes(Lam, p: Params = DEFAULT, N=4000, dt=0.5, tmax=6000.0, seed=0, kill=True):
    """Simulate N cells from rest under constant load Lam. Returns (tau, D_samples). tau=tmax if censored."""
    rg = np.random.default_rng(seed)
    n = np.zeros(N, int); D = np.zeros(N); alive = np.ones(N, bool); tau = np.full(N, tmax)
    e = np.exp(-p.rho * dt); pend = 1 - np.exp(-dt / p.T); samp = []
    for s in range(int(tmax / dt)):
        D = D * e + (p.rAD * n / p.rho) * (1 - e)
        n = n - rg.binomial(n, pend) + rg.poisson(Lam * dt, N)
        if kill:
            die = (rg.random(N) < 1 - np.exp(-hazard(D, p) * dt)) & alive
            tau[die] = (s + 1) * dt; alive &= ~die; D[~alive] = 0; n[~alive] = 0
        elif s * dt > 5 / p.rho and s % 40 == 0:
            samp.append(D.copy())
    return tau, (np.concatenate(samp) if samp else None)

def phi_mc(Lam, s, p=DEFAULT, **kw):
    tau, _ = lifetimes(Lam, p, **kw); v = np.exp(-s * tau); return v.mean(), v.std() / np.sqrt(len(v))

def stationary_damage(Lam, p=DEFAULT, N=3000, tmax=3000.0, seed=0):
    _, D = lifetimes(Lam, p, N=N, tmax=tmax, seed=seed, kill=False); return D
