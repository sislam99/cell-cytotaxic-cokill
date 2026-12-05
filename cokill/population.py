"""Population closures and ODE / birth-death analysis."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.stats import poisson
from .params import Params, DEFAULT

# ---------------- contact closures -----------------
def holling_factor(a, c, Tatt):
    """Attack starts per arrested effector with c contacts: a c / (1 + a c Tatt)  (an effector attacks one target at a time)."""
    return a * c / (1.0 + a * c * Tatt)

def load_per_cell(T, E, a, Tatt, mc=0.0, saturate=True, theta=1.0, cmax=60):
    """Mean attack-start load per tumour cell, Lambda(T) = theta*E/T * E_c[ a c /(1+a c Tatt) ], c = 1 + Poisson(mc),
    mc = n*pi*Rc^2 the mean number of additional tumour neighbours of an arrested effector."""
    T = np.asarray(T, float)
    if np.isscalar(mc): mc = np.full_like(T, mc, dtype=float)
    c = 1 + np.arange(cmax)
    out = np.empty_like(T, dtype=float)
    flat = out.ravel(); Tf = T.ravel(); mf = np.asarray(mc).ravel()
    for i, (Ti, mi) in enumerate(zip(Tf, mf)):
        w = poisson.pmf(np.arange(cmax), max(mi, 1e-12))
        g = holling_factor(a, c, Tatt) if saturate else a * c
        flat[i] = theta * E / max(Ti, 1e-12) * np.sum(w * g)
    return out

def per_capita(T, E, a, kill, r, K, Tatt, Area=None, Rc=0.0, saturate=True, theta=1.0):
    mc = 0.0 if Area is None else np.asarray(T, float) / Area * np.pi * Rc ** 2
    Lam = load_per_cell(T, E, a, Tatt, mc=mc, saturate=saturate, theta=theta)
    return r * (1 - np.asarray(T, float) / K) - kill(Lam)

def zeros_of(F, K, n=3000):
    Ts = np.logspace(0, np.log10(K), n); v = F(Ts)
    idx = np.where(np.sign(v[:-1]) * np.sign(v[1:]) < 0)[0]
    return [brentq(lambda x: float(F(np.array([x]))[0]), Ts[i], Ts[i + 1]) for i in idx]

def integrate(T0, E, a, kill, r, K, Tatt, Area=None, Rc=0.0, saturate=True, tend=20000.0, theta=1.0, npts=201):
    f = lambda t, y: y * per_capita(np.maximum(y, 1e-9), E, a, kill, r, K, Tatt, Area, Rc, saturate, theta)
    ts = np.linspace(0, tend, npts)
    sol = solve_ivp(f, [0, tend], [T0], t_eval=ts, rtol=1e-7, atol=1e-9, method='LSODA')
    return sol.t, sol.y[0]

# ---------------- stochastic escape: birth-death chain -----------------
def escape_probability(T0, E, a, kill, r, K, Tatt, Area=None, Rc=0.0, saturate=True, theta=1.0, Nup=None):
    """Exact probability that the birth-death chain with birth r(1-T/K)T and death T*k(Lambda(T)) started at T0
    reaches Nup before 0 (standard gambler's-ruin product formula)."""
    Nup = int(Nup or 0.9 * K)
    T = np.arange(1, Nup + 1, dtype=float)
    mc = 0.0 if Area is None else T / Area * np.pi * Rc ** 2
    Lam = load_per_cell(T, E, a, Tatt, mc=mc, saturate=saturate, theta=theta)
    b = np.maximum(r * (1 - T / K), 1e-300) * T; d = kill(Lam) * T
    logpi = np.concatenate([[0.0], np.cumsum(np.log(d[:-1] / b[:-1]))])  # pi_j = prod_{l=1}^{j} d_l/b_l, j=0..Nup-1 (state l <-> T=l)
    mx = logpi.max(); w = np.exp(logpi - mx)
    T0 = int(T0); num = w[:T0].sum(); den = w[:Nup].sum()
    return float(num / den)

# ---------------- refined closure: Engset kill table mixed over Poisson contact numbers -----------------
def k_eff_contact(T, E, a, Tatt, kt, Area, Rc, theta=1.0, gain=1.0):
    """Population kill rate at tumour size T: each tumour cell has c ~ Poisson(lam_c) effectors in contact
    (lam_c = theta*E*cbar/T, cbar = 1 + n pi Rc^2 the mean number of contacts of an arrested effector); an effector with
    cbar contacts is idle with probability 1/(1+a cbar Tatt), so the per-pair attack rate is a_eff = a/(1+a cbar Tatt)."""
    T = np.asarray(T, float); out = np.empty_like(T)
    for i, Ti in np.ndenumerate(T):
        mc = Ti / Area * np.pi * Rc ** 2; cbar = 1 + mc; a_eff = a / (1 + a * cbar * Tatt)
        out[i] = kt.mixture(a_eff, gain * theta * E * cbar / Ti)
    return out

def percap_refined(T, E, a, Tatt, kt, r, K, Area, Rc, theta=1.0, gain=1.0):
    T = np.asarray(T, float)
    return r * (1 - T / K) - k_eff_contact(T, E, a, Tatt, kt, Area, Rc, theta, gain)

def zeros_refined(E, a, Tatt, kt, r, K, Area, Rc, theta=1.0, n=400, gain=1.0):
    Ts = np.logspace(0, np.log10(K), n); v = percap_refined(Ts, E, a, Tatt, kt, r, K, Area, Rc, theta, gain)
    idx = np.where(np.sign(v[:-1]) * np.sign(v[1:]) < 0)[0]
    return [brentq(lambda x: float(percap_refined(np.array([x]), E, a, Tatt, kt, r, K, Area, Rc, theta, gain)[0]), Ts[i], Ts[i + 1]) for i in idx]

def escape_probability_refined(T0, E, a, Tatt, kt, r, K, Area, Rc, theta=1.0, Nup=None, gain=1.0):
    Nup = int(Nup or 0.8 * K); T = np.arange(1, Nup + 1, dtype=float)
    kk = k_eff_contact(T, E, a, Tatt, kt, Area, Rc, theta, gain)
    b = np.maximum(r * (1 - T / K), 1e-300) * T; d = kk * T
    logpi = np.concatenate([[0.0], np.cumsum(np.log(d[:-1] / b[:-1]))]); w = np.exp(logpi - logpi.max())
    return float(w[:int(T0)].sum() / w[:Nup].sum())

def integrate_refined(T0, E, a, Tatt, kt, r, K, Area, Rc, theta=1.0, tend=20000.0, npts=401, gain=1.0):
    f = lambda t, y: y * percap_refined(np.maximum(y, 1e-9), E, a, Tatt, kt, r, K, Area, Rc, theta, gain)
    ts = np.linspace(0, tend, npts)
    sol = solve_ivp(f, [0, tend], [T0], t_eval=ts, rtol=1e-6, atol=1e-8, method='LSODA')
    return sol.t, sol.y[0]

def E_critical(T0, a, Tatt, kt, r, K, Area, Rc, theta=0.97, gain=1.0, lo=5.0, hi=2000.0):
    """Effector number at which the per-capita growth rate at T0 vanishes (deterministic control threshold)."""
    f = lambda E: float(percap_refined(np.array([float(T0)]), E, a, Tatt, kt, r, K, Area, Rc, theta, gain)[0])
    return brentq(f, lo, hi)

# ---------------- licensed killers with a tumour sink for the activating cytokine -----------------
def attack_licensed(P, ab, aM, KP=0.1):
    H = P ** 2 / (P ** 2 + KP ** 2); return ab + (aM - ab) * H

def percap_licensed(T, L_kill, S_sec, C0, Tatt, kt, r, K, Area, Rc, ab=3.33e-4, aM=0.1, KP=0.1, theta=0.97, gain=1.0, sink=1.0):
    """Per-capita growth with cytokine-licensed killers: P(T)=S/(S+sink*T+C0); killers' per-contact attack rate a(P)."""
    T = np.asarray(T, float); out = np.empty_like(T)
    for i, Ti in np.ndenumerate(T):
        P = S_sec / (S_sec + sink * Ti + C0); a = attack_licensed(P, ab, aM, KP)
        out[i] = r * (1 - Ti / K) - k_eff_contact(np.array([Ti]), L_kill, a, Tatt, kt, Area, Rc, theta, gain)[0]
    return out

def blockade_margin(f, T0, H0, L0, g, sM, C0, Tatt, kt, r, K, Area, Rc, **kw):
    """-(per-capita growth) at T0 for conversion fraction f; positive means the tumour of size T0 is controlled."""
    S = (1 - f) * H0 + 0.1 * (L0 + f * H0) + 0.1 * g + sM
    return -float(percap_licensed(np.array([float(T0)]), L0 + f * H0, S, C0, Tatt, kt, r, K, Area, Rc, **kw)[0])
