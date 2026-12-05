"""Cytokine licensing and checkpoint-blockade analysis (Section 7)."""
import numpy as np
from scipy.optimize import brentq

def pool_P(S, U, C0):
    return S / (S + U + C0)

def hill(P, KP=0.1, n=2):
    return P ** n / (P ** n + KP ** n)

def attack_rate(P, ab, aM, KP=0.1):
    return ab + (aM - ab) * hill(P, KP)

def Q_of_f(f, H0, L0, g, sM, UC, ab=3.33e-4, aM=0.1, KP=0.1, Tatt=None, z=None):
    """Licensed kill capacity after converting a fraction f of helpers to killers.
    If Tatt and z are given the Holling-saturated capacity L a/(1+z a Tatt) is returned."""
    H = (1 - f) * H0; L = L0 + f * H0
    S = H + 0.1 * L + 0.1 * g + sM
    P = pool_P(S, 0.0, UC)           # UC = U + C0 (sink+loss), S/(S+UC)
    a = attack_rate(P, ab, aM, KP)
    if Tatt is not None: a = a / (1 + z * a * Tatt)
    return L * a, P

def f_star_analytic(H0, L0, g, sM):
    """Closed-form optimum in the sink-dominated regime (Corollary)."""
    return (H0 + sM + 0.1 * g - 1.7 * L0) / (2.7 * H0)

def f_star_numeric(H0, L0, g, sM, UC, **kw):
    fs = np.linspace(0, 1, 2001); q = np.array([Q_of_f(f, H0, L0, g, sM, UC, **kw)[0] for f in fs])
    return fs[np.argmax(q)], q.max() / q[0], q[-1] / q[0]

def threshold_with_sink(zQfun, Lr, Tmax=1e6):
    """Unique root T* of Lambda(T)=Lr when Lambda(T)=zQ(T)/T with Q decreasing in T (sink): LHS decreasing, RHS increasing."""
    g = lambda T: zQfun(T) / T - Lr
    return brentq(g, 1e-6, Tmax)
