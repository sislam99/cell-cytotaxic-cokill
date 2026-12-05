"""Closed-form results of the paper."""
import numpy as np, mpmath as mp
from math import factorial
from scipy.optimize import minimize_scalar
from .params import Params, DEFAULT

def cumulant(n, Lam, p: Params = DEFAULT):
    """Exact stationary cumulants of damage, Theorem 1."""
    prod = np.prod([1 + j * p.q for j in range(1, n)]) if n > 1 else 1.0
    return Lam * factorial(n - 1) * p.T ** n / (p.rho * prod) * p.rAD ** n

def cumulant_gamma(n, Lam, p=DEFAULT):
    return Lam * factorial(n - 1) * p.T ** n / p.rho * p.rAD ** n

def cgf(theta, Lam, p: Params = DEFAULT, nmax=600):
    """log E exp(theta D) from the cumulant series (entire)."""
    a = 1.0 / p.q; x = mp.mpf(theta) * p.rAD / p.rho
    s = mp.mpf(0)
    for n in range(1, nmax):
        term = x ** n / (n * mp.gamma(n + a)); s += term
        if n > 30 and abs(term) < mp.mpf(10) ** -30 * abs(s): break
    return float(Lam * p.T * mp.gamma(1 + a) * s)

def chernoff_exponent(x, Lam, p=DEFAULT):
    """I(x)=sup_{theta>0}(theta x - cgf(theta)); then P_pi(D>x) <= exp(-I(x))."""
    mean = Lam * p.T * p.rAD / p.rho
    if x <= mean: return 0.0
    f = lambda th: -(th * x - cgf(th, Lam, p))
    res = minimize_scalar(f, bounds=(1e-6, 1.0), method='bounded', options={'xatol': 1e-9})
    return -res.fun

def kappa_upper_chernoff(Lam, p=DEFAULT):
    """Rigorous explicit upper bound on kappa (step limit): a0+(aM-a0)exp(-I(dh))."""
    return p.a0 + (p.aM - p.a0) * np.exp(-chernoff_exponent(p.dh, Lam, p))

def t_star(p=DEFAULT):
    return -np.log(1 - p.rho * p.dh / p.rAD) / p.rho

def c1_step(p: Params = DEFAULT):
    """Probability that one isolated attack ends in apoptosis (step hazard, chi<1)."""
    chi = p.chi
    if chi >= 1: return 0.0
    mu = 1 / p.T; ts = t_star(p); w = 1 - chi; beta = p.aM / p.rho; gam = (mu + p.aM) / p.rho
    return float(np.exp(-mu * ts) * (1 - (mu * (1 - w) ** beta / (p.rho * gam)) * mp.hyp2f1(beta, gam, gam + 1, w)))

def cooperativity_number(p=DEFAULT, rtol=1e-9):
    """Cooperativity number m_*: the smallest number of effectors that can ever push a cell's damage *strictly above*
    the threshold D_{1/2} of the step hazard.  With at most k simultaneous attackers and damage started at rest,
    D_t < gamma*k/rho for every finite t, so a kill needs gamma*k/rho > D_{1/2}, i.e. k > chi := rho*D_{1/2}/gamma.
    Hence m_* = floor(chi) + 1.  (It equals ceil(chi) only when chi is not an integer: if chi is an integer, k = chi
    attackers approach the threshold asymptotically and never cross it.)  A relative tolerance `rtol` makes values of
    chi that are integers up to floating-point error behave as integers."""
    chi = p.chi
    return int(np.floor(chi * (1.0 + rtol) + rtol)) + 1


def kappa_small_load_bound(Lam, p: Params = DEFAULT):
    """Explicit upper bound on the asymptotic kill rate for the step hazard (Appendix A, Proposition 1):
        kappa <= alpha_0 + Lam * pi(m_*-1) / sum_{j<m_*} pi(j),     pi = Poisson(Lam * tau_a),
    which is O(Lam^{m_*}) as Lam -> 0 once alpha_0 is subtracted."""
    from scipy.stats import poisson
    m = cooperativity_number(p); mu = Lam * p.T
    return p.a0 + Lam * poisson.pmf(m - 1, mu) / poisson.pmf(np.arange(m), mu).sum()

def lifetime_large_load(Lam, p=DEFAULT):
    return 1 / p.aM + np.sqrt(2 * p.dh / (p.rAD * Lam))
