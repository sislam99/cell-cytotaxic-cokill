"""Finite-size escape of a tumour from the closure: exact first-passage of the birth-death chain, and its linear-noise (Gaussian) limit."""
import numpy as np
from scipy.special import ndtr

def escape_probability(T0, Tc, eps, col, b, up=3.0):
    """P(reach up*Tc cells before extinction) from T0 cells. Birth rate b T, death rate T (b - lambda(Lambda(T))) with
    lambda from the damage-structured lineage; exact gambler's-ruin product formula for this chain."""
    Tup = int(np.ceil(up * Tc))
    T = np.arange(1, Tup + 1, dtype=float)
    d = b - col.rate(T / Tc, eps)                 # per-capita death rate = b - lambda  (> 0 always: alpha_0 > 0)
    if np.any(d <= 0):
        raise ValueError("non-positive death rate")
    logU = np.r_[0.0, np.cumsum(np.log(d[:-1] / b))]   # Upsilon_n = prod_{i<=n} d_i / b , n = 0..Tup-1
    w = np.exp(logU - logU.max())
    T0 = int(np.clip(round(T0), 0, Tup))
    return float(w[:T0].sum() / w.sum())

def gaussian_width(col, eps, Tc, b):
    """Standard deviation of the committor in x = T/T_c from the linearised (unstable Ornstein-Uhlenbeck) dynamics:
    P_esc(x0) = Phi((x0 - x*)/sigma_x),  sigma_x^2 = b x* / (Tc s_u)."""
    xs = col.x_star(eps); su = col.unstable_rate(eps)
    return float(np.sqrt(b * xs / (Tc * su)))

def committor_gauss(x0, col, eps, Tc, b):
    return ndtr((np.asarray(x0) - col.x_star(eps)) / gaussian_width(col, eps, Tc, b))

def transition_width(Tc, eps, col, b, up=3.0):
    """x0 at P=0.5 and the 10-90% width, from the exact chain (bisection on integer T0)."""
    Ts = np.arange(1, int(np.ceil(up * Tc)))
    P = np.array([escape_probability(t, Tc, eps, col, b, up) for t in Ts]) if len(Ts) < 400 else None
    if P is None:                                   # fast path: reuse one cumulative array
        Tup = int(np.ceil(up * Tc)); T = np.arange(1, Tup + 1, dtype=float)
        d = b - col.rate(T / Tc, eps); logU = np.r_[0.0, np.cumsum(np.log(d[:-1] / b))]
        w = np.exp(logU - logU.max()); cs = np.r_[0.0, np.cumsum(w)]; P = cs[1:Tup] / cs[-1]; Ts = np.arange(1, Tup)
    x = Ts / Tc
    q = lambda p_: float(np.interp(p_, P, x))
    return q(0.5), q(0.9) - q(0.1)
