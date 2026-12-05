"""Small statistics toolbox for the ABM comparisons (numpy/scipy only).

* wilson_ci / clopper_pearson   binomial confidence intervals for an elimination probability k/n
* fit_logistic                  binomial GLM  logit P = a + b*x  (x = log E), by Newton / Fisher scoring
* e50_logistic                  E50 = exp(-a/b) with a profile-likelihood confidence interval
* e50_interpolated              the linear-interpolation estimator used in the first version of the paper
* width_logistic                width of the transition, E_90/E_10 ratio, from the same fit

All functions take the *counts* (k eliminated out of n runs) at each tested effector number, never only the
proportions, so that sample size enters every interval.
"""
import numpy as np
from scipy import stats, optimize


# ----------------------------------------------------------------------------------------------- binomial CIs
def wilson_ci(k, n, level=0.95):
    """Wilson score interval for a binomial proportion (good coverage also for k=0 and k=n)."""
    k = np.asarray(k, float); n = np.asarray(n, float)
    z = stats.norm.ppf(0.5 + level / 2); ph = k / n
    den = 1 + z ** 2 / n; c = (ph + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z ** 2 / (4 * n ** 2)) / den
    return np.clip(c - h, 0, 1), np.clip(c + h, 0, 1)


def clopper_pearson(k, n, level=0.95):
    """Exact (conservative) Clopper-Pearson interval."""
    a = 1 - level; k = np.asarray(k); n = np.asarray(n)
    lo = np.where(k == 0, 0.0, stats.beta.ppf(a / 2, np.maximum(k, 1e-12), n - k + 1))
    hi = np.where(k == n, 1.0, stats.beta.ppf(1 - a / 2, k + 1, np.maximum(n - k, 1e-12)))
    return lo, hi


# ----------------------------------------------------------------------------------------------- logistic GLM
def _loglik(a, b, x, k, n):
    eta = a + b * x
    # log-likelihood of binomial counts, numerically stable: k*eta - n*log(1+exp(eta))
    return float(np.sum(k * eta - n * np.logaddexp(0.0, eta)))


def fit_logistic(E, k, n, log_scale=True, b_max=200.0):
    """MLE of logit P = a + b x, with x = log E (default) or E.  Returns dict(a,b,x0,ll).  The slope is bounded by
    b_max so that a perfectly separated data set gives a finite (but very steep) fit rather than a divergence."""
    E = np.asarray(E, float); k = np.asarray(k, float); n = np.asarray(n, float)
    x = np.log(E) if log_scale else E
    xm = x.mean(); xs = x - xm
    # start: crude interpolation
    p = (k + 0.5) / (n + 1.0); lg = np.log(p / (1 - p)); b0, a0 = np.polyfit(xs, lg, 1)
    f = lambda th: -_loglik(th[0], th[1], xs, k, n)
    res = optimize.minimize(f, [a0, max(b0, 1e-3)], method="L-BFGS-B", bounds=[(-1e3, 1e3), (1e-6, b_max)])
    a, b = res.x
    x0 = xm - a / b                                   # x at which P = 1/2
    return dict(a=float(a), b=float(b), x0=float(x0), xm=float(xm), ll=float(-res.fun), log_scale=log_scale)


def _profile_ll(x0, xs_center, x, k, n, b_max):
    """Maximised log-likelihood with the 50% point fixed at x0: logit P = b (x - x0)."""
    g = lambda lb: -_loglik(-np.exp(lb) * x0, np.exp(lb), x, k, n)
    res = optimize.minimize_scalar(g, bounds=(np.log(1e-3), np.log(b_max)), method="bounded", options={"xatol": 1e-8})
    return -res.fun


def e50_logistic(E, k, n, level=0.95, log_scale=True, b_max=2000.0):
    """E50 and profile-likelihood confidence interval.  Returns dict(E50, lo, hi, slope, ll)."""
    E = np.asarray(E, float); k = np.asarray(k, float); n = np.asarray(n, float)
    x = np.log(E) if log_scale else E
    fit = fit_logistic(E, k, n, log_scale=log_scale, b_max=b_max)
    x0_hat = fit["x0"]; ll_hat = fit["ll"]
    crit = 0.5 * stats.chi2.ppf(level, 1)
    # the model with logit P = b (x - x0) must be refitted in the *uncentred* x; use x directly
    prof = lambda x0: _profile_ll(x0, 0.0, x, k, n, b_max)
    lo_bound, hi_bound = x.min(), x.max()
    d = lambda x0: ll_hat - prof(x0) - crit
    def edge(direction):
        step = (hi_bound - lo_bound) / 400.0; xx = x0_hat
        for _ in range(400):
            xn = xx + direction * step
            if xn < lo_bound - (hi_bound - lo_bound) or xn > hi_bound + (hi_bound - lo_bound): return np.nan
            if d(xn) > 0:
                try: return optimize.brentq(d, xx, xn, xtol=1e-10) if direction > 0 else optimize.brentq(d, xn, xx, xtol=1e-10)
                except ValueError: return np.nan
            xx = xn
        return np.nan
    lo, hi = edge(-1), edge(+1)
    conv = (lambda v: np.exp(v)) if log_scale else (lambda v: v)
    return dict(E50=float(conv(x0_hat)), lo=float(conv(lo)) if np.isfinite(lo) else np.nan,
                hi=float(conv(hi)) if np.isfinite(hi) else np.nan, slope=fit["b"], ll=ll_hat)


def e50_interpolated(E, P):
    """First E at which the observed proportion crosses 1/2 (linear interpolation); the estimator of the first version."""
    E = np.asarray(E, float); P = np.asarray(P, float)
    for i in range(len(E) - 1):
        if P[i] < 0.5 <= P[i + 1]:
            return float(E[i] + (0.5 - P[i]) / (P[i + 1] - P[i]) * (E[i + 1] - E[i]))
    return float("nan")


def width_logistic(E, k, n, lo=0.1, hi=0.9, log_scale=True):
    """Ratio E_hi / E_lo of the effector numbers at which the fitted P crosses `hi` and `lo`: a scale-free transition width."""
    fit = fit_logistic(E, k, n, log_scale=log_scale)
    q = lambda p: fit["xm"] + (np.log(p / (1 - p)) - fit["a"]) / fit["b"]
    r = q(hi) - q(lo)
    return float(np.exp(r)) if log_scale else float(r)
