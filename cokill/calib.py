"""Calibration of the unmeasured damage threshold to an imaging observable: the lethality of an isolated attack."""
import numpy as np
from scipy.optimize import brentq
from .pdmp import kappa

def isolated_lethality(p, L1=2e-5):
    """q1 = lim_{Lambda->0} (kappa(Lambda) - alpha_0)/Lambda: probability that one attack on an otherwise unattacked cell ends in apoptosis.
    Two small loads and Richardson extrapolation remove the O(Lambda) bias."""
    s1 = (kappa(L1, p) - p.a0) / L1
    s2 = (kappa(2 * L1, p) - p.a0) / (2 * L1)
    return float(2 * s1 - s2)

def calibrate_dh(p, q1, lo=6.0, hi=160.0):
    """Half-hazard damage D_half that reproduces isolated-attack lethality q1 (q1 decreases with D_half)."""
    f = lambda d: isolated_lethality(p.with_(dh=d)) - q1
    return float(brentq(f, lo, hi, xtol=1e-4))
