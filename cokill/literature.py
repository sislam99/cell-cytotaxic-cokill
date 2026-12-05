"""Literature-anchored parameter sets.  Units: minutes, dimensionless damage (attacker-minutes).

Measured quantities (all from imaging of B16F10/OVA melanoma cells attacked by OT-I CTL):
  Weigelin et al., Nat. Commun. 12, 5217 (2021): damage half-life 56.7 min (95% CI 33.1-112.2),
  median individual contact time 15-30 min, ~5% of single contacts kill directly, three hits < 50 min apart discriminate death.
Proliferation: B16-F10 doubling time ~17 h in culture (Cellosaurus CVCL_0159), ~12 h for the Luc2 line (CVCL_A4CJ).
Computational values (hazard shape and rates; not measured) are the pancreatic-cancer example of Johnson et al., Cell 188, 4711 (2025),
as transcribed in the package this work started from; they have NOT been re-checked against the original SI by the present authors.
"""
import math
from .params import Params

LN2 = math.log(2.0)
WEIGELIN_HALF_LIFE = 56.7                       # min
WEIGELIN_HALF_LIFE_CI = (33.1, 112.2)           # min
WEIGELIN_CONTACT_MEDIAN = (15.0, 30.0)          # min (median individual CTL-tumour contact)
WEIGELIN_DIRECT_KILL = 0.05                     # fraction of single contacts killing directly (upper bound for isolated contacts)
DOUBLING_H = (12.0, 17.0, 24.0)                 # h: Luc2 line, B16-F10, slow-growth bound (assumption)
ET_RATIOS_WEIGELIN = (1 / 2, 1 / 16)            # effector:target ratios of the density titration (effective / ineffective)

def rho_from_half_life(t_half):
    return LN2 / t_half

def b_from_doubling(hours):
    return LN2 / (hours * 60.0)

def set_P():
    """Computational reference (Johnson et al. 2025, pancreatic example)."""
    return Params()                              # rho=0.012, tau_a=15, D_half=45, h=16, aM=0.023, a0=7.2e-5, b=7.2e-4

def set_W(dh=None, q1=None, dD=0.25):
    """Imaging-anchored set: Weigelin repair rate and contact time, B16-F10 growth; D_half calibrated to isolated-attack lethality q1."""
    from .calib import calibrate_dh
    p = Params(rho=rho_from_half_life(WEIGELIN_HALF_LIFE), T=WEIGELIN_CONTACT_MEDIAN[0] / LN2, r=b_from_doubling(17.0), dD=dD)
    if dh is None:
        dh = calibrate_dh(p, WEIGELIN_DIRECT_KILL if q1 is None else q1)
    return p.with_(dh=dh)
