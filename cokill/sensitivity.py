"""Local sensitivity (elasticities) of the critical load Lambda_r by central differences."""
import numpy as np
from .params import Params, DEFAULT
from .branching import critical_load

def elasticities(p: Params = DEFAULT, names=("rho", "T", "dh", "h", "aM", "a0", "r"), rel=0.1):
    base = critical_load(p); out = {}
    for nm in names:
        v = getattr(p, nm)
        up = critical_load(p.with_(**{nm: v * (1 + rel)})); dn = critical_load(p.with_(**{nm: v * (1 - rel)}))
        out[nm] = (np.log(up) - np.log(dn)) / (np.log(1 + rel) - np.log(1 - rel))
    return base, out
