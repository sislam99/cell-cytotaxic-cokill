"""Exact lineage extinction probability versus load, and simulated lineage survival."""
from common import *
from cokill import Params
from cokill.branching import extinction_probability, lineage_survival
p = Params(); Lg = np.linspace(0.003, 0.0145, 24); out = dict(Lam=Lg.tolist(), p_ext=[extinction_probability(L, p) for L in Lg], sims=[])
for L in [0.006, 0.009, 0.012]:
    s, se = lineage_survival(L, p, M=500, seed=int(L * 1e4)); out["sims"].append(dict(Lam=L, survive=s, se=se, theory=1 - extinction_probability(L, p))); print(out["sims"][-1], flush=True)
save_json("exp2b_extinction.json", out)
