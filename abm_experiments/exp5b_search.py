"""Search-limited regime: ABM P(elimination) vs E at the SI speed (1 um/min), with arrested fractions and Wilson intervals.
usage: python exp5b_search.py [nrep=30]"""
from common import *
from cokill import Params, abm, stats
nrep = int(sys.argv[1]) if len(sys.argv) > 1 else 30
p = Params(); L = 500.0; Rc = 18.0; K = 1500.0; a = 0.03; T0 = 300; rows = []
for E in [120, 140, 160, 180, 200, 230]:
    fin = []; th = []
    for sd in range(nrep):
        o = abm.run(T0=(T0, 0), classes=[dict(n=E, a_base=(a, a), a_max=(a, a), lic=0)], p=p, L=L, Rc=Rc, K=K, tend=16000, dt=1.0, rec_every=50, speed=1.0, seed=700 + sd + 100 * (E // 20))
        fin.append(o["final"]); c = o["cum"]; th.append((c[20, 2] - c[0, 2]) / (1000 * E))
    k = int(sum(v < 50 for v in fin)); lo, hi = stats.wilson_ci(k, nrep)
    rows.append(dict(E=E, k=k, n=nrep, P_elim=k / nrep, lo=float(lo), hi=float(hi), theta_first1000=float(np.mean(th)))); print(rows[-1], flush=True)
save_json("exp5b_search.json", rows)
