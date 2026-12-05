"""E3b: probability of tumour elimination versus effector number E at fixed T0 (ABM) and the mean-field prediction.
usage: python abm_Esweep.py a T0 [nrep] [speed]   -> results/abm_Esweep_a{a}_T{T0}.json"""
from common import *
from cokill import Params, abm
from cokill import population as pop
a = float(sys.argv[1]); T0 = int(sys.argv[2]); nrep = int(sys.argv[3]) if len(sys.argv) > 3 else 24; speed = float(sys.argv[4]) if len(sys.argv) > 4 else 10.0
p = Params(); kt = killtable(p); L = 500.0; Area = L * L; Rc = 18.0; K = 1500.0; tend = 16000
Es = [int(x) for x in np.linspace(40, 140, 11)] if len(sys.argv) <= 5 else [int(x) for x in sys.argv[5].split(",")]
out = {"a": a, "T0": T0, "nrep": nrep, "speed": speed, "rows": []}
for E in Es:
    fin = []; th = []
    for sd in range(nrep):
        o = abm.run(T0=(T0, 0), classes=[dict(n=E, a_base=(a, a), a_max=(a, a), lic=0)], p=p, L=L, Rc=Rc, K=K, tend=tend, dt=1.0, rec_every=50, speed=speed, seed=31 * E + sd)
        fin.append(o["final"]); c = o["cum"]; th.append((c[40, 2] - c[0, 2]) / (2000 * E))
    pel = float(np.mean(np.array(fin) < 50))
    out["rows"].append(dict(E=E, P_elim=pel, theta=float(np.mean(th)), finals=fin))
    print(f"a={a} T0={T0} E={E}: ABM P(elim)={pel:.2f} theta={np.mean(th):.2f}", flush=True)
save_json(f"abm_Esweep_a{a}_T{T0}.json", out)
