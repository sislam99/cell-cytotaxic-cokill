"""Refinement of the threshold sweeps (second stage).  The first stage (abm_Esweep.py) used 20-24 runs per effector
number on a coarse grid; this stage adds runs on a finer grid around the observed transition.  Both stages are pooled
in calibrate.py.  Every run records the tumour size at several horizons so that the effect of the finite observation
time can be quantified, and the experiment can be repeated at a smaller time step (dt) to test numerical convergence.

usage: python abm_Erefine.py a T0 nrep E1,E2,... [dt=1.0] [tend=24000]  ->  results/abm_Erefine_a{a}_T{T0}_dt{dt}.json
Every effector number is checkpointed in results/_cache/ as soon as it is finished, so an interrupted run resumes
where it stopped.  Seeds are 100000 + 997*E + s (s < nrep) and never coincide with those of abm_Esweep.py (31*E + s)."""
from common import *
from cokill import Params, abm
a = float(sys.argv[1]); T0 = int(sys.argv[2]); nrep = int(sys.argv[3]); Es = [int(x) for x in sys.argv[4].split(",")]
dt = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0; tend = float(sys.argv[6]) if len(sys.argv) > 6 else 24000.0; tstop = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0
p = Params(); L = 500.0; Rc = 18.0; K = 1500.0
rec = int(round(100.0 / dt))                       # one record every 100 min whatever dt is
HOR = [8000, 12000, 16000, 20000, 24000]; HOR = [h for h in HOR if h <= tend] or [int(tend)]
CACHE = os.path.join(RES, "_cache"); os.makedirs(CACHE, exist_ok=True)
t0 = time.time(); rows = []
for E in Es:
    cf = os.path.join(CACHE, f"refine_a{a}_T{T0}_dt{dt:g}_tend{int(tend)}_n{nrep}_E{E}.json")
    if os.path.exists(cf):
        row = json.load(open(cf)); rows.append(row); print(f"a={a} T0={T0} dt={dt} E={E}: [cached] elim(16000)={row['k16']}/{nrep}", flush=True); continue
    sizes = {h: [] for h in HOR}; th = []; t_ext = []
    for s in range(nrep):
        o = abm.run(T0=(T0, 0), classes=[dict(n=E, a_base=(a, a), a_max=(a, a), lic=0)], p=p, L=L, Rc=Rc, K=K, tend=tend, dt=dt,
                    rec_every=rec, speed=10.0, seed=100000 + 997 * E + s, tstop=tstop)
        T = o["T"][:, 0]; t = o["t"]
        for h in HOR: sizes[h].append(int(T[int(np.argmin(abs(t - h)))]))
        c = o["cum"]; i2000 = int(np.argmin(abs(t - 2000)))
        th.append((c[i2000, 2] - c[0, 2]) / ((2000.0 / dt) * E))      # arrested effector-steps / (steps * E)
        z = np.where(T == 0)[0]; t_ext.append(float(t[z[0]]) if len(z) else None)
    row = dict(E=E, n=nrep, theta=float(np.mean(th)), sizes={str(h): v for h, v in sizes.items()}, t_extinct=t_ext,
               k16=int(sum(v < 50 for v in sizes[16000])) if 16000 in HOR else None)
    json.dump(row, open(cf, "w")); rows.append(row)
    print(f"a={a} T0={T0} dt={dt} E={E}: elim(16000)={row['k16']}/{nrep} theta={row['theta']:.3f}  [{time.time()-t0:.0f}s]", flush=True)
save_json(f"abm_Erefine_a{a}_T{T0}_dt{dt:g}.json", {"a": a, "T0": T0, "nrep": nrep, "dt": dt, "tend": tend, "horizons": HOR, "rows": rows})
