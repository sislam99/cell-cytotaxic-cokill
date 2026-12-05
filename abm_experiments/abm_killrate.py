"""E2: direct measurement of the population kill rate in the ABM (division off) versus the finite-source closure.
For each (E, T0) the ABM log-slope of the replicate-mean tumour size over 300-800 min is compared with
  (i)  the closure evaluated at the geometric-mean tumour size of that window  (Tmid; as in the first version),
  (ii) the closure integrated as an ODE from T0 and read with the same estimator (the closure does not have to be
       evaluated at one tumour size although the tumour shrinks during the window),
each with the asymptotic-kill-rate table (b -> 0, the closure for a non-dividing population) and, for comparison,
with the Malthusian table at b = 7.2e-4 used in the first version.  95% intervals: bootstrap over replicates.
usage: python abm_killrate.py [nrep=40] [speed=10] [dt=1.0] -> results/abm_killrate_v{speed}[_dt{dt}].json"""
from common import *
from cokill import Params, abm
from cokill import population as pop
nrep = int(sys.argv[1]) if len(sys.argv) > 1 else 40; speed = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
dt = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
p = Params(); p0 = p.with_(r=0.0); ktM = killtable(p); ktK = kappatable(p)
L = 500.0; Area = L * L; Rc = 18.0; Tatt = p.T; a = 0.03; T_LO, T_HI, MINT = 300.0, 800.0, 5.0
rec = int(round(10.0 / dt)); NB = 1000; rng = np.random.default_rng(12345)
def slope(t, m):
    w = (t >= T_LO) & (t <= T_HI) & (m > MINT)
    if w.sum() < 5: return np.nan, np.nan
    return -np.polyfit(t[w], np.log(m[w]), 1)[0], float(np.exp(np.mean(np.log(m[w]))))
def theory(kt, Tmid, E, th): return float(pop.k_eff_contact(np.array([Tmid]), E, a, Tatt, kt, Area, Rc, theta=th)[0])
def theory_ode(kt, T0, E, th, t):
    tt, y = pop.integrate_refined(T0, E, a, Tatt, kt, 0.0, 3000.0, Area, Rc, theta=th, tend=900, npts=len(t))
    return slope(t, y)[0]
rows = []
for E in [60, 100, 200]:
    for T0 in [200, 400, 800]:
        trs = []; ths = []
        for sd in range(nrep):
            o = abm.run(T0=(T0, 0), classes=[dict(n=E, a_base=(a, a), a_max=(a, a), lic=0)], p=p0, L=L, Rc=Rc, K=3000.0, tend=900, dt=dt,
                        rec_every=rec, speed=speed, seed=500 + sd)
            trs.append(o["T"][:, 0]); ths.append(o["stats"]["arrested_frac"]); t = o["t"]
        trs = np.array(trs); ths = np.array(ths)
        k_abm, Tmid = slope(t, trs.mean(0))
        if not np.isfinite(k_abm): continue
        th = float(ths.mean())
        r = dict(E=E, T0=T0, nrep=nrep, dt=dt, Tmid=Tmid, k_abm=k_abm, theta=th, theta_sd=float(ths.std(ddof=1)),
                 k_theory=theory(ktK, Tmid, E, th), k_theory_ode=theory_ode(ktK, T0, E, th, t),
                 k_theory_malthus=theory(ktM, Tmid, E, th), k_theory_ode_malthus=theory_ode(ktM, T0, E, th, t))
        bs = []                                                                  # bootstrap over replicates
        for _ in range(NB):
            idx = rng.integers(0, nrep, nrep); kb, Tb = slope(t, trs[idx].mean(0))
            if np.isfinite(kb) and kb > 0: bs.append((kb, theory(ktK, Tb, E, float(ths[idx].mean()))))
        bs = np.array(bs)
        r["k_abm_ci"] = [float(np.percentile(bs[:, 0], 2.5)), float(np.percentile(bs[:, 0], 97.5))]
        rr = bs[:, 1] / bs[:, 0]; r["ratio"] = r["k_theory"] / k_abm; r["ratio_ci"] = [float(np.percentile(rr, 2.5)), float(np.percentile(rr, 97.5))]
        r["ratio_ode"] = r["k_theory_ode"] / k_abm; r["ratio_malthus"] = r["k_theory_malthus"] / k_abm
        r["mean_traj"] = trs.mean(0).tolist(); r["t"] = t.tolist()
        rows.append(r)
        print(f"E={E:4d} T0={T0:4d} Tmid={Tmid:6.1f} k_ABM={k_abm:.5f} [{r['k_abm_ci'][0]:.5f},{r['k_abm_ci'][1]:.5f}] theory(kappa)={r['k_theory']:.5f} ratio={r['ratio']:.2f} "
              f"[{r['ratio_ci'][0]:.2f},{r['ratio_ci'][1]:.2f}]  ODE ratio={r['ratio_ode']:.2f}  Malthus-table ratio={r['ratio_malthus']:.2f}  theta={th:.3f}", flush=True)
save_json(f"abm_killrate_v{int(speed)}" + ("" if dt == 1.0 else f"_dt{dt:g}") + ".json", rows)
