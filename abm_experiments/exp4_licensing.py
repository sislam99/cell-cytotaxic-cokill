"""E4: cytokine licensing and checkpoint blockade.
 (A) accuracy of the closed-form optimum f* (Corollary 1) on random sink-dominated parameter draws;
 (B) THEORY-GUIDED DESIGN: scan 192 compositions with the mean-field theory and keep the one that maximises the smallest of
     (best interior margin, -margin at f=0, -margin at f=1).  This is a deliberately favourable scenario for the effect
     under test; the full scan is saved so that the selection can be audited, and exp10 tests random compositions;
 (C) ABM test of the design with pooled-cytokine licensing; elimination probabilities are given with Wilson intervals.
zeta is read from results/calibration.json.   usage: python exp4_licensing.py [nrep=30] [dt=1.0]"""
from common import *
from cokill import Params, abm, licensing, stats
from cokill import population as pop
nrep = int(sys.argv[1]) if len(sys.argv) > 1 else 30; dt = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
p = Params(); kt = killtable(p); L = 500.0; Area = L * L; Rc = 18.0; K = 1500.0; Tatt = p.T; T0 = 300
gain = load_json("calibration.json")["gain"]; out = {"gain": gain, "dt": dt, "nrep": nrep}
tag = "" if dt == 1.0 else f"_dt{dt:g}"
def classes(H0, L0, g, f):
    H = int(round((1 - f) * H0)); Lk = L0 + int(round(f * H0))
    return [dict(n=H, a_base=(0, 0), a_max=(0, 0), lic=0, S=1.0), dict(n=Lk, a_base=(0, 3.33e-4), a_max=(0, 0.1), lic=1, S=0.1), dict(n=g, a_base=(0, 0), a_max=(0, 0), lic=0, S=0.1)]
if dt == 1.0:
    # ---- (A) closed-form f* vs numerical optimum on random sink-dominated draws
    rng = np.random.default_rng(0); err = []
    for _ in range(400):
        H0 = rng.uniform(40, 150); L0 = rng.uniform(5, 40); g = rng.uniform(0, 60); sM = rng.uniform(0, 30); UC = rng.uniform(1500, 8000) * (H0 / 60.0)
        fn, mx, q1 = licensing.f_star_numeric(H0, L0, g, sM, UC); fa = licensing.f_star_analytic(H0, L0, g, sM); S0 = H0 + 0.1 * L0 + 0.1 * g + sM
        if S0 / (S0 + UC) < 0.03 and 0 < fa < 1: err.append(abs(fa - fn))
    out["fstar_validity"] = dict(n=len(err), median_abs_err=float(np.median(err)), p90_abs_err=float(np.percentile(err, 90)))
    print("closed-form f* vs numeric:", out["fstar_validity"], flush=True)
    # ---- (B) theory-guided design: keep the full scan
    fgrid = np.linspace(0, 1, 6); scan = []; best = None
    for H0 in [60, 90, 120, 150]:
        for L0 in [10, 20, 40]:
            for g in [20, 40]:
                for sM in [5, 15]:
                    for C0 in [600, 1200, 2400, 4800]:
                        m = np.array([pop.blockade_margin(f, T0, H0, L0, g, sM, C0, Tatt, kt, p.r, K, Area, Rc, gain=gain) for f in fgrid])
                        score = min(m[1:-1].max(), -m[0], -m[-1]); scan.append(dict(H0=H0, L0=L0, g=g, sM=sM, C0=C0, margins=m.tolist(), score=float(score)))
                        if best is None or score > best[0]: best = (score, dict(H0=H0, L0=L0, g=g, sM=sM, C0=C0), m)
    out["scan"] = scan; out["n_scanned"] = len(scan); out["n_interior_window"] = int(sum(s["score"] > 0 for s in scan))
    out["design"] = best[1]; out["theory_margin"] = dict(f=fgrid.tolist(), margin=best[2].tolist())
    print(f"scanned {len(scan)} compositions; {out['n_interior_window']} give an interior window in the theory; design:", best[1], np.round(best[2], 6), flush=True)
else:
    out["design"] = load_json("exp4_blockade.json")["design"]
des = out["design"]
# ---- (C) ABM
fs = [0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0]; rows = []
for i, f in enumerate(fs):
    cls = classes(des["H0"], des["L0"], des["g"], f); fin = []; Pm = []; th = []
    for sd in range(nrep):
        o = abm.run(T0=(0, T0), classes=cls, p=p, L=L, Rc=Rc, K=K, tend=16000, dt=dt, rec_every=int(round(50 / dt)), speed=10.0, mode=1, KP=0.1, C0=des["C0"], sM=des["sM"], U=(0.0, 1.0), seed=200000 + 1009 * i + sd)
        fin.append(o["final"]); Pm.append(o["stats"]["P_mean"]); c = o["cum"]; t = o["t"]; i2 = int(np.argmin(abs(t - 2000)))
        nE = sum(k_["n"] for k_ in cls); th.append((c[i2, 2] - c[0, 2]) / ((2000.0 / dt) * nE))
    k = int(sum(v < 50 for v in fin)); lo, hi = stats.wilson_ci(k, nrep)
    S = (1 - f) * des["H0"] + 0.1 * (des["L0"] + f * des["H0"]) + 0.1 * des["g"] + des["sM"]
    mg = pop.blockade_margin(f, T0, des["H0"], des["L0"], des["g"], des["sM"], des["C0"], Tatt, kt, p.r, K, Area, Rc, gain=gain)
    mg_meas = pop.blockade_margin(f, T0, des["H0"], des["L0"], des["g"], des["sM"], des["C0"], Tatt, kt, p.r, K, Area, Rc, gain=gain, theta=float(np.mean(th)))
    rows.append(dict(f=f, k=k, n=nrep, P_elim=k / nrep, lo=float(lo), hi=float(hi), P_pool_mean=float(np.mean(Pm)), P_pool_T0=S / (S + T0 + des["C0"]), theta=float(np.mean(th)),
                     margin_theory=mg, margin_theory_measured_theta=mg_meas, finals=fin))
    print(f"dt={dt} f={f:.2f}: ABM P(elim)={k}/{nrep}={k/nrep:.2f} [{float(lo):.2f},{float(hi):.2f}]  theta={np.mean(th):.3f}  mean P={np.mean(Pm):.3f}  theory margin={mg:+.6f}", flush=True)
out["abm"] = rows
save_json(f"exp4_blockade{tag}.json", out)
