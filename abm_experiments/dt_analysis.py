"""Time-step sensitivity of the ABM thresholds and of the calibrated spatial factor (no extrapolation to dt -> 0: the thresholds are not linear in dt).
For each time step dt in {1, 0.5, 0.25} min the refinement runs (same protocol: 16 000-min outcome, logistic E50) give the
reference threshold E50 and, with the arrested fraction at that E50, the amplification zeta calibrated on the reference
condition.  Where the other conditions were also run at dt (0.06,300 and 0.03,150) the held-out error of the theory is
recomputed with the zeta of the same dt.  A linear extrapolation in dt gives the value at dt -> 0.
usage: python dt_analysis.py -> results/dt_analysis.json"""
from common import *
from cokill import Params, stats
from cokill import population as pop
from scipy.optimize import brentq
p = Params(); kt = killtable(p); L = 500.0; Area = L * L; Rc = 18.0; K = 1500.0; Tatt = p.T
CONDS = {"ref": (0.03, 300), "high": (0.06, 300), "small": (0.03, 150), "low": (0.015, 300), "big": (0.03, 500)}
def load(a, T0, dt):
    fn = f"abm_Erefine_a{a}_T{T0}_dt{dt:g}.json"; return load_json(fn) if os.path.exists(os.path.join(RES, fn)) else None
def e50(d, h="16000"):
    rows = d["rows"]; E = np.array([r["E"] for r in rows]); n = np.array([r["n"] for r in rows]); k = np.array([sum(v < 50 for v in r["sizes"][h]) for r in rows]); th = np.array([r["theta"] for r in rows])
    lg = stats.e50_logistic(E, k, n); return lg, float(np.interp(lg["E50"], E, th)), dict(E=E.tolist(), k=k.tolist(), n=n.tolist())
Estar = lambda T0, a, th, z: pop.E_critical(T0, a, Tatt, kt, p.r, K, Area, Rc, theta=th, gain=z)
out = {"dts": {}}
for dt in (1.0, 0.5, 0.25, 0.125):
    res = {}
    for nm, (a, T0) in CONDS.items():
        d = load(a, T0, dt)
        if d is None: continue
        lg, th, raw = e50(d); res[nm] = dict(a=a, T0=T0, E50=lg["E50"], ci=[lg["lo"], lg["hi"]], theta=th, raw=raw, nruns=int(sum(raw["n"])), one_sided=bool(not np.isfinite(lg["lo"]) or not np.isfinite(lg["hi"])))
    if "ref" not in res: continue
    z = brentq(lambda z_: Estar(300, 0.03, res["ref"]["theta"], z_) - res["ref"]["E50"], 0.5, 3.0, xtol=1e-6)
    for nm in res:
        if nm == "ref": continue
        r = res[nm]; r["E_theory"] = Estar(r["T0"], r["a"], r["theta"], z); r["err"] = r["E_theory"] / r["E50"] - 1; r["over_g1"] = Estar(r["T0"], r["a"], r["theta"], 1.0) / r["E50"] - 1
    res["ref"]["E_theory_g1"] = Estar(300, 0.03, res["ref"]["theta"], 1.0); res["ref"]["over_g1"] = res["ref"]["E_theory_g1"] / res["ref"]["E50"] - 1
    out["dts"][f"{dt:g}"] = dict(zeta=z, conditions=res)
    print(f"dt={dt:g}: ref E50 {res['ref']['E50']:.1f} {res['ref']['ci']} zeta={z:.3f}", {k: (round(100 * v['err'], 1)) for k, v in res.items() if 'err' in v}, flush=True)
# no extrapolation: the thresholds are not linear in dt, so only the measured values are reported
out["trend"] = [dict(dt=float(k), E50=v["conditions"]["ref"]["E50"], zeta=v["zeta"], over_g1=v["conditions"]["ref"]["over_g1"]) for k, v in sorted(out["dts"].items(), key=lambda kv: -float(kv[0]))]
out["monotone"] = bool(all(a["E50"] < b["E50"] for a, b in zip(out["trend"][:-1], out["trend"][1:])))
print("trend (dt, E50, zeta, overestimate at zeta=1):", [(t["dt"], round(t["E50"], 1), round(t["zeta"], 3), round(100 * t["over_g1"], 1)) for t in out["trend"]], "monotone:", out["monotone"])
save_json("dt_analysis.json", out)
