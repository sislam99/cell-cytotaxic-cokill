"""Calibrate the single spatial-amplification factor zeta on ONE ABM condition and predict E50 in the other four.
Pools the coarse sweeps (abm_Esweep.py) and the refinement runs (abm_Erefine.py, dt = 1).  Analysis choices, fixed here:
  * ABM E50: maximum-likelihood logistic regression of elimination (final size < 50 at 16 000 min) on ln E, with a
    95% profile-likelihood interval; the linear-interpolation estimator of the first version is kept for comparison;
  * theory threshold E_*: effector number at which the per-capita growth rate at T0 vanishes (the 50% point of the exact
    escape probability, eq. (esc), is computed as well and differs by < 0.5 effectors);
  * arrested fraction theta: the ABM value in the first 2000 min, interpolated to the ABM's own E50 (the same theta is
    used to calibrate zeta and to predict, so that the calibration condition is reproduced exactly);
  * zeta is calibrated on (beta, T0) = (0.03, 300); every other condition is out of sample.
Also reported: calibration on each condition in turn, the effect of the analysis variants, transition widths, horizon
sensitivity.   usage: python calibrate.py   ->  results/calibration.json"""
from common import *
from cokill import Params, stats
from cokill import population as pop
from scipy.optimize import brentq
from scipy import stats as sst
p = Params(); kt = killtable(p); L = 500.0; Area = L * L; Rc = 18.0; K = 1500.0; Tatt = p.T
conds = [(0.03, 300), (0.015, 300), (0.03, 500), (0.06, 300), (0.03, 150)]; REF = conds[0]
PUBLISHED_ZETA = 1.313
def load_pooled(a, T0):
    """E -> (k, n, theta*n) pooled over the coarse sweep and the refinement."""
    pool = {}
    d = load_json(f"abm_Esweep_a{a}_T{T0}.json")
    for r in d["rows"]:
        n = d["nrep"]; k = int(round(r["P_elim"] * n)); q = pool.setdefault(r["E"], [0, 0, 0.0]); q[0] += k; q[1] += n; q[2] += r["theta"] * n
    fn = f"abm_Erefine_a{a}_T{T0}_dt1.json"; stage2 = None
    if os.path.exists(os.path.join(RES, fn)):
        stage2 = load_json(fn)
        for r in stage2["rows"]:
            q = pool.setdefault(r["E"], [0, 0, 0.0]); q[0] += r["k16"]; q[1] += r["n"]; q[2] += r["theta"] * r["n"]
    E = np.array(sorted(pool)); k = np.array([pool[e][0] for e in E]); n = np.array([pool[e][1] for e in E]); th = np.array([pool[e][2] / pool[e][1] for e in E])
    return E, k, n, th, stage2
def Estar(T0, a, theta, zeta): return pop.E_critical(T0, a, Tatt, kt, p.r, K, Area, Rc, theta=theta, gain=zeta)
def p_elim(T0, a, theta, zeta, E): return 1 - pop.escape_probability_refined(T0, E, a, Tatt, kt, p.r, K, Area, Rc, theta=theta, gain=zeta)
def E_at(T0, a, theta, zeta, q, lo, hi): return brentq(lambda E: p_elim(T0, a, theta, zeta, E) - q, lo, hi, xtol=1e-3)
def fit_zeta(E50, theta): return brentq(lambda z: Estar(300, 0.03, theta, z) - E50, 0.5, 3.0, xtol=1e-6)
D = {}
for c in conds:
    E, k, n, th, st2 = load_pooled(*c); lg = stats.e50_logistic(E, k, n)
    D[c] = dict(E=E, k=k, n=n, th=th, st2=st2, logit=lg, interp=stats.e50_interpolated(E, k / n), width=stats.width_logistic(E, k, n))
    D[c]["theta_near"] = float(np.interp(lg["E50"], E, th))
def theta_rule(c, rule, e50):
    d = D[c]
    if rule == "all": return float(d["th"].mean())              # first version: unweighted mean over every tested E (calibration)
    if rule == "first6": return float(d["th"][:6].mean())       # first version: mean over the six smallest E (prediction)
    if rule == "near": return float(np.interp(e50, d["E"], d["th"]))
    if rule == "one": return 1.0
cal = {"conditions": [], "pooled_runs": {f"{c[0]}_{c[1]}": int(D[c]["n"].sum()) for c in conds}}
# ------------------------------------------------------------------ primary analysis
e50 = {c: D[c]["logit"]["E50"] for c in conds}; th = {c: D[c]["theta_near"] for c in conds}
zeta = fit_zeta(e50[REF], th[REF]); z_lo = fit_zeta(D[REF]["logit"]["hi"], th[REF]); z_hi = fit_zeta(D[REF]["logit"]["lo"], th[REF])
cal["gain"] = zeta; cal["gain_ci"] = [z_lo, z_hi]; cal["reference"] = dict(a=REF[0], T0=REF[1], E50_abm=e50[REF], E50_ci=[D[REF]["logit"]["lo"], D[REF]["logit"]["hi"]])
print(f"zeta = {zeta:.3f}  (95% interval from the calibration E50 alone: {z_lo:.3f}-{z_hi:.3f})", flush=True)
rng = np.random.default_rng(2024)
for c in conds:
    a, T0 = c; d = D[c]; lg = d["logit"]; t_c = th[c]
    Eg1 = Estar(T0, a, t_c, 1.0); Egc = Estar(T0, a, t_c, zeta); Egc_lo = Estar(T0, a, t_c, z_hi); Egc_hi = Estar(T0, a, t_c, z_lo)
    err = Egc / lg["E50"] - 1
    # interval for the error: E50 interval of the condition itself and zeta interval from the calibration condition
    err_lo = Egc_lo / lg["hi"] - 1; err_hi = Egc_hi / lg["lo"] - 1
    s50_1 = E_at(T0, a, t_c, 1.0, 0.5, 0.5 * Eg1, 1.5 * Eg1); s50_c = E_at(T0, a, t_c, zeta, 0.5, 0.5 * Egc, 1.5 * Egc)
    Ef = np.arange(max(2, int(0.6 * Egc)), int(1.45 * Eg1) + 1, 1.0)
    pc = [p_elim(T0, a, t_c, zeta, E) for E in Ef[::2]]; p1 = [p_elim(T0, a, t_c, 1.0, E) for E in Ef[::2]]
    wlo, whi = stats.wilson_ci(d["k"], d["n"])
    # transition widths E90/E10: ABM (logistic fit, parametric bootstrap interval) and theory (zeta calibrated)
    fit = stats.fit_logistic(d["E"], d["k"], d["n"]); pf = 1 / (1 + np.exp(-(fit["a"] + fit["b"] * (np.log(d["E"]) - fit["xm"]))))
    ws = []
    for _ in range(300):
        kb = rng.binomial(d["n"], pf)
        try: ws.append(stats.width_logistic(d["E"], kb, d["n"]))
        except Exception: pass
    w_th = E_at(T0, a, t_c, zeta, 0.9, 0.5 * Egc, 1.6 * Egc) / E_at(T0, a, t_c, zeta, 0.1, 0.5 * Egc, 1.6 * Egc)
    # lack of fit of the logistic model (deviance)
    pe = np.clip(pf, 1e-12, 1 - 1e-12); kk = d["k"].astype(float); nn = d["n"].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        dev = 2 * np.nansum(np.where(kk > 0, kk * np.log(kk / (nn * pe)), 0) + np.where(nn - kk > 0, (nn - kk) * np.log((nn - kk) / (nn * (1 - pe))), 0))
    row = dict(a=a, T0=T0, E50_abm=lg["E50"], E50_ci=[lg["lo"], lg["hi"]], E50_interp=d["interp"], slope=lg["slope"], theta=t_c, n_runs=int(d["n"].sum()),
               E_theory_g1=Eg1, E_theory_gcal=Egc, err_gcal=err, err_ci=[err_lo, err_hi], err_g1=Eg1 / lg["E50"] - 1,
               E50_theory_stoch_g1=s50_1, E50_theory_stoch_gcal=s50_c, out_of_sample=(c != REF), deviance=float(dev), dev_df=int(len(d["E"]) - 2),
               dev_p=float(1 - sst.chi2.cdf(dev, max(len(d["E"]) - 2, 1))),
               width_abm=d["width"], width_abm_ci=[float(np.percentile(ws, 2.5)), float(np.percentile(ws, 97.5))], width_theory=w_th,
               curve=dict(E=d["E"].tolist(), k=d["k"].tolist(), n=d["n"].tolist(), abm=(d["k"] / d["n"]).tolist(), abm_lo=wlo.tolist(), abm_hi=whi.tolist(),
                          E_fine=Ef[::2].tolist(), theory_g1=p1, theory_gcal=pc))
    cal["conditions"].append(row)
    print(f"beta={a} T0={T0}: ABM E50 {lg['E50']:.1f} [{lg['lo']:.1f},{lg['hi']:.1f}] (interp {d['interp']:.1f}) | theory g=1 {Eg1:.1f} | g={zeta:.3f}: {Egc:.1f} (err {100*err:+.1f}% [{100*err_lo:+.1f},{100*err_hi:+.1f}]) "
          f"| stochastic E50 {s50_c:.1f} | width ABM {d['width']:.2f} [{row['width_abm_ci'][0]:.2f},{row['width_abm_ci'][1]:.2f}] theory {w_th:.2f}", flush=True)
cal["max_diff_Estar_vs_E50th"] = max(abs(r["E_theory_gcal"] - r["E50_theory_stoch_gcal"]) for r in cal["conditions"])
# ------------------------------------------------------------------ calibration on each condition in turn
M = []; zs = []
for j in conds:
    zj = brentq(lambda z: Estar(j[1], j[0], th[j], z) - e50[j], 0.5, 3.0, xtol=1e-6); zs.append(zj)
    M.append([Estar(c[1], c[0], th[c], zj) / e50[c] - 1 for c in conds])
M = np.array(M); off = np.array([[M[i, j] for j in range(5) if j != i] for i in range(5)])
cal["loo"] = dict(zetas=zs, matrix=M.tolist(), mean_abs_offdiag=float(np.mean(np.abs(off))), max_abs_offdiag=float(np.max(np.abs(off))),
                  mean_abs_by_calibration=[float(np.mean(np.abs(off[i]))) for i in range(5)])
zall = fit_zeta  # least squares in log E over all five conditions
from scipy.optimize import minimize_scalar
fz = lambda z: sum(np.log(Estar(c[1], c[0], th[c], z) / e50[c]) ** 2 for c in conds)
zg = minimize_scalar(fz, bounds=(0.8, 2.0), method="bounded").x
cal["pooled_fit"] = dict(zeta=zg, errors=[Estar(c[1], c[0], th[c], zg) / e50[c] - 1 for c in conds])
print("calibration on each condition:", np.round(zs, 3), " mean |err| (other four) %.1f%%, max %.1f%%" % (100 * cal["loo"]["mean_abs_offdiag"], 100 * cal["loo"]["max_abs_offdiag"]))
print("global least-squares zeta %.3f, errors" % zg, np.round(100 * np.array(cal["pooled_fit"]["errors"]), 1), flush=True)
# ------------------------------------------------------------------ analysis variants (estimator x theta rule), zeta recalibrated each time
var = []
for est in ["interp", "logit"]:
    E50v = {c: (D[c]["interp"] if est == "interp" else D[c]["logit"]["E50"]) for c in conds}
    for rule in ["all", "first6", "near", "one"]:
        tv = {c: theta_rule(c, rule, E50v[c]) for c in conds}
        zv = brentq(lambda z: Estar(300, 0.03, tv[REF], z) - E50v[REF], 0.5, 3.0, xtol=1e-6)
        errs = [Estar(c[1], c[0], tv[c], zv) / E50v[c] - 1 for c in conds[1:]]
        var.append(dict(estimator=est, theta_rule=rule, zeta=zv, errors=errs, mean_abs=float(np.mean(np.abs(errs))), max_abs=float(np.max(np.abs(errs)))))
cal["variants"] = var
cal["published"] = dict(zeta=PUBLISHED_ZETA, errors=[-0.068, -0.021, 0.021, -0.028], note="first version: zeta fitted with unweighted mean theta over all E, predictions with mean over six smallest E")
print("variants: max|err| %.1f-%.1f%%, mean|err| %.1f-%.1f%%" % (100 * min(v["max_abs"] for v in var), 100 * max(v["max_abs"] for v in var), 100 * min(v["mean_abs"] for v in var), 100 * max(v["mean_abs"] for v in var)), flush=True)
# ------------------------------------------------------------------ horizon (refinement runs only: same runs read at several times)
hz = {}
for c in conds:
    st2 = D[c]["st2"]
    if not st2 or 24000 not in st2["horizons"]: continue
    hs = st2["horizons"]; E = np.array([r["E"] for r in st2["rows"]]); n = np.array([r["n"] for r in st2["rows"]])
    kh = {h: np.array([sum(v < 50 for v in r["sizes"][str(h)]) for r in st2["rows"]]) for h in hs}
    e50h = {h: stats.e50_logistic(E, kh[h], n)["E50"] for h in hs}
    undec = sum(int(sum(1 for v in r["sizes"]["16000"] if 50 <= v < 900)) for r in st2["rows"])           # not yet decided at 16 000 min
    late = sum(int(sum(1 for v16, v24 in zip(r["sizes"]["16000"], r["sizes"]["24000"]) if v16 >= 50 and v24 < 50)) for r in st2["rows"])
    back = sum(int(sum(1 for v16, v24 in zip(r["sizes"]["16000"], r["sizes"]["24000"]) if v16 < 50 and v24 >= 50)) for r in st2["rows"])
    hz[f"{c[0]}_{c[1]}"] = dict(horizons=hs, E50_by_horizon={str(h): e50h[h] for h in hs}, k_by_horizon={str(h): kh[h].tolist() for h in hs}, E=E.tolist(), n=n.tolist(),
                                undecided_at_16000=undec, eliminated_between_16000_and_24000=late, regrown=back, runs=int(n.sum()))
    print(f"horizon {c}: E50 by horizon", {h: round(e50h[h], 1) for h in hs}, "| undecided at 16000:", undec, " late eliminations:", late, " regrown:", back, flush=True)
cal["horizon"] = hz
# ------------------------------------------------------------------ calibration repeated at each observation horizon (refinement runs only, so the 16 000 and 24 000 min analyses use the same runs)
hc = {}
for h in (16000, 24000):
    e50h = {}; thh = {}; okc = True
    for c in conds:
        st2 = D[c]["st2"]
        if not st2 or h not in st2["horizons"]: okc = False; break
        E = np.array([r["E"] for r in st2["rows"]]); n = np.array([r["n"] for r in st2["rows"]]); k = np.array([sum(v < 50 for v in r["sizes"][str(h)]) for r in st2["rows"]])
        lg = stats.e50_logistic(E, k, n); e50h[c] = lg; thh[c] = float(np.interp(lg["E50"], E, [r["theta"] for r in st2["rows"]]))
    if not okc: continue
    zh = brentq(lambda z: Estar(300, 0.03, thh[REF], z) - e50h[REF]["E50"], 0.5, 3.0, xtol=1e-6)
    rowsh = []
    for c in conds:
        Et = Estar(c[1], c[0], thh[c], zh); lg = e50h[c]
        rowsh.append(dict(a=c[0], T0=c[1], E50_abm=lg["E50"], E50_ci=[lg["lo"], lg["hi"]], E_theory=Et, err=Et / lg["E50"] - 1, theta=thh[c]))
    held = [r["err"] for r in rowsh[1:]]
    hc[str(h)] = dict(zeta=zh, rows=rowsh, mean_abs=float(np.mean(np.abs(held))), max_abs=float(np.max(np.abs(held))))
    print(f"horizon {h} (refinement runs only): zeta={zh:.3f}; errors", [f"{100*e:+.1f}%" for e in held], f"mean|err| {100*hc[str(h)]['mean_abs']:.1f}%  max {100*hc[str(h)]['max_abs']:.1f}%", flush=True)
cal["horizon_cal"] = hc
save_json("calibration.json", cal)
