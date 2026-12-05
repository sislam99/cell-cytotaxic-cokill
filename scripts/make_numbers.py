"""Write every number quoted in the text as a LaTeX macro (output/numbers.tex) from results/.  Names contain letters only."""
from common import *
thr = load_json("threshold.json"); cell = load_json("cell.json"); tip = load_json("tipping.json"); abm = load_json("abm.json"); bs = load_json("band_summary.json")
band = [s for s in load_json("band_samples.json") if not s.get("skipped")]
M = {}
def put(name, val, fmt="{:.3g}"):
    v = fmt.format(val) if not isinstance(val, str) else val
    M[name] = v.replace("-", "$-$") if v.startswith("-") else v
c = thr["core"]
for k in ("P", "W"):
    K = k
    put(f"Lstar{K}", c[k]["Lstar"], "{:.4f}"); put(f"nbar{K}", c[k]["nbar"], "{:.2f}"); put(f"nbarprec{K}", c[k]["nbar"], "{:.3f}")
    put(f"hitsperrepair{K}", c[k]["hits_per_repair"], "{:.2f}"); put(f"meandfrac{K}", 100 * c[k]["meanD_frac"], "{:.0f}")
    put(f"annealedratio{K}", c[k]["annealed_over_kM"], "{:.1f}"); put(f"killorder{K}", c[k]["order"], "{:.1f}")
    put(f"qone{K}", 100 * c[k]["q1"], "{:.2f}"); put(f"nbarMA{K}", c[k]["nbar_massaction"], "{:.2f}"); put(f"MAfactor{K}", c[k]["nbar_massaction"] / c[k]["nbar"], "{:.1f}")
    put(f"chi{K}", c[k]["chi"], "{:.2f}"); put(f"nu{K}", c[k]["nu"], "{:.2f}"); put(f"dh{K}", c[k]["dh"], "{:.0f}"); put(f"rho{K}", c[k]["rho"], "{:.4f}")
    put(f"tau{K}", c[k]["tau"], "{:.1f}"); put(f"bb{K}", c[k]["b"], "{:.2e}"); put(f"Lmd{K}", c[k]["chi"] / c[k]["tau"], "{:.4f}"); put(f"hitsthr{K}", c[k]["hits_to_threshold"], "{:.1f}")
    put(f"LstarMA{K}", c[k]["Lstar_massaction"], "{:.3f}"); put(f"ETinvP" if False else f"ETinv{K}", 1.0 / c[k]["nbar"], "{:.1f}")
put("dblW", np.log(2) / c["W"]["b"] / 60, "{:.0f}")
r = cell["cumulant_ratio_curve"]
for k in ("P", "W"):
    for n in (2, 3, 4): put(f"cumratio{k}{'abc'[n-2]}", r[k][n - 1], "{:.2f}")
cv = thr["convergence"]; put("convPone", cv[0]["P"]["Lstar"], "{:.5f}"); put("convPtwo", cv[1]["P"]["Lstar"], "{:.5f}"); put("convPthree", cv[2]["P"]["Lstar"], "{:.5f}")
put("convWone", cv[0]["W"]["Lstar"], "{:.5f}"); put("convWtwo", cv[1]["W"]["Lstar"], "{:.5f}"); put("convWthree", cv[2]["W"]["Lstar"], "{:.5f}")
put("convPdiff", 100 * abs(cv[2]["P"]["Lstar"] / cv[1]["P"]["Lstar"] - 1), "{:.1f}"); put("convWdiff", 100 * abs(cv[2]["W"]["Lstar"] / cv[1]["W"]["Lstar"] - 1), "{:.1f}")
# n*(q1) slope for the central repair half-life
nq = thr["nbar_vs_q1"]; q = np.array(nq["q1"]); y = np.array(nq["curves"]["56.7"], float); sl = np.polyfit(np.log(q), np.log(y), 1)[0]
put("slopeq", -sl, "{:.2f}"); put("nbarlowq", y[0], "{:.2f}"); put("nbarhighq", y[-1], "{:.2f}"); put("qlow", 100 * q[0], "{:.1f}"); put("qhigh", 100 * q[-1], "{:.0f}")
put("nbarcurvemin", min(min(v for v in cv_ if v is not None) for cv_ in nq["curves"].values()), "{:.2f}"); put("nbarcurvemax", max(max(v for v in cv_ if v is not None) for cv_ in nq["curves"].values()), "{:.2f}")
ma_lo = (nq["b"] - nq["a0"]) * nq["massaction_tau"] / q[0]; ma_hi = (nq["b"] - nq["a0"]) * nq["massaction_tau"] / q[-1]; put("MAcurvehigh", ma_lo, "{:.1f}"); put("MAcurvelow", ma_hi, "{:.2f}")
st = {(d["q1"], str(d["h"])): d["nbar"] for d in thr["steepness_fixed_q1"]}
put("steepfivehfour", st[(0.05, "4")], "{:.2f}"); put("steepfivestep", st[(0.05, "step")], "{:.2f}"); put("steepfivehtwo", st[(0.05, "2")], "{:.2f}")
put("steeplowhfour", st[(0.0075, "4")], "{:.2f}"); put("steeplowstep", st[(0.0075, "step")], "{:.2f}")
put("bandmedian", bs["nbar_median"], "{:.2f}"); put("bandlo", bs["nbar_p05"], "{:.2f}"); put("bandhi", bs["nbar_p95"], "{:.2f}"); put("bandmin", bs["nbar_min"], "{:.2f}"); put("bandmax", bs["nbar_max"], "{:.2f}")
put("bandMAmedian", bs["massaction_median"], "{:.1f}"); put("bandratio", bs["ratio_median"], "{:.1f}"); put("bandn", bs["n"], "{:d}")
put("ETlo", 1.0 / bs["nbar_p95"], "{:.1f}"); put("EThi", 1.0 / bs["nbar_p05"], "{:.1f}"); put("ETmed", 1.0 / bs["nbar_median"], "{:.1f}")
for nm, key in (("sprhoq", "q1"), ("sprh", "h"), ("sprdbl", "doubling_h"), ("sprcontact", "contact_median"), ("sprhalf", "half_life")): put(nm, bs["spearman"][key], "{:+.2f}")
# fraction of draws whose critical ratio exceeds 1:16 and 1:2
nb = np.array([s["nbar"] for s in band]); put("fracabove", 100 * np.mean(nb > 1 / 16), "{:.0f}"); put("fracbelowhalf", 100 * np.mean(nb < 0.5), "{:.0f}")
# tipping
for k in ("W", "P"):
    t = tip[k]; su = t["s_u"]; put(f"timescale{k}", 1 / su["0.1"], "{:.0f}"); put(f"timescalelo{k}", 1 / su["0.0"], "{:.0f}"); put(f"timescalehi{k}", 1 / su["0.5"], "{:.0f}")
    cl = dict(zip(np.round(t["clear"]["f"], 3), t["clear"]["t99_h"]))
    put(f"clearone{k}", cl[1.01], "{:.0f}"); put(f"clearfive{k}", cl[1.05], "{:.0f}"); put(f"cleartwo{k}", cl[2.5], "{:.0f}"); put(f"clearzero{k}", cl[1.002], "{:.0f}")
    put(f"Ecex{k}", t["Ec"], "{:.1f}")
fsr = tip["W"]["finite_size"]["rows"]; put("widthsmall", fsr[0]["width"], "{:.2f}"); put("widthbig", fsr[-1]["width"], "{:.3f}"); put("Tcsmall", fsr[0]["Tc"], "{:d}"); put("Tcbig", fsr[-1]["Tc"], "{:d}")
ex = np.polyfit(np.log([r_["Tc"] for r_ in fsr]), np.log([r_["width"] for r_ in fsr]), 1)[0]; put("fsexponent", -ex, "{:.2f}")
put("gaussdev", 100 * max(abs(r_["width"] / (2.563 * r_["sigma"]) - 1) for k in ("W", "P") for r_ in tip[k]["finite_size"]["rows"]), "{:.1f}")
asy = tip["W"]["assay"]
for T0, v in asy.items():
    Pe = np.array(v["P_elim"]); Ex = np.array(v["E_over_Ec"]); w = float(np.interp(0.9, Pe, Ex) - np.interp(0.1, Pe, Ex)); put("assaywidth" + {"30": "thirty", "100": "hundred", "300": "threehundred", "1000": "thousand"}[T0], 100 * w, "{:.0f}")
cvl = tip["W"]["chain_vs_lineage"]; put("chaindev", 100 * max(abs(x["surv_chain"] - x["surv_exact"]) for k in ("W", "P") for x in tip[k]["chain_vs_lineage"]), "{:.1f}")
# ABM
ks = abm["killrate_summary"]; put("abmwithintwelve", ks["within12"], "{:d}"); put("abmEmaxdev", 100 * ks["E_le_100_max_dev"], "{:.0f}")
put("abmElo", 100 * (ks["E200_range"][0] - 1), "{:.0f}"); put("abmEhi", 100 * (ks["E200_range"][1] - 1), "{:.0f}")
th = abm["thresholds_dt1"]; put("abmoverlo", 100 * min(x["err_g1"] for x in th), "{:.0f}"); put("abmoverhi", 100 * max(x["err_g1"] for x in th), "{:.0f}")
put("abmcallo", 100 * min(x["err_gcal"] for x in th), "{:.0f}"); put("abmcalhi", 100 * max(x["err_gcal"] for x in th), "{:.0f}"); put("abmzeta", abm["zeta"], "{:.2f}")
ds = abm["dt_series"]; put("abmEone", ds[0]["E50"], "{:.1f}"); put("abmEfine", ds[-1]["E50"], "{:.1f}"); put("abmEtheory", abm["E_theory_ref"], "{:.1f}"); put("abmfinedev", 100 * abs(ds[-1]["E50"] / abm["E_theory_ref"] - 1), "{:.1f}")
put("abmoverquarter", 100 * ds[2]["over_g1"]["high"], "{:.0f}")
L = abm["licensing"]; put("licinterior", L["n_interior"], "{:d}"); put("licscanned", L["n_scanned"], "{:d}")

# closed-form quantities quoted in the text (set P)
pp = c["P"]; chiP = pp["chi"]; tst = -np.log(1 - chiP) / pp["rho"]
put("tstar", tst, "{:.0f}"); put("pstar", 100 * np.exp(-tst / pp["tau"]), "{:.1f}"); put("chidouble", 2 * chiP, "{:.1f}")
for n_, nm in ((2, "b"), (3, "c"), (4, "d")): put("cumover" + nm, 100 * (1.0 / r["P"][n_ - 1] - 1), "{:.0f}")
put("halfrepair", 100 * (1 - 2 ** (-c["W"]["order"] * 0 - 0.79)), "{:.0f}")           # lowering rho by half lowers nbar* by 1 - 2^-0.79
put("hardrelax", 1 / pp["rho"] / 60, "{:.1f}")
put("lethalratioW", 0.05 / c["P"]["q1"], "{:.1f}")
for k_ in ("P", "W"):
    n_ = c[k_]["nbar"]; put(f"ptwo{k_}", 100 * (1 - np.exp(-n_) * (1 + n_)), "{:.1f}"); put(f"gap{k_}", 1.0 / c[k_]["Lstar"], "{:.0f}")
open(os.path.join(OUTDIR, "numbers.tex"), "w").write("% generated by scripts/make_numbers.py -- do not edit\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items()))
save_json("numbers.json", M); print(len(M), "macros written")
