"""Additional analyses from the agent-based model (stored runs; see README for the commands that regenerate them).
Writes results/abm.json: kill-rate closure, effector thresholds, time-step dependence, cytokine-licensing window."""
from common import *
t0 = time.time()
kr = load_json("abm_killrate_v10.json", CACHE); cal = load_json("calibration.json", CACHE)
dta = load_json("dt_analysis.json", CACHE); bl = load_json("exp4_blockade.json", CACHE)
out = {}
out["killrate"] = [dict(E=r["E"], T0=r["T0"], Tmid=r["Tmid"], E_over_T=r["E"] / r["Tmid"], ratio=r["ratio"], ratio_ci=r["ratio_ci"],
                        theta=r["theta"], k_abm=r["k_abm"], k_theory=r["k_theory"]) for r in kr]
rat = np.array([r["ratio"] for r in kr]); Ev = np.array([r["E"] for r in kr])
out["killrate_summary"] = dict(n=len(kr), within12=int(np.sum(np.abs(rat - 1) <= 0.12)), within29=int(np.sum(np.abs(rat - 1) <= 0.29)),
                               E_le_100_max_dev=float(np.max(np.abs(rat[Ev <= 100] - 1))), E200_range=[float(rat[Ev == 200].min()), float(rat[Ev == 200].max())])
conds = []
for c in cal["conditions"]:
    conds.append({k: c[k] for k in ("a", "T0", "E50_abm", "E50_ci", "E_theory_g1", "err_g1", "E_theory_gcal", "err_gcal", "out_of_sample")})
out["thresholds_dt1"] = conds; out["zeta"] = cal["gain"]; out["zeta_ci"] = cal["gain_ci"]
trend = dta["trend"]; ser = []
for t in trend:
    dtk = str(int(t["dt"])) if float(t["dt"]).is_integer() else str(t["dt"])
    cd = dta["dts"][dtk]["conditions"]
    ser.append(dict(dt=t["dt"], E50=t["E50"], ci=cd["ref"]["ci"], zeta=t["zeta"], over_g1={k: v["over_g1"] for k, v in cd.items()}))
out["dt_series"] = ser; out["E_theory_ref"] = dta["dts"]["1"]["conditions"]["ref"]["E_theory_g1"]
out["licensing"] = dict(design=bl["design"], n_scanned=bl["n_scanned"], n_interior=bl["n_interior_window"],
                        f=[r["f"] for r in bl["abm"]], P=[r["P_elim"] for r in bl["abm"]], lo=[r["lo"] for r in bl["abm"]], hi=[r["hi"] for r in bl["abm"]],
                        margin=[r["margin_theory"] for r in bl["abm"]], nrep=bl["nrep"], theory_f=bl["theory_margin"]["f"], theory_margin=bl["theory_margin"]["margin"])
save_json("abm.json", out)
print(out["killrate_summary"]); print("thresholds err_g1:", [round(c["err_g1"], 3) for c in conds], "err_gcal:", [round(c["err_gcal"], 3) for c in conds])
print("dt series:", [(s["dt"], round(s["E50"], 1), {k: round(v, 3) for k, v in s["over_g1"].items()}) for s in ser]); print("E_theory_ref", out["E_theory_ref"])
print("licensing f:", out["licensing"]["f"], "P:", [round(x, 2) for x in out["licensing"]["P"]])
