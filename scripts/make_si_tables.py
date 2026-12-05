"""Write output/si_tables.tex (Tables S2 and S3) from results/."""
from common import *
thr = load_json("threshold.json"); abm = load_json("abm.json"); e2 = load_json("exp2.json", CACHE); xb = load_json("exp2b_extinction.json", CACHE)
L = []
def sci(x):
    m, e = f"{x:.2e}".split("e"); return f"${float(m):.2f}\\times10^{{{int(e)}}}$"
def row(*c): return " & ".join(str(x) for x in c) + r"\\"
# Table S2: convergence and verification
t = [r"\newcommand{\tableconv}{\begin{tabular}{@{}lccc@{}}\toprule", row(r"Grid step $\Delta D$", "0.5", "0.25", "0.125") + r"\midrule"]
t.append(row(r"$\Lambda^*$, set P (min$^{-1}$)", *[f"{r['P']['Lstar']:.5f}" for r in thr["convergence"]]))
t.append(row(r"$\Lambda^*$, set W (min$^{-1}$)", *[f"{r['W']['Lstar']:.5f}" for r in thr["convergence"]]))
t.append(row(r"$q_1$, set P (\%)", *[f"{100*r['P']['q1']:.3f}" for r in thr["convergence"]]))
t.append(row(r"$D_{1/2}$, set W, calibrated to $q_1=5\%$", *[f"{r['W']['dh']:.2f}" for r in thr["convergence"]]))
t.append(r"\bottomrule\end{tabular}}")
t.append(r"\newcommand{\tablemalthus}{\begin{tabular}{@{}lccc@{}}\toprule" + "\n" + row(r"Load $\Lambda$ (min$^{-1}$)", r"$\lambda$ theory (min$^{-1}$)", r"$\lambda$ simulation, $\Delta t\to0$", "difference") + r"\midrule")
for r in e2["malthus"]: t.append(row(f"{r['Lam']:g}", sci(r["theory"]), sci(r["richardson"]), sci(abs(r["theory"]-r["richardson"]))))
t.append(r"\bottomrule\end{tabular}}")
t.append(r"\newcommand{\tablelineage}{\begin{tabular}{@{}lcc@{}}\toprule" + "\n" + row(r"Load $\Lambda$ (min$^{-1}$)", "lineage survival, simulation (500 lineages)", "exact") + r"\midrule")
for r in xb["sims"]: t.append(row(f"{r['Lam']:g}", f"{r['survive']:.3f} $\\pm$ {r['se']:.3f}", f"{r['theory']:.3f}"))
t.append(r"\bottomrule\end{tabular}}")
# Table S3: agent-based kill-rate closure and thresholds
t.append(r"\newcommand{\tableabmkill}{\begin{tabular}{@{}rrrrc@{}}\toprule" + "\n" + row("$E$", "$T_0$", r"$T_{\mathrm{mid}}$", r"$E/T_{\mathrm{mid}}$", r"closure / simulation [95\% CI]") + r"\midrule")
for r in abm["killrate"]: t.append(row(r["E"], r["T0"], f"{r['Tmid']:.0f}", f"{r['E_over_T']:.2f}", f"{r['ratio']:.2f} [{r['ratio_ci'][0]:.2f}, {r['ratio_ci'][1]:.2f}]"))
t.append(r"\bottomrule\end{tabular}}")
t.append(r"\newcommand{\tableabmthr}{\begin{tabular}{@{}rrcccc@{}}\toprule" + "\n" + row(r"$\beta$", "$T_0$", r"$E_{50}$ simulation [95\% CI]", r"theory $\zeta=1$", r"error", r"error, $\zeta=" + f"{abm['zeta']:.2f}$") + r"\midrule")
for c in abm["thresholds_dt1"]:
    cal = r"(calibration)" if not c["out_of_sample"] else f"{100*c['err_gcal']:+.0f}\\%"
    t.append(row(f"{c['a']:g}", c["T0"], f"{c['E50_abm']:.1f} [{c['E50_ci'][0]:.1f}, {c['E50_ci'][1]:.1f}]", f"{c['E_theory_g1']:.1f}", f"{100*c['err_g1']:+.0f}\\%", cal))
t.append(r"\bottomrule\end{tabular}}")
open(os.path.join(OUTDIR, "si_tables.tex"), "w").write("\n".join(t) + "\n"); print("si tables written")
