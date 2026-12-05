"""Cell-level results: exact damage statistics, kill laws, cooperativity.  Writes results/cell.json and results/killlaws_{P,W}.npz"""
from common import *
from cokill import theory as th, pdmp, exact_mc, engset, branching
from cokill.closure import GrowthCurve
from cokill import calib
from scipy.stats import kstat
t0 = time.time(); P = sets(); out = {}
# (a) exact cumulants vs Monte Carlo and the jump-limit (Gamma) law, parameter set P
rows = []
for Lam in (0.01, 0.03, 0.06):
    D = exact_mc.stationary_damage(Lam, P["P"], N=6000, tmax=3000, seed=1)
    for n in (1, 2, 3, 4):
        rows.append(dict(Lam=Lam, n=n, exact=th.cumulant(n, Lam, P["P"]), gamma=th.cumulant_gamma(n, Lam, P["P"]), mc=float(kstat(D, n))))
out["cumulants"] = rows
out["cumulant_ratio_curve"] = {k: [float(th.cumulant(n, 0.03, P[k]) / th.cumulant_gamma(n, 0.03, P[k])) for n in range(1, 9)] for k in P}
print("cumulants", round(time.time() - t0), flush=True)
# (b) kill laws on a load grid, both sets
Lg = np.geomspace(1e-3, 0.4, 34)
for k, p in P.items():
    curve = GrowthCurve.build(p, Lmin=5e-4, Lmax=0.8, n=56, cache=os.path.join(RES, f"growth_{k}.npz"))
    kap = np.array([pdmp.kappa(L, p) for L in Lg]); ann = np.array([pdmp.annealed(L, p) for L in Lg])
    kM = p.r - curve(Lg); q1 = calib.isolated_lethality(p)
    ps = p.with_(step=True); chern = np.array([th.kappa_upper_chernoff(L, ps) for L in Lg])
    np.savez(os.path.join(RES, f"killlaws_{k}.npz"), L=Lg, kappa=kap, annealed=ann, kM=kM, chernoff=chern, mass_action=p.a0 + q1 * Lg)
    lg = np.log(Lg); ex = np.gradient(np.log(kM), lg)
    out[f"exponent_{k}"] = dict(L=Lg.tolist(), local_exponent=ex.tolist())
    print("kill law", k, round(time.time() - t0), flush=True)
# (c) cooperativity: kill rate of a cell touched by c effectors (step hazard, a0 = 0), five healing rates
coop = []
for rho in (0.012, 1 / 45, 0.03, 2 / 45, 0.08):
    pr = P["P"].with_(step=True, a0=0.0, rho=rho)
    ks = [engset.kappa_e(0.05, c, pr) if c > 0 else 0.0 for c in (1, 2, 3, 4, 5)]
    coop.append(dict(rho=rho, chi=pr.chi, m_star=th.cooperativity_number(pr), kappa_c=ks))
out["cooperativity"] = coop
# (d) threshold relative to the mean-field load as a function of the hazard steepness (fixed D_half = 45, set P)
rows = []
for h in (1, 2, 4, 8, 16):
    p = P["P"].with_(h=float(h)); Ls = branching.critical_load(p, lo=1e-3, hi=0.6)
    rows.append(dict(h=h, Lstar=Ls, ratio_to_meanfield=Ls / (p.chi / p.T)))
ps = P["P"].with_(step=True); Ls = branching.critical_load(ps, lo=1e-3, hi=0.6)
rows.append(dict(h=float("inf"), Lstar=Ls, ratio_to_meanfield=Ls / (ps.chi / ps.T)))
out["hazard_steepness"] = rows
save_json("cell.json", out); print("done", round(time.time() - t0), "s")
