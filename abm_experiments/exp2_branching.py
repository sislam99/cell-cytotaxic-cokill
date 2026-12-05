"""E2: validate the Malthusian parameter, critical load and extinction probability against exact branching simulations."""
from common import *
from cokill import Params
from cokill.branching import lam_malthus, simulate_bh, growth_rate, critical_load, extinction_probability
p = Params(); out = {"malthus": []}; t0 = time.time()
for Lam in [0.006, 0.01, 0.014, 0.02, 0.03]:
    th_ = lam_malthus(Lam, p); sims = {}
    for dt in [1.0, 0.5]:
        v = []
        for sd in range(5):
            N0 = 8000 if Lam < 0.016 else 25000
            tt, N = simulate_bh(Lam, p, N0=N0, tmax=4000, dt=dt, seed=sd + 10)
            v.append(growth_rate(tt, N, 1000)[0])
        sims[dt] = (float(np.mean(v)), float(np.std(v) / np.sqrt(len(v))))
    rich = 2 * sims[0.5][0] - sims[1.0][0]
    out["malthus"].append(dict(Lam=Lam, theory=th_, sim_dt1=sims[1.0], sim_dt05=sims[0.5], richardson=rich))
    print(f"Lam={Lam}: theory {th_:+.6f}  sim(dt=1) {sims[1.0][0]:+.6f}  sim(dt=.5) {sims[0.5][0]:+.6f}  Richardson {rich:+.6f}  [{time.time()-t0:.0f}s]", flush=True)
# damage inheritance ablation
Lam = 0.02; inh = []
for sd in range(4):
    tt, N = simulate_bh(Lam, p, N0=20000, tmax=4000, dt=0.5, seed=50 + sd, inherit=True); inh.append(growth_rate(tt, N, 1000)[0])
out["inherit_Lam0.02"] = dict(growth=float(np.mean(inh)), se=float(np.std(inh) / 2), reset_theory=lam_malthus(0.02, p))
print("inherit", out["inherit_Lam0.02"], flush=True)
# lineage extinction probability at Lam=0.01 (supercritical): fraction of single-cell lineages that reach 40 cells
Lam = 0.01; q_th = extinction_probability(Lam, p)
rg = np.random.default_rng(1)
surv = 0; nl = 0; M = 600
import numpy as _np
from cokill.pdmp import hazard
# vectorised: each lineage tracked by label
n = _np.zeros(M, int); D = _np.zeros(M); lab = _np.arange(M); done = _np.zeros(M, bool); est = _np.zeros(M, bool)
dt = 0.5; e = _np.exp(-p.rho * dt); pend = 1 - _np.exp(-dt / p.T); pdiv = 1 - _np.exp(-p.r * dt)
for s in range(int(30000 / dt)):
    m = len(n)
    D = D * e + (p.rAD * n / p.rho) * (1 - e); n = n + rg.poisson(Lam * dt, m) - rg.binomial(n, pend)
    die = rg.random(m) < 1 - _np.exp(-hazard(D, p) * dt); div = (~die) & (rg.random(m) < pdiv); keep = ~die & ~div
    nd = int(div.sum())
    lab = _np.concatenate([lab[keep], lab[div], lab[div]]); n = _np.concatenate([n[keep], _np.zeros(2 * nd, int)]); D = _np.concatenate([D[keep], _np.zeros(2 * nd)])
    if s % 200 == 0:
        cnt = _np.bincount(lab, minlength=M); est |= cnt >= 40
        alive_l = cnt > 0
        # lineages that are neither extinct nor established continue; stop when all decided
        if (est | ~alive_l).all(): break
        # remove cells of established lineages to save work
        keepc = ~est[lab]; lab, n, D = lab[keepc], n[keepc], D[keepc]
cnt = _np.bincount(lab, minlength=M)
out["extinction"] = dict(Lam=Lam, q_theory=q_th, P_survive_sim=float(est.mean()), P_survive_theory=1 - q_th, n_lineages=M, se=float(_np.sqrt(est.mean() * (1 - est.mean()) / M)))
print("extinction", out["extinction"], f"[{time.time()-t0:.0f}s]")
save_json("exp2.json", out)
