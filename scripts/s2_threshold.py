"""Critical load and critical occupancy: both parameter sets, convergence, hazard steepness at fixed observable lethality,
n*(q1) curves, elasticities, and the literature-anchored uncertainty band.  Resumable: re-run until it prints DONE.
Writes results/threshold.json and results/band_samples.json."""
from common import *
from cokill import literature as lit, calib, pdmp, branching
from cokill.params import Params
from cokill.sensitivity import elasticities
from scipy.stats import qmc, spearmanr
T0_ = time.time(); BUDGET = float(os.environ.get("BUDGET", 230))
LN2 = lit.LN2

def nbar(p):
    Ls = branching.critical_load(p, lo=2e-4, hi=0.6); return Ls, Ls * p.T

def with_q1(p, q1):
    """p with D_half calibrated so that isolated-attack lethality equals q1."""
    for lo, hi in ((6.0, 160.0), (2.0, 300.0)):
        try: return p.with_(dh=calib.calibrate_dh(p, q1, lo, hi))
        except ValueError: continue
    return None                                   # q1 not reachable by any D_half in the bracket (e.g. very soft hazards at low lethality)

if not exists("threshold.json"):
    P = sets(); out = {}
    # (1) headline numbers
    core = {}
    for k, p in P.items():
        Ls, nb = nbar(p); q1 = calib.isolated_lethality(p); lam = branching.lam_malthus(Ls, p)
        ann = pdmp.annealed(Ls, p); Lmd = p.chi / p.T
        e = 1e-3; kM = lambda L: p.r - branching.lam_malthus(L, p)
        ex = (np.log(kM(Ls * (1 + e))) - np.log(kM(Ls * (1 - e)))) / (np.log(1 + e) - np.log(1 - e))
        order = (np.log(kM(Ls * (1 + e)) - p.a0) - np.log(kM(Ls * (1 - e)) - p.a0)) / (np.log(1 + e) - np.log(1 - e))
        core[k] = dict(rho=p.rho, tau=p.T, dh=p.dh, h=p.h, aM=p.aM, a0=p.a0, b=p.r, chi=p.chi, nu=p.q, q1=q1, Lstar=Ls, nbar=nb,
                       hits_per_repair=Ls / p.rho, meanD_frac=p.rAD * Ls * p.T / p.rho / p.dh, Lstar_over_meanfield=Ls / Lmd,
                       annealed_over_kM=ann / (p.r - lam), exponent=ex, order=order, nbar_massaction=(p.r - p.a0) / q1 * p.T,
                       Lstar_massaction=(p.r - p.a0) / q1, hits_to_threshold=p.dh * 1.0 / (p.rAD * p.T))
    out["core"] = core; print("core", round(time.time() - T0_), flush=True)
    # (2) convergence in the damage grid
    conv = []
    for dD in (0.5, 0.25, 0.125):
        row = {"dD": dD}
        for k, base in (("P", lit.set_P()), ("W", lit.set_W(dD=dD))):
            p = base.with_(dD=dD); Ls, nb = nbar(p); row[k] = dict(Lstar=Ls, nbar=nb, q1=calib.isolated_lethality(p), dh=p.dh)
        conv.append(row)
    out["convergence"] = conv; print("conv", round(time.time() - T0_), flush=True)
    # (3) hazard steepness at fixed observable q1 (set-W kinetics), and n*(q1) for three repair half-lives
    W = P["W"]; steep = []
    for q1 in (0.0075, 0.05):
        for h in (1, 2, 4, 8, 16, "step"):
            p = W.with_(step=True) if h == "step" else W.with_(h=float(h))
            p = with_q1(p, q1)
            if p is None: steep.append(dict(q1=q1, h=h, dh=None, Lstar=None, nbar=None)); continue
            Ls, nb = nbar(p); steep.append(dict(q1=q1, h=h, dh=p.dh, Lstar=Ls, nbar=nb))
    out["steepness_fixed_q1"] = steep; print("steep", round(time.time() - T0_), flush=True)
    curves = {}
    q1g = np.geomspace(0.004, 0.12, 11)
    for th_ in (lit.WEIGELIN_HALF_LIFE_CI[0], lit.WEIGELIN_HALF_LIFE, lit.WEIGELIN_HALF_LIFE_CI[1]):
        base = W.with_(rho=lit.rho_from_half_life(th_)); nbs = []
        for q1 in q1g:
            p = with_q1(base, q1); nbs.append(nbar(p)[1] if p is not None else None)
        curves[str(th_)] = nbs
    out["nbar_vs_q1"] = dict(q1=q1g, curves=curves, massaction_tau=W.T, b=W.r, a0=W.a0)
    print("curves", round(time.time() - T0_), flush=True)
    # (4) elasticities of the critical load, local, at both sets
    el = {}
    for k, p in P.items():
        base, e = elasticities(p, names=("rho", "T", "dh", "h", "aM", "a0", "r")); el[k] = dict(Lstar=base, **e)
    out["elasticities"] = el
    save_json("threshold.json", out); print("saved threshold.json", round(time.time() - T0_))

# (5) literature-anchored joint band: Latin hypercube over measured / bracketed ranges (resumable)
N = 64; samples = load_json("band_samples.json") if exists("band_samples.json") else []
u = qmc.LatinHypercube(d=6, seed=20261107).random(N)
hmap = [4.0, 8.0, 16.0, "step"]
base = lit.set_P().with_(dD=0.25)
while len(samples) < N and time.time() - T0_ < BUDGET:
    i = len(samples); ui = u[i]
    th_ = np.exp(np.log(lit.WEIGELIN_HALF_LIFE_CI[0]) + ui[0] * np.log(lit.WEIGELIN_HALF_LIFE_CI[1] / lit.WEIGELIN_HALF_LIFE_CI[0]))
    med = lit.WEIGELIN_CONTACT_MEDIAN[0] + ui[1] * (lit.WEIGELIN_CONTACT_MEDIAN[1] - lit.WEIGELIN_CONTACT_MEDIAN[0])
    q1 = np.exp(np.log(0.005) + ui[2] * np.log(0.05 / 0.005))
    dbl = lit.DOUBLING_H[0] + ui[3] * (lit.DOUBLING_H[2] - lit.DOUBLING_H[0])
    h = hmap[min(3, int(ui[4] * 4))]
    p = base.with_(rho=lit.rho_from_half_life(th_), T=med / LN2, r=lit.b_from_doubling(dbl))
    p = p.with_(step=True) if h == "step" else p.with_(h=h)
    p = with_q1(p, q1)
    if p is None:                                  # redraw impossible: record as missing and move on
        samples.append(dict(skipped=True)); save_json("band_samples.json", samples); continue
    Ls, nb = nbar(p)
    samples.append(dict(half_life=th_, contact_median=med, q1=q1, doubling_h=dbl, h=(1e3 if h == "step" else h), dh=p.dh, Lstar=Ls, nbar=nb,
                        nbar_massaction=(p.r - p.a0) / q1 * p.T))
    save_json("band_samples.json", samples)
print("band samples:", len(samples), "/", N, " elapsed", round(time.time() - T0_))
if len(samples) == N and not exists("band_summary.json"):
    samples = [s for s in samples if not s.get("skipped")]
    nb = np.array([s["nbar"] for s in samples]); ma = np.array([s["nbar_massaction"] for s in samples])
    summ = dict(n=len(samples), nbar_median=float(np.median(nb)), nbar_p05=float(np.percentile(nb, 5)), nbar_p95=float(np.percentile(nb, 95)),
                nbar_min=float(nb.min()), nbar_max=float(nb.max()),
                massaction_median=float(np.median(ma)), ratio_median=float(np.median(ma / nb)),
                spearman={k: float(spearmanr([s[k] for s in samples], nb).correlation) for k in ("half_life", "contact_median", "q1", "doubling_h", "h")})
    save_json("band_summary.json", summ); print("DONE", summ)
