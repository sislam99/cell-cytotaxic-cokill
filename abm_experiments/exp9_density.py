"""Sample path of one tumour cell and the stationary damage density: exact (Laplace inversion of the closed-form cgf) vs Gamma (jump limit) vs Monte Carlo."""
from common import *
_trapz = getattr(np, "trapezoid", None) or np.trapz          # numpy >= 2 renamed trapz to trapezoid
import mpmath as mp
from scipy.stats import gamma as gamma_dist
from cokill import Params, exact_mc
from cokill.pdmp import hazard
p = Params(); Lam = 0.03
# ---- sample path with killing (Lam = 0.04, seed chosen so that death falls in 150-500 min)
def path(Lam, seed, dt=0.05, tmax=700.0):
    rg = np.random.default_rng(seed); n = 0; D = 0.0; H = 0.0; thr = rg.exponential(1.0); ts = []; Ns = []; Ds = []; hz = []
    e = np.exp(-p.rho * dt); pend = 1 - np.exp(-dt / p.T); t = 0.0
    while t < tmax:
        D = D * e + (p.rAD * n / p.rho) * (1 - e); n += rg.poisson(Lam * dt) - rg.binomial(n, pend)
        a = float(hazard(D, p)); H += a * dt; t += dt
        ts.append(t); Ns.append(n); Ds.append(D); hz.append(a)
        if H > thr: break
    return dict(t=ts, N=Ns, D=Ds, alpha=hz, death=bool(H > thr))
for sd in range(200):
    P_ = path(0.04, sd)
    if P_["death"] and 200 < P_["t"][-1] < 450: break
print("sample path seed", sd, "death at", P_["t"][-1])
# ---- exact density by Fourier inversion of the characteristic function exp(cgf(i w)) (Theorem 1)
mp.mp.dps = 120
nu = mp.mpf(p.rho) * mp.mpf(p.T); a_ = 1 / nu
def Kfun(theta):                       # cgf series, recursion t_n = x^n / (n Gamma(n+a)); a must be a multiprecision number
    x = mp.mpmathify(theta) * p.rAD / mp.mpf(p.rho); t = x / mp.gamma(1 + a_); s_ = t
    for n in range(2, 2000):
        t = t * x * (n - 1) / (n * (n - 1 + a_)); s_ += t
        if n > 40 and abs(t) < mp.mpf(10) ** (-40) * abs(s_): break
    return mp.mpf(Lam) * p.T * mp.gamma(1 + a_) * s_
ws = np.linspace(0, 1.0, 401); psi = np.array([complex(mp.exp(Kfun(1j * w))) for w in ws])
print("|psi(w=1)| =", abs(psi[-1]), flush=True)
xs = np.linspace(2, 140, 70)
dens = [float(_trapz((np.exp(-1j * ws * x) * psi).real, ws) / np.pi) for x in xs]
D = exact_mc.stationary_damage(Lam, p, N=8000, tmax=3000, seed=4)
gd = gamma_dist(a=Lam / p.rho, scale=p.rAD * p.T)
out = dict(path=P_, x=xs.tolist(), exact=dens, gamma=gd.pdf(xs).tolist(), mc=np.histogram(D, bins=40, range=(0, 140), density=True)[0].tolist(), mc_edges=np.linspace(0, 140, 41).tolist(),
           Lam=Lam, mean=float(D.mean()), var=float(D.var()), trapz_exact=float(_trapz(dens, xs)))
save_json("exp9_density.json", out); print("integral of exact density on [2,140]:", out["trapz_exact"])
