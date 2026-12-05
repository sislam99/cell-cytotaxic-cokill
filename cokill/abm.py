"""ctypes wrapper for the C agent-based model (abm/abm.c). Compiles on first use with gcc."""
import ctypes, os, subprocess, numpy as np
from .params import Params, DEFAULT

_HERE = os.path.dirname(os.path.abspath(__file__)); _SRC = os.path.join(_HERE, "..", "abm", "abm.c")
_LIB = os.path.join(_HERE, "..", "abm", "libabm.so"); _lib = None

def build():
    subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", _LIB, _SRC, "-lm"])

def _load():
    global _lib
    if _lib is None:
        if not os.path.exists(_LIB) or os.path.getmtime(_LIB) < os.path.getmtime(_SRC): build()
        _lib = ctypes.CDLL(_LIB)
        _lib.run_abm.restype = ctypes.c_int
    return _lib

STAT_NAMES = ["starts", "tumtime", "deaths", "contacts", "arrested", "Pmean", "divs", "attacking", "steps", "efftime"]

def run(T0=(300, 0), classes=(), p: Params = DEFAULT, L=500.0, Rc=18.0, K=1500.0, dt=1.0, tend=20000.0,
        speed=1.0, taup=5.0, Rd=10.0, mode=0, KP=0.1, C0=0.0, sM=0.0, U=(0.0, 1.0), arrest_half=0.1,
        inherit=False, rec_every=50, seed=0, tstop=0.0):
    """classes: list of dicts(n=int, a_base=(aLo,aHi), a_max=(aLo,aHi), lic=0/1, S=float).
    mode 0: constant attack rates a_base; mode 1: cytokine-pool licensing a = a_base+(a_max-a_base)H(P).
    tstop > 0 ends the run as soon as the tumour has at least tstop cells (an irreversible escape; the trajectory up to that step is unchanged)."""
    lib = _load()
    P = np.zeros(24)
    P[:] = [L, dt, tend, Rc, speed, taup, p.rho, p.T, p.rAD, p.a0, p.aM, p.dh, p.h, p.r, K, Rd, KP, C0, sM,
            arrest_half, 1.0 if inherit else 0.0, U[0], U[1], tstop]
    ncls = len(classes); nrec = int(tend / dt / rec_every) + 1
    I = np.array([ncls, mode, rec_every, seed, nrec, int(T0[0]), int(T0[1])], dtype=np.int32)
    cd = np.zeros(6 * max(ncls, 1)); cn = np.zeros(max(ncls, 1), dtype=np.int32)
    for c, k in enumerate(classes):
        cd[6 * c:6 * c + 6] = [k["a_base"][0], k["a_base"][1], k["a_max"][0], k["a_max"][1], k.get("lic", 0), k.get("S", 0.0)]
        cn[c] = k["n"]
    out_t = np.zeros(nrec); out_T = np.zeros(2 * nrec); st = np.zeros(10); hist = np.zeros(64); out_c = np.zeros(3 * nrec)
    dp = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)); ip = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    nfin = lib.run_abm(dp(P), ip(I), dp(cd), ip(cn), dp(out_t), dp(out_T), dp(st), dp(hist), dp(out_c))
    s = dict(zip(STAT_NAMES, st)); nE = max(int(cn.sum()), 1)
    steps = max(s["steps"], 1)
    s["Lambda_meas"] = s["starts"] / max(s["tumtime"], 1e-9)           # attack starts per tumour-cell-minute
    s["contacts_per_eff"] = s["contacts"] / max(s["efftime"], 1)       # time-averaged contact number per effector
    s["arrested_frac"] = s["arrested"] / max(s["efftime"], 1)
    s["attacking_frac"] = s["attacking"] / max(s["efftime"], 1)
    s["P_mean"] = s["Pmean"] / steps
    hc = hist[:32] / max(hist[:32].sum(), 1); ha = hist[32:] / max(hist[32:].sum(), 1)
    return dict(t=out_t, T=out_T.reshape(-1, 2), final=nfin, stats=s, cum=out_c.reshape(-1, 3), contact_hist=hc, attacker_hist=ha, hist_raw=hist.copy())
