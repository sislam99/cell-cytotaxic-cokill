"""Application 2: size-dependent control, tipping point, critical slowing down, finite-size escape.  Writes results/tipping.json"""
from common import *
from cokill.closure import Collapse, GrowthCurve
from cokill import stochastic as st, branching, literature as lit
t0 = time.time(); P = sets(); out = {}
H = 60.0   # minutes per hour
for key in ("W", "P"):
    p = P[key]; col = Collapse(p, cache=os.path.join(RES, f"growth_{key}.npz")); b = p.r; res = {}
    res["Lstar"] = col.Ls; res["nbar"] = col.nbar; res["b"] = b; res["lambda0"] = b - p.a0
    xi = np.geomspace(0.05, 12, 120); res["G"] = dict(xi=xi, g=col.G(xi) / (b - p.a0), G_per_h=col.G(xi) * H)
    # (a) per-capita rate vs x for several search parameters
    xs = np.linspace(0.0, 1.6, 321); res["rate_vs_x"] = {str(e): (col.rate(xs, e) * H).tolist() for e in (0.0, 0.1, 0.3, 0.6)}
    res["x"] = xs
    # (b) linear instability of the separatrix, in 1/h and as a time scale
    res["s_u"] = {str(e): col.unstable_rate(e) * H for e in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)}
    # (c) trajectories for a concrete assay: T0 = 100 cells, a*tau_a = 0.1 per cell (s0 = 10)
    T0, s0 = 100.0, 10.0; Ec = col.nbar * T0 * (1 + 1 / s0); res["T0"] = T0; res["s0"] = s0; res["Ec"] = Ec
    traj = {}
    for f in (0.8, 0.95, 0.99, 1.01, 1.05, 1.2, 1.6):
        E = f * Ec; x0 = T0 * col.nbar / E; eps = x0 / s0
        t, x = col.integrate(x0, eps, tend=14 * 24 * 60.0, npts=600)
        traj[str(f)] = dict(t_h=(t / H).tolist(), T_over_T0=(x / x0).tolist())
    res["traj"] = traj
    # (d) clearance time (T falls to 1% of T0) vs distance above the threshold
    fs = np.array([1.002, 1.005, 1.01, 1.02, 1.05, 1.1, 1.2, 1.4, 1.8, 2.5, 4.0]); tc = []
    for f in fs:
        E = f * Ec; x0 = T0 * col.nbar / E; eps = x0 / s0
        tc.append(col.time_to_reach(x0, 0.01 * x0, eps) / H)
    res["clear"] = dict(f=fs, t99_h=np.array(tc))
    # (e) phase diagram: control boundary in the (E, T) plane for three handling numbers a*tau_a, and the single-hit comparison
    c = load_json("threshold.json")["core"][key]; nMA = c["nbar_massaction"]
    res["phase"] = {str(a): dict(E=np.linspace(0, 60, 121), Tstar=np.linspace(0, 60, 121) / col.nbar - 1 / a,
                                 Tstar_MA=np.linspace(0, 60, 121) / nMA - 1 / a) for a in (0.03, 0.1, 0.3)}
    # (f) finite-size scaling of the escape probability (exact birth-death chain) at fixed eps = 0.1, and the Gaussian prediction
    eps = 0.1; fs_rows = []
    for Tc in (25, 50, 100, 200, 400, 800, 1600):
        x50, w = st.transition_width(Tc, eps, col, b); fs_rows.append(dict(Tc=Tc, x50=x50, width=w, sigma=st.gaussian_width(col, eps, Tc, b)))
    res["finite_size"] = dict(eps=eps, x_star=col.x_star(eps), rows=fs_rows)
    # committor curves for collapse: P_esc vs (x0 - x*) sqrt(Tc)
    curves = {}
    for Tc in (50, 200, 800):
        xs_ = np.linspace(0.6, 1.2, 241); P_ = [st.escape_probability(x * Tc, Tc, eps, col, b) for x in xs_]
        curves[str(Tc)] = dict(x=xs_, P=P_, gauss=st.committor_gauss(xs_, col, eps, Tc, b))
    res["committor"] = curves
    # (g) the same in assay units: escape probability against the effector number for four tumour sizes (a*tau_a = 0.1)
    assay = {}
    for T0_ in (30, 100, 300, 1000):
        Ec_ = col.nbar * (T0_ + 1 / 0.1); Es = np.linspace(0.6, 1.4, 161) * Ec_; Pe = []
        for E in Es:
            x0 = T0_ * col.nbar / E; eps_ = col.nbar / (0.1 * E); Tc_ = E / col.nbar
            Pe.append(1.0 - st.escape_probability(T0_, Tc_, eps_, col, b))      # elimination probability
        assay[str(T0_)] = dict(E_over_Ec=Es / Ec_, P_elim=Pe, Ec=Ec_)
    res["assay"] = assay
    # (h) chain versus exact single-lineage survival at fixed load (accuracy of the reduced stochastic model)
    cmp_ = []
    for L in np.array([0.5, 0.7, 0.9, 1.2]) * col.Ls * 0 + np.array([0.003, 0.004, 0.005, 0.0055]) * (col.Ls / 0.00667):
        lam = float(col.curve(L)); ph = branching.extinction_probability(L, p)
        cmp_.append(dict(L=float(L), surv_chain=max(lam, 0) / b, surv_exact=1.0 - ph))
    res["chain_vs_lineage"] = cmp_
    out[key] = res; print("done set", key, round(time.time() - t0), flush=True)
save_json("tipping.json", out); print("saved", round(time.time() - t0))
