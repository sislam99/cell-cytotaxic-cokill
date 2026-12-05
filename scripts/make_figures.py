"""Redrawn Figures 1-5 and S1 (layout/style revision; the data are read from results/ exactly as in make_figures.py).
Changes: new schematic in Fig. 1A; equal, balanced panel boxes in every figure; consistent log-axis labels; de-cluttered legends/annotations.
Output: output/figs/*.pdf, *.png and output/figs/svg/*.svg"""
from common import *
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch, Arc, Ellipse
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, MaxNLocator
OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442", blue="#0072B2", vermil="#D55E00", purple="#CC79A7", grey="#7f7f7f")
CP, CW = OI["blue"], OI["vermil"]
WIDTH = 7.0
FS = 1.15   # global text scale for explicit font sizes
INK = "#000000"; SOFT = "#5f6b76"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "font.size": 8.6, "axes.labelsize": 9.2, "axes.titlesize": 9.2, "xtick.labelsize": 8.0, "ytick.labelsize": 8.0, "legend.fontsize": 7.8,
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    "xtick.major.size": 2.8, "ytick.major.size": 2.8, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6, "xtick.major.pad": 2, "ytick.major.pad": 2,
    "axes.labelpad": 3, "lines.linewidth": 1.4, "lines.markersize": 4, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK, "text.color": INK,
    "legend.frameon": False, "legend.handlelength": 2.4, "legend.labelspacing": 0.3, "legend.borderaxespad": 0.3,
    "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True,
    "svg.fonttype": "none", "svg.hashsalt": "cokill-newton"})
# Axis labels in sentence case: capitalise the first character when it is a plain lower-case letter; symbols/units untouched.
from matplotlib.axes import Axes as _Axes
def _cap(f):
    def g(self, label, *a, **k): return f(self, (label[0].upper() + label[1:]) if label and label[0].isalpha() and label[0].islower() else label, *a, **k)
    return g
_Axes.set_xlabel = _cap(_Axes.set_xlabel); _Axes.set_ylabel = _cap(_Axes.set_ylabel)
# All text in data panels is black; only the Fig. 1A schematic (axes flagged _schematic) keeps coloured labels.
def _black(f):
    def g(self, *a, **k):
        if not getattr(self, "_schematic", False):
            k.pop("c", None); k["color"] = "black"
        return f(self, *a, **k)
    return g
_Axes.text = _black(_Axes.text); _Axes.annotate = _black(_Axes.annotate)
OUT = os.path.join(OUTDIR, "figs"); os.makedirs(os.path.join(OUT, "svg"), exist_ok=True)
thr = load_json("threshold.json"); cell = load_json("cell.json"); tip = load_json("tipping.json"); abm = load_json("abm.json")
dens = load_json("exp9_density.json", CACHE); band = [s for s in load_json("band_samples.json") if not s.get("skipped")]
core = thr["core"]; H = 60.0

def panel(ax, letter, x=-0.2, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=FS*10.5, fontweight="bold", va="bottom", ha="left")
def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf")); fig.savefig(os.path.join(OUT, name + ".png"), dpi=300)
    p = os.path.join(OUT, "svg", name + ".svg"); fig.savefig(p, format="svg")
def dec(ax, axis="x"):
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(FuncFormatter(lambda v, _: np.format_float_positional(float(f"{v:.6g}"), trim="-")))
def pow10(ax, axis="y"):
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(LogLocator(base=10, numticks=12)); a.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=12)); a.set_minor_formatter(NullFormatter())
    a.set_major_formatter(FuncFormatter(lambda v, _: r"$10^{%d}$" % round(np.log10(v))))
def grid(fig, rows, cols, left, right, bottom, top, wgap, hgap):
    """Axes of identical size on a regular grid (figure fractions)."""
    w = (right - left - (cols - 1) * wgap) / cols; h = (top - bottom - (rows - 1) * hgap) / rows
    return [[fig.add_axes([left + c * (w + wgap), top - (r + 1) * h - r * hgap, w, h]) for c in range(cols)] for r in range(rows)]

# ===================================================================== Figure 1
def card(ax, x0, x1, y0, y1, fc="#F4F7FA", ec="#D3DCE5"):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.6", fc=fc, ec=ec, lw=0.8, zorder=0))
def badge(ax, x, y, n, title):
    ax.add_patch(Circle((x, y), 1.35, fc=INK, ec="none", zorder=3)); ax.text(x, y - 0.05, str(n), color="white", fontsize=FS*7.5, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(x + 2.1, y, title, fontsize=FS*7.8, fontweight="bold", ha="left", va="center")
def shaded_disc(ax, c, r, inner, outer, n=26, zorder=1, off=(-0.25, 0.3)):
    """Disc with a soft radial gradient (lighter towards an off-centre highlight)."""
    ci = np.array(mpl.colors.to_rgb(inner)); co = np.array(mpl.colors.to_rgb(outer))
    for k in range(n, 0, -1):
        f = k / n; cc = c[0] + off[0] * r * (1 - f), c[1] + off[1] * r * (1 - f)
        ax.add_patch(Circle(cc, r * f, fc=co * f ** 1.6 + ci * (1 - f ** 1.6), ec="none", zorder=zorder))
def mini_axes(ax, x0, y0, w, h):
    g = ax.inset_axes([x0 / 100, y0 / ax.get_ylim()[1], w / 100, h / ax.get_ylim()[1]])
    g._schematic = True; g.patch.set_alpha(0); [g.spines[s].set_color(SOFT) for s in ("left", "bottom")]; g.tick_params(colors=SOFT, length=2)
    return g

def fig1():
    FH = 4.52; fig = plt.figure(figsize=(WIDTH, FH))
    # ----------------------------------------------------------- A: model schematic
    Y = 30.0; YL = Y + 1.1; hA = 7.0 * YL / 100 / FH; ax = fig.add_axes([0.0, 1 - hA, 1.0, hA]); ax.set_xlim(0, 100); ax.set_ylim(0, YL); ax.set_aspect("equal"); ax.axis("off"); ax._schematic = True
    ax.text(0.3, YL - 0.1, "A", fontsize=FS*10.5, fontweight="bold", va="top")
    ax.add_patch(FancyBboxPatch((0.2, 0.1), 99.6, Y - 1.7, boxstyle="round,pad=0,rounding_size=1.2", fc="none", ec="#7d8893", lw=0.9, ls=(0, (4, 2.5)), zorder=0))   # dashed frame: panel A is one schematic
    # card 0: the cell
    card(ax, 0.6, 27.6, 0.6, Y - 2.6, fc="#FFFFFF", ec="#FFFFFF")
    cx, cy, R = 14.2, 15.9, 6.5
    shaded_disc(ax, (cx, cy), R, "#F3F8FD", "#C9DFF1", zorder=1)
    ax.add_patch(Circle((cx, cy), R, fc="none", ec="#1D5D96", lw=1.8, zorder=2))
    shaded_disc(ax, (cx - 0.5, cy - 0.8), 2.6, "#E4E8F7", "#AEB8DE", n=14, zorder=2)
    ax.add_patch(Circle((cx - 0.5, cy - 0.8), 2.6, fc="none", ec="#4B5B9C", lw=0.9, zorder=3)); ax.add_patch(Circle((cx - 0.0, cy - 0.35), 0.65, fc="#6C76A8", ec="none", zorder=3))
    rng = np.random.default_rng(3)
    from matplotlib.patches import Polygon as _Poly
    for ang, rT in ((128, 2.85), (32, 2.6), (232, 2.7)):
        u = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))]); perp = np.array([-u[1], u[0]]); ce = np.array([cx, cy]) + (R + rT - 0.55) * u
        # lymphocyte outline: microvilli ruffles and a short uropod at the back; flattened against the target at the synapse
        ph = np.linspace(0, 2 * np.pi, 400, endpoint=False); rel = ph - np.radians(ang)
        rr = rT * (1 + 0.028 * np.sin(13 * ph + ang) + 0.012 * np.sin(29 * ph) + 0.16 * np.clip(np.cos(rel), 0, None) ** 6)
        pts = ce + np.c_[rr * np.cos(ph), rr * np.sin(ph)]
        outline = _Poly(pts, closed=True, fc="none", ec="#7A4E00", lw=1.0, zorder=5); ax.add_patch(outline)
        clip = _Poly(pts, closed=True, fc="none", ec="none", transform=ax.transData); ax.add_patch(clip)
        n0 = len(ax.patches); shaded_disc(ax, tuple(ce), rT * 1.2, "#FDEFCB", "#EDB54A", n=16, zorder=4, off=(0.3, 0.3))
        for pt in ax.patches[n0:]: pt.set_clip_path(clip)
        # large kidney-shaped nucleus pushed to the back (high nucleus:cytoplasm ratio of a lymphocyte)
        nc = ce + 0.30 * rT * u; nang = np.degrees(np.arctan2(perp[1], perp[0]))
        ax.add_patch(Ellipse(tuple(nc), 1.45 * rT, 1.0 * rT, angle=nang, fc="#B9853A", ec="#6E4600", lw=0.7, zorder=5))
        ax.add_patch(Ellipse(tuple(nc + 0.40 * rT * u), 0.5 * rT, 0.26 * rT, angle=nang, fc="#F6D48C", ec="none", zorder=5))   # nuclear indentation
        # cytotoxic granules polarised to the immunological synapse
        for o, dd, s in ((-1.15, 1.75, 0.36), (0.0, 1.95, 0.40), (1.15, 1.75, 0.36), (-0.55, 1.25, 0.30), (0.55, 1.25, 0.30)):
            ax.add_patch(Circle(tuple(ce - dd * u * rT / 3.1 + o * perp * rT / 3.1), s, fc="#5A3300", ec="none", zorder=6))
        for o in (-1.6, -0.55, 0.55, 1.6):                                                                                                      # perforin pores in the target membrane
            q = np.array([cx, cy]) + R * (u * np.cos(o / R) + perp * np.sin(o / R)); ax.add_patch(Circle(tuple(q), 0.32, fc=OI["vermil"], ec="white", lw=0.3, zorder=6))
        for j in range(5):                                                                                                                       # granzyme entering
            q = np.array([cx, cy]) + (R - 1.1 - 0.55 * j - rng.uniform(0, 0.4)) * u + rng.uniform(-1.4, 1.4) * perp
            ax.add_patch(Circle(tuple(q), 0.24, fc=OI["vermil"], ec="none", alpha=0.85 - 0.12 * j, zorder=3))
    ax.annotate("cytotoxic\nT cells", xy=(cx + (R + 2.4) * np.cos(np.radians(32)) + 1.6, cy + (R + 2.4) * np.sin(np.radians(32)) + 1.0), xytext=(24.0, Y - 4.4),
                fontsize=FS*7, color="#8A5A00", ha="center", va="center", arrowprops=dict(arrowstyle="-", lw=0.6, color="#8A5A00"))
    ax.annotate("perforin,\ngranzyme", xy=(cx + (R - 1.7) * np.cos(np.radians(128)), cy + (R - 1.7) * np.sin(np.radians(128))), xytext=(4.3, 15.6),
                fontsize=FS*6.0, color=OI["vermil"], ha="center", va="center", arrowprops=dict(arrowstyle="-", lw=0.6, color=OI["vermil"]))
    ax.text(cx + 3.6, cy - 7.9, "tumor cell", fontsize=FS*7.0, ha="center", va="center", color="#1D5D96", fontweight="bold", zorder=6)
    # division inset
    dx, dy = 22.2, 5.0; ax.add_patch(Circle((dx - 2.6, dy), 1.3, fc="#DCEAF6", ec="#1D5D96", lw=0.8))
    ax.add_patch(FancyArrowPatch((dx - 1.0, dy), (dx + 0.8, dy), arrowstyle="-|>", mutation_scale=6, lw=0.8, color=SOFT))
    for yy in (dy + 1.05, dy - 1.05): ax.add_patch(Circle((dx + 2.1, yy), 0.95, fc="#EEF5FB", ec="#1D5D96", lw=0.8))
    ax.text(dx - 0.2, 1.7, "division, rate $b$", fontsize=FS*6.2, ha="center", va="center", color=SOFT, linespacing=1.05)
    # modules
    mods = [(30.0, 51.2), (55.4, 76.6), (80.8, 98.9)]; ytop = Y - 2.6
    for (x0, x1), (n, tt) in zip(mods, ((1, "Attacks"), (2, "Damage"), (3, "Death"))):
        card(ax, x0, x1, 0.6, ytop); badge(ax, x0 + 2.4, ytop - 2.4, n, tt)
    t = np.linspace(0, 100, 2001); bars = [(6, 44), (25, 60), (38, 84)]; N = sum(((t >= s) & (t < e)).astype(float) for s, e in bars)
    # module 1: attack timelines and N_t
    g1 = mini_axes(ax, 33.6, 9.0, 16.0, 13.2)
    for k, (s, e) in enumerate(bars): g1.add_patch(FancyBboxPatch((s, 3.95 - 0.95 * k), e - s, 0.62, boxstyle="round,pad=0,rounding_size=0.25", fc="#F2B544", ec="#8A5A00", lw=0.7, mutation_aspect=0.12))
    g1.step(t, N * 0.55, where="post", color="#8A5A00", lw=1.1); g1.fill_between(t, 0, N * 0.55, step="post", color="#F2B544", alpha=0.25, lw=0)
    g1.set_xlim(0, 100); g1.set_ylim(-0.15, 4.75); g1.set_xticks([]); g1.set_yticks([0.55, 1.1, 1.65]); g1.set_yticklabels(["1", "2", "3"], fontsize=FS*6)
    g1.set_xlabel("time", fontsize=FS*6.6, labelpad=1, color=SOFT); g1.text(101, 1.1, "$N_t$", fontsize=FS*7, va="center", color="#8A5A00")
    ax.text(40.7, 3.0, r"rate $\Lambda$,  duration $\tau_a$", fontsize=FS*7.2, ha="center")
    # module 2: damage from the same attacks
    rho, gam = 0.035, 1.0; D = np.zeros_like(t); dt_ = t[1] - t[0]
    for i in range(1, len(t)): D[i] = D[i - 1] * np.exp(-rho * dt_) + gam * N[i - 1] / rho * (1 - np.exp(-rho * dt_))
    g2 = mini_axes(ax, 59.0, 9.0, 16.8, 13.2); Dh = 38.0
    g2.fill_between(t, 0, D, color=OI["sky"], alpha=0.22, lw=0); g2.fill_between(t, Dh, D, where=D > Dh, color=OI["vermil"], alpha=0.35, lw=0, interpolate=True)
    g2.plot(t, D, color=OI["blue"], lw=1.4); g2.axhline(Dh, color=SOFT, ls=(0, (3, 2)), lw=0.8); g2.text(2, Dh + 2.5, r"$D_{1/2}$", fontsize=FS*6.6, color=SOFT, ha="left")
    g2.set_xlim(0, 100); g2.set_ylim(0, 70); g2.set_xticks([]); g2.set_yticks([]); g2.set_xlabel("time", fontsize=FS*6.6, labelpad=1, color=SOFT); g2.set_ylabel("damage $D_t$", fontsize=FS*6.6, labelpad=1, color=SOFT)
    ax.text(66.3, 3.0, r"$\dot D=\gamma N_t-\rho D$", fontsize=FS*7.6, ha="center")
    # module 3: hazard
    Dg = np.linspace(0, 90, 400); a0_, aM_ = 0.05, 1.0; hz = a0_ + (aM_ - a0_) * (Dg / 45.0) ** 12 / (1 + (Dg / 45.0) ** 12)
    g3 = mini_axes(ax, 85.6, 9.0, 12.2, 13.2)
    g3.fill_between(Dg, 0, hz, color=OI["vermil"], alpha=0.14, lw=0); g3.plot(Dg, hz, color=OI["vermil"], lw=1.5); g3.axvline(45, color=SOFT, ls=(0, (3, 2)), lw=0.8)
    g3.set_xlim(0, 90); g3.set_ylim(0, 1.15); g3.set_xticks([45]); g3.set_xticklabels([r"$D_{1/2}$"], fontsize=FS*6.4); g3.set_yticks([a0_, aM_]); g3.set_yticklabels([r"$\alpha_0$", r"$\alpha_M$"], fontsize=FS*6.6)
    g3.set_xlabel("damage $D$", fontsize=FS*6.6, labelpad=0, color=SOFT); g3.set_ylabel(r"hazard $\alpha(D)$", fontsize=FS*6.6, labelpad=1, color=SOFT)
    ax.text(89.9, 3.0, r"Hill coefficient $h$", fontsize=FS*7.2, ha="center")
    for (xa, xb), lab in (((26.0, 29.7), ""), ((51.6, 55.1), "$N_t$"), ((77.0, 80.5), "$D_t$")):
        ax.add_patch(FancyArrowPatch((xa - 0.1, 15.6), (xb + 0.1, 15.6), arrowstyle="-|>,head_length=0.45,head_width=0.26", mutation_scale=12, lw=1.6, color="#3d4852", zorder=6))
        if lab: ax.text((xa + xb) / 2, 17.4, lab, fontsize=FS*7.6, ha="center", color="#3d4852")
    # ----------------------------------------------------------- B, C, D: equal-height panels
    bot = 0.42 / FH; hB = 1.52 / FH
    p = dens["path"]; t_ = np.array(p["t"]); N_ = np.array(p["N"]); D_ = np.array(p["D"])
    xB, wB = 0.085, 0.235
    b1 = fig.add_axes([xB, bot + 0.66 * hB, wB, 0.34 * hB]); b2 = fig.add_axes([xB, bot, wB, 0.56 * hB], sharex=b1); panel(b1, "B", -0.34, 1.1)
    b1.fill_between(t_, 0, N_, step="post", color="#F2B544", alpha=0.35, lw=0); b1.step(t_, N_, where="post", color="#8A5A00", lw=1.1)
    b1.set_ylabel("attackers $N_t$"); b1.set_yticks([0, 2, 4]); b1.set_ylim(0, 4.6); plt.setp(b1.get_xticklabels(), visible=False)
    b2.plot(t_, D_, color=OI["blue"], lw=1.4); b2.axhline(45, color=SOFT, ls=(0, (3, 2)), lw=0.9); b2.text(6, 48, r"$D_{1/2}$", fontsize=FS*7, color=SOFT)
    if p["death"]:
        b2.plot([t_[-1]], [D_[-1]], marker="X", color=OI["vermil"], ms=8, mec="white", mew=0.5, zorder=5)
        b2.annotate("apoptosis", (t_[-1], D_[-1]), (t_[-1] - 120, 92), fontsize=FS*7, color=OI["vermil"], arrowprops=dict(arrowstyle="-", lw=0.6, color=OI["vermil"]))
    b2.set_xlabel("time (min)"); b2.set_ylabel(r"damage $D_t$"); [a_.yaxis.set_label_coords(-0.155, 0.5) for a_ in (b1, b2)]; b2.set_ylim(0, 100); b2.set_yticks([0, 50, 100]); b2.set_xlim(0, t_[-1] + 12)
    # C
    ax = fig.add_axes([0.425, bot, 0.24, hB]); panel(ax, "C", -0.3, 1.04)
    x = np.array(dens["x"]); ed = np.array(dens["mc_edges"]); mc = np.array(dens["mc"])
    ax.stairs(mc, ed, color=OI["sky"], lw=0, fill=True, alpha=0.35, label="simulation"); ax.plot(x, dens["gamma"], color=OI["orange"], ls=(0, (3, 1.6)), label="jump limit (Gamma)")
    ax.plot(x, dens["exact"], color="k", lw=1.3, label="exact"); ax.axvline(45, color=SOFT, ls=(0, (1, 1.5)), lw=1.0); ax.text(47, 2.5e-3, r"$D_{1/2}$", fontsize=FS*7, color=SOFT)
    ax.set_yscale("log"); ax.set_ylim(3e-5, 0.6); pow10(ax, "y"); ax.set_xlim(0, 125); ax.set_xlabel("stationary damage $D$"); ax.set_ylabel("probability density")
    ax.legend(loc="upper right", bbox_to_anchor=(1.04, 1.04), fontsize=FS*6.4, handlelength=2.3, frameon=True, framealpha=1, facecolor="white", edgecolor="none", borderpad=0.25)
    # D
    ax = fig.add_axes([0.755, bot, 0.235, hB]); panel(ax, "D", -0.33, 1.04); n = np.arange(1, 9)
    for k, c in (("P", CP), ("W", CW)): ax.plot(n, cell["cumulant_ratio_curve"][k], "-o", color=c, ms=3.4, label=("set P" if k == "P" else "set W"))
    mcr = [r for r in cell["cumulants"] if abs(r["Lam"] - 0.03) < 1e-9]; ax.plot([r["n"] for r in mcr], [r["mc"] / r["gamma"] for r in mcr], "s", mfc="none", mec="k", ms=5.2, mew=0.9, label="simulation (P)")
    ax.axhline(1, color=SOFT, lw=0.7, ls=(0, (1, 1.5))); ax.set_yscale("log"); ax.set_ylim(1e-3, 1.5); pow10(ax, "y"); ax.set_xlim(0.5, 8.5); ax.set_xticks(range(1, 9))
    ax.set_xlabel("cumulant order $n$"); ax.set_ylabel("exact / jump-limit cumulant"); ax.legend(loc="lower left", fontsize=FS*6.4)
    save(fig, "fig1"); plt.close(fig)

# ===================================================================== Figure 2
def fig2():
    fig = plt.figure(figsize=(WIDTH, 5.3)); (a, b), (c, d) = grid(fig, 2, 2, 0.095, 0.985, 0.085, 0.95, 0.115, 0.135)
    zP = np.load(os.path.join(RES, "killlaws_P.npz")); cP = core["P"]
    ax = a; panel(ax, "A"); L = zP["L"]
    ax.plot(L, zP["chernoff"], color=OI["purple"], ls=(0, (5, 1.5, 1, 1.5)), lw=1.2, label="Chernoff bound")
    ax.plot(L, zP["annealed"], color=OI["green"], ls=(0, (4, 2)), label="annealed")
    ax.plot(L, zP["kappa"], color="k", label=r"exact $\kappa$"); ax.plot(L, zP["kM"], color=CP, label="Malthusian")
    ax.plot(L, zP["mass_action"], color=OI["grey"], ls=(0, (1, 1.5)), lw=1.5, label="single-hit")
    ax.axhline(cP["b"], color=OI["vermil"], lw=0.9); ax.text(0.97, cP["b"] * 0.82, r"division rate $b$", transform=ax.get_yaxis_transform(), ha="right", va="top", fontsize=FS*6.8)
    ax.axvline(cP["Lstar"], color=CP, ls=(0, (1, 1.5)), lw=1.0); ax.text(cP["Lstar"] * 0.9, 0.032, r"$\Lambda^*$", color=CP, fontsize=FS*7.5, ha="right")
    ax.axvline(cP["chi"] / cP["tau"], color=OI["grey"], ls=(0, (1, 1.5)), lw=1.0); ax.text(cP["chi"] / cP["tau"] * 1.1, 0.032, "mean-field", color=OI["grey"], fontsize=FS*6.6, ha="left")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-3, 0.4); ax.set_ylim(1.0e-5, 0.05); pow10(ax, "x"); pow10(ax, "y")
    ax.set_xlabel(r"attack load $\Lambda$ (min$^{-1}$)"); ax.set_ylabel(r"death rate (min$^{-1}$)"); ax.legend(loc="lower right", bbox_to_anchor=(1.03, 0.015), fontsize=FS*6.3, labelspacing=0.2, frameon=True, framealpha=1, facecolor="white", edgecolor="none", borderpad=0.25)
    ax = b; panel(ax, "B")
    for k, cc, nm in (("P", CP, "set P"), ("W", CW, "set W")):
        z = np.load(os.path.join(RES, f"killlaws_{k}.npz")); ex = np.gradient(np.log(z["kM"] - core[k]["a0"]), np.log(z["L"]))
        ax.plot(z["L"], ex, color=cc, label=nm); ax.axvline(core[k]["Lstar"], color=cc, ls=(0, (1, 1.5)), lw=1.0)
    for yv, lab in ((1, "single hit"), (2, "two hits")): ax.axhline(yv, color=OI["grey"], ls=(0, (4, 2)), lw=0.8); ax.text(0.38, yv + 0.07, lab, fontsize=FS*6.6, color=OI["grey"], ha="right")
    ax.set_xscale("log"); ax.set_xlim(1e-3, 0.4); ax.set_ylim(0, 3.0); pow10(ax, "x"); ax.set_xlabel(r"attack load $\Lambda$ (min$^{-1}$)")
    ax.set_ylabel("kill order  " + r"$\mathrm{d}\ln(\kappa_M-\alpha_0)/\mathrm{d}\ln\Lambda$", fontsize=FS*7.4); ax.legend(loc="upper left")
    ax = c; panel(ax, "C"); cols = [OI["blue"], OI["sky"], OI["green"], OI["orange"], OI["vermil"]]; fl = 3e-8
    for j, (r, cc) in enumerate(zip(cell["cooperativity"], cols)):
        k = np.array(r["kappa_c"]); xs = np.arange(1, 6); ok = k > 1e-12
        ax.plot(xs[ok], k[ok], "-o", color=cc, ms=3.6, label=rf"$\chi={r['chi']:.2f}$, $m_*={r['m_star']}$"); ax.plot(xs[~ok] + 0.08 * (j - 2), np.full((~ok).sum(), fl), "o", mfc="white", mec=cc, ms=4.2, mew=1.0)
    ax.axhspan(1e-8, 7e-8, color="#EEF1F4", lw=0, zorder=0); ax.text(5.35, 3.1e-8, "no kill (< $10^{-12}$ min$^{-1}$)", fontsize=FS*6.2, ha="right", va="center")
    ax.set_yscale("log"); ax.set_ylim(1e-8, 0.1); pow10(ax, "y"); ax.set_xticks(range(1, 6)); ax.set_xlim(0.6, 5.4)
    ax.set_xlabel("effectors touching the cell, $c$"); ax.set_ylabel(r"kill rate $\kappa$ (min$^{-1}$)"); ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.17), fontsize=FS*6.3, labelspacing=0.2)
    ax = d; panel(ax, "D"); hs = cell["hazard_steepness"]; hv = [("step" if np.isinf(r["h"]) else f"{int(r['h'])}") for r in hs]
    ax.bar(range(len(hs)), [r["ratio_to_meanfield"] for r in hs], color=OI["blue"], width=0.6); ax.set_xticks(range(len(hs))); ax.set_xticklabels(hv)
    for i, r in enumerate(hs): ax.text(i, r["ratio_to_meanfield"] + 0.01, f"{r['ratio_to_meanfield']:.2f}", ha="center", fontsize=FS*6.8)
    ax.set_xlabel(r"hazard steepness $h$  ($D_{1/2}$ = 45)"); ax.set_ylabel("critical load / mean-field load"); ax.set_ylim(0, 0.5); ax.set_xlim(-0.6, len(hs) - 0.4)
    save(fig, "fig2"); plt.close(fig)

# ===================================================================== Figure 3
def fig3():
    fig = plt.figure(figsize=(WIDTH, 5.3)); (a, b), (c, d) = grid(fig, 2, 2, 0.145, 0.985, 0.085, 0.95, 0.12, 0.135)
    ax = a; panel(ax, "A")
    for k, cc, nm in (("P", CP, "set P"), ("W", CW, "set W")):
        g = tip[k]["G"]; xi = np.array(g["xi"]); ax.plot(xi, g["G_per_h"], color=cc, label=nm)
        q1 = core[k]["q1"]; ax.plot(xi, ((core[k]["b"] - core[k]["a0"]) - q1 * core[k]["Lstar"] * xi) * H, color=cc, ls=(0, (4, 2)), lw=1.1)
    ax.axhline(0, color="k", lw=0.7); ax.axvline(1, color=SOFT, ls=(0, (1, 1.5)), lw=1.0); ax.set_xscale("log"); ax.set_xlim(0.1, 12); ax.set_ylim(-1.35, 0.1); dec(ax, "x")
    ax.set_xlabel(r"attack load relative to critical, $\Lambda/\Lambda^*$"); ax.set_ylabel(r"tumor growth rate $\lambda$ (h$^{-1}$)")
    l1 = ax.legend(loc="lower left"); ax.add_artist(l1)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color="k", lw=1.4), Line2D([], [], color="k", lw=1.1, ls=(0, (4, 2)))], labels=["cooperative theory", "single-hit model"], loc="lower left", bbox_to_anchor=(0.0, 0.2), frameon=True, framealpha=1, facecolor="white", edgecolor="none", borderpad=0.25)
    ax = b; panel(ax, "B"); nq = thr["nbar_vs_q1"]; q = np.array(nq["q1"]); cu = {k: np.array([np.nan if v is None else v for v in c_]) for k, c_ in nq["curves"].items()}
    ks = list(cu); ax.fill_between(q, cu[ks[2]], cu[ks[0]], color=OI["vermil"], alpha=0.2, lw=0); ax.plot(q, cu[ks[1]], color=OI["vermil"], label="cooperative theory")
    ma = (nq["b"] - nq["a0"]) * nq["massaction_tau"] / q; ax.plot(q, ma, color=OI["grey"], ls=(0, (4, 2)), label="single-hit model")
    ax.axvline(0.05, color=OI["green"], lw=2.0, alpha=0.55)
    ax.plot([core["P"]["q1"]], [core["P"]["nbar"]], "o", color=CP, ms=5.5, mec="white", mew=0.6, label="set P", zorder=5); ax.plot([core["W"]["q1"]], [core["W"]["nbar"]], "s", color=CW, ms=5.5, mec="white", mew=0.6, label="set W", zorder=5)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.004, 0.12); ax.set_ylim(0.05, 4.5); ax.set_xlabel(r"isolated-attack lethality $q_1$"); ax.set_ylabel(r"critical occupancy $\bar n^*$")
    ax.legend(handles=ax.get_legend_handles_labels()[0][:2], labels=ax.get_legend_handles_labels()[1][:2], loc="upper center", bbox_to_anchor=(0.47, 1.0), labelspacing=0.25, handlelength=2.87)  # 3 whole dashes
    ax.text(core["P"]["q1"], core["P"]["nbar"] * 0.78, "set P", ha="center", va="top", fontsize=FS*6.8); ax.text(core["W"]["q1"] * 0.92, core["W"]["nbar"] * 0.72, "set W", ha="right", va="top", fontsize=FS*6.8)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([0.005, 0.01, 0.02, 0.05, 0.1]); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100*v:g}%")); ax.xaxis.set_minor_formatter(NullFormatter())
    ax = c; panel(ax, "C"); names = [("rho", r"$\rho$ (repair)"), ("T", r"$\tau_a$ (contact)"), ("dh", r"$D_{1/2}$ (threshold)"), ("h", r"$h$ (steepness)"), ("aM", r"$\alpha_M$ (maximum rate)"), ("a0", r"$\alpha_0$ (basal rate)"), ("r", r"$b$ (division)")]
    y = np.arange(len(names)); w = 0.38
    for i, (k, cc) in enumerate((("P", CP), ("W", CW))):
        el = [thr["elasticities"][k][n_] + (1.0 if n_ == "T" else 0.0) for n_, _ in names]; ax.barh(y + (i - 0.5) * w, el, height=w, color=cc, label=("set P" if k == "P" else "set W"))
    ax.set_yticks(y); ax.set_yticklabels([l for _, l in names]); ax.invert_yaxis(); ax.axvline(0, color="k", lw=0.7); ax.set_xlabel(r"elasticity of $\bar n^*$"); ax.legend(loc="upper right", handlelength=0.9, handleheight=0.9, handletextpad=0.5)
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax = d; panel(ax, "D"); nb = np.array([s["nbar"] for s in band]); nma = np.array([s["nbar_massaction"] for s in band]); bins = np.geomspace(0.1, 8, 28)
    ax.hist(nma, bins=bins, color=OI["grey"], alpha=0.6, label="single-hit model"); ax.hist(nb, bins=bins, color=OI["vermil"], alpha=0.85, label="cooperative theory")
    ax.set_xscale("log"); ax.set_xlim(1e-3, 10); ax.set_ylim(0, 18); ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    for xv, lab, ha in ((1 / 250, "<1:250", "center"), (1 / 16, "1:16", "center"), (0.5, "1:2", "right"), (1.0, "1:1", "left")):
        ax.axvline(xv, color=OI["blue"], ls=(0, (1, 1.5)), lw=1.0); ax.text(xv * {"center": 1.0, "right": 1.06, "left": 0.94}[ha], 18.3, lab, fontsize=FS*6.4, va="bottom", ha=ha)
    ax.set_xlabel(r"critical effector : target ratio $E/T$"); ax.set_ylabel("parameter sets (of 64)"); ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.98), fontsize=FS*6.4, handlelength=1.1, frameon=True, framealpha=1, facecolor="white", edgecolor="none", borderpad=0.25)
    pow10(ax, "x")
    save(fig, "fig3"); plt.close(fig)

# ===================================================================== Figure 4
def fig4():
    fig = plt.figure(figsize=(WIDTH, 5.3)); (a, b), (c, d) = grid(fig, 2, 2, 0.095, 0.985, 0.085, 0.95, 0.115, 0.135)
    t = tip["W"]; x = np.array(t["x"]); ax = a; panel(ax, "A")
    ax.axhspan(0, 0.06, color=OI["vermil"], alpha=0.10, lw=0); ax.axhspan(-0.4, 0, color=OI["sky"], alpha=0.10, lw=0)
    for e, cc in zip(("0.0", "0.1", "0.3", "0.6"), (OI["black"], OI["blue"], OI["green"], OI["orange"])):
        ax.plot(x, t["rate_vs_x"][e], color=cc, label=rf"$\varepsilon$ = {e}"); ax.plot([1 - float(e)], [0], "o", color=cc, ms=4.6, mec="white", mew=0.6, zorder=5)
    ax.axhline(0, color="k", lw=0.7); ax.text(0.03, 0.045, "tumor grows", fontsize=FS*6.8, color=OI["vermil"], va="center"); ax.text(0.55, -0.3, "tumor shrinks", fontsize=FS*6.8, color=OI["blue"], va="center")
    ax.set_xlim(0, 1.6); ax.set_ylim(-0.4, 0.06); ax.set_xlabel(r"relative tumor size $x = T\;\bar{n}^{*}\!/E$"); ax.set_ylabel(r"per-capita growth rate (h$^{-1}$)"); ax.legend(loc="lower right")
    ax = b; panel(ax, "B"); ph = t["phase"]
    E = np.array(ph["0.1"]["E"]); ax.fill_between(E, 0, np.maximum(np.array(ph["0.1"]["Tstar"]), 0), color=OI["blue"], alpha=0.10, lw=0)
    for aa, cc in zip(("0.03", "0.1", "0.3"), (OI["orange"], OI["blue"], OI["green"])):
        E_ = np.array(ph[aa]["E"]); T_ = np.array(ph[aa]["Tstar"]); ok = T_ >= 0; ax.plot(E_[ok], T_[ok], color=cc, label=rf"$a\tau_a$ = {aa}")
    Tm = np.array(ph["0.1"]["Tstar_MA"]); ok = Tm >= 0; ax.plot(E[ok], Tm[ok], color=OI["grey"], ls=(0, (4, 2)), label="single-hit model")
    ax.text(30, 40, "controlled", color=OI["blue"], fontsize=FS*7.8, ha="center"); ax.text(9, 175, "escape", color=OI["vermil"], fontsize=FS*7.8, ha="center")
    ax.set_xlim(0, 40); ax.set_ylim(0, 300); ax.set_xlabel("effectors $E$"); ax.set_ylabel("tumor cells $T$"); ax.legend(loc="upper left")
    ax = c; panel(ax, "C"); fs = sorted(t["traj"], key=float); cm = ["#b30000", "#e34a33", "#fc8d59", "#9ecae1", "#4292c6", "#2171b5", "#08306b"]
    for f, cc in zip(fs, cm):
        tr = t["traj"][f]; th = np.array(tr["t_h"]); yv = np.maximum(np.array(tr["T_over_T0"]), 1e-4); m = th <= 189; ax.plot(th[m], yv[m], color=cc, label=f"{float(f):g}", solid_capstyle="round")
    ax.set_yscale("log"); ax.set_ylim(1e-3, 1e3); pow10(ax, "y"); ax.set_xlim(0, 192); ax.set_xticks([0, 48, 96, 144, 192]); ax.axhline(1, color=SOFT, lw=0.7, ls=(0, (1, 1.5)))
    ax.set_xlabel("time (h)"); ax.set_ylabel(r"tumor size $T/T_0$"); ax.legend(loc="lower right", title=r"$E/E_c$", title_fontsize=FS*6.6, fontsize=FS*6.3, labelspacing=0.12, ncol=2, columnspacing=0.8, handlelength=1.2)
    ax = d; panel(ax, "D"); cols = [OI["orange"], OI["green"], OI["blue"], OI["black"]]
    for (T0, v), cc in zip(t["assay"].items(), cols): ax.plot(v["E_over_Ec"], v["P_elim"], color=cc, label=rf"$T_0$ = {T0}")
    ax.set_xlabel(r"effectors relative to threshold, $E/E_c$"); ax.set_ylabel("elimination probability"); ax.set_xlim(0.6, 1.4); ax.set_ylim(-0.02, 1.02); ax.legend(loc="upper left")
    ins = ax.inset_axes([0.63, 0.16, 0.35, 0.36]); fsz = t["finite_size"]["rows"]; Tc = np.array([r["Tc"] for r in fsz]); w = np.array([r["width"] for r in fsz])
    ins.loglog(Tc, w[0] * (Tc / Tc[0]) ** -0.5, color=SOFT, lw=0.8); ins.loglog(Tc, w, "o", color=OI["vermil"], ms=3.2)
    ins.set_xlabel(r"$T_c$", fontsize=FS*6.4, labelpad=0); ins.set_ylabel("10–90% width", fontsize=FS*6.2, labelpad=1); ins.tick_params(labelsize=FS*5.8, length=2)
    ins.set_xlim(10, 3000); ins.set_ylim(0.03, 1.0)
    for A in (ins.xaxis, ins.yaxis):   # standard log axes: majors at powers of ten, unlabelled minors at 2..9 x 10^k
        A.set_major_locator(LogLocator(base=10, numticks=12)); A.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=12)); A.set_minor_formatter(NullFormatter())
        A.set_major_formatter(FuncFormatter(lambda v, _: r"$10^{%d}$" % round(np.log10(v))))
    ins.tick_params(which="minor", length=1.2)
    ins.set_aspect("equal", adjustable="box"); ins.set_anchor("SE")   # one decade = same length on both axes, so the drawn slope is the true -1/2
    save(fig, "fig4"); plt.close(fig)

# ===================================================================== Figure 5
def fig5():
    fig = plt.figure(figsize=(WIDTH, 2.55)); (a, b, c), = grid(fig, 1, 3, 0.085, 0.99, 0.18, 0.88, 0.1, 0)
    ax = a; panel(ax, "A", -0.27); kr = abm["killrate"]; colE = {60: OI["blue"], 100: OI["green"], 200: OI["vermil"]}
    ax.axhspan(0.88, 1.12, color="#E9EDF1", lw=0); ax.axhline(1, color="k", lw=0.7)
    for E in (60, 100, 200):
        rr = [r for r in kr if r["E"] == E]; ax.errorbar([r["E_over_T"] for r in rr], [r["ratio"] for r in rr], yerr=[[max(r["ratio"] - r["ratio_ci"][0], 0) for r in rr], [max(r["ratio_ci"][1] - r["ratio"], 0) for r in rr]],
                                                     fmt="o", color=colE[E], ms=3.2, label=f"E = {E}", capsize=2.6, capthick=0.9, elinewidth=0.9)
    ax.set_xscale("log"); dec(ax, "x"); ax.set_xlim(0.06, 10); ax.set_xlabel("effectors per tumor cell, $E/T$"); ax.set_ylabel("kill rate: theory / simulation"); ax.set_ylim(0.8, 1.9); ax.legend(loc="upper left", handletextpad=0.2)
    ax = b; panel(ax, "B", -0.27); s = abm["dt_series"]; dts = np.array([r["dt"] for r in s]); E50 = np.array([r["E50"] for r in s]); ci = np.array([r["ci"] for r in s])
    ax.axhline(abm["E_theory_ref"], color=OI["blue"], ls=(0, (4, 2)), lw=1.1, label="well-mixed theory")
    ax.errorbar(dts, E50, yerr=[np.maximum(E50 - ci[:, 0], 0), np.maximum(ci[:, 1] - E50, 0)], fmt="o-", color="k", ms=3.2, capsize=2.6, capthick=0.9, elinewidth=0.9, label="simulation")
    ax.set_xscale("log"); ax.set_xticks([0.125, 0.25, 0.5, 1]); ax.set_xticklabels(["0.125", "0.25", "0.5", "1"]); ax.set_xlim(0.1, 1.3); ax.set_ylim(70, 105); ax.minorticks_off()
    ax.set_xlabel("simulation time step (min)"); ax.set_ylabel(r"critical effectors $E_{50}$"); ax.legend(loc="lower left")
    ax = c; panel(ax, "C", -0.27); Lc = abm["licensing"]; f = np.array(Lc["f"]); P = np.array(Lc["P"]); lo = np.array(Lc["lo"]); hi = np.array(Lc["hi"])
    ax.axvspan(0.33, 0.92, color=OI["green"], alpha=0.12, lw=0)
    ax.plot(f, P, color=SOFT, lw=0.7, ls=(0, (2, 1.5))); ax.errorbar(f, P, yerr=[np.maximum(P - lo, 0), np.maximum(hi - P, 0)], fmt="o", color="k", ms=3.2, capsize=2.6, capthick=0.9, elinewidth=0.9)
    ax.set_xlabel("helpers converted to killers, $f$"); ax.set_ylabel("elimination probability"); ax.set_ylim(-0.05, 1.08); ax.set_xlim(-0.04, 1.04)
    save(fig, "fig5"); plt.close(fig)

# ===================================================================== Figure S1
def figS1():
    fig = plt.figure(figsize=(WIDTH, 2.8)); (a, b), = grid(fig, 1, 2, 0.085, 0.99, 0.2, 0.9, 0.12, 0)
    ax = a; panel(ax, "A", -0.17); th = abm["thresholds_dt1"]; lab = [rf"$\beta$ = {c_['a']:g}" + "\n" + rf"$T_0$ = {c_['T0']}" for c_ in th]; x = np.arange(len(th)); w = 0.27
    ax.bar(x - w, [c_["E50_abm"] for c_ in th], w, color="k", label="simulation", yerr=[[c_["E50_abm"] - c_["E50_ci"][0] for c_ in th], [c_["E50_ci"][1] - c_["E50_abm"] for c_ in th]], capsize=2.4, error_kw=dict(elinewidth=1.0, capthick=1.0, ecolor="#e41a1c", zorder=4))
    ax.bar(x, [c_["E_theory_g1"] for c_ in th], w, color=OI["blue"], label=r"well-mixed theory, $\zeta$ = 1"); ax.bar(x + w, [c_["E_theory_gcal"] for c_ in th], w, color=OI["orange"], label=rf"theory, $\zeta$ = {abm['zeta']:.2f}")
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=FS*6.4, linespacing=1.1); ax.tick_params(axis="x", length=0); ax.set_ylabel("effectors for 50% elimination"); ax.set_ylim(0, 165); ax.legend(loc="upper right", fontsize=FS*6.4)
    ax = b; panel(ax, "B", -0.17); names = dict(ref="0.03, 300 (reference)", high="0.06, 300", small="0.03, 150", low="0.015, 300", big="0.03, 500"); cols = dict(ref="k", high=OI["vermil"], small=OI["green"], low=OI["blue"], big=OI["orange"])
    for k in names:
        pts = [(r["dt"], 100 * r["over_g1"][k]) for r in abm["dt_series"] if k in r["over_g1"]]; ax.plot([p_[0] for p_ in pts], [p_[1] for p_ in pts], "-o", color=cols[k], ms=3.6, label=names[k])
    ax.set_xscale("log"); ax.set_xticks([0.125, 0.25, 0.5, 1]); ax.set_xticklabels(["0.125", "0.25", "0.5", "1"]); ax.minorticks_off(); ax.set_xlim(0.1, 1.3)
    ax.set_xlabel("simulation time step (min)"); ax.set_ylabel(r"theory overestimates $E_{50}$ by (%)"); ax.legend(loc="upper left", title=r"$\beta$, $T_0$", title_fontsize=FS*6.6, fontsize=FS*6.3); ax.set_ylim(0, 40)
    save(fig, "figS1"); plt.close(fig)

if __name__ == "__main__":
    import sys
    for k in (sys.argv[1:] or ["1", "2", "3", "4", "5", "S1"]): globals()["fig" + k](); print("figure", k, "done")
