"""Figure style: print style (sans-serif, >= 7 pt at print size, 178 mm double-column width), Okabe-Ito colours."""
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442", blue="#0072B2", vermil="#D55E00", purple="#CC79A7", grey="#7f7f7f")
CP, CW = OI["blue"], OI["vermil"]          # parameter sets P (computational) and W (imaging-anchored)
WIDTH = 7.0                                 # inches (178 mm)
def setup():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold",
        "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.2,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.minor.size": 1.8, "ytick.minor.size": 1.8, "lines.linewidth": 1.6, "lines.markersize": 4.5, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True,
        "svg.fonttype": "none", "svg.hashsalt": "cokill-newton"})
def panel(ax, letter, x=-0.17, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="left")
def save(fig, name, outdir):
    """PDF (vector), PNG (300 dpi) and SVG with live text (editable in Inkscape/Illustrator; Arial-compatible font stack)."""
    import os, re
    fig.savefig(os.path.join(outdir, name + ".pdf")); fig.savefig(os.path.join(outdir, name + ".png"), dpi=300)
    svgdir = os.path.join(outdir, "svg"); os.makedirs(svgdir, exist_ok=True); p = os.path.join(svgdir, name + ".svg")
    fig.savefig(p, format="svg")
    t = open(p, encoding="utf-8").read()
    t = t.replace("'Liberation Sans'", "'Arial', 'Liberation Sans', Helvetica, sans-serif").replace("Liberation Sans", "Arial, Liberation Sans, Helvetica, sans-serif") if False else t.replace("'Liberation Sans'", "Arial, 'Liberation Sans', Helvetica, sans-serif")
    open(p, "w", encoding="utf-8").write(t)
