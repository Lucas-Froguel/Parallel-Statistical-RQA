"""Figures for the paper, from the CSV files in results/.

Usage: .venv/bin/python paper/figures.py
Colour encodes the system (fixed order), marker fill and line style encode the
estimator, so no figure relies on colour alone.
"""
import csv
import pathlib
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES, OUT = ROOT / "results", ROOT / "paper" / "figures"
OUT.mkdir(exist_ok=True)

COLORS = {"noise": "#257de0", "logistic": "#f47230", "lorenz": "#00b894", "pink": "#f2a600"}
MARKERS = {"noise": "o", "logistic": "s", "lorenz": "^", "pink": "D"}
LABELS = {"noise": "White noise", "logistic": "Logistic map", "lorenz": "Lorenz", "pink": "1/f noise"}
INK, MUTED = "#191919", "#666666"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.grid": True, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.4, "lines.markersize": 4.5,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def load(name):
    with open(RES / name) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def by(rows, key):
    out = defaultdict(list)
    for r in rows:
        out[r[key]].append(r)
    return out


def style_handles(fig, entries):
    """Legend for estimator styles, in neutral ink, below the panels."""
    handles = [plt.Line2D([], [], **{"color": MUTED, **spec}) for _, spec in entries]
    return fig.legend(handles, [name for name, _ in entries], loc="upper center", ncol=len(entries),
                      bbox_to_anchor=(0.5, -0.02))


def system_legend(fig, systems):
    handles = [plt.Line2D([], [], color=COLORS[s], marker=MARKERS[s], ls="-") for s in systems]
    fig.legend(handles, [LABELS[s] for s in systems], loc="upper center", ncol=len(systems),
               bbox_to_anchor=(0.5, 1.03))


def fig_truncation_law():
    rows = [r for r in load("bias_vs_q.csv") if r["eps"] == 0.1 and r["q"] >= 4]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    for ax, quant in zip(axes, ("DET", "LAM")):
        for sysname, rs in by(rows, "system").items():
            q = [r["q"] for r in rs]
            ax.plot(q, [-r[f"pred_{quant}"] / r[quant] for r in rs], color=COLORS[sysname], lw=1.2)
            # keep the points that are resolved: bias at least twice its standard error
            ok = [r for r in rs if -r[f"bias_ros_{quant}"] > 2 * r[f"se_ros_{quant}"]]
            ax.errorbar([r["q"] for r in ok], [-r[f"bias_ros_{quant}"] / r[quant] for r in ok],
                        yerr=[2 * r[f"se_ros_{quant}"] / r[quant] for r in ok], ls="none",
                        marker=MARKERS[sysname], color=COLORS[sysname], mfc="white", mew=1.1,
                        elinewidth=0.8, capsize=0)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("block size $q$"); ax.set_title(quant, fontsize=9, loc="left")
    axes[0].set_ylabel("relative underestimation")
    style_handles(fig, [("measured, isolated blocks (bars: 2 s.e.)", dict(marker="o", ls="none", mfc="white")),
                        ("truncation law", dict(ls="-"))])
    system_legend(fig, ["noise", "logistic", "lorenz"])
    fig.savefig(OUT / "truncation_law.pdf"); plt.close(fig)


def _orig_vs_halo(rows, xkey, xlabel, fname, floor=False, se=False):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    for ax, quant in zip(axes, ("DET", "LAM")):
        for sysname, rs in by(rows, "system").items():
            x = [r[xkey] for r in rs]
            c = COLORS[sysname]
            ax.plot(x, [r[f"E_orig_{quant}"] for r in rs], ls="--", marker=MARKERS[sysname],
                    color=c, mfc="white", mew=1.1)
            ax.plot(x, [r[f"E_halo_{quant}"] for r in rs], ls="-", marker=MARKERS[sysname], color=c)
            if floor:
                ax.axhline(rs[0][f"floor_{quant}"], color=c, lw=0.8, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(xlabel); ax.set_title(quant, fontsize=9, loc="left")
    axes[0].set_ylabel("relative RMSE")
    entries = [("original (isolated blocks, mean of ratios)", dict(marker="o", ls="--", mfc="white")),
               ("halo, ratio of sums", dict(marker="o", ls="-"))]
    if floor:
        entries.append(("truncation law", dict(ls=":")))
    style_handles(fig, entries)
    system_legend(fig, ["noise", "logistic", "lorenz"])
    fig.savefig(OUT / fname); plt.close(fig)


def fig_error_vs_q():
    rows = [r for r in load("bias_vs_q.csv") if r["eps"] == 0.1]
    _orig_vs_halo(rows, "q", "block size $q$  ($n = K/q$ blocks)", "error_vs_q.pdf")


def fig_error_vs_n():
    _orig_vs_halo(load("error_vs_n.csv"), "n", "number of blocks $n$  ($q = 100$)", "error_vs_n.pdf", floor=True)


def fig_error_vs_K():
    _orig_vs_halo(load("error_vs_K.csv"), "K", "series length $K$  ($q = 100$, $n = K/q$)", "error_vs_K.pdf", floor=True)


def fig_cost():
    rows = load("cost_vs_K.csv")
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    for sysname, rs in by(rows, "system").items():
        ax.plot([r["K"] for r in rs], [r["evals"] for r in rs], marker=MARKERS[sysname],
                color=COLORS[sysname], label=LABELS[sysname])
    ks = sorted({r["K"] for r in rows})
    ax.plot(ks, [k * k for k in ks], color=MUTED, ls=":", lw=1.0)
    ax.annotate("full plot, $K^2$", (ks[1], ks[1] ** 2), textcoords="offset points", xytext=(6, -10),
                color=MUTED, fontsize=8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("series length $K$"); ax.set_ylabel("distance evaluations (tolerance 0.01)")
    ax.legend(loc="center right")
    fig.savefig(OUT / "cost_vs_K.pdf"); plt.close(fig)


def fig_efficiency():
    rows = load("efficiency_vs_q.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    for ax, quant in zip(axes, ("DET", "LAM")):
        for sysname, rs in by(rows, "system").items():
            ax.plot([r["q"] for r in rs], [r[f"evals_{quant}"] for r in rs], marker=MARKERS[sysname],
                    color=COLORS[sysname])
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xlabel("block size $q$"); ax.set_title(quant, fontsize=9, loc="left")
    axes[0].set_ylabel("distance evaluations for s.e. = 0.01")
    system_legend(fig, ["noise", "logistic", "lorenz", "pink"])
    fig.savefig(OUT / "efficiency_vs_q.pdf"); plt.close(fig)


def fig_colored():
    rows = load("colored_noise.csv")
    shades = {100.0: "#84b9f3", 200.0: "#257de0", 400.0: "#0e3d7e"}   # one hue, light to dark
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    for ax, quant in zip(axes, ("DET", "LAM")):
        for q, rs in by(rows, "q").items():
            b = [r["beta"] for r in rs]
            ax.plot(b, [r[f"E_orig_{quant}"] for r in rs], ls="--", marker="o", mfc="white", mew=1.1, color=shades[q])
            ax.plot(b, [r[f"E_halo_{quant}"] for r in rs], ls="-", marker="o", color=shades[q], label=f"$q={int(q)}$")
        ax.set_yscale("log")
        ax.set_xlabel(r"spectral exponent $\beta$"); ax.set_title(quant, fontsize=9, loc="left")
    axes[0].set_ylabel("relative RMSE")
    axes[1].legend(*axes[0].get_legend_handles_labels(), loc="lower left")
    style_handles(fig, [("original", dict(marker="o", ls="--", mfc="white")),
                        ("halo, ratio of sums", dict(marker="o", ls="-"))])
    fig.savefig(OUT / "colored_noise.pdf"); plt.close(fig)


def fig_halo():
    """Schematic: the same block analysed in isolation and with its halo."""
    from matplotlib.patches import Rectangle
    N, lo, q = 10, 3, 4                       # patch size, first block row/column, block size
    lines = {"A": [(2, 2), (3, 3)], "B": [(4, 5), (5, 6)], "C": [(6, 4), (7, 5), (8, 6)]}
    single = [(3, 6)]
    decor = [(0, 6), (1, 7), (8, 1), (9, 2), (1, 0), (6, 9), (0, 3)]
    rec = set(sum(lines.values(), [])) | set(single) | set(decor)
    inblock = lambda c: lo <= c[0] < lo + q and lo <= c[1] < lo + q
    inhalo = lambda c: lo - 1 <= c[0] <= lo + q and lo - 1 <= c[1] <= lo + q

    def classify(visible):
        """Cells of the block on a diagonal line of length >= 2, using only `visible` cells."""
        seen = {c for c in rec if visible(c)}
        return {c for c in seen if inblock(c) and
                ((c[0] - 1, c[1] - 1) in seen or (c[0] + 1, c[1] + 1) in seen)}

    truth = classify(lambda c: True)
    panels = [("(a) full plot", lambda c: True, None),
              ("(b) isolated block", inblock, classify(inblock)),
              ("(c) block with halo", inhalo, classify(inhalo))]
    BLUE, ORANGE, GREY, FAINT = "#257de0", "#f47230", "#9c9c9c", "#e6e6e6"
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.0))
    for ax, (title, visible, online) in zip(axes, panels):
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.set_xlim(0, N); ax.set_ylim(N, 0); ax.set_aspect("equal"); ax.axis("off"); ax.grid(False)
        for r in range(N):
            for c in range(N):
                shown = visible((r, c))
                face = "white" if shown else "#f6f6f6"
                ax.add_patch(Rectangle((c, r), 1, 1, fc=face, ec=FAINT, lw=0.5))
                if (r, c) not in rec:
                    continue
                if not shown:                                   # not read by the estimator
                    ax.add_patch(Rectangle((c + .2, r + .2), .6, .6, fc="none", ec="#c8c8c8", lw=0.8, ls=":"))
                elif online is None or not inblock((r, c)):     # read, but not a cell of the block
                    ax.add_patch(Rectangle((c + .14, r + .14), .72, .72, fc=GREY, ec="none"))
                elif (r, c) in online:
                    ax.add_patch(Rectangle((c + .1, r + .1), .8, .8, fc=BLUE, ec="none"))
                elif (r, c) in truth:                           # on a line, but counted as isolated
                    ax.add_patch(Rectangle((c + .1, r + .1), .8, .8, fc="white", ec=ORANGE, lw=1.6))
                    ax.plot([c + .3, c + .7], [r + .3, r + .7], color=ORANGE, lw=1.6)
                    ax.plot([c + .3, c + .7], [r + .7, r + .3], color=ORANGE, lw=1.6)
                else:                                           # truly isolated
                    ax.add_patch(Rectangle((c + .1, r + .1), .8, .8, fc="white", ec=INK, lw=1.2))
        if online is not None and visible is inhalo:
            ax.add_patch(Rectangle((lo - 1, lo - 1), q + 2, q + 2, fc="none", ec=BLUE, lw=1.1, ls="--"))
            ax.annotate("halo, width $\\ell-1$", (lo + q + 1, lo - 1), xytext=(lo + q + 1.2, lo - 2.2), fontsize=7.5,
                        color=INK, ha="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
        ax.add_patch(Rectangle((lo, lo), q, q, fc="none", ec=INK, lw=1.6))
        if online is not None:
            nrec = sum(1 for c in rec if inblock(c))
            ax.text(N / 2, N + 0.9, f"{len(online)} of {nrec} on a line,  DET = {len(online) / nrec:.1f}",
                    ha="center", fontsize=8)
        else:
            ax.text(lo - 0.3, lo + q / 2, "block, $q = 4$", ha="right", va="center", rotation=90, fontsize=7.5)
            nrec = sum(1 for c in rec if inblock(c))
            ax.text(N / 2, N + 0.9, f"truth: {len(truth)} of {nrec} on a line,  DET = {len(truth) / nrec:.1f}",
                    ha="center", fontsize=8)
    handles = [Rectangle((0, 0), 1, 1, fc=BLUE, ec="none"), Rectangle((0, 0), 1, 1, fc="white", ec=INK, lw=1.2),
               plt.Line2D([], [], marker="X", ls="none", mfc="white", mec=ORANGE, mew=1.4, ms=8),
               Rectangle((0, 0), 1, 1, fc=GREY, ec="none"),
               Rectangle((0, 0), 1, 1, fc="none", ec="#c8c8c8", ls=":")]
    fig.legend(handles, ["counted on a line", "counted as isolated", "on a line, wrongly counted as isolated",
                         "recurrent cell that is read", "recurrent cell that is not read"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06), handlelength=1.2)
    fig.savefig(OUT / "halo.pdf"); plt.close(fig)


def fig_entropy_bounds():
    rows = load("entropy_bounds.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9))
    for ax, sysname in zip(axes, ("noise", "logistic", "lorenz")):
        rs = [r for r in rows if r["system"] == sysname]
        c = COLORS[sysname]
        n = [r["n"] for r in rs]
        ax.fill_between(n, [r["lower"] for r in rs], [r["upper"] for r in rs], color=c, alpha=0.15, lw=0)
        ax.plot(n, [r["upper"] for r in rs], color=c, ls="-")
        ax.plot(n, [r["lower"] for r in rs], color=c, ls="--")
        ax.axhline(rs[0]["exact"], color=INK, lw=0.8, ls=":")
        sm = [r for r in rs if r["evals"] > 0]
        for key in ("lower", "upper"):
            ax.errorbar([r["n"] for r in sm], [r[f"{key}_s"] for r in sm], yerr=[2 * r[f"{key}_se"] for r in sm],
                        ls="none", marker=MARKERS[sysname], color=c, mfc="white", mew=1.1, elinewidth=0.8)
        ax.set_title(LABELS[sysname], fontsize=9, loc="left")
        ax.set_xlabel("depth $n$")
        ax.set_xlim(2, {"noise": 10, "logistic": 24, "lorenz": 60}[sysname])
    axes[0].set_ylabel("line-length entropy")
    style_handles(fig, [("upper bound", dict(ls="-")), ("lower bound", dict(ls="--")),
                        ("exact value", dict(ls=":", color=INK)),
                        ("from sampled blocks (bars: 2 s.e.)", dict(marker="o", ls="none", mfc="white"))])
    fig.tight_layout()
    fig.savefig(OUT / "entropy_bounds.pdf"); plt.close(fig)


def fig_benchmark(threads=16):
    rows = [r for r in load(f"compare_rma_t{threads}.csv") if r["K"] == 100000.0]
    series = [("RMA.jl", 1.0, "RecurrenceMicrostatesAnalysis.jl", dict(color="#f47230", marker="s", ls="-")),
              ("StatRQA", 32.0, "this work, $q=32$", dict(color="#257de0", marker="o", ls="-")),
              ("StatRQA", 8.0, "this work, $q=8$", dict(color="#257de0", marker="o", ls="--", mfc="white", mew=1.1))]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True, sharey="row")
    for i, quant in enumerate(("DET", "LAM")):
        for j, sysname in enumerate(("noise", "logistic", "lorenz")):
            ax = axes[i, j]
            for method, q, label, spec in series:
                rs = [r for r in rows if r["system"] == sysname and r["method"] == method and r["q"] == q]
                ax.plot([1e3 * r[f"time_{quant}"] for r in rs], [r[f"rmse_{quant}"] for r in rs], label=label, **spec)
            ax.set_xscale("log"); ax.set_yscale("log")
            if i == 0:
                ax.set_title(LABELS[sysname], fontsize=9, loc="left")
            if i == 1:
                ax.set_xlabel("wall time (ms)")
            if j == 0:
                ax.set_ylabel(f"RMSE of {quant}")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04))
    fig.savefig(OUT / f"benchmark_t{threads}.pdf"); plt.close(fig)


def fig_gpu():
    rows = load("compare_gpu.csv")
    series = [("RMA.jl CPU", "RMA.jl, CPU", dict(color="#f47230", marker="s", ls="--", mfc="white", mew=1.1)),
              ("RMA.jl GPU", "RMA.jl, GPU", dict(color="#f47230", marker="s", ls="-")),
              ("StatRQA CPU", "this work, CPU", dict(color="#257de0", marker="o", ls="--", mfc="white", mew=1.1)),
              ("StatRQA GPU", "this work, GPU", dict(color="#257de0", marker="o", ls="-"))]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True, sharey="row")
    for i, quant in enumerate(("DET", "LAM")):
        for j, sysname in enumerate(("noise", "logistic", "lorenz")):
            ax = axes[i, j]
            for method, label, spec in series:
                rs = [r for r in rows if r["system"] == sysname and r["method"] == method]
                ax.plot([1e3 * r[f"time_{quant}"] for r in rs], [r[f"rmse_{quant}"] for r in rs], label=label, **spec)
            ax.set_xscale("log"); ax.set_yscale("log")
            if i == 0:
                ax.set_title(LABELS[sysname], fontsize=9, loc="left")
            if i == 1:
                ax.set_xlabel("wall time (ms)")
            if j == 0:
                ax.set_ylabel(f"RMSE of {quant}")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.04))
    fig.savefig(OUT / "benchmark_gpu.pdf"); plt.close(fig)


def fig_benchmark_1():
    fig_benchmark(1)


if __name__ == "__main__":
    for f in (fig_halo, fig_truncation_law, fig_error_vs_q, fig_error_vs_n, fig_error_vs_K, fig_cost,
              fig_efficiency, fig_colored, fig_benchmark, fig_benchmark_1, fig_gpu, fig_entropy_bounds):
        try:
            f(); print("ok  ", f.__name__)
        except FileNotFoundError as e:
            print("skip", f.__name__, "-", e.filename)
