"""EDS-2026-0083.R1 -> R2: main-text figures without the upstream-only panel, the upstream-only
supplementary figure (all from committed CSVs; nothing is refitted). The pipeline schematic is
in rev2_eds_fig_pipeline.py.

fig1_coverage        Protocol B coverage (calibrated members) by level, local-only and combined;
                     units as lines, labelled at L20; range of null-refit coverage shaded;
                     nominal 0.95 dashed, the 0.90 counting threshold as a hairline
fig2_net_inflation   net inflation (mean signed divergence, contaminated minus null) by benchmark
                     quintile, local-only and combined
fig3_conformal       coverage before and after LOBO split conformal calibration, two tracks
fig4_width           interval width ratio (after / before) by level, two tracks
fig3alt_conformal_width  figures 3 and 4 as one three-panel figure (optional)
figS_upstream        the four panels of the upstream-only track, for the supplement
Outputs: figures/rev2_eds/<name>.pdf and .png (300 dpi).

TERM_NET and TERM_WIDTH hold the two names still to be agreed with the text; change them here.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
R = REPO / "reports/rev_eds"
FIG = REPO / "figures/rev2_eds"
TERM_NET = "net inflation"                      # R1: "excess divergence over the null"
TERM_WIDTH = "interval width ratio (after / before)"   # R1: "width inflation factor"
MAIN = [("local_only", "local-only"), ("combined", "combined")]
UP = ("upstream_only", "upstream-only")
LEVELS = [3, 10, 20]
LEVEL_COLS = ["#9ecae1", "#3182bd", "#08306b"]
TRACK_COLS = {"local_only": "#1b9e77", "upstream_only": "#d95f02", "combined": "#7570b3"}
UNITS = {
    "Astacus_astacus": (r"$\it{A.\,astacus}$", r"$\it{A.\,ast.}$"),
    "Austropotamobius_fulcisianus_pooled": (r"$\it{A.\,fulcisianus}$", r"$\it{A.\,ful.}$"),
    "Austropotamobius_torrentium_pooled": (r"$\it{A.\,torrentium}$", r"$\it{A.\,tor.}$"),
    "Faxonius_limosus_alien": (r"$\it{F.\,limosus}$", r"$\it{F.\,lim.}$"),
    "Pacifastacus_leniusculus_alien": (r"$\it{P.\,leniusculus}$", r"$\it{P.\,len.}$"),
    "Pontastacus_leptodactylus_pooled": (r"$\it{P.\,leptodactylus}$", r"$\it{P.\,lep.}$"),
    "Procambarus_clarkii_alien": (r"$\it{P.\,clarkii}$ (non-native)", r"$\it{P.\,cla.}$ (non-nat.)"),
    "Procambarus_clarkii_native": (r"$\it{P.\,clarkii}$ (native)", r"$\it{P.\,cla.}$ (native)"),
}
UNIT_COLS = dict(zip(UNITS, ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#000000", "#56B4E9", "#F0E442"]))
UNIT_MARK = dict(zip(UNITS, ["o", "s", "^", "D", "v", "P", "X", "*"]))
NOMINAL, THRESH = 0.95, 0.90
INK, MUTED = "0.15", "0.45"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "0.3", "xtick.color": "0.3",
                     "ytick.color": "0.3", "axes.labelcolor": INK, "text.color": INK})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})  # byte-stable
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote figures/rev2_eds/{name}.pdf and .png")


def panel_platt():
    pan = pd.read_csv(R / "protocol_b_platt_panel.csv")
    return pan[pan["method"] == "platt"]


def null_platt():
    nul = pd.read_csv(R / "null_coverage.csv", keep_default_na=False, na_values=[""])  # "null" is an NA token
    nul = nul[(nul["method"] == "platt") & (nul["source"] == "null")]
    expected = len(panel_platt())          # 72 in R1; on the repaired table A. fulcisianus cannot reach 20%
    assert len(nul) == expected, f"expected {expected} null conditions, found {len(nul)}"
    return nul


def level_axis(ax, ticks):
    ax.set_xticks(list(ticks))
    ax.set_xticklabels(["L3", "L10", "L20"])
    ax.set_xlabel("contamination level")


def spread(y, gap):
    """Move label positions apart so that neighbours are at least `gap` apart, keeping their order."""
    order = np.argsort(y)
    pos = np.asarray(y, dtype=float)[order].copy()
    for _ in range(200):
        moved = False
        for i in range(1, len(pos)):
            d = pos[i] - pos[i - 1]
            if d < gap - 1e-9:
                shift = (gap - d) / 2
                pos[i - 1] -= shift
                pos[i] += shift
                moved = True
        if not moved:
            break
    out = np.empty_like(pos)
    out[order] = pos
    return out


def coverage_panel(ax, pan, nul, track, ylim, label_units=True):
    n = nul[nul["track"] == track].groupby("level")["coverage"].agg(["min", "max"])
    ax.fill_between(n.index, n["min"], n["max"], color="0.55", alpha=0.4, lw=0, zorder=0)
    ax.axhline(NOMINAL, ls="--", color="0.2", lw=0.8, zorder=1)
    ax.axhline(THRESH, color="0.55", lw=0.6, zorder=1)
    ends, shown = [], []
    for ed in UNITS:
        d = pan[(pan["entity_dir"] == ed) & (pan["track"] == track)].sort_values("level")
        if d.empty:
            continue
        ax.plot(d["level"], d["coverage"], "-", marker=UNIT_MARK[ed], color=UNIT_COLS[ed], mec="0.25", mew=0.4,
                ms=3.8, lw=1.1, zorder=3)
        ends.append(float(d["coverage"].iloc[-1]))
        shown.append((ed, int(d["level"].iloc[-1])))   # a unit may not reach 20% (A. fulcisianus on v1)
    level_axis(ax, LEVELS)
    ax.set_ylim(*ylim)
    if label_units:
        gap = (ylim[1] - ylim[0]) * 0.052
        ypos = spread(ends, gap)
        for (ed, last), y0, y1 in zip(shown, ends, ypos):
            ax.plot([20.25, 21.0], [y0, y1], color="0.6", lw=0.4, clip_on=False, zorder=2)
            name = UNITS[ed][1] + ("" if last == 20 else f" (to {last}%)")
            ax.text(21.15, y1, name, fontsize=6, va="center", ha="left", color=INK, clip_on=False)
        ax.set_xlim(2.2, 20.4)
    print(f"  {track}: null-refit coverage range " +
          ", ".join(f"L{lvl} {r['min']:.3f}-{r['max']:.3f}" for lvl, r in n.iterrows()))


def fig1():
    pan, nul = panel_platt(), null_platt()
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.9), sharey=True)
    print("fig1:")
    for ax, (t, tl), letter in zip(axes, MAIN, "ab"):
        coverage_panel(ax, pan, nul, t, (0.63, 1.008))
        ax.set_title(f"({letter}) {tl}", loc="left")
    axes[0].set_ylabel("coverage of the clean benchmark")
    h = [Line2D([], [], ls="--", color="0.2", lw=0.8, label="nominal 0.95"),
         Line2D([], [], color="0.55", lw=0.6, label="0.90, below which a condition counts as miscovered"),
         plt.Rectangle((0, 0), 1, 1, fc="0.55", alpha=0.4, lw=0, label="null refits, range over units")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=5.5)
    save(fig, "fig1_coverage")


def inflation_panel(ax, b, track):
    for lvl, col in zip(LEVELS, LEVEL_COLS):
        d = b[(b["track"] == track) & (b["level"] == lvl)]
        for _, g in d.groupby("entity_dir"):
            g = g.sort_values("bin")
            ax.plot(g["bin"] + 1, g["excess"], color=col, alpha=0.3, lw=0.7)
        m = d.groupby("bin")["excess"].mean()
        ax.plot(m.index + 1, m.values, "-o", color=col, lw=1.8, ms=3.5, label=f"L{lvl}")
    ax.axhline(0, color="0.3", lw=0.6)
    ax.set_xticks([1, 2, 3, 4, 5])


def fig2():
    b = pd.read_csv(R / "protocol_b_platt_bins.csv")
    b = b[b["method"] == "platt"]
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.6), sharey=True)
    for ax, (t, tl), letter in zip(axes, MAIN, "ab"):
        inflation_panel(ax, b, t)
        ax.set_title(f"({letter}) {tl}", loc="left")
        ax.set_xlabel("quintile of benchmark suitability (1 = lowest)")
    axes[0].set_ylabel(TERM_NET)
    axes[0].legend(loc="upper left", title="mean over units", frameon=True, facecolor="white", edgecolor="none",
                   framealpha=0.9, borderpad=0.3)
    fig.tight_layout()
    save(fig, "fig2_net_inflation")
    m = b[b["track"].isin([t for t, _ in MAIN])].groupby(["track", "level", "bin"])["excess"].mean().unstack()
    print("fig2 means over units by quintile:\n" + m.round(4).to_string())


def conformal_panel(ax, pan, track, ylim):
    d = pan[pan["track"] == track]
    for i, lvl in enumerate(LEVELS):
        dl = d[d["level"] == lvl]
        for _, r in dl.iterrows():
            c = UNIT_COLS[r["entity_dir"]]
            m = UNIT_MARK[r["entity_dir"]]
            ax.plot([i - 0.14, i + 0.14], [r["coverage_uncorrected"], r["coverage_conformal"]], color="0.8", lw=0.5,
                    zorder=1)
            ax.plot(i - 0.14, r["coverage_uncorrected"], marker=m, color=c, mec="0.25", mew=0.3, ms=3.2, alpha=0.55,
                    zorder=2)
            ax.plot(i + 0.14, r["coverage_conformal"], marker=m, color=c, mec="0.25", mew=0.3, ms=3.2, zorder=2)
        ax.plot([i - 0.25, i - 0.03], [dl["coverage_uncorrected"].mean()] * 2, color="k", lw=1.6, zorder=4)
        ax.plot([i + 0.03, i + 0.25], [dl["coverage_conformal"].mean()] * 2, color="k", lw=1.6, zorder=4)
    ax.axhline(NOMINAL, ls="--", color="0.2", lw=0.8, zorder=0)
    level_axis(ax, range(3))
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(*ylim)


def conformal_handles():
    h = [Line2D([], [], marker=UNIT_MARK[u], ls="", color=UNIT_COLS[u], mec="0.25", mew=0.3, ms=4, label=UNITS[u][0])
         for u in UNITS]
    h += [Line2D([], [], color="k", lw=1.6, label="mean over units"),
          Line2D([], [], ls="--", color="0.2", lw=0.8, label="nominal 0.95")]
    return h


def fig3():
    pan = panel_platt()
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 3.1), sharey=True)
    for ax, (t, tl), letter in zip(axes, MAIN, "ab"):
        conformal_panel(ax, pan, t, (0.63, 1.008))
        ax.set_title(f"({letter}) {tl}", loc="left")
        ax.text(0.02, 0.03, "left of each pair: before;  right: after", transform=ax.transAxes, fontsize=6,
                color=MUTED)
    axes[0].set_ylabel("coverage of the clean benchmark")
    fig.legend(handles=conformal_handles(), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02),
               fontsize=6.5, columnspacing=1.2, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    save(fig, "fig3_conformal")


def width_panel(ax, pan, tracks):
    rng = np.random.default_rng(1)
    offs = np.linspace(-0.14, 0.14, len(tracks)) if len(tracks) > 1 else [0.0]
    for off, (t, tl) in zip(offs, tracks):
        for i, lvl in enumerate(LEVELS):
            v = pan[(pan["track"] == t) & (pan["level"] == lvl)]["width_inflation_factor"].to_numpy()
            x = i + off + rng.uniform(-0.05, 0.05, len(v))
            ax.scatter(x, v, s=10, color=TRACK_COLS[t], alpha=0.75, lw=0, label=tl if i == 0 else None, zorder=2)
            ax.plot([i + off - 0.1, i + off + 0.1], [np.median(v)] * 2, color=TRACK_COLS[t], lw=2, zorder=3)
    ax.axhline(1, color="0.3", lw=0.6)
    level_axis(ax, range(3))
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel(TERM_WIDTH)


def fig4():
    pan = panel_platt()
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    width_panel(ax, pan, MAIN)
    ax.legend(frameon=False, loc="upper left", title="points: units; bars: medians")
    fig.tight_layout()
    save(fig, "fig4_width")
    for t, tl in MAIN:
        a_ = pan[pan["track"] == t]
        print(f"fig4 {tl:11s} medians " + " ".join(
            f"L{l} {a_[a_['level'] == l]['width_inflation_factor'].median():.2f}" for l in LEVELS))


def fig3alt():
    pan = panel_platt()
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 3.0), gridspec_kw={"width_ratios": [1, 1, 0.95]})
    for ax, (t, tl), letter in zip(axes[:2], MAIN, "ab"):
        conformal_panel(ax, pan, t, (0.63, 1.008))
        ax.set_title(f"({letter}) coverage, {tl}", loc="left")
        ax.text(0.02, 0.03, "left of each pair: before;  right: after", transform=ax.transAxes, fontsize=6,
                color=MUTED)
    axes[0].set_ylabel("coverage of the clean benchmark")
    axes[1].set_yticklabels([])
    width_panel(axes[2], pan, MAIN)
    axes[2].set_title("(c) cost in width", loc="left")
    axes[2].legend(frameon=False, loc="upper left", fontsize=6.5)
    fig.legend(handles=conformal_handles(), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02),
               fontsize=6.5, columnspacing=1.2, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    save(fig, "fig3alt_conformal_width")


def figS_upstream():
    pan, nul = panel_platt(), null_platt()
    b = pd.read_csv(R / "protocol_b_platt_bins.csv")
    b = b[b["method"] == "platt"]
    t, tl = UP
    fig, axes = plt.subplots(2, 2, figsize=(6.7, 5.2))
    print("figS_upstream:")
    coverage_panel(axes[0, 0], pan, nul, t, (0.40, 1.01))
    axes[0, 0].set_ylabel("coverage of the clean benchmark")
    axes[0, 0].set_title("(a) coverage", loc="left")
    inflation_panel(axes[0, 1], b, t)
    axes[0, 1].set_xlabel("quintile of benchmark suitability\n(1 = lowest)")
    axes[0, 1].set_ylabel(TERM_NET)
    axes[0, 1].legend(loc="upper left", title="mean over units", frameon=True, facecolor="white", edgecolor="none",
                      framealpha=0.9, borderpad=0.3)
    axes[0, 1].set_title(f"(b) {TERM_NET}", loc="left")
    conformal_panel(axes[1, 0], pan, t, (0.40, 1.01))
    axes[1, 0].set_ylabel("coverage of the clean benchmark")
    axes[1, 0].set_title("(c) before and after conformal calibration", loc="left")
    width_panel(axes[1, 1], pan, [UP])
    axes[1, 1].set_title("(d) cost in width", loc="left")
    h = [Line2D([], [], ls="--", color="0.2", lw=0.8, label="nominal 0.95"),
         Line2D([], [], color="0.55", lw=0.6, label="0.90"),
         plt.Rectangle((0, 0), 1, 1, fc="0.55", alpha=0.4, lw=0, label="null refits, range over units"),
         Line2D([], [], color="k", lw=1.6, label="mean over units")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=4.0, h_pad=1.6)
    save(fig, "figS_upstream")


def main():
    for f in (fig1, fig2, fig3, fig4, fig3alt, figS_upstream):
        f()


if __name__ == "__main__":
    main()
