"""EDS-2026-0083.R1 -> R2: schematic of the pipeline (Reviewer 2, major comment 1 and the
comment on lines 125-155).

Four bands: how the records become a benchmark set and a low-accuracy pool; the five training
sets of a configuration (clean, three contaminated levels, their nulls); the consensus ensemble
and the three surfaces it yields; the four evaluations. Counts come from
reports/rev_eds/table_s1_units.csv. Every text is checked against its box after drawing; the
script fails if one overflows.
Output: figures/rev2_eds/fig_pipeline.pdf and .png (300 dpi).

TERM_NET holds the name still to be agreed with the text (R1: "excess divergence over the null").
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
R = REPO / "reports/rev_eds"
FIG = REPO / "figures/rev2_eds"
TERM_NET = "net inflation"
INK, MUTED = "0.15", "0.42"
LEVEL_COLS = ["#9ecae1", "#3182bd", "#08306b"]
C_CLEAN, C_CONT, C_NULL, C_BOX = "#e6e6e6", "#d3e4f3", "#ffffff", "#f7f7f7"
E_CLEAN, E_CONT, E_NULL, E_BOX = "0.25", "#3182bd", "0.45", "0.62"
W, H = 100.0, 112.0          # drawing units; the figure is 7.0 in wide, so 1 unit = 5.04 pt
FS, FS_HEAD, FS_STAGE, FS_NOTE = 6.1, 6.6, 7.4, 5.9
plt.rcParams.update({"font.size": FS, "text.color": INK})
CHECKS = []


def box(ax, x, y, w, h, text="", fc=C_BOX, ec=E_BOX, fs=FS, weight="normal", ls="-", lw=0.8, color=INK,
        head=None):
    """A rounded box; `head` is a bold first line set at the top, `text` the body below it."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=fc, ec=ec, lw=lw,
                                linestyle=ls, zorder=2))
    if head is not None:
        t = ax.text(x + w / 2, y + h - 1.3, head, ha="center", va="top", fontsize=FS_HEAD, weight="bold",
                    color=color, zorder=3)
        CHECKS.append((t, (x, y, w, h)))
        if text:
            t = ax.text(x + w / 2, y + h - 4.1, text, ha="center", va="top", fontsize=fs, color=color, zorder=3,
                        linespacing=1.2)
            CHECKS.append((t, (x, y, w, h)))
    elif text:
        t = ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight=weight, color=color,
                    zorder=3, linespacing=1.2)
        CHECKS.append((t, (x, y, w, h)))


def note(ax, x, y, text, ha="center", va="center", fs=FS_NOTE, color=MUTED, weight="normal"):
    t = ax.text(x, y, text, ha=ha, va=va, fontsize=fs, color=color, weight=weight, linespacing=1.2, zorder=3)
    CHECKS.append((t, (0.0, 0.0, W, H)))
    return t


def arrow(ax, p0, p1, color="0.35", lw=0.8):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=6, lw=lw, color=color, zorder=1,
                                 shrinkA=0, shrinkB=0))


def stage(ax, y_top, number, title):
    ax.plot([0, W], [y_top, y_top], color="0.82", lw=0.6, zorder=0)
    t = ax.text(0.3, y_top - 1.5, f"{number}   {title}", fontsize=FS_STAGE, weight="bold", va="top", ha="left")
    CHECKS.append((t, (0.0, 0.0, W, H)))


def check_fit(fig, ax):
    """Fail if a text leaves its box (0.4 units of padding) or the drawing area."""
    fig.canvas.draw()
    inv = ax.transData.inverted()
    bad = []
    for t, (x, y, w, h) in CHECKS:
        bb = t.get_window_extent(fig.canvas.get_renderer()).transformed(inv)
        pad = 0.4 if (w, h) != (W, H) else 0.0
        if bb.x0 < x + pad or bb.x1 > x + w - pad or bb.y0 < y + pad or bb.y1 > y + h - pad:
            bad.append((t.get_text().replace("\n", " / ")[:60], round(bb.x0 - x, 1), round(x + w - bb.x1, 1),
                        round(bb.y0 - y, 1), round(y + h - bb.y1, 1)))
    for b in bad:
        print("  overflow (text, margins left/right/bottom/top):", b)
    return not bad


def main():
    s1 = pd.read_csv(R / "table_s1_units.csv")
    n_min, n_max = int(s1["n_presences"].min()), int(s1["n_presences"].max())
    d_min, d_max = int(s1["domain_subcatchments"].min()), int(s1["domain_subcatchments"].max())
    p_min, p_max = int(s1["n_low_accuracy_pool"].min()), int(s1["n_low_accuracy_pool"].max())
    fig, ax = plt.subplots(figsize=(7.0, 7.0 * H / W))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # 1 records: y 87-112 ----------------------------------------------------------------------
    stage(ax, 112, "1", "Occurrence records, per modelling unit")
    box(ax, 1, 92.5, 19, 12.5, "World of Crayfish\noccurrence records\n(presences only)\n\n7 species,\n8 modelling units")
    box(ax, 25, 94.5, 19, 8.5, "snapped to the nearest\nstream segment\n(Hydrography90m)")
    arrow(ax, (20, 98.75), (25, 98.75))
    box(ax, 49, 101.0, 25, 6.0, "flagged high accuracy,\nsnapped within 200 m", fc=C_CLEAN, ec=E_CLEAN)
    box(ax, 49, 94.0, 25, 6.0, "flagged low accuracy\n(any snapping distance)", fc=C_CONT, ec=E_CONT)
    box(ax, 49, 88.6, 25, 4.4, "flagged high, 200–1000 m", fc="white", ec="0.7", ls=(0, (3, 2)), color=MUTED)
    for yy in (104.0, 97.0, 90.8):
        arrow(ax, (44, 98.75), (49, yy))
    box(ax, 79, 101.0, 20, 6.0, "benchmark set", fc=C_CLEAN, ec=E_CLEAN, weight="bold", fs=FS_HEAD)
    box(ax, 79, 94.0, 20, 6.0, "low-accuracy pool", fc=C_CONT, ec=E_CONT, weight="bold", fs=FS_HEAD)
    note(ax, 89, 90.8, "not used")
    arrow(ax, (74, 104.0), (79, 104.0))
    arrow(ax, (74, 97.0), (79, 97.0))
    arrow(ax, (74, 90.8), (84.2, 90.8), color="0.7")
    note(ax, 89, 108.6, "one presence per sub-catchment")
    note(ax, 22.5, 90.3, f"benchmark set: {n_min:,}–{n_max:,} presences per unit;\n"
         f"low-accuracy pool: {p_min:,}–{p_max:,}")

    # 2 training sets: y 60-87 -----------------------------------------------------------------
    stage(ax, 87, "2", "Training sets of one configuration (modelling unit × predictor track)")
    box(ax, 1, 67.0, 21, 14.0, "all presences from\nthe benchmark set", fc=C_CLEAN, ec=E_CLEAN, head="clean")
    box(ax, 26, 67.0, 36, 14.0, fc=C_CONT, ec=E_CONT, head="contaminated")
    box(ax, 66, 67.0, 33, 14.0, fc=C_NULL, ec=E_NULL, head="null")
    for i, (lab, col) in enumerate(zip(("L3", "L10", "L20"), LEVEL_COLS)):
        box(ax, 27.6 + i * 11.2, 73.0, 10.4, 4.0, lab, fc="white", ec=col, lw=1.3, weight="bold")
        box(ax, 67.6 + i * 10.2, 73.0, 9.4, 4.0, lab, fc="white", ec=col, lw=1.3, weight="bold")
    note(ax, 44, 70.0, "3, 10 or 20% of the presences replaced\nby records from the low-accuracy pool", color=INK,
         fs=FS)
    note(ax, 82.5, 70.0, "the same share replaced by duplicates\nof retained benchmark presences", color=INK,
         fs=FS)
    note(ax, 50, 64.6, "The number of presences is the same in all seven sets; background points are drawn 1:1 from "
         "the modelling domain.")
    note(ax, 50, 61.9, "Predictor tracks: local-only (the segment's own sub-catchment) and combined (local + upstream "
         "catchment).")

    # 3 ensemble: y 34-60 ----------------------------------------------------------------------
    stage(ax, 60, "3", "Consensus ensemble, fitted once to each training set")
    for i, a in enumerate(("GLM", "GAM", "Random Forest", "XGBoost")):
        box(ax, 1, 51.0 - i * 4.1, 14, 3.3, a)
    box(ax, 20, 38.7, 21, 15.6, "each member mapped\nonto a common scale\n(Platt scaling, fitted on\nthe clean model's\n"
        "out-of-fold predictions)", head="member calibration")
    box(ax, 46, 38.7, 21, 15.6, "prediction: mean of the\nfour calibrated members\n\ninterval: their 2.5–97.5\n"
        "percentile range", head="consensus")
    arrow(ax, (15, 46.5), (20, 46.5))
    arrow(ax, (41, 46.5), (46, 46.5))
    box(ax, 72, 49.7, 27, 4.6, "benchmark surface", fc=C_CLEAN, ec=E_CLEAN)
    box(ax, 72, 44.2, 27, 4.6, "contaminated prediction + interval", fc=C_CONT, ec=E_CONT)
    box(ax, 72, 38.7, 27, 4.6, "null prediction + interval", fc=C_NULL, ec=E_NULL)
    for yy in (52.0, 46.5, 41.0):
        arrow(ax, (67, 46.5), (72, yy))
    note(ax, 50, 36.0, f"One value per sub-catchment of the modelling domain ({d_min:,}–{d_max:,} sub-catchments "
         "per unit).")

    # 4 evaluation: y 0-34 ---------------------------------------------------------------------
    stage(ax, 34, "4", "Evaluation of each condition (configuration × contamination level)")
    w, gap, y0, h = 23.6, 1.2, 9.6, 19.4
    texts = [
        ("validation", "basin-blocked 5-fold\ncross-validation of the\nclean and of the\ncontaminated model\n\n"
                       "competence gate:\nAUC ≥ 0.70"),
        ("coverage", "share of sub-catchments\nwhose benchmark value\nlies inside the\ncontaminated interval\n\n"
                     "miscovered: below 0.90\nbaseline: null coverage"),
        (TERM_NET, "mean of (contaminated\n− benchmark) minus mean\nof (null − benchmark)\n\n"
                   "the shift that a\nperturbation of the same\nsize does not produce"),
        ("conformal calibration", "one basin held out; the\nother basins give the\nmargin needed for 95%\ncoverage; "
                                  "the held-out\nintervals are widened by it\n\ncoverage after; width ratio"),
    ]
    for i, (head, body) in enumerate(texts):
        box(ax, 1 + i * (w + gap), y0, w, h, body, head=head)
    xs = [1 + i * (w + gap) + w / 2 for i in range(4)]
    box(ax, 1, 0.6, 2 * w + gap, 6.6, "miscovered, yet the contaminated model passes the gate",
        fc="white", ec=INK, lw=0.9, head="silent failure")
    arrow(ax, (xs[0], y0), (xs[0], 7.2))
    arrow(ax, (xs[1], y0), (xs[1], 7.2))
    # condition counts from the Protocol B panel actually run (a unit whose pool is too small
    # for a level has no condition there)
    pan = pd.read_csv(R / "protocol_b_platt_panel.csv")
    pan = pan[pan["method"] == "platt"]
    main = pan[pan["track"].isin(["local_only", "combined"])]
    n_cfg = main.groupby(["entity_dir", "track"]).ngroups
    n_units = main["entity_dir"].nunique()
    short = sorted(set(main["entity_dir"]) - set(main.loc[main["level"] == 20, "entity_dir"]))
    names = {"Austropotamobius_fulcisianus_pooled": r"$\mathit{A.\ fulcisianus}$"}
    miss = (", but " + ", ".join(names.get(u, u) for u in short) + " does not reach 20%") if short else ""
    note(ax, (xs[2] + xs[3]) / 2, 3.9,
         f"{n_units} units × 2 tracks = {n_cfg} configurations;\n"
         f"{len(main)} conditions: 3 levels each{miss};\n"
         f"with the upstream-only track of the Supplement: "
         f"{pan.groupby(['entity_dir', 'track']).ngroups} and {len(pan)}", color=INK)

    # links between bands ----------------------------------------------------------------------
    for y_from, y_to in ((88.0, 86.2), (61.0, 59.2), (35.0, 33.2)):
        arrow(ax, (97.0, y_from + 0.6), (97.0, y_to - 0.4), color="0.5")

    ok = check_fit(fig, ax)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig_pipeline.pdf", metadata={"CreationDate": None})
    fig.savefig(FIG / "fig_pipeline.png", dpi=300)
    plt.close(fig)
    print("wrote figures/rev2_eds/fig_pipeline.pdf and .png" + ("" if ok else "  (TEXT OVERFLOW, see above)"))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
