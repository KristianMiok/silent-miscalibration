"""EDS-2026-0083.R1 -> R2: Protocol B on the re-aligned master table against R1, condition by
condition (local-only and combined tracks). Left: coverage of the clean benchmark; right: net
inflation. Points on the diagonal are unchanged by the repair of the table.

Input: reports/rev2_eds/protocol_b_realigned.csv (rev2_eds_protocol_b_table.py)
Output: figures/rev2_eds/figR_realigned_vs_r1.{pdf,png}
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
SHORT = {"Astacus_astacus": "A. astacus", "Pontastacus_leptodactylus_pooled": "P. leptodactylus",
         "Pacifastacus_leniusculus_alien": "P. leniusculus", "Austropotamobius_torrentium_pooled": "A. torrentium",
         "Faxonius_limosus_alien": "F. limosus", "Austropotamobius_fulcisianus_pooled": "A. fulcisianus",
         "Procambarus_clarkii_alien": "P. clarkii (non-native)", "Procambarus_clarkii_native": "P. clarkii (native)"}
LEVELS = {3: ("#9ecae1", "o", "3%"), 10: ("#4292c6", "s", "10%"), 20: ("#08306b", "^", "20%")}
INK, GRID = "#222222", "#d9d9d9"


def panel(ax, d, x, y, lim, title, thresh=None, labels=()):
    ax.plot(lim, lim, color="#888888", lw=1, zorder=1)
    if thresh is not None:
        ax.axhline(thresh, color="#888888", lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.axvline(thresh, color="#888888", lw=0.8, ls=(0, (4, 3)), zorder=1)
    for lvl, (col, mk, lab) in LEVELS.items():
        g = d[d["level"] == lvl]
        ax.scatter(g[x], g[y], s=34, marker=mk, color=col, edgecolor="white", linewidth=0.7, zorder=3,
                   label=f"{lab} of presences replaced")
    for unit, track, lvl, dx, dy, ha in labels:
        r = d[(d["entity_dir"] == unit) & (d["track"] == track) & (d["level"] == lvl)].iloc[0]
        ax.annotate(f"{SHORT[unit]}, {lvl}%", (r[x], r[y]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.5, color=INK, ha=ha, va="center", style="italic",
                    arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.6, "shrinkA": 0, "shrinkB": 3})
    ax.set_xlim(lim), ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("R1 (table as stored)", fontsize=9, color=INK)
    ax.set_ylabel("re-aligned table", fontsize=9, color=INK)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.grid(color=GRID, lw=0.6, zorder=0)
    ax.tick_params(labelsize=8, colors=INK, length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    d = pd.read_csv(REPO / "reports/rev2_eds/protocol_b_realigned.csv")
    d = d[d["track"].isin(["local_only", "combined"])]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.6))
    panel(axes[0], d, "coverage_r1", "coverage", (0.62, 1.01), "Coverage of the clean benchmark", thresh=0.90,
          labels=(("Astacus_astacus", "combined", 20, 56, -12, "left"), ("Astacus_astacus", "combined", 10, -8, 26, "right"),
                  ("Pontastacus_leptodactylus_pooled", "local_only", 20, 6, -80, "left"),
                  ("Pacifastacus_leniusculus_alien", "combined", 20, -4, -40, "right")))
    panel(axes[1], d, "net_inflation_r1", "net_inflation", (-0.008, 0.095), "Net inflation")
    axes[0].text(0.905, 0.628, "0.90", fontsize=7.5, color="#666666", va="bottom")
    axes[1].legend(loc="lower right", fontsize=8, frameon=False, handletextpad=0.3)
    fig.tight_layout(w_pad=2.5)
    out = REPO / "figures/rev2_eds"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "figR_realigned_vs_r1.pdf")
    fig.savefig(out / "figR_realigned_vs_r1.png", dpi=200)
    print("written", out / "figR_realigned_vs_r1.png")


if __name__ == "__main__":
    main()
