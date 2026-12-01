"""EDS-2026-0083.R1 -> R2: the occurrence data of the eight modelling units (Reviewer 2, major
comment 1 and the comments on lines 103-115 and 154-158).

One panel per unit: the benchmark set and the low-accuracy pool at their stored coordinates
(one point per sub-catchment, as the models see them), with the number of presences, the size
of the pool and the size of the modelling domain. Each panel is drawn on the extent of its own
records; the non-native unit of P. clarkii is global and is drawn on a world extent.

Basemap: Natural Earth 1:50m land, lakes and country boundaries (public domain), read from
data/rev2_eds/natural_earth/ and downloaded there if missing.
Outputs: figures/rev2_eds/fig_occurrences.pdf and .png (300 dpi);
         reports/rev2_eds/occurrences_by_region.csv (records of each set by region).
"""
import json
import urllib.request
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

import rev2_eds_common as C

NE = C.WORK / "natural_earth"
NE_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/{}.geojson"
FIG = C.REPO / "figures/rev2_eds"
INK, MUTED = "0.15", "0.4"
C_BENCH, C_LOW = "0.2", "#2b8cbe"
ORDER = [("Astacus astacus", r"$\it{Astacus\ astacus}$", "native"),
         ("Austropotamobius torrentium (pooled)", r"$\it{Austropotamobius\ torrentium}$", "native + translocated"),
         ("Austropotamobius fulcisianus (pooled)", r"$\it{Austropotamobius\ fulcisianus}$", "native + translocated"),
         ("Pontastacus leptodactylus (pooled)", r"$\it{Pontastacus\ leptodactylus}$", "native + translocated"),
         ("Faxonius limosus (alien)", r"$\it{Faxonius\ limosus}$", "non-native"),
         ("Pacifastacus leniusculus (alien)", r"$\it{Pacifastacus\ leniusculus}$", "non-native"),
         ("Procambarus clarkii (alien)", r"$\it{Procambarus\ clarkii}$", "non-native"),
         ("Procambarus clarkii (native)", r"$\it{Procambarus\ clarkii}$", "native")]
REGIONS = [("Europe", -12, 45, 34, 72), ("North America", -170, -50, 5, 75), ("East Asia", 95, 150, 15, 50),
           ("West and Central Asia", 45, 95, 30, 72), ("Africa and Middle East", -20, 55, -36, 34),
           ("South America", -90, -30, -56, 5)]
plt.rcParams.update({"font.size": 7, "text.color": INK})


def natural_earth(name):
    NE.mkdir(parents=True, exist_ok=True)
    p = NE / f"{name}.geojson"
    if not p.exists():
        urllib.request.urlretrieve(NE_URL.format(name), p)
    with open(p) as f:
        return json.load(f)["features"]


def rings(features):
    out = []
    for ft in features:
        g = ft["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"] if g["type"] == "MultiPolygon" else []
        out += [np.asarray(poly[0]) for poly in polys]
    return out


def lines(features):
    out = []
    for ft in features:
        g = ft["geometry"]
        parts = [g["coordinates"]] if g["type"] == "LineString" else g["coordinates"] if g["type"] == "MultiLineString" else []
        out += [np.asarray(p) for p in parts]
    return out


def region_of(lon, lat):
    r = np.full(len(lon), "elsewhere", dtype=object)
    for name, x0, x1, y0, y1 in REGIONS[::-1]:
        r[(lon > x0) & (lon < x1) & (lat > y0) & (lat <= y1)] = name
    return r


def extent(lon, lat, min_span=14.0, pad=0.08):
    x0, x1 = np.percentile(lon, [0.5, 99.5])
    y0, y1 = np.percentile(lat, [0.5, 99.5])
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = max(x1 - x0, min_span), max(y1 - y0, min_span * 0.6)
    k = np.cos(np.radians(cy))
    side = max(w * k, h) * (1 + 2 * pad)           # square panels in ground distance
    return cx - side / k / 2, cx + side / k / 2, cy - side / 2, cy + side / 2


def main():
    warnings.simplefilter("ignore")
    land, lakes = rings(natural_earth("ne_50m_land")), rings(natural_earth("ne_50m_lakes"))
    borders = lines(natural_earth("ne_50m_admin_0_boundary_lines_land"))
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 4.15))
    rows = []
    for ax, (entity, label, status), letter in zip(axes.ravel(), ORDER, "abcdefgh"):
        inp = C.entity_inputs(entity)
        b, p = inp["benchmark"], inp["pool"]
        lon = np.r_[b["long_or"].to_numpy(), p["long_or"].to_numpy()]
        lat = np.r_[b["lat_or"].to_numpy(), p["lat_or"].to_numpy()]
        for name, d in (("benchmark set", b), ("low-accuracy pool", p), ("modelling domain", inp["acc"])):
            reg = pd.Series(region_of(d["long_or"].to_numpy(), d["lat_or"].to_numpy())).value_counts()
            rows += [{"entity_dir": C.edir_of(entity), "set": name, "region": k, "sub_catchments": int(v)}
                     for k, v in reg.items()]
        world = np.percentile(lon, 99.5) - np.percentile(lon, 0.5) > 150
        x0, x1, y0, y1 = (-170, 180, -58, 78) if world else extent(lon, lat)
        ax.add_collection(PolyCollection(land, facecolors="0.93", edgecolors="0.7", linewidths=0.25, zorder=1, rasterized=True))
        ax.add_collection(PolyCollection(lakes, facecolors="white", edgecolors="0.7", linewidths=0.2, zorder=2, rasterized=True))
        ax.add_collection(LineCollection(borders, colors="0.78", linewidths=0.25, zorder=3, rasterized=True))
        s = 0.5 if world else 1.1
        ax.scatter(b["long_or"], b["lat_or"], s=s, color=C_BENCH, lw=0, alpha=0.75, zorder=4, rasterized=True)
        ax.scatter(p["long_or"], p["lat_or"], s=s, color=C_LOW, lw=0, alpha=0.75, zorder=5, rasterized=True)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("auto" if world else 1 / np.cos(np.radians((y0 + y1) / 2)))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("0.6")
            sp.set_linewidth(0.5)
        ax.set_title(f"({letter}) {label}\n{status}", loc="left", fontsize=6.6, linespacing=1.25, pad=3)
        ax.text(0.5, -0.04, f"{len(b):,} presences; pool {len(p):,};\ndomain {len(inp['acc']):,} sub-catchments",
                transform=ax.transAxes, ha="center", va="top", fontsize=6.0, color=INK, linespacing=1.25)
    h = [Line2D([], [], marker="o", ls="", color=C_BENCH, ms=3.5, label="benchmark set (high accuracy, snapped within 200 m)"),
         Line2D([], [], marker="o", ls="", color=C_LOW, ms=3.5, label="low-accuracy pool")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=6.6, bbox_to_anchor=(0.5, -0.005))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.13, wspace=0.06, hspace=0.42)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig_occurrences.pdf", dpi=300, metadata={"CreationDate": None})
    fig.savefig(FIG / "fig_occurrences.png", dpi=300)
    plt.close(fig)
    r = pd.DataFrame(rows)
    C.OUT.mkdir(parents=True, exist_ok=True)
    r.to_csv(C.OUT / "occurrences_by_region.csv", index=False)
    print("wrote figures/rev2_eds/fig_occurrences.pdf and .png")
    print(r.pivot_table(index=["entity_dir", "set"], columns="region", values="sub_catchments", fill_value=0).to_string())


if __name__ == "__main__":
    main()
