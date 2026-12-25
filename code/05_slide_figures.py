"""Redraw the detailed charts for slides: larger text, no built-in titles.

Usage:  python 05_slide_figures.py          (run after 04_analysis.py)
Output: figures/slides/*.png
"""
import importlib.util
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("analysis", HERE / "04_analysis.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
plt = A.plt
OUT = A.FIG / "slides"
OUT.mkdir(exist_ok=True)
PAPER = "#F7F8F6"
plt.rcParams.update({"font.size": 19, "figure.facecolor": PAPER, "axes.facecolor": PAPER})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200, facecolor=PAPER)
    plt.close(fig)


def map_axes(df, dist):
    fig, ax = plt.subplots(figsize=(10.6, 7.6), layout="constrained")
    A.base_map(ax, dist, df)
    for t in ax.texts:
        t.set_fontsize(16)
    return fig, ax


df, st = A.load(), pd.read_csv(A.DATA / "stations.csv")
dist, hood = gpd.read_file(A.DATA / "districts.geojson"), gpd.read_file(A.DATA / "neighbourhoods.geojson")

# Rent map
fig, ax = map_axes(df, dist)
s = ax.scatter(df.lng, df.lat, c=df.rent_m2, cmap=A.SEQ, s=70, ec="white", lw=.8, zorder=3,
               vmin=df.rent_m2.quantile(.05), vmax=df.rent_m2.quantile(.95))
for status, face in (("open", A.INK), ("planned", "white")):
    q = st[st.status == status]
    ax.scatter(q.lng, q.lat, marker="s", s=44, fc=face, ec=A.INK, lw=1.3, zorder=4, label=f"{status.title()} station")
fig.colorbar(s, ax=ax, shrink=.6, label="Asking rent, TL per m²", extend="both").outline.set_visible(False)
ax.legend(loc="lower right", frameon=True, facecolor=PAPER, edgecolor="none", fontsize=17)
ax.set(xlabel="", ylabel="")
save(fig, "map")

# Rent by distance
labels = ["<0.5", "0.5–1", "1–2", "2–4", "4–8", "8+"]
band = pd.cut(df.open_km, [0, .5, 1, 2, 4, 8, 50], labels=labels)
fig, ax = plt.subplots(figsize=(11, 6.6), layout="constrained")
rng = np.random.default_rng(A.SEED)
for i, b in enumerate(labels):
    g = df[band == b].rent_m2
    ax.scatter(i + rng.uniform(-.22, .22, len(g)), g, s=36, color=A.BLUE, alpha=.35, lw=0)
    ax.hlines(g.median(), i - .32, i + .32, color=A.INK, lw=4, zorder=3)
    ax.text(i, g.median() + 16, f"{g.median():.0f}", ha="center", fontweight="bold", zorder=4,
            bbox={"fc": PAPER, "ec": "none", "pad": 1.5, "alpha": .85})
ax.set_xticks(range(6), [f"{b} km\nn={int((band == b).sum())}" for b in labels])
ax.grid(axis="x", visible=False)
ax.set_ylim(0, 1000)
ax.set_xlabel("Straight-line distance to nearest open station")
ax.set_ylabel("Asking rent, TL per m²")
save(fig, "distance")

# Claims
c = pd.read_csv(A.RES / "metro_claims.csv").query("claim == 'near'")
fig, ax = plt.subplots(figsize=(11, 4.6), layout="constrained")
km, ok = c.dist_open_m / 1000, c.dist_open_m <= A.NEAR
y = rng.uniform(-.3, .3, len(c))
ax.scatter(km[ok], y[ok], s=130, color=A.BLUE, alpha=.75, ec=PAPER)
ax.scatter(km[~ok], y[~ok], s=130, color=A.ORANGE, alpha=.9, ec=PAPER, marker="D")
ax.axvline(1, color=A.INK, lw=2)
ax.text(.5, .47, f"True: {ok.sum()}", ha="center", fontweight="bold")
ax.text(1.12, .47, f"Farther than 1 km: {(~ok).sum()}", ha="left", fontweight="bold")
ax.set_xlim(0, 4.6)
ax.set_ylim(-.42, .62)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("Straight-line distance to nearest open station, km")
save(fig, "claims")

# Fair-rent map
a = pd.read_csv(A.RES / "fair_rent_by_neighbourhood.csv")
hood["district"] = gpd.sjoin(hood.set_geometry(hood.representative_point()), dist[["name", "geometry"]],
                             predicate="within")["name_right"].groupby(level=0).first()
shp = hood.rename(columns={"name": "neighbourhood"}).merge(a, on=["neighbourhood", "district"])
norm = A.TwoSlopeNorm(0, -30, 30)
fig, ax = map_axes(df, dist)
shp[shp.n < 5].plot(ax=ax, color="#E9ECEB", ec=A.AXIS, lw=.5)
shp[shp.n >= 5].plot(ax=ax, column="gap_pct", cmap=A.DIV, norm=norm, ec="white", lw=.8)
# Labels sit beside their area, joined by a thin line.
for name, dx, dy in (("Alacaatlı", -.075, -.045), ("Beytepe", .02, .05), ("Serhat", .02, .06), ("Taşpınar", .075, .005)):
    r = shp[shp.neighbourhood.eq(f"{name} Mahallesi") & (shp.n >= 5)].iloc[0]
    p = r.geometry.representative_point()
    ax.plot([p.x, p.x + dx], [p.y, p.y + dy], color=A.INK, lw=1.2, zorder=5)
    ax.text(p.x + dx, p.y + dy, f"{name}\n{r.gap_pct:+.0f}%", ha="center", va="center", fontsize=16, fontweight="bold", zorder=6,
            bbox={"fc": PAPER, "ec": "none", "pad": 2, "alpha": .85})
fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=A.DIV), ax=ax, shrink=.6, extend="both",
             label="Asking rent vs model, %").outline.set_visible(False)
ax.set(xlabel="", ylabel="")
save(fig, "fair")
print("saved", sorted(p.name for p in OUT.glob("*.png")))
