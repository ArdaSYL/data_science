"""Analysis: metro premium, "close to metro" claims, rent prediction, fair-rent map.

Usage:  python 04_analysis.py          (run after 03_clean_join.py)
Output: figures/*.png, figures/fair_rent_map.html, results/*.csv, results/results.json

Lecture techniques used: groupby (4), scaling and distances (6), one-hot encoding and
column transformers (7), bag of words and n-grams (8), tf-idf and cosine distance (9),
K-nearest neighbours (11), cross-validation (12), grid search (13), precision and
recall (15), K-means (16), web scraping (17), joining data (18).
Beyond the lectures: hedonic regression with clustered errors, random forest,
neighbourhood-grouped cross-validation.
"""
import json
import re
import warnings
from pathlib import Path

import folium
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from sklearn.cluster import KMeans
from sklearn.compose import TransformedTargetRegressor, make_column_transformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, precision_score, r2_score, recall_score
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA, FIG, RES = ROOT / "data" / "processed", ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
SEED = 42
NEAR = 1000  # "close" = within 1 km in a straight line, roughly a 15-minute walk

BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
INK, INK2, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#c2c2c2"
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#0f4a96", "#6aabf1", "#efefef", "#f08a8a", "#b52a2b"])
plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 12, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
    "figure.facecolor": "white", "savefig.dpi": 200,
})
R = {}


def finish(fig, ax, name, title, sub):
    if name.endswith("map"):
        ax.set(xlabel="", ylabel="")
    ax.set_title(f"{title}\n", loc="left", fontsize=16, fontweight="bold", color=INK)
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=11, color=INK2, va="bottom")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def tr_lower(s):
    return (s or "").replace("İ", "i").replace("I", "ı").lower()


# ---------- metro claims in the adverts ----------
# Not the railway: Metropol, Metromall, Metrolife, Metro Market, "metrekare".
RAIL = re.compile(r"metro(?!pol|kare|life|mall|kent|\s*kare|\s+market|\s+gros)|ankaray")
NEAR_WORDS = re.compile(r"yakın|yürüme|yürüyüş|yürüyerek|yanı\b|yanında|dibinde|önünde|karşısı|\d+\s*(?:dk|dak|dakika)\b")
RIDE_WORDS = re.compile(r"\bring|araçla\b|arabayla|otobüsle|otobüsüyle|\bego\b|kalkan")
PLAN_WORDS = re.compile(r"planlanan metro|yapılan metro|yapılacak metro|açılacak metro|metro projesi|metro yatırımı")
METRES = re.compile(r"(\d+(?:[.,]\d+)?)\s*(km|kilometre|metre|mt|m)\b")


def claim(title, description):
    """Return (kind, stated distance in metres or nan, text around the first mention).

    none: no metro; mention: metro named without claiming to be close;
    planned: the advert itself says the station is not open yet; near: claims to be close.
    """
    text = re.sub(r"\s+", " ", tr_lower(f"{title} . {description}"))
    kinds, stated, snippet, ride = [], np.nan, "", False
    for m in RAIL.finditer(text):
        before, after = text[max(0, m.start() - 30): m.start()], text[m.end(): m.end() + 48]
        snippet = snippet or text[max(0, m.start() - 30): m.end() + 50]
        if RIDE_WORDS.search(before + " | " + after):
            ride = True
            continue
        if PLAN_WORDS.search(before + m.group() + after):
            kinds.append("planned")
            continue
        d, metres = METRES.search(after), np.nan
        if d:
            metres = float(d.group(1).replace(",", ".")) * (1000 if d.group(2).startswith("k") else 1)
            if not 20 <= metres <= 20_000:
                metres = np.nan
        if np.isnan(stated):
            stated = metres
        if metres <= NEAR or (np.isnan(metres) and NEAR_WORDS.search(after)):
            kinds.append("near")
        else:
            kinds.append("mention")
    if stated > NEAR:  # a stated distance over 1 km is a disclosure, not a claim to be close
        kinds = ["mention"]
    if ride and "planned" not in kinds and not stated <= NEAR:  # reached by bus or car, so not a claim to be close
        kinds = ["mention"]
    for k in ("planned", "near", "mention"):
        if k in kinds:
            return k, stated, snippet
    return "none", np.nan, ""


# ---------- load ----------
def load():
    df = pd.read_csv(DATA / "listings.csv")
    df = df[df.pin_ok].copy()
    R["n_pin_ok"] = len(df)
    df["furnished"] = df.furnished.eq("Evet").astype(int)
    df["in_complex"] = df.in_complex.eq("Evet").astype(int)
    df["age_missing"] = df.age.isna().astype(int)
    df["age_f"] = df.age.fillna(df.age.median())
    df["bed_f"] = df.bedrooms.fillna(df.bedrooms.median())
    df["log_rent"], df["log_m2"] = np.log(df.rent), np.log(df.gross_m2)
    df["centre_km"], df["uni_km"] = df.dist_centre_m / 1000, df.dist_uni_m / 1000
    df["open_km"], df["planned_km"] = df.dist_open_m / 1000, df.dist_planned_m / 1000
    df["near_open"] = (df.dist_open_m <= NEAR).astype(int)
    df["near_planned"] = (df.dist_planned_m <= NEAR).astype(int)
    df["n_food"] = df.n_cafe_800m + df.n_restaurant_800m
    df["log_food"] = np.log1p(df.n_food)
    return df


# ---------- 1. overview ----------
def base_map(ax, dist, df):
    dist.boundary.plot(ax=ax, color=AXIS, lw=0.8)
    pad = 0.02
    ax.set_xlim(df.lng.quantile(.01) - pad, df.lng.quantile(.99) + pad)
    ax.set_ylim(df.lat.quantile(.01) - pad, df.lat.quantile(.99) + pad)
    ax.set_aspect(1 / np.cos(np.radians(39.93)))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.spines[:].set_visible(False)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    for n, p in zip(dist.name, dist.geometry):
        c = p.intersection(__import__("shapely").box(x0, y0, x1, y1))
        if not c.is_empty and c.area > 0.002:
            q = c.representative_point()
            ax.text(q.x, q.y, n, fontsize=10, color=INK2, ha="center", style="italic")


def overview(df, st, dist):
    by = df.groupby("district").agg(listings=("rent", "size"), median_rent=("rent", "median"),
                                    median_rent_m2=("rent_m2", "median"),
                                    median_metro_km=("open_km", "median")).round(1)
    by.sort_values("median_rent_m2", ascending=False).to_csv(RES / "district_summary.csv", encoding="utf-8-sig")
    R["overview"] = {"n": len(df), "neighbourhoods": int(df.neighbourhood.nunique()),
                     "median_rent": float(df.rent.median()), "median_rent_m2": float(df.rent_m2.median()),
                     "median_m2": float(df.gross_m2.median()),
                     "near_open": int(df.near_open.sum()), "near_planned": int(df.near_planned.sum()),
                     "near_planned_only": int(((df.near_planned == 1) & (df.near_open == 0)).sum())}

    fig, ax = plt.subplots(figsize=(11, 8.5))
    base_map(ax, dist, df)
    s = ax.scatter(df.lng, df.lat, c=df.rent_m2, cmap=SEQ, s=42, ec="white", lw=0.8, zorder=3,
                   vmin=df.rent_m2.quantile(.05), vmax=df.rent_m2.quantile(.95))
    o, p = st[st.status == "open"], st[st.status == "planned"]
    ax.scatter(o.lng, o.lat, marker="s", s=26, color=INK, zorder=4, label="Open metro station")
    ax.scatter(p.lng, p.lat, marker="s", s=26, fc="white", ec=INK, lw=1, zorder=4, label="Planned metro station")
    fig.colorbar(s, ax=ax, shrink=.5, label="Asking rent (TL per m², gross)", extend="both").outline.set_visible(False)
    ax.legend(loc="lower right", frameon=False)
    finish(fig, ax, "1_rent_map", "Where Ankara's advertised rents are highest",
           f"{len(df)} rental flats, December 2026")


# ---------- 2. metro premium ----------
CONTROLS = "log_m2 + bed_f + age_f + age_missing + furnished + in_complex + centre_km + uni_km + log_food"


def fit(df, formula):
    return smf.ols(formula, data=df).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df.neighbourhood)[0]})


def pct(m, k):
    lo, hi = m.conf_int().loc[k]
    return {"pct": round(100 * np.expm1(m.params[k]), 1), "lo": round(100 * np.expm1(lo), 1),
            "hi": round(100 * np.expm1(hi), 1), "p": round(float(m.pvalues[k]), 4)}


def premium(df):
    models = {
        "Raw difference in rent per m²": fit(df.assign(y=np.log(df.rent_m2)), "y ~ near_open + near_planned"),
        "Same size, age and features": fit(df, "log_rent ~ near_open + near_planned + log_m2 + bed_f + age_f + "
                                               "age_missing + furnished + in_complex"),
        "…and same centrality and amenities": fit(df, f"log_rent ~ near_open + near_planned + {CONTROLS}"),
        "…and same district": fit(df, f"log_rent ~ near_open + near_planned + {CONTROLS} + C(district)"),
    }
    rows = [{"model": k, "station": s, **pct(m, f"near_{s}"), "r2": round(m.rsquared, 3)}
            for k, m in models.items() for s in ("open", "planned")]
    t = pd.DataFrame(rows)
    t.to_csv(RES / "metro_premium.csv", index=False, encoding="utf-8-sig")
    R["premium"] = rows
    main = models["…and same centrality and amenities"]
    (RES / "regression_table.txt").write_text(str(main.summary()), encoding="utf-8")
    R["open_equals_planned_p"] = round(float(main.t_test("near_open = near_planned").pvalue), 4)

    R["premium_by_cutoff"] = {}
    for cut in (500, 750, 1000, 1500, 2000):
        d = df.assign(near_open=(df.dist_open_m <= cut).astype(int), near_planned=(df.dist_planned_m <= cut).astype(int))
        m = fit(d, f"log_rent ~ near_open + near_planned + {CONTROLS}")
        R["premium_by_cutoff"][cut] = {"n_open": int(d.near_open.sum()), "n_planned": int(d.near_planned.sum()),
                                       "open": pct(m, "near_open"), "planned": pct(m, "near_planned")}

    # Does the answer survive other reasonable choices?
    full = f"log_rent ~ near_open + near_planned + {CONTROLS}"
    daily = df.daily_category.astype(bool)
    checks = {"pins within 500 m of the stated area": df[~(df.pin_to_stated_m > 500)],
              "without the daily-rental category": df[~daily],
              "central districts only (within 15 km of Kizilay)": df[df.centre_km <= 15]}
    R["robustness"] = {k: {"n": len(d), "open": pct(fit(d, full), "near_open"),
                           "planned": pct(fit(d, full), "near_planned")} for k, d in checks.items()}
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    names = list(models)
    for s, off, col in (("open", .13, BLUE), ("planned", -.13, ORANGE)):
        q = t[t.station == s].set_index("model").loc[names]
        y = np.arange(len(names))[::-1] + off
        ax.hlines(y, q.lo, q.hi, color=col, lw=2.5)
        ax.scatter(q.pct, y, s=75, color=col, ec="white", lw=1.5, zorder=3,
                   label=f"Within 1 km of {'an open' if s == 'open' else 'a planned'} station")
        for yy, v, hi in zip(y, q.pct, q.hi):
            ax.text(hi + 1, yy, f"{v:+.0f}%", va="center", fontsize=11, color=INK)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(np.arange(len(names))[::-1], names, color=INK)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-.6, len(names) - .4)
    ax.set_xlabel("Difference in asking rent (%), with 95% confidence interval")
    ax.legend(loc="upper center", bbox_to_anchor=(.4, -.16), ncol=2, frameon=False)
    finish(fig, ax, "2_metro_premium", "What is a metro stop worth?", "Each row compares flats that are more alike")

    bands = pd.cut(df.open_km, [0, .5, 1, 2, 4, 8, 50],
                   labels=["<0.5", "0.5–1", "1–2", "2–4", "4–8", "8+"])
    R["rent_m2_by_band"] = df.groupby(bands, observed=False).rent_m2.agg(["size", "median"]).round().to_dict("index")
    fig, ax = plt.subplots(figsize=(10, 5.6))
    rng = np.random.default_rng(SEED)
    for i, (b, g) in enumerate(df.groupby(bands, observed=False)):
        ax.scatter(i + rng.uniform(-.24, .24, len(g)), g.rent_m2, s=20, color=BLUE, alpha=.35, lw=0)
        if len(g):
            med = g.rent_m2.median()
            ax.hlines(med, i - .33, i + .33, color=INK, lw=2.5, zorder=3)
            ax.text(i + .35, med, f"{med:.0f}", va="center", fontsize=11, fontweight="bold")
    ax.set_xticks(range(6), [f"{b} km\n(n={int((bands == b).sum())})" for b in bands.cat.categories])
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, df.rent_m2.quantile(.995) * 1.05)
    ax.set_xlabel("Straight-line distance to the nearest open metro station")
    ax.set_ylabel("Asking rent (TL per m²)")
    finish(fig, ax, "3_rent_by_distance", "Rent per m² by distance to the metro", "One dot is one flat; black lines are medians")


# ---------- 3. claims ----------
def claims():
    df = pd.read_csv(DATA / "listings_for_claims.csv")
    df = df[df.pin_ok].copy()
    df["claim"], df["stated_m"], df["snippet"] = zip(*[
        claim(t, d) for t, d in zip(df.title.fillna(""), df.description.fillna(""))])
    # One building can post the same advert many times; count each wording once per neighbourhood.
    same = df.claim.ne("none") & df.duplicated(["neighbourhood", "snippet"])
    R["claims_repeated_adverts_removed"] = int(same.sum())
    df = df[~same].copy()
    df["near_open_name"] = df.near_open
    df["near_open"], df["open_km"] = (df.dist_open_m <= NEAR).astype(int), df.dist_open_m / 1000
    near_claim, truth = df.claim.eq("near"), df.near_open.eq(1)
    c = df[near_claim]
    R["claims"] = {
        "adverts_checked": len(df), "mention_metro": int(df.claim.ne("none").sum()), "claim_near": int(near_claim.sum()),
        "says_station_is_planned": int(df.claim.eq("planned").sum()),
        "claim_near_true": int((near_claim & truth).sum()),
        "precision": round(precision_score(truth, near_claim, zero_division=0), 3),
        "recall": round(recall_score(truth, near_claim, zero_division=0), 3),
        "median_km_when_claimed": round(float(c.open_km.median()), 2) if len(c) else None,
        "share_true_by_cutoff": {k: round(float((c.dist_open_m <= k).mean()), 3) for k in (500, 1000, 1500, 2000)},
        "claims_nearer_to_planned_station": int(((c.dist_planned_m < c.dist_open_m) & (c.dist_open_m > NEAR)).sum()),
    }
    st = df[df.stated_m.notna()][["site", "id", "url", "neighbourhood", "near_open", "stated_m", "dist_open_m"]].copy()
    st["station"] = [df.near_open_name[i] for i in st.index]
    st["ratio"] = (st.dist_open_m / st.stated_m).round(2)
    st.sort_values("ratio", ascending=False).to_csv(RES / "stated_vs_measured.csv", index=False, encoding="utf-8-sig")
    df[df.claim.ne("none")][["site", "id", "url", "neighbourhood", "claim", "stated_m", "dist_open_m", "snippet",
                             "dist_planned_m", "title"]].sort_values("dist_open_m", ascending=False).to_csv(
        RES / "metro_claims.csv", index=False, encoding="utf-8-sig")
    R["stated"] = {"n": len(st), "median_ratio": round(float(st.ratio.median()), 2) if len(st) else None}

    fig, ax = plt.subplots(figsize=(10, 4.6))
    rng = np.random.default_rng(SEED)
    top = 8
    for i, (k, lab, col) in enumerate((("none", "No metro mention", MUTED), ("near", 'Says "close to metro"', BLUE))):
        g = df[df.claim.eq(k)]
        ax.scatter(g.open_km.clip(upper=top), i + rng.uniform(-.24, .24, len(g)), s=26, color=col, alpha=.6, lw=0)
        ax.text(-.15, i, f"{lab}\n(n={len(g)})", ha="right", va="center", color=INK)
    ax.axvline(1, color=INK, lw=1.2)
    ax.text(1.05, 1.42, "1 km", fontsize=11)
    ax.set_yticks([])
    ax.set_xlim(0, top + .15)
    ax.set_ylim(-.5, 1.6)
    ax.set_xticks(range(0, top + 1, 2), [*map(str, range(0, top, 2)), f"{top}+"])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Straight-line distance to the nearest open metro station (km)")
    x = R["claims"]
    finish(fig, ax, "4_metro_claims", 'Is "close to metro" true?',
           f"{x['claim_near_true']} of {x['claim_near']} adverts claiming it are within 1 km of an open station")


# ---------- 4. prediction ----------
NUM = ["log_m2", "bedrooms", "living_rooms", "baths", "age", "floor", "floors_total", "furnished", "in_complex",
       "open_km", "planned_km", "centre_km", "uni_km", "log_food", "n_supermarket_800m", "n_park_800m",
       "n_school_800m", "n_bus_stop_800m", "lat", "lng"]


def predict(df):
    heat = df.heating.fillna("Unknown")
    df["heating_f"] = heat.where(heat.map(heat.value_counts()) >= 10, "Other")
    X, y, groups = df[NUM + ["heating_f"]], df.rent, df.neighbourhood
    # Whole neighbourhoods are held out, so the score reflects areas the model has never seen.
    outer, inner = GroupKFold(5), GroupKFold(4)

    def pre():
        return make_column_transformer(
            (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM),
            (OneHotEncoder(handle_unknown="ignore"), ["heating_f"]))

    def logged(model):
        return TransformedTargetRegressor(make_pipeline(pre(), model), func=np.log, inverse_func=np.exp)

    grids = {
        "K-nearest neighbours": (logged(KNeighborsRegressor()),
                                 {"regressor__kneighborsregressor__n_neighbors": [3, 5, 8, 12, 20],
                                  "regressor__kneighborsregressor__weights": ["uniform", "distance"]}),
        "Ridge regression": (logged(Ridge()), {"regressor__ridge__alpha": [.3, 1, 3, 10, 30, 100]}),
        "Random forest": (logged(RandomForestRegressor(200, random_state=SEED, n_jobs=4)),
                          {"regressor__randomforestregressor__min_samples_leaf": [2, 4],
                           "regressor__randomforestregressor__max_features": [.3, .6]}),
    }
    preds, rows = {}, []
    base = np.empty(len(df))
    for tr, te in outer.split(X, y, groups):
        base[te] = df.rent_m2.iloc[tr].median() * df.gross_m2.iloc[te]
    preds["Baseline: median TL/m² × size"] = base
    for name, (model, grid) in grids.items():
        p = np.empty(len(df))
        for tr, te in outer.split(X, y, groups):
            gs = GridSearchCV(model, grid, cv=inner, scoring="neg_mean_absolute_error")
            gs.fit(X.iloc[tr], y.iloc[tr], groups=groups.iloc[tr])
            p[te] = gs.predict(X.iloc[te])
        preds[name] = p
    for name, p in preds.items():
        rows.append({"model": name, "MAE_TL": round(mean_absolute_error(y, p)),
                     "median_error_pct": round(100 * float(np.median(np.abs(p - y) / y)), 1),
                     "R2_log": round(r2_score(np.log(y), np.log(p)), 3)})
    t = pd.DataFrame(rows)
    t.to_csv(RES / "model_scores.csv", index=False, encoding="utf-8-sig")
    R["models"] = rows
    best = t.sort_values("MAE_TL").model.iloc[0]
    R["best_model"] = best
    df["predicted"] = preds[best]
    df["gap_pct"] = 100 * (df.rent / df.predicted - 1)

    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    q = t.sort_values("MAE_TL", ascending=False)
    ax.barh(q.model, q.MAE_TL, height=.5, color=[BLUE if m == best else MUTED for m in q.model])
    for i, (v, e) in enumerate(zip(q.MAE_TL, q.median_error_pct)):
        ax.text(v, i, f"  {v:,.0f} TL (typical error {e:.0f}%)", va="center")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlim(0, q.MAE_TL.max() * 1.45)
    ax.set_xlabel("Mean absolute error (TL per month); lower is better")
    finish(fig, ax, "5_model_comparison", "How well can we predict rent?", "Tested on neighbourhoods the model never saw")


# ---------- 5. fair-rent map ----------
def fair(df, dist, hood):
    k = 5  # shrink areas with few adverts towards zero
    a = df.assign(lg=np.log(df.rent / df.predicted)).groupby(["district", "neighbourhood"]).agg(
        n=("lg", "size"), mean=("lg", "mean"), median_rent=("rent", "median"), metro_km=("open_km", "median")).reset_index()
    a["gap_pct"] = 100 * np.expm1(a["mean"] * a.n / (a.n + k))
    a = a.drop(columns="mean").round({"gap_pct": 1, "metro_km": 2})
    a.sort_values("gap_pct").to_csv(RES / "fair_rent_by_neighbourhood.csv", index=False, encoding="utf-8-sig")
    big = a[a.n >= 5]
    R["fair"] = {"areas": len(a), "areas_5plus": len(big),
                 "cheapest": big.nsmallest(6, "gap_pct").to_dict("records"),
                 "priciest": big.nlargest(6, "gap_pct").to_dict("records")}
    cent = hood.copy()
    cent["district"] = gpd.sjoin(cent.set_geometry(cent.representative_point()), dist[["name", "geometry"]],
                                 predicate="within")["name_right"].groupby(level=0).first()
    shp = cent.rename(columns={"name": "neighbourhood"}).merge(a, on=["neighbourhood", "district"])
    norm = TwoSlopeNorm(0, -30, 30)

    fig, ax = plt.subplots(figsize=(11, 8.5))
    base_map(ax, dist, df)
    shp[shp.n < 5].plot(ax=ax, color="#f4f4f4", ec=AXIS, lw=.4)
    b = shp[shp.n >= 5]
    if len(b):
        b.plot(ax=ax, column="gap_pct", cmap=DIV, norm=norm, ec="white", lw=.8)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=DIV)
    fig.colorbar(sm, ax=ax, shrink=.5, extend="both",
                 label="Asking rent compared with the model (%)").outline.set_visible(False)
    ax.text(.01, .01, "Light grey: fewer than 5 adverts, not judged", transform=ax.transAxes, fontsize=10, color=INK2)
    finish(fig, ax, "6_fair_rent_map", "Where are rents above or below what the flat explains?",
           "Red: dearer than similar flats elsewhere. Blue: cheaper.")

    m = folium.Map([39.92, 32.80], zoom_start=11, tiles="cartodbpositron")
    hexof = lambda v: matplotlib.colors.to_hex(DIV(norm(np.clip(v, -30, 30))))
    for _, r in shp.iterrows():
        enough = r.n >= 5
        verdict = f"{r.gap_pct:+.0f}% compared with the model" if enough else "too few adverts to judge"
        folium.GeoJson(r.geometry.__geo_interface__,
                       style_function=lambda _, c=hexof(r.gap_pct) if enough else "#eeeeee": {
                           "fillColor": c, "color": "#999999", "weight": .7, "fillOpacity": .7},
                       tooltip=f"<b>{r.neighbourhood}</b> ({r.district})<br>{verdict}<br>Median rent {r.median_rent:,.0f} TL"
                               f"<br>{r.n} adverts, metro {r.metro_km:.1f} km").add_to(m)
    st = pd.read_csv(DATA / "stations.csv")
    for _, s in st[st.status.isin(["open", "planned"])].iterrows():
        folium.CircleMarker([s.lat, s.lng], radius=4, color=INK, weight=1.5, fill=True, fill_opacity=1,
                            fill_color=INK if s.status == "open" else "white",
                            tooltip=f"{s['name']} ({s.status})").add_to(m)
    m.save(str(FIG / "fair_rent_map.html"))


# ---------- 6. text and clusters ----------
STOP = set("ve ile bir bu için de da olan olarak en çok daha her ya ki mi name phone email kiralık daire dairemiz "
           "ankara çankaya coldwell banker century cb c21 türkiye mahallesi mah".split())


def words(df):
    text = [tr_lower(f"{t} {d}") for t, d in zip(df.title.fillna(""), df.description.fillna(""))]
    vec = CountVectorizer(binary=True, min_df=max(12, int(.04 * len(df))), max_df=.7, ngram_range=(1, 2),
                          token_pattern=r"(?u)\b[^\W\d_]{4,}\b", stop_words=list(STOP))
    B = vec.fit_transform(text).toarray().astype(bool)
    ctrl = fit(df, f"log_rent ~ {CONTROLS} + C(district)")
    res = ctrl.resid.to_numpy()
    rows = []
    for j, w in enumerate(vec.get_feature_names_out()):
        a, b = res[B[:, j]], res[~B[:, j]]
        se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        rows.append({"word": w, "n": len(a), "areas": int(df.neighbourhood[B[:, j]].nunique()),
                     "diff_pct": round(100 * np.expm1(a.mean() - b.mean()), 1), "t": round((a.mean() - b.mean()) / se, 2)})
    t = pd.DataFrame(rows).query("areas >= 8").sort_values("t", ascending=False)
    t.to_csv(RES / "words_and_rent.csv", index=False, encoding="utf-8-sig")
    R["words"] = {"tested": len(t), "up": t.head(12).to_dict("records"), "down": t.tail(12).to_dict("records")}

    T = TfidfVectorizer(min_df=3, token_pattern=r"(?u)\b[^\W\d_]{3,}\b", stop_words=list(STOP)).fit_transform(text)
    sim = (T @ T.T).toarray()  # tf-idf rows have length 1, so this is cosine similarity
    np.fill_diagonal(sim, 0)
    R["copied_adverts_over_90pct_similar"] = int((sim.max(axis=1) > .9).sum())


def word_chart():
    """English labels for a readable selection of the strongest words."""
    label = {"kapalı otopark": "indoor parking", "spor salonu": "gym", "prestijli": "prestigious", "lüks": "luxury",
             "seçkin": "exclusive", "şarj": "(EV) charging", "bulaşık makinesi": "dishwasher", "sessiz": "quiet",
             "şehir merkezine": "to the city centre", "aile yaşamına": "suits family life", "ilkokul": "primary school",
             "kızılay": "Kızılay", "kombili": "own gas boiler"}
    t = pd.read_csv(RES / "words_and_rent.csv").set_index("word")
    t = t.loc[[w for w in label if w in t.index and abs(t.t[w]) >= 3]].sort_values("diff_pct")
    fig, ax = plt.subplots(figsize=(10, 5.8))
    ax.barh(range(len(t)), t.diff_pct, height=.55, color=[BLUE if v > 0 else ORANGE for v in t.diff_pct])
    for i, v in enumerate(t.diff_pct):
        ax.text(v + (.5 if v > 0 else -.5), i, f"{v:+.0f}%", va="center", ha="left" if v > 0 else "right")
    ax.set_yticks(range(len(t)), [f"{label[w]} ({w})" for w in t.index], color=INK)
    ax.axvline(0, color=INK2, lw=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(t.diff_pct.min() - 5, t.diff_pct.max() + 5)
    ax.set_xlabel("Difference in asking rent after size, age, features, location and district (%)")
    finish(fig, ax, "7_words", "The words that come with higher and lower rents",
           "Selected from the strongest links; a word signals the kind of flat, it does not raise the rent")


def segments(df):
    cols = ["rent_m2", "gross_m2", "age_f", "centre_km", "open_km"]
    km = make_pipeline(StandardScaler(), KMeans(4, n_init=20, random_state=SEED)).fit(df[cols])
    df["segment"] = km[-1].labels_
    s = df.groupby("segment").agg(n=("rent", "size"), rent=("rent", "median"), rent_m2=("rent_m2", "median"),
                                  m2=("gross_m2", "median"), age=("age_f", "median"), centre_km=("centre_km", "median"),
                                  metro_km=("open_km", "median"), top_district=("district", lambda x: x.mode()[0])).round(1)
    s.to_csv(RES / "segments.csv", encoding="utf-8-sig")
    R["segments"] = s.reset_index().to_dict("records")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    df, st = load(), pd.read_csv(DATA / "stations.csv")
    dist, hood = gpd.read_file(DATA / "districts.geojson"), gpd.read_file(DATA / "neighbourhoods.geojson")
    overview(df, st, dist)
    premium(df)
    claims()
    predict(df)
    fair(df, dist, hood)
    words(df)
    word_chart()
    segments(df)
    df.drop(columns=["description"]).to_csv(RES / "listings_scored.csv", index=False, encoding="utf-8-sig")
    (RES / "results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(R, ensure_ascii=False, indent=1, default=float))
