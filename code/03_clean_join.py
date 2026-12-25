"""Clean the listings and join them with the OpenStreetMap data.

Usage:  python 03_clean_join.py
Output: data/processed/listings.csv, stations.csv, districts.geojson, neighbourhoods.geojson
Every row that is dropped is counted and printed, so the poster can report it.
"""
import json
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point
from shapely.ops import polygonize, unary_union

ROOT = Path(__file__).resolve().parent.parent
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
METRIC = 32636  # UTM zone 36N: distances in metres
KIZILAY = Point(32.8541, 39.9208)
# Adverts often use old or informal area names (Oran, Baglica), so only clear errors are excluded.
PIN_LIMIT = 4000


# ---------- listings ----------
def number(s):
    m = re.search(r"\d[\d.]*(?:,\d+)?", s or "")
    return float(m.group().replace(".", "").replace(",", ".")) if m else np.nan


def midpoint(s):
    """'11-15' -> 13, '31+' -> 31, '7' -> 7"""
    nums = [int(x) for x in re.findall(r"\d+", s or "")]
    return np.mean(nums[:2]) if nums else np.nan


def rooms(*texts):
    """First 'bedrooms+living rooms' pattern found, e.g. '3+1' -> (3, 1)"""
    for t in texts:
        m = re.search(r"(?<!\d)([0-9])(?:[.,]5)?\s*\+\s*([0-3])(?!\d)", t or "")
        if m:
            return int(m.group(1)), int(m.group(2))
    return np.nan, np.nan


def size_from_text(*texts):
    """Gross size written in the advert, used only when the size field is empty."""
    text = " ".join(t or "" for t in texts).replace("İ", "i").lower()
    unit = r"\s*(?:m2|m²|metrekare)"
    m = (re.search(rf"brüt\D{{0,12}}(\d{{2,3}}){unit}", text) or re.search(rf"(\d{{2,3}}){unit}\s*\(?brüt", text)
         or re.search(rf"(?<![\d.,])(\d{{2,3}}){unit}", text))
    return float(m.group(1)) if m else np.nan


def floor(s):
    s = (s or "").lower()
    m = re.search(r"-?\d+", s)
    if m:
        return float(m.group())
    return 0.0 if re.search(r"giriş|zemin|bahçe", s) else np.nan


def load_listings():
    rows = [json.loads(x) for p in sorted(RAW.glob("*.jsonl"))
            for x in p.read_text(encoding="utf-8").splitlines() if x.endswith("}")]
    out = []
    for r in rows:
        s = r["specs"]
        bed, living = rooms(s.get("Oda Sayısı"), r["title"], r["description"])
        gross = number(s.get("Metre Kare (Brüt)"))
        out.append({
            "site": r["site"], "id": r["id"], "url": r["url"],
            "area_slug": r["area_slug"].removesuffix("-gunluk"), "daily_category": r["area_slug"].endswith("-gunluk"),
            "size_from_text": bool(np.isnan(gross)),
            "title": r["title"], "description": r["description"],
            "rent": number(r["price_text"]), "is_lira": "₺" in (r["price_text"] or ""),
            "gross_m2": size_from_text(r["title"], r["description"]) if np.isnan(gross) else gross, "net_m2": number(s.get("Metre Kare (Net)")),
            "bedrooms": bed, "living_rooms": living,
            "age": midpoint(s.get("Bina Yaşı")), "floor": floor(s.get("Bulunduğu Kat")),
            "floors_total": number(s.get("Kat Sayısı")), "baths": number(s.get("Banyo Sayısı")),
            "heating": s.get("Isıtma"), "furnished": s.get("Eşyalı"), "in_complex": s.get("Site İçerisinde"),
            "lat": r["lat"], "lng": r["lng"],
        })
    return pd.DataFrame(out)


def drop(df, mask, reason):
    print(f"  dropped {int(mask.sum()):4}  {reason}")
    return df[~mask].copy()


def clean(df):
    print(f"raw listings {len(df)}")
    df = drop(df, ~df.is_lira | df.rent.isna(), "no rent in lira")
    title = df.title.fillna("").str.replace("İ", "i").str.replace("I", "ı").str.lower()
    # "Home office" flats stay: people can live in them.
    office = title.str.contains(r"iş ?yeri|ofis|dükkan|devren") & ~title.str.contains(r"konut|home|daire")
    df = drop(df, office, "advertised only as an office or shop")
    df = drop(df, title.reindex(df.index).str.contains("satılık") & (df.rent > 300_000), "flat for sale, not rent")
    df = drop(df, ~df.gross_m2.between(20, 600), "size missing or outside 20-600 m2")
    df["rent_m2"] = df.rent / df.gross_m2
    df = drop(df, ~df.rent.between(5_000, 1_000_000) | ~df.rent_m2.between(50, 2_500), "impossible rent")
    df = drop(df, ~(df.lat.between(39.6, 40.2) & df.lng.between(32.3, 33.2)), "no usable map pin")
    key = [df.rent, df.gross_m2, df.lat.round(3), df.lng.round(3)]
    print(f"  size recovered from the advert text: {int(df.size_from_text.sum())}")
    df = drop(df, df.assign(a=key[2], b=key[3]).duplicated(["rent", "gross_m2", "a", "b"]), "duplicate flat")
    bad_net = (df.net_m2 > df.gross_m2) | (df.net_m2 < 0.4 * df.gross_m2)
    df.loc[bad_net, "net_m2"] = np.nan
    print(f"  net size set to missing: {int(bad_net.sum())}")
    return df


# ---------- map layers ----------
def elements(name):
    return json.loads((RAW / "osm" / f"{name}.json").read_text(encoding="utf-8"))["elements"]


def point_of(e):
    if "lat" in e:
        return Point(e["lon"], e["lat"])
    if "center" in e:
        return Point(e["center"]["lon"], e["center"]["lat"])
    b = e.get("bounds")
    return Point((b["minlon"] + b["maxlon"]) / 2, (b["minlat"] + b["maxlat"]) / 2) if b else None


def layer(rows):
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=4326).to_crs(METRIC)


def stations():
    rows = []
    for e in elements("rail"):
        t = e.get("tags", {})
        rw, g = t.get("railway"), point_of(e)
        if g is None or not t.get("name"):
            continue
        if t.get("station") == "subway" and rw in ("station", "proposed"):
            rows.append({"name": t["name"], "status": "open" if rw == "station" else "planned", "geometry": g})
        elif rw in ("station", "halt") and t.get("station") != "subway":
            rows.append({"name": t["name"], "status": "train", "geometry": g})
    return layer(rows)


def boundaries(level):
    rows = []
    for e in elements("boundary"):
        if e["tags"].get("admin_level") != level:
            continue
        lines = [LineString([(p["lon"], p["lat"]) for p in m["geometry"]])
                 for m in e.get("members", [])
                 if m["type"] == "way" and m.get("role") != "inner" and len(m.get("geometry") or []) > 1]
        polys = list(polygonize(unary_union(lines))) if lines else []
        if polys:
            rows.append({"name": e["tags"].get("name"), "geometry": unary_union(polys)})
    return layer(rows)


def simple(s):
    """Neighbourhood names and URL slugs in one comparable form."""
    s = (s or "").replace("İ", "i").replace("I", "ı").lower()
    s = re.sub(r"\b(mahallesi|mah)\b", "", s)
    return re.sub(r"[^a-z0-9]", "", s.translate(str.maketrans("çğıöşüâîû", "cgiosuaiu")))


# ---------- join ----------
def join(df):
    g = gpd.GeoDataFrame(df.reset_index(drop=True), crs=4326,
                         geometry=gpd.points_from_xy(df.lng, df.lat)).to_crs(METRIC)
    st, dist, hood = stations(), boundaries("6"), boundaries("8")
    print("stations", st.status.value_counts().to_dict(), "| districts", len(dist), "| neighbourhoods", len(hood))

    for status in ("open", "planned", "train"):
        s = st[st.status == status].reset_index(drop=True)
        d = np.column_stack([g.distance(p) for p in s.geometry])
        g[f"dist_{status}_m"] = d.min(axis=1).round()
        g[f"near_{status}"] = s.name.to_numpy()[d.argmin(axis=1)]
    g["dist_centre_m"] = g.distance(gpd.GeoSeries([KIZILAY], crs=4326).to_crs(METRIC).iloc[0]).round()

    uni = layer([{"name": e["tags"].get("name"), "geometry": point_of(e)}
                 for e in elements("university") if e["tags"].get("name")])
    g["dist_uni_m"] = g.geometry.apply(lambda p: uni.distance(p).min()).round()

    am = layer([{"kind": t.get("shop") if t.get("shop") in ("supermarket", "mall") else
                 t.get("amenity") or t.get("leisure") or t.get("highway"), "geometry": point_of(e)}
                for e in elements("amenity") for t in [e["tags"]]])
    for kind in ("supermarket", "cafe", "restaurant", "park", "school", "bus_stop"):
        pts = am[am.kind == kind]
        hits = pts.sindex.query(g.buffer(800), predicate="contains")[0]
        g[f"n_{kind}_800m"] = np.bincount(hits, minlength=len(g))

    for col, polys in (("district", dist), ("neighbourhood", hood)):
        hit = gpd.sjoin(g[["geometry"]], polys, predicate="within")
        g[col] = hit[~hit.index.duplicated()]["name"].reindex(g.index)

    # Does the map pin agree with the neighbourhood written in the advert?
    district_slug = g.area_slug.str.split("-").str[0]
    stated = [simple(a[len(d) + 1:]) for a, d in zip(g.area_slug, district_slug)]
    by_name = {}
    for n, geom in zip(hood.name, hood.geometry):
        by_name.setdefault(simple(n), []).append(geom)
    g["stated_district"] = district_slug
    g["pin_to_stated_m"] = [min((p.distance(q) for q in by_name[s]), default=np.nan) if s in by_name else np.nan
                            for p, s in zip(g.geometry, stated)]
    g["pin_ok"] = np.where(g.pin_to_stated_m.isna(),
                           [simple(d) == s for d, s in zip(g.district, district_slug)],
                           g.pin_to_stated_m <= PIN_LIMIT)
    return g, st, dist, hood


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    everything = load_listings()
    # The metro-claim check needs a map pin and text, but not a size or a valid rent.
    pinned = everything[everything.lat.between(39.6, 40.2) & everything.lng.between(32.3, 33.2)]
    pinned = pinned[~pinned.duplicated(["title", "lat", "lng"])]
    claims = join(pinned)[0]
    claims.drop(columns="geometry").to_csv(OUT / "listings_for_claims.csv", index=False, encoding="utf-8-sig")
    g, st, dist, hood = join(clean(everything))
    g.drop(columns="geometry").to_csv(OUT / "listings.csv", index=False, encoding="utf-8-sig")
    s = st.to_crs(4326)
    s.assign(lat=s.geometry.y, lng=s.geometry.x).drop(columns="geometry").to_csv(
        OUT / "stations.csv", index=False, encoding="utf-8-sig")
    dist.to_crs(4326).to_file(OUT / "districts.geojson", driver="GeoJSON")
    hood.to_crs(4326).to_file(OUT / "neighbourhoods.geojson", driver="GeoJSON")

    print(f"\nclean listings {len(g)}")
    print("pin agrees with stated area:", int(g.pin_ok.sum()), "| checked against neighbourhood shape:",
          int(g.pin_to_stated_m.notna().sum()))
    print("missing:", g[["bedrooms", "age", "floor", "net_m2", "district", "neighbourhood"]].isna().sum().to_dict())
    print(g[["rent", "gross_m2", "rent_m2", "age", "dist_open_m", "dist_planned_m", "dist_centre_m"]]
          .describe().loc[["min", "25%", "50%", "75%", "max"]].round().to_string())
    print(g.district.value_counts().to_string())
