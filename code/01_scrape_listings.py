"""Collect Ankara rental-flat listings from Coldwell Banker and Century 21 Turkey.

Usage:  python 01_scrape_listings.py [--limit N]   (N = listings per site)

- URLs come from each site's public sitemap; robots.txt is checked for every URL.
- One request at a time per site, with a pause after each one.
- Phone numbers, e-mails and the listing agent's name are removed BEFORE saving. Adverts can name
  other people too: after collecting, the text was checked and the few names left were removed.
- Safe to stop and restart: listings already saved are skipped.
"""
import argparse
import html
import json
import re
import threading
import time
from datetime import date
from pathlib import Path
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

SITES = {
    "coldwell_banker": "https://www.cb.com.tr",
    "century21": "https://www.century21.com.tr",
}
AGENT = "student-data-project/1.0"
PAUSE = 3.0
OUT = Path(__file__).resolve().parent.parent / "data" / "raw"

PHONE = re.compile(r"(?:\+?90|0)?[\s().\-/]*[2-5]\d{2}[\s().\-/]*\d{3}[\s.\-/]*\d{2}[\s.\-/]*\d{2}(?!\d)")
# Landlines and mobiles written in unusual groups, e.g. 0312 000 0 000
ODD_PHONE = re.compile(r"(?<![\d.,])0\s?\(?[2-5]\d{2}\)?[\s.\-/]*\d{3}[\d\s.\-/]{1,8}\d")
EMAIL = re.compile(r"\S+@\S+\.\w+")


def tr_lower(s):
    return s.replace("I", "ı").replace("İ", "i").lower()


def tr_number(s):
    """'68.000 ₺' -> 68000.0 ; '39,85' -> 39.85"""
    m = re.search(r"\d[\d.]*(?:,\d+)?", s or "")
    return float(m.group().replace(".", "").replace(",", ".")) if m else None


def redact(text, agent):
    text = EMAIL.sub("[email]", text)
    text = ODD_PHONE.sub("[phone]", PHONE.sub("[phone]", text))
    for part in {agent, *agent.split()} if agent else ():
        if len(part) > 2:
            # Compare in Turkish lowercase; lengths match, so positions carry over.
            low, target = tr_lower(text), tr_lower(part)
            for m in reversed(list(re.finditer(rf"\b{re.escape(target)}\b", low))):
                text = text[: m.start()] + "[name]" + text[m.end():]
    return text


def parse(page, url, site):
    soup = BeautifulSoup(page, "lxml")
    specs = {}
    for row in soup.select("tr"):
        cells = row.find_all("td")
        if len(cells) == 2 and cells[0].find("b"):
            key = cells[0].get_text(" ", strip=True)
            specs.setdefault(key, re.sub(r"\s+", " ", cells[1].get_text(" ", strip=True)))

    agent_tag = soup.select_one(".cb-portfolio-title h2")
    agent = agent_tag.get_text(" ", strip=True) if agent_tag else ""
    h1 = soup.find("h1")
    # Long descriptions add an inner #detail-expand; short ones only have the card body.
    desc = soup.select_one(".cb-detail-description .card-body")
    price = soup.select_one(".price-box .price") or soup.select_one("a.price")

    def coord(name):
        m = re.search(rf"googleMapOperations\.{name}\s*=\s*'([^']*)'", page)
        return tr_number(m.group(1)) if m else None

    slug = re.search(r"/ankara-(.+)-kiralik/daire/(\d+)", url)
    has_map = re.search(r"mapExists\s*=\s*(true|false)", page)
    return {
        "site": site,
        "id": slug.group(2),
        "url": url,
        "area_slug": slug.group(1),
        "scraped_on": date.today().isoformat(),
        "title": redact(h1.get_text(" ", strip=True), agent) if h1 else None,
        "price_text": price.get_text(" ", strip=True) if price else None,
        "lat": coord("lat"),
        "lng": coord("lng"),
        "map_exists": has_map.group(1) == "true" if has_map else None,
        "agent_found": bool(agent),
        "specs": {k: redact(v, agent) for k, v in specs.items()},
        "description": redact(desc.get_text("\n", strip=True), agent) if desc else None,
    }


def scrape_site(site, base, limit):
    session = requests.Session()
    session.headers["User-Agent"] = AGENT
    robots = RobotFileParser()
    robots.parse(session.get(f"{base}/robots.txt", timeout=20).text.splitlines())

    sitemap = session.get(f"{base}/sitemap/ilanDetay-1.xml", timeout=60).text
    urls = sorted({
        html.unescape(u) for u in re.findall(r"<loc>\s*([^<]+?)\s*</loc>", sitemap)
        if re.search(r"/ankara-[^/]*-kiralik/daire/\d+$", u)
    })
    path = OUT / f"{site}.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(x)["url"] for x in path.read_text(encoding="utf-8").splitlines()}
    todo = [u for u in urls if u not in done and robots.can_fetch(AGENT, u)]
    if limit:
        # Spread a test across the whole list instead of taking one district.
        todo = todo[:: max(1, len(todo) // limit)][:limit]
    print(f"{site}: {len(urls)} in sitemap, {len(done)} saved, {len(todo)} to fetch", flush=True)

    failures = 0
    with path.open("a", encoding="utf-8") as f:
        for i, url in enumerate(todo, 1):
            try:
                r = session.get(url, timeout=25)
                if r.status_code in (403, 429):
                    print(f"{site}: HTTP {r.status_code}, the site refused. Stopping.", flush=True)
                    return
                if r.status_code == 200 and r.url.rstrip("/") == url.rstrip("/"):
                    f.write(json.dumps(parse(r.text, url, site), ensure_ascii=False) + "\n")
                    f.flush()
                    failures = 0
                else:
                    print(f"{site}: skipped {url} (HTTP {r.status_code}, landed on {r.url})", flush=True)
            except requests.RequestException as e:
                failures += 1
                print(f"{site}: {type(e).__name__} on {url}", flush=True)
                if failures >= 5:
                    print(f"{site}: 5 failures in a row. Stopping.", flush=True)
                    return
            if i % 50 == 0:
                print(f"{site}: {i}/{len(todo)}", flush=True)
            time.sleep(PAUSE)
    print(f"{site}: finished", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    threads = [threading.Thread(target=scrape_site, args=(s, b, args.limit)) for s, b in SITES.items()]
    [t.start() for t in threads]
    [t.join() for t in threads]
