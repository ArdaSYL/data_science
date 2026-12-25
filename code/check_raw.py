"""Quick quality and privacy check of the raw listings."""
import json
import re
from collections import Counter
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
rows = [json.loads(x) for p in sorted(RAW.glob("*.jsonl"))
        for x in p.read_text(encoding="utf-8").splitlines()]
n = len(rows)
print("listings", n, dict(Counter(r["site"] for r in rows)))
print("unique urls", len({r["url"] for r in rows}))
for f in ("price_text", "lat", "lng", "title", "description", "agent_found"):
    print(f"{f:12} present {sum(bool(r[f]) for r in rows)}/{n}")
print("inside Ankara box", sum(bool(r["lat"] and 39.6 < r["lat"] < 40.3 and 32.2 < r["lng"] < 33.3) for r in rows))
print("repeated pins", [c for c in Counter((r["lat"], r["lng"]) for r in rows).most_common(5) if c[1] > 1])
print("\nspec coverage")
for k, c in Counter(k for r in rows for k in r["specs"]).most_common(30):
    print(f"  {c:4} {k}")

text = [f"{r['title']}\n{r['description']}\n{json.dumps(r['specs'], ensure_ascii=False)}" for r in rows]
print("\nprivacy: e-mails", sum(bool(re.search(r"\S+@\S+\.\w", t)) for t in text),
      "| 10+ digit runs", [m for t in text for m in re.findall(r"(?:\d[\s().\-/]*){10,}", t)][:8])
print("redactions", {k: sum(t.count(k) for t in text) for k in ("[phone]", "[email]", "[name]")})
print("mentions metro", sum("metro" in t.lower() for t in text))
print("\nsample")
for r in rows[:: max(1, n // 20)][:20]:
    s = r["specs"]
    print(r["site"][:3], r["area_slug"], "|", r["price_text"], "|", s.get("Metre Kare (Brüt)"), "m2 |",
          s.get("Oda Sayısı"), "|", s.get("Bina Yaşı"), "|", r["lat"], r["lng"], "|", (r["title"] or "")[:60])
