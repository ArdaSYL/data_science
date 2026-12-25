# What's a Metro Stop Worth?

Decoding Ankara's rental market from listings, maps and text.
Arda Sayil, Ilke Semerci · Data Science · Ankara Yildirim Beyazit University · December 2026

We collected 556 rental adverts, joined them with OpenStreetMap, and asked what a nearby metro station adds to the rent, whether "close to metro" adverts are true, and where rents look high or low.

## Start here

- **`Ankara_Metro_Rent.html`**: the finished analysis, readable in any browser.
- **`Ankara_Metro_Rent.ipynb`**: the same analysis as a notebook you can run.

## Run it

Needs Python 3.12. In this folder:

```
python -m pip install -r requirements.txt
python -m jupyter lab Ankara_Metro_Rent.ipynb
```

Choose **Run > Run All Cells**. It takes about a minute, needs no internet, and ends with a check against the saved results.

## Folders

| Path | Contents |
|---|---|
| `code/` | The scripts, numbered in running order |
| `data/raw/` | Collected adverts and OpenStreetMap downloads |
| `data/processed/` | Cleaned and joined data |
| `figures/` | Charts; `fair_rent_map.html` is an interactive map (needs internet) |
| `results/` | Result tables |

To rebuild every table and figure from the raw data, run scripts 03, 04 and 05 in order, for example `python code/03_clean_join.py`. Scripts 01 and 02 collected the data and do not need to run again. Adverts change over time, so collecting again would give different numbers.

## Data and privacy

- Adverts: Coldwell Banker Turkey (cb.com.tr) and Century 21 Turkey (century21.com.tr), collected 25 December 2026. Advert texts belong to their owners. They are included for this course only; please do not republish them.
- Map data: © OpenStreetMap contributors, Open Database License.
- Phone numbers, emails and the names of agents were removed.

## Limits

Asking rents rather than final rents, mostly one agency, straight-line distances, and one point in time. The results show links, not causes.
