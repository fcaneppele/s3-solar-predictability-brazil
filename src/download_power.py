"""
download_power.py: retrieve the NASA POWER daily series used in the study and check them against data/raw.

Request (one per site): POWER Daily API, point endpoint, Renewable Energy (RE) community, local solar time (LST),
1 January 2013 to 31 December 2023, the ten parameters below, at the coordinates of data/raw.

Usage (from the repository root):
  python src/download_power.py --out data/power_as_retrieved   # download the unmodified JSON responses + retrieval_log.csv
  python src/download_power.py --check data/power_as_retrieved # compare those responses with data/raw (exit 1 if any value differs)
  python src/download_power.py --to-raw DIR_JSON OUT_DIR       # write CSV files in the data/raw format from the JSON responses

POWER products can be reprocessed, so a later download may differ from data/raw; --check reports every difference.
"""
from pathlib import Path
import argparse, csv, datetime, hashlib, json, sys, time, urllib.parse, urllib.request

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
API = "https://power.larc.nasa.gov/api/temporal/daily/point"
PARAMS = ["ALLSKY_SFC_SW_DWN", "T2M", "RH2M", "WS2M", "WD2M", "T2M_MAX", "T2M_MIN",
          "TOA_SW_DWN", "CLRSKY_SFC_SW_DWN", "PRECTOTCORR"]
START, END = "20130101", "20231231"
SITES = {  # city: (latitude, longitude), as stored in data/raw
    "Manaus": (-3.119, -60.022), "Belem": (-1.456, -48.502), "Cuiaba": (-15.601, -56.097),
    "Brasilia": (-15.794, -47.882), "Belo_Horizonte": (-19.917, -43.935), "Fortaleza": (-3.732, -38.527),
    "Recife": (-8.048, -34.877), "Rio_de_Janeiro": (-22.907, -43.173), "Sao_Paulo": (-23.551, -46.633),
    "Curitiba": (-25.429, -49.271), "Porto_Alegre": (-30.035, -51.218)}


def url(lat, lon):
    q = dict(parameters=",".join(PARAMS), community="RE", longitude=lon, latitude=lat,
             start=START, end=END, format="JSON", **{"time-standard": "LST"})
    return API + "?" + urllib.parse.urlencode(q, safe=",")


def download(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    log = []
    for city, (lat, lon) in SITES.items():
        u = url(lat, lon)
        for attempt in range(5):
            try:
                with urllib.request.urlopen(u, timeout=300) as r:
                    body = r.read()
                break
            except Exception as e:  # transient API errors: retry with back-off
                print(f"{city}: attempt {attempt + 1} failed ({e})"); time.sleep(10 * (attempt + 1))
        else:
            sys.exit(f"{city}: download failed")
        (out / f"{city}.json").write_bytes(body)
        h = json.loads(body)["header"]
        log.append(dict(retrieved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                        city=city, lat=lat, lon=lon, api_version=h["api"]["version"], time_standard=h["time_standard"],
                        sources=";".join(h["sources"]), bytes=len(body), sha256=hashlib.sha256(body).hexdigest(), url=u))
        print(city, h["api"]["version"], len(body), "bytes")
    with open(out / "retrieval_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0])); w.writeheader(); w.writerows(log)


def read_json(path):
    d = json.loads(Path(path).read_bytes())
    fill = d["header"]["fill_value"]; p = d["properties"]["parameter"]
    dates = sorted(p[PARAMS[0]])
    rows = []
    for k in dates:
        vals = [p[v][k] for v in PARAMS]
        if any(x == fill for x in vals):
            raise ValueError(f"{path}: fill value on {k}")
        rows.append([f"{k[:4]}-{k[4:6]}-{k[6:]}"] + vals)
    return rows


def to_raw(src, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for city, (lat, lon) in SITES.items():
        rows = read_json(Path(src) / f"{city}.json")
        with open(out / f"{city}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n"); w.writerow(["date", "city", "lat", "lon"] + PARAMS)
            for r in rows:
                w.writerow([r[0], city, lat, lon] + [repr(float(x)) for x in r[1:]])


def check(src):
    ndiff = 0
    for city in SITES:
        new = {r[0]: [float(x) for x in r[1:]] for r in read_json(Path(src) / f"{city}.json")}
        with open(RAW / f"{city}.csv", encoding="utf-8") as f:
            old = {r["date"]: [float(r[v]) for v in PARAMS] for r in csv.DictReader(f)}
        if set(new) != set(old):
            print(f"{city}: dates differ ({len(set(new) ^ set(old))} dates)"); ndiff += 1; continue
        for j, v in enumerate(PARAMS):
            d = [abs(new[k][j] - old[k][j]) for k in old]
            n = sum(x > 0 for x in d)
            if n:
                ndiff += 1
            print(f"{city:15s} {v:18s} days differing: {n:5d}  max |diff|: {max(d):.4g}")
    print("IDENTICAL" if ndiff == 0 else f"DIFFERENT ({ndiff} city-parameter series)")
    return ndiff


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--out"); g.add_argument("--check"); g.add_argument("--to-raw", nargs=2)
    o = a.parse_args()
    if o.out:
        download(o.out)
    elif o.check:
        sys.exit(1 if check(o.check) else 0)
    else:
        to_raw(*o.to_raw)
