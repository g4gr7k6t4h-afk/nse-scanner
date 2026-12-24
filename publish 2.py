#!/usr/bin/env python3
"""Run a full scan and write site/ for GitHub Pages."""
import concurrent.futures as cf
import json
import math
import shutil
from datetime import datetime, time as dtime, timedelta, timezone
from pathlib import Path

import pandas as pd

import nse_bullish_scanner as scanner

IST = timezone(timedelta(hours=5, minutes=30))


def constituents():
    try:
        return scanner.download_constituents()
    except Exception as e:
        # NSE sometimes blocks cloud servers: fall back to an uploaded copy of the list.
        if not Path("ind_nifty500list.csv").exists():
            raise SystemExit(f"Nifty 500 download failed ({e}). Upload ind_nifty500list.csv to the repository.")
        df = pd.read_csv("ind_nifty500list.csv")
        return pd.DataFrame({"Symbol": df["Symbol"].str.strip(), "Company": df["Company Name"]})


def one(symbol, company):
    _, frames = scanner.fetch_symbol(symbol)
    row = scanner.score_stock(frames, symbol, company)
    if not row:
        return None
    row = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
    row = {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in row.items()}
    d = frames["1d"].iloc[-120:].fillna(0)
    bars = [[i.strftime("%Y-%m-%d"), round(float(r.Open), 2), round(float(r.High), 2),
             round(float(r.Low), 2), round(float(r.Close), 2), int(r.Volume)]
            for i, r in zip(d.index, d.itertuples())]
    return row, bars


def main():
    now = datetime.now(IST)
    stocks = constituents()
    rows, charts, skipped = [], {}, []
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(one, s.Symbol, s.Company): s.Symbol for s in stocks.itertuples()}
        for f in cf.as_completed(futures):
            try:
                result = f.result()
            except Exception as e:
                print(futures[f], "failed:", e)
                result = None
            if result:
                rows.append(result[0])
                charts[futures[f]] = result[1]
            else:
                skipped.append(futures[f])
    # A throttled, mostly empty scan must not replace a good one.
    if len(rows) < len(stocks) * 0.6:
        raise SystemExit(f"Only {len(rows)}/{len(stocks)} usable; not publishing.")
    site = Path("site")
    site.mkdir(exist_ok=True)
    meta = {"scanned_at": now.strftime("%d %b %Y, %H:%M IST"),
            "last_candle": max(c[-1][0] for c in charts.values()),
            "partial_candle": now.weekday() < 5 and dtime(9, 15) <= now.time() < dtime(15, 45),
            "total": len(stocks), "usable": len(rows), "skipped": sorted(skipped)}
    (site / "data.json").write_text(json.dumps({"meta": meta, "rows": rows, "charts": charts}))
    pd.DataFrame(rows).to_csv(site / "scan.csv", index=False)
    shutil.copy("index.html", site / "index.html")
    print(f"Published {len(rows)} stocks")


if __name__ == "__main__":
    main()
