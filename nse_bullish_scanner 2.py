#!/usr/bin/env python3
"""
NSE Nifty 500 Multi-Timeframe Bullish Swing Scanner
Educational decision-support tool; not an automated trading system.

Data:
- Constituents: official NSE Indices Nifty 500 CSV
- OHLCV: Yahoo Finance via yfinance (Yahoo symbols: NSE ticker + .NS)
- Timeframes: Weekly, Daily, 4-hour and 1-hour
- Intended holding period: 2-5 trading sessions

Install:
    pip install -r requirements.txt

Run:
    python nse_bullish_scanner.py
    python nse_bullish_scanner.py --limit 30
    python nse_bullish_scanner.py --min-score 80 --top 10
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import io
import logging
import math
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf

NIFTY500_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"
INTERVALS = {"1h": "60d", "1d": "2y"}
PATTERN_NAMES = {
    1: "Inverse Head & Shoulders",
    2: "Cup & Handle",
    3: "Ascending Triangle",
    4: "Bull Flag",
    5: "Double Bottom",
    6: "Flat Base Breakout",
    7: "Falling Wedge",
    8: "Bullish Pennant",
    9: "Rounding Bottom",
}
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def download_constituents() -> pd.DataFrame:
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "text/csv,*/*"}
    r = requests.get(NIFTY500_URL, headers=headers, timeout=30)
    r.raise_for_status()
    df = pd.read_csv(io.BytesIO(r.content))
    symbol_col = next((c for c in df.columns if c.strip().lower() in ("symbol", "ticker")), None)
    name_col = next((c for c in df.columns if "company" in c.lower()), None)
    if not symbol_col:
        raise RuntimeError("Could not identify Symbol column in official Nifty 500 CSV.")
    df["Symbol"] = df[symbol_col].astype(str).str.strip()
    df["Company"] = df[name_col].astype(str).str.strip() if name_col else df["Symbol"]
    df = df[df["Symbol"].str.match(r"^[A-Z0-9&.-]+$", na=False)]
    return df[["Symbol", "Company"]].drop_duplicates("Symbol").reset_index(drop=True)


def clean_yf_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        # Single ticker download can still return a MultiIndex.
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=lambda x: str(x).title())
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in df.columns for c in required):
        return pd.DataFrame()
    out = df[required].copy()
    out = out.apply(pd.to_numeric, errors="coerce").dropna(subset=["Open", "High", "Low", "Close"])
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def fetch_symbol(symbol: str) -> Tuple[str, Dict[str, pd.DataFrame]]:
    ticker = symbol + ".NS"
    result: Dict[str, pd.DataFrame] = {}
    try:
        # Daily history is used for Daily and resampled Weekly.
        # Ticker.history, not yf.download: download() collects results in a
        # module-level dict, so parallel calls can swap data between symbols.
        stock = yf.Ticker(ticker)
        daily = clean_yf_frame(stock.history(
            period="2y", interval="1d", auto_adjust=True, timeout=25
        ))
        if not daily.empty:
            result["1d"] = daily
            result["1w"] = daily.resample("W-FRI").agg(
                {"Open": "first", "High": "max", "Low": "min",
                 "Close": "last", "Volume": "sum"}
            ).dropna()
        hourly = clean_yf_frame(stock.history(
            period="60d", interval="1h", auto_adjust=True, timeout=25
        ))
        if not hourly.empty:
            result["1h"] = hourly
            result["4h"] = hourly.resample("4h").agg(
                {"Open": "first", "High": "max", "Low": "min",
                 "Close": "last", "Volume": "sum"}
            ).dropna()
    except Exception as e:
        logging.debug("%s download failed: %s", symbol, e)
    return symbol, result


def _safe_ratio(a: float, b: float) -> float:
    return a / b if b and np.isfinite(b) else np.nan


def detect_patterns(df: pd.DataFrame) -> List[int]:
    """Heuristic pattern detection. Returned patterns are candidates, not visual certification."""
    if len(df) < 55:
        return []
    c, h, l, v = (df[x].astype(float) for x in ("Close", "High", "Low", "Volume"))
    close, high, low = c.iloc[-1], h.iloc[-1], l.iloc[-1]
    hi20, lo20 = h.rolling(20).max(), l.rolling(20).min()
    patterns: List[int] = []

    # 1) Inverse H&S: three separated local troughs, middle deepest, shoulders similar,
    # and close breaks the intervening neckline approximation.
    trough_idx = [i for i in range(2, len(l)-2)
                  if l.iloc[i] <= min(l.iloc[i-2:i+3])]
    trough_idx = trough_idx[-12:]
    if len(trough_idx) >= 3:
        a, b, d = trough_idx[-3:]
        if b-a >= 3 and d-b >= 3:
            la, lb, ld = l.iloc[a], l.iloc[b], l.iloc[d]
            shoulder_sim = abs(la-ld) / max(la, ld) < .06
            head_lower = lb < min(la, ld) * .97
            neckline = max(h.iloc[a:b+1].max(), h.iloc[b:d+1].max())
            if shoulder_sim and head_lower and close > neckline:
                patterns.append(1)

    # 2) Cup & handle: rounded prior base, recovery near rim, shallow pullback, rim break.
    if len(df) >= 65:
        x = c.iloc[-60:]
        left_rim = x.iloc[:20].max()
        cup_low = x.iloc[15:45].min()
        right_rim = x.iloc[40:55].max()
        depth = _safe_ratio(left_rim-cup_low, left_rim)
        handle_low = l.iloc[-5:].min()
        if (np.isfinite(depth) and .08 <= depth <= .35 and
            abs(right_rim-left_rim)/left_rim < .04 and
            handle_low > cup_low + .50*(left_rim-cup_low) and
            close > right_rim):
            patterns.append(2)

    # 3) Ascending triangle: flat resistance, rising lows, breakout.
    resistance = h.iloc[-25:-1].max()
    old_resistance = h.iloc[-45:-21].max() if len(df) >= 45 else np.nan
    lows_recent = l.iloc[-12:].min()
    lows_prior = l.iloc[-24:-12].min()
    if (np.isfinite(old_resistance) and abs(resistance-old_resistance)/resistance < .018
        and lows_recent > lows_prior and close > resistance):
        patterns.append(3)

    # 4) Bull flag: strong impulse followed by narrow/slightly declining consolidation.
    if len(df) >= 35:
        impulse = _safe_ratio(c.iloc[-9], c.iloc[-25]) - 1
        flag_range = _safe_ratio(h.iloc[-8:].max()-l.iloc[-8:].min(), c.iloc[-8:].mean())
        prior_range = _safe_ratio(h.iloc[-25:-8].max()-l.iloc[-25:-8].min(), c.iloc[-25:-8].mean())
        if impulse > .08 and np.isfinite(flag_range) and flag_range < prior_range*.55 and close > h.iloc[-9:-1].max():
            patterns.append(4)

    # 5) Double bottom: two lows of similar value separated by a rebound, neckline breakout.
    if len(trough_idx) >= 2:
        a, b = trough_idx[-2:]
        if b-a >= 5:
            la, lb = l.iloc[a], l.iloc[b]
            neckline = h.iloc[a:b+1].max()
            if abs(la-lb)/max(la,lb) < .025 and close > neckline:
                patterns.append(5)

    # 6) Flat base: tight 20-bar base then close above its prior ceiling.
    base_hi, base_lo = h.iloc[-21:-1].max(), l.iloc[-21:-1].min()
    base_width = _safe_ratio(base_hi-base_lo, base_lo)
    if np.isfinite(base_width) and base_width < .10 and close > base_hi:
        patterns.append(6)

    # 7) Falling wedge: lower highs/lows, with range contracting and price breaking upper boundary.
    if len(df) >= 45:
        old_width = h.iloc[-40:-20].max() - l.iloc[-40:-20].min()
        new_width = h.iloc[-20:-1].max() - l.iloc[-20:-1].min()
        lower_highs = h.iloc[-20:-1].max() < h.iloc[-40:-20].max()
        lower_lows = l.iloc[-20:-1].min() < l.iloc[-40:-20].min()
        if old_width > 0 and lower_highs and lower_lows and new_width < old_width*.82 and close > h.iloc[-10:-1].max():
            patterns.append(7)

    # 8) Bullish pennant: impulse, short contracting consolidation, breakout.
    if len(df) >= 35:
        impulse = _safe_ratio(c.iloc[-9], c.iloc[-25]) - 1
        r1 = h.iloc[-8:].max()-l.iloc[-8:].min()
        r2 = h.iloc[-25:-8].max()-l.iloc[-25:-8].min()
        if impulse > .08 and r2 > 0 and r1 < r2*.42 and close > h.iloc[-9:-1].max():
            patterns.append(8)

    # 9) Rounding bottom: trough in middle of 40-bar window, recovering right side.
    if len(df) >= 45:
        window = l.iloc[-40:]
        trough_pos = int(np.argmin(window.values))
        if 12 <= trough_pos <= 28 and close > c.iloc[-40]*1.03 and close > h.iloc[-10:-1].max():
            patterns.append(9)

    return list(dict.fromkeys(patterns))


def ema_trend(df: pd.DataFrame) -> bool:
    # Intraday and weekly Yahoo history may not contain 200 bars.
    # Use 20/50 alignment when 200 bars are unavailable; use full stack otherwise.
    if len(df) < 55:
        return False
    c = df["Close"]
    e20 = c.ewm(span=20, adjust=False).mean()
    e50 = c.ewm(span=50, adjust=False).mean()
    if len(df) >= 205:
        e200 = c.ewm(span=200, adjust=False).mean()
        return bool(c.iloc[-1] > e20.iloc[-1] > e50.iloc[-1] > e200.iloc[-1])
    return bool(c.iloc[-1] > e20.iloc[-1] > e50.iloc[-1])


def rsi(series: pd.Series, period: int = 14) -> float:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    val = 100 - 100/(1+rs)
    return float(val.iloc[-1])


def atr(df: pd.DataFrame, period: int = 14) -> float:
    prev = df["Close"].shift(1)
    tr = pd.concat([df["High"]-df["Low"], (df["High"]-prev).abs(),
                    (df["Low"]-prev).abs()], axis=1).max(axis=1)
    return float(tr.rolling(period).mean().iloc[-1])


def score_stock(frames: Dict[str, pd.DataFrame], symbol: str, company: str) -> Optional[dict]:
    required = ["1w", "1d", "4h", "1h"]
    if any(k not in frames or len(frames[k]) < 55 for k in required):
        return None

    pats = {tf: detect_patterns(frames[tf]) for tf in required}
    # Pattern points: strongest detected pattern, weighted by its framework priority.
    pattern_priority = {1: 100, 2: 95, 3: 90, 4: 90, 5: 85, 6: 85, 7: 80, 8: 78, 9: 75}
    found = [(tf, p) for tf in required for p in pats[tf]]
    best_pattern = max((pattern_priority[p] for _, p in found), default=0)
    pattern_points = best_pattern * .25

    trends = {tf: ema_trend(frames[tf]) for tf in required}
    mtf_points = sum(trends.values()) * 6.25

    d = frames["1d"]
    vol_avg = float(d["Volume"].rolling(20).mean().iloc[-1])
    vol_now = float(d["Volume"].iloc[-1])
    vol_ratio = vol_now/vol_avg if vol_avg > 0 else 0
    volume_points = 15 if vol_ratio >= 1.5 else 10 if vol_ratio >= 1.2 else 5 if vol_ratio >= 1 else 0

    trend_points = 7.5 * (int(trends["1d"]) + int(trends["4h"]))
    rsi_now = rsi(d["Close"])
    macd = d["Close"].ewm(span=12, adjust=False).mean() - d["Close"].ewm(span=26, adjust=False).mean()
    signal = macd.ewm(span=9, adjust=False).mean()
    momentum_points = 10 if 55 < rsi_now < 70 and macd.iloc[-1] > signal.iloc[-1] else 5 if rsi_now > 50 and macd.iloc[-1] > signal.iloc[-1] else 0

    prior_20_high = float(d["High"].iloc[-21:-1].max())
    close = float(d["Close"].iloc[-1])
    breakout = close > prior_20_high
    breakout_points = 10 if breakout else 0
    score = round(pattern_points + mtf_points + volume_points + trend_points + momentum_points + breakout_points)

    # Swing levels: next-session entry trigger slightly above confirmed daily breakout.
    a = atr(d)
    swing_low = float(d["Low"].iloc[-10:].min())
    entry = max(close, prior_20_high * 1.001)
    stop = min(swing_low, entry - 1.5*a) if np.isfinite(a) and a > 0 else np.nan
    risk = entry - stop if np.isfinite(stop) else np.nan
    t1 = entry + 2*risk if np.isfinite(risk) and risk > 0 else np.nan
    t2 = entry + 3*risk if np.isfinite(risk) and risk > 0 else np.nan

    # Overhead supply filter: reject if recent 60-day high leaves less than 2R upside.
    resistance = float(d["High"].iloc[-60:].max())
    upside_to_resistance = (resistance-entry)/risk if risk and risk > 0 else -1
    trade_ok = bool(score >= 75 and breakout and vol_ratio >= 1.5 and risk > 0 and
                    entry > 0 and upside_to_resistance >= 2)

    # Use the best-ranked detected formation, prefer Daily then 4h/1h/Weekly on ties.
    tf_order = {"1d": 0, "4h": 1, "1h": 2, "1w": 3}
    chosen = sorted(found, key=lambda z: ( -pattern_priority[z[1]], tf_order[z[0]]))[0] if found else (None, None)

    return {
        "Symbol": symbol, "Company": company, "Score": score,
        "Pattern": PATTERN_NAMES[chosen[1]] if chosen[1] else "None",
        "Pattern_TF": chosen[0] or "-",
        "Weekly_Trend": trends["1w"], "Daily_Trend": trends["1d"],
        "4H_Trend": trends["4h"], "1H_Trend": trends["1h"],
        "RSI_D": round(rsi_now, 1), "Volume_Ratio": round(vol_ratio, 2),
        "Daily_Close": round(close, 2), "Breakout_Level": round(prior_20_high, 2),
        "Entry_Trigger": round(entry, 2) if np.isfinite(entry) else np.nan,
        "Stop_Loss": round(stop, 2) if np.isfinite(stop) else np.nan,
        "Target_1_2R": round(t1, 2) if np.isfinite(t1) else np.nan,
        "Target_2_3R": round(t2, 2) if np.isfinite(t2) else np.nan,
        "Resistance_60D": round(resistance, 2),
        "Upside_to_Resistance_R": round(upside_to_resistance, 2),
        "Trade_Status": "BUY CANDIDATE" if trade_ok else "WATCH / NO TRADE",
        "Patterns_Found": "; ".join(f"{tf}:{PATTERN_NAMES[p]}" for tf, p in found) or "None",
    }


def main():
    parser = argparse.ArgumentParser(description="Nifty 500 bullish multi-timeframe swing scanner")
    parser.add_argument("--min-score", type=int, default=75)
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--limit", type=int, default=0, help="For testing only; 0 scans all constituents")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", default="nifty500_bullish_scan.csv")
    args = parser.parse_args()

    logging.info("Downloading official Nifty 500 constituents...")
    constituents = download_constituents()
    if args.limit:
        constituents = constituents.head(args.limit)
    logging.info("Scanning %d symbols. Yahoo Finance data may be delayed, incomplete or rate-limited.", len(constituents))

    results = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch_symbol, row.Symbol): row for row in constituents.itertuples()}
        for i, future in enumerate(cf.as_completed(futures), 1):
            row = futures[future]
            try:
                symbol, frames = future.result()
                scored = score_stock(frames, symbol, row.Company)
                if scored:
                    results.append(scored)
            except Exception as e:
                logging.warning("%s failed: %s", row.Symbol, e)
            if i % 25 == 0 or i == len(futures):
                logging.info("Progress: %d/%d | usable results: %d", i, len(futures), len(results))

    if not results:
        logging.error("No usable results. Check internet access, Yahoo throttling and data availability.")
        sys.exit(2)

    out = pd.DataFrame(results).sort_values(["Trade_Status", "Score", "Volume_Ratio"],
                                            ascending=[True, False, False])
    out.to_csv(args.output, index=False)
    qualified = out[(out["Score"] >= args.min_score) & (out["Trade_Status"] == "BUY CANDIDATE")]
    print("\n=== TOP QUALIFIED SWING CANDIDATES ===")
    if qualified.empty:
        print("NO TRADE — EDGE NOT SUFFICIENT. No stock passed all filters.")
    else:
        cols = ["Symbol", "Score", "Pattern", "Pattern_TF", "Daily_Close",
                "Entry_Trigger", "Stop_Loss", "Target_1_2R", "Target_2_3R",
                "Volume_Ratio", "RSI_D"]
        print(qualified[cols].head(args.top).to_string(index=False))
    print(f"\nSaved full scan ({len(out)} usable symbols) to: {args.output}")
    print("Review charts and verify prices/liquidity before placing any order.")


if __name__ == "__main__":
    main()
