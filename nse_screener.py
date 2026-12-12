#!/usr/bin/env python3
"""
NSE Cash Market End-of-Day (EOD) Stock Screener
-----------------------------------------------
Downloads official NSE UDiFF Cash Market Bhavcopy files, maintains a rolling
historical dataset (up to 300 trading days), and outputs three datasets to JSON/CSV:

  1. Daily Breakout Scan (`stocks`):
     - Daily gain > 4%
     - Today's volume > 2x the previous 10-day average volume
     - Close > 9 EMA and Close > 20 EMA
     - (10-day average volume * Close) > INR 2 Crore

  2. Multi-Timeframe Gainers Universe (`timeframe_universe`):
     - All NSE cash stocks with (10-day average volume * Close) > INR 2 Crore
     - Exact trading-day returns: 5D, 1M (21D), 3M (63D), 6M (126D)

  3. Potential 1500% Movers Universe (`movers_1500_universe`):
     - Lowest close in last 260 trading days (or all available days if <260)
     - Peak move from that lowest close >= 100%
     - Today's close within 25% of the highest price reached during that move
     - (10-day average volume * Close) > INR 2 Crore
     - Interactive 1-day move filter (e.g. >= 5% today) applied live in the UI

  4. Episodic Pivot Scanner (`ep_candidates`):
     - Gap up >= 2% from the previous close
     - Daily gain > 4%
     - Today's volume > 2x the previous 10-day average volume
     - (10-day average volume * Close) > INR 2 Crore
     - Flags stocks with upcoming earnings announcements (BSE)

Usage:
  # First-time setup: backfill last 400 calendar days (~265-275 NSE trading days)
  python nse_screener.py --backfill 400

  # Daily EOD update (default: fetches latest available trading day)
  python nse_screener.py
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import time
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("nse_screener")

# NSE UDiFF Cash Market Bhavcopy archive URL
BHAVCOPY_URL = (
    "https://nsearchives.nseindia.com/content/cm/"
    "BhavCopy_NSE_CM_0_0_0_{ymd}_F_0000.csv.zip"
)

# Browser-like headers required to avoid NSE bot blocks
NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/all-reports",
    "Connection": "keep-alive",
}

# Screening thresholds
MIN_PCT_CHANGE = 4.0
VOL_MULTIPLIER = 2.0
EMA_FAST = 9
EMA_SLOW = 20
AVG_VOL_WINDOW = 10
MIN_AVG_TURNOVER_INR = 20_000_000.0  # INR 2 Crore

# Trading-day lookbacks
TRADING_DAYS_5D = 5
TRADING_DAYS_1M = 21
TRADING_DAYS_3M = 63
TRADING_DAYS_6M = 126
LOOKBACK_1500_DAYS = 260
MIN_MOVE_1500_PCT = 100.0
MAX_OFF_HIGH_1500_PCT = 25.0
HISTORY_TRADING_DAYS_KEEP = 300      # Keeps >= 260 trading days + buffer


def create_nse_session() -> requests.Session:
    """Initialize a requests session with NSE headers and base cookies."""
    session = requests.Session()
    session.headers.update(NSE_HEADERS)
    try:
        session.get("https://www.nseindia.com", timeout=15)
    except requests.RequestException as exc:
        log.warning("Could not warm up NSE homepage cookies: %s", exc)
    return session


def fetch_bhavcopy(
    session: requests.Session,
    trade_date: date,
    allowed_series: Iterable[str] = ("EQ",),
    retries: int = 2,
) -> pd.DataFrame | None:
    """Download and parse the NSE UDiFF Cash Market Bhavcopy for a given date."""
    if trade_date.weekday() >= 5:
        return None

    url = BHAVCOPY_URL.format(ymd=trade_date.strftime("%Y%m%d"))
    for attempt in range(1, retries + 1):
        try:
            resp = session.get(url, timeout=20)
            if resp.status_code == 404:
                log.info("No Bhavcopy for %s (holiday or not yet published).", trade_date)
                return None
            resp.raise_for_status()

            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
                if not csv_names:
                    log.warning("Zip for %s contained no CSV.", trade_date)
                    return None
                with zf.open(csv_names[0]) as csv_file:
                    raw = pd.read_csv(csv_file)

            return normalize_bhavcopy(raw, allowed_series=allowed_series)

        except (requests.RequestException, zipfile.BadZipFile) as exc:
            log.warning(
                "Attempt %d/%d failed for %s: %s", attempt, retries, trade_date, exc
            )
            if attempt < retries:
                time.sleep(2 * attempt)

    return None


def normalize_bhavcopy(
    raw: pd.DataFrame,
    allowed_series: Iterable[str] = ("EQ",),
) -> pd.DataFrame:
    """Extract and clean relevant UDiFF Bhavcopy columns for cash equities."""
    required = {
        "TradDt": "date",
        "TckrSymb": "symbol",
        "SctySrs": "series",
        "OpnPric": "open",
        "HghPric": "high",
        "LwPric": "low",
        "ClsPric": "close",
        "PrvsClsgPric": "prev_close",
        "TtlTradgVol": "volume",
    }
    missing = [col for col in required if col not in raw.columns]
    if missing:
        raise ValueError(f"Unexpected Bhavcopy schema; missing columns: {missing}")

    df = raw[list(required.keys())].rename(columns=required).copy()
    if "ISIN" in raw.columns:
        df["isin"] = raw.loc[df.index, "ISIN"].astype(str).str.strip().str.upper()
    else:
        df["isin"] = None

    df["symbol"] = df["symbol"].astype(str).str.strip()
    df["series"] = df["series"].astype(str).str.strip()

    allowed = {s.strip().upper() for s in allowed_series}
    df = df[df["series"].isin(allowed)]

    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    for col in ("open", "high", "low", "close", "prev_close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["symbol", "date", "close", "prev_close", "volume"])
    df = df[(df["close"] > 0) & (df["prev_close"] > 0)]
    return df.reset_index(drop=True)


def load_history(history_path: Path) -> pd.DataFrame:
    """Load existing historical OHLCV data from Parquet if present."""
    if history_path.exists():
        history = pd.read_parquet(history_path)
        if "isin" not in history.columns:
            history["isin"] = None
        return history
    return pd.DataFrame(
        columns=["date", "symbol", "series", "open", "high", "low", "close", "prev_close", "volume"]
    )


def save_history(df: pd.DataFrame, history_path: Path) -> pd.DataFrame:
    """Deduplicate, trim to recent trading days, and save history as Parquet."""
    history_path.parent.mkdir(parents=True, exist_ok=True)
    df = (
        df.drop_duplicates(subset=["symbol", "date"], keep="last")
        .sort_values(["symbol", "date"])
        .reset_index(drop=True)
    )

    unique_dates = sorted(df["date"].unique())
    if len(unique_dates) > HISTORY_TRADING_DAYS_KEEP:
        cutoff = unique_dates[-HISTORY_TRADING_DAYS_KEEP]
        df = df[df["date"] >= cutoff].reset_index(drop=True)

    df.to_parquet(history_path, index=False)
    log.info(
        "Saved history (%d rows, %d trading days) to %s",
        len(df),
        df["date"].nunique(),
        history_path,
    )
    return df


def _compute_1500_movers(
    df: pd.DataFrame,
    today_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build the Potential 1500% Movers universe:
      - Lowest close in last 260 trading days (or fewer if less history exists)
      - Peak move from that lowest close >= 100%
      - Today's close within 25% of the highest price reached during that move
      - 10D avg volume * close > INR 2 Crore
    """
    liquid_today = today_df[today_df["avg_turnover_inr"] > MIN_AVG_TURNOVER_INR].set_index("symbol")
    if liquid_today.empty:
        return pd.DataFrame()

    records: list[dict] = []
    liquid_symbols = set(liquid_today.index)

    for sym, grp in df[df["symbol"].isin(liquid_symbols)].groupby("symbol", sort=False):
        window = grp.tail(LOOKBACK_1500_DAYS)
        if window.empty:
            continue

        low_idx = window["close"].idxmin()
        low_260d = float(window.loc[low_idx, "close"])
        if low_260d <= 0:
            continue

        # Highest price reached from the 260-day lowest close forward to today
        move_slice = window.loc[low_idx:]
        high_in_move = float(move_slice["high"].max())
        if pd.isna(high_in_move) or high_in_move <= 0:
            high_in_move = float(move_slice["close"].max())

        row_today = liquid_today.loc[sym]
        today_close = float(row_today["close"])

        peak_growth_pct = (high_in_move - low_260d) / low_260d * 100.0
        cur_growth_pct = (today_close - low_260d) / low_260d * 100.0
        off_high_pct = (high_in_move - today_close) / high_in_move * 100.0

        if peak_growth_pct >= MIN_MOVE_1500_PCT and off_high_pct <= MAX_OFF_HIGH_1500_PCT:
            records.append({
                "symbol": sym,
                "series": row_today["series"],
                "close": today_close,
                "pct_change": float(row_today["pct_change"]),
                "low_260d": low_260d,
                "move_high": high_in_move,
                "peak_growth_pct": peak_growth_pct,
                "cur_growth_pct": cur_growth_pct,
                "off_high_pct": off_high_pct,
                "days_used": int(len(window)),
                "volume": float(row_today["volume"]),
                "avg_vol_10d": float(row_today["avg_vol_10d"]),
                "avg_turnover_cr": float(row_today["avg_turnover_cr"]),
                "tradingview_url": row_today["tradingview_url"],
            })

    if not records:
        return pd.DataFrame(columns=[
            "symbol", "series", "close", "pct_change", "low_260d", "move_high",
            "peak_growth_pct", "cur_growth_pct", "off_high_pct", "days_used",
            "volume", "avg_vol_10d", "avg_turnover_cr", "tradingview_url",
        ])

    return (
        pd.DataFrame(records)
        .sort_values("pct_change", ascending=False)
        .reset_index(drop=True)
    )


def run_screener(
    history: pd.DataFrame,
) -> tuple[str, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, bool]:
    """Compute indicators across all stocks and return all three scan datasets."""
    if history.empty:
        raise ValueError("Historical dataset is empty. Run with --backfill 400 first.")

    df = history.sort_values(["symbol", "date"]).copy()
    grouped = df.groupby("symbol", sort=False)

    df["avg_vol_10d"] = grouped["volume"].transform(
        lambda s: s.shift(1).rolling(AVG_VOL_WINDOW, min_periods=AVG_VOL_WINDOW).mean()
    )
    df["ema_9"] = grouped["close"].transform(lambda s: s.ewm(span=EMA_FAST, adjust=False).mean())
    df["ema_20"] = grouped["close"].transform(lambda s: s.ewm(span=EMA_SLOW, adjust=False).mean())

    df["ret_5d"] = grouped["close"].transform(
        lambda s: (s - s.shift(TRADING_DAYS_5D)) / s.shift(TRADING_DAYS_5D) * 100.0
    )
    df["ret_1m"] = grouped["close"].transform(
        lambda s: (s - s.shift(TRADING_DAYS_1M)) / s.shift(TRADING_DAYS_1M) * 100.0
    )
    df["ret_3m"] = grouped["close"].transform(
        lambda s: (s - s.shift(TRADING_DAYS_3M)) / s.shift(TRADING_DAYS_3M) * 100.0
    )
    df["ret_6m"] = grouped["close"].transform(
        lambda s: (s - s.shift(TRADING_DAYS_6M)) / s.shift(TRADING_DAYS_6M) * 100.0
    )
    df["bars"] = grouped["close"].cumcount() + 1

    latest_date = df["date"].max()
    today_df = df[df["date"] == latest_date].copy()

    today_df["pct_change"] = (
        (today_df["close"] - today_df["prev_close"]) / today_df["prev_close"] * 100.0
    )
    today_df["vol_ratio"] = today_df["volume"] / today_df["avg_vol_10d"]
    today_df["avg_turnover_inr"] = today_df["avg_vol_10d"] * today_df["close"]
    today_df["avg_turnover_cr"] = today_df["avg_turnover_inr"] / 1e7
    today_df["tradingview_url"] = today_df["symbol"].map(
        lambda sym: f"https://www.tradingview.com/chart/?symbol=NSE:{sym}"
    )
    today_df["gap_pct"] = (
        (today_df["open"] - today_df["prev_close"]) / today_df["prev_close"] * 100.0
    )

    # Scan 1: Daily Breakout Screener
    daily_mask = (
        (today_df["bars"] >= EMA_SLOW)
        & (today_df["pct_change"] > MIN_PCT_CHANGE)
        & (today_df["volume"] > VOL_MULTIPLIER * today_df["avg_vol_10d"])
        & (today_df["close"] > today_df["ema_9"])
        & (today_df["close"] > today_df["ema_20"])
        & (today_df["avg_turnover_inr"] > MIN_AVG_TURNOVER_INR)
    )
    daily_cols = [
        "symbol", "series", "close", "prev_close", "pct_change",
        "volume", "avg_vol_10d", "vol_ratio", "ema_9", "ema_20",
        "avg_turnover_cr", "ret_5d", "ret_1m", "ret_3m", "ret_6m", "tradingview_url",
    ]
    daily_matched = (
        today_df[daily_mask]
        .sort_values("pct_change", ascending=False)[daily_cols]
        .reset_index(drop=True)
    )

    # Scan 2: 5D / 1M / 3M / 6M Liquid Universe
    tf_mask = (
        (today_df["avg_turnover_inr"] > MIN_AVG_TURNOVER_INR)
        & (
            today_df["ret_5d"].notna()
            | today_df["ret_1m"].notna()
            | today_df["ret_3m"].notna()
            | today_df["ret_6m"].notna()
        )
    )
    tf_cols = [
        "symbol", "series", "close", "pct_change", "volume", "avg_vol_10d",
        "avg_turnover_cr", "ret_5d", "ret_1m", "ret_3m", "ret_6m", "tradingview_url",
    ]
    timeframe_universe = (
        today_df[tf_mask]
        .sort_values("ret_5d", ascending=False, na_position="last")[tf_cols]
        .reset_index(drop=True)
    )

    # Scan 3: Potential 1500% Movers Universe
    movers_1500 = _compute_1500_movers(df, today_df)

    # Scan 4: Episodic Pivot candidates
    ep_mask = (
        (today_df["gap_pct"] >= 2.0)
        & (today_df["pct_change"] >= 4.0)
        & (today_df["volume"] >= 2.0 * today_df["avg_vol_10d"])
        & (today_df["avg_turnover_inr"] > MIN_AVG_TURNOVER_INR)
    )
    earnings_matches, bse_available = fetch_bse_earnings_symbols(str(latest_date), df)

    ep_cols = [
        "symbol", "close", "open", "prev_close", "gap_pct", "pct_change",
        "volume", "avg_vol_10d", "vol_ratio", "avg_turnover_cr", "tradingview_url",
    ]
    ep_candidates = today_df[ep_mask][ep_cols].copy()
    ep_candidates["has_earnings"] = ep_candidates["symbol"].isin(earnings_matches)
    ep_candidates["earnings_headline"] = ep_candidates["symbol"].map(
        lambda sym: earnings_matches.get(sym, {}).get("earnings_headline")
    )
    ep_candidates["earnings_date"] = ep_candidates["symbol"].map(
        lambda sym: earnings_matches.get(sym, {}).get("earnings_date")
    )
    ep_candidates["earnings_pdf_url"] = ep_candidates["symbol"].map(
        lambda sym: earnings_matches.get(sym, {}).get("earnings_pdf_url")
    )
    ep_candidates = ep_candidates.sort_values(
        ["has_earnings", "pct_change"], ascending=[False, False]
    ).reset_index(drop=True)

    return latest_date, daily_matched, timeframe_universe, movers_1500, ep_candidates, bse_available


def _clean_records(df: pd.DataFrame, float_cols: Iterable[str]) -> list[dict]:
    """Round numeric columns and convert NaN to JSON-safe None."""
    if df.empty:
        return []
    out = df.copy()
    for col in float_cols:
        if col in out.columns:
            out[col] = out[col].round(2)
    for col in ("volume", "avg_vol_10d", "days_used"):
        if col in out.columns:
            out[col] = out[col].round(0).astype("int64")
    return json.loads(out.to_json(orient="records"))


def write_outputs(
    latest_date: str,
    daily_matched: pd.DataFrame,
    timeframe_universe: pd.DataFrame,
    movers_1500: pd.DataFrame,
    ep_candidates: pd.DataFrame,
    bse_earnings_available: bool,
    out_dir: Path,
) -> None:
    """Write all screener datasets to JSON (for frontend) and CSV."""
    out_dir.mkdir(parents=True, exist_ok=True)

    float_cols = (
        "close", "open", "prev_close", "gap_pct", "pct_change", "vol_ratio",

        "ema_9", "ema_20", "avg_turnover_cr", "ret_5d", "ret_1m", "ret_3m", "ret_6m",
        "low_260d", "move_high", "peak_growth_pct", "cur_growth_pct", "off_high_pct",
    )
    daily_records = _clean_records(daily_matched, float_cols)
    tf_records = _clean_records(timeframe_universe, float_cols)
    m1500_records = _clean_records(movers_1500, float_cols)

    payload = {
        "trade_date": latest_date,
        "generated_at_utc": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "filters": {
            "min_pct_change": MIN_PCT_CHANGE,
            "min_volume_multiplier": VOL_MULTIPLIER,
            "ema_fast": EMA_FAST,
            "ema_slow": EMA_SLOW,
            "min_avg_turnover_cr": MIN_AVG_TURNOVER_INR / 1e7,
            "trading_days_5d": TRADING_DAYS_5D,
            "trading_days_1m": TRADING_DAYS_1M,
            "trading_days_3m": TRADING_DAYS_3M,
            "trading_days_6m": TRADING_DAYS_6M,
            "lookback_1500_days": LOOKBACK_1500_DAYS,
            "min_move_1500_pct": MIN_MOVE_1500_PCT,
            "max_off_high_1500_pct": MAX_OFF_HIGH_1500_PCT,
        },
        "count": len(daily_records),
        "stocks": daily_records,
        "timeframe_universe_count": len(tf_records),
        "timeframe_universe": tf_records,
        "movers_1500_count": len(m1500_records),
        "movers_1500_universe": m1500_records,
        "ep_candidates_count": len(ep_candidates),
        "ep_candidates": _clean_records(ep_candidates, float_cols),
        "bse_earnings_available": bse_earnings_available,
    }

    json_path = out_dir / "screener_results.json"
    csv_path = out_dir / "screener_results.csv"

    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    daily_matched.round(2).to_csv(csv_path, index=False)
    log.info(
        "Wrote %d daily breakouts, %d liquid stocks, %d potential 1500%% movers for %s -> %s",
        len(daily_records),
        len(tf_records),
        len(m1500_records),
        latest_date,
        json_path,
    )


def fetch_bse_earnings_symbols(latest_date_str: str, nse_history: pd.DataFrame | None = None) -> tuple[dict[str, dict], bool]:
    """Fetch recent BSE Result announcements and map matching securities to NSE symbols."""
    available = False
    try:
        latest_date = datetime.strptime(latest_date_str, "%Y-%m-%d").date()
        prev_date = latest_date - timedelta(days=3)
        headers = {
            "User-Agent": NSE_HEADERS["User-Agent"],
            "Referer": "https://www.bseindia.com/",
        }

        announcements: list[dict] = []
        for page in range(1, 101):
            resp = requests.get(
                "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w",
                headers=headers,
                params={
                    "pageno": page,
                    "strCat": "Result",
                    "strPrevDate": prev_date.strftime("%Y%m%d"),
                    "strToDate": latest_date.strftime("%Y%m%d"),
                    "strScrip": "",
                    "strSearch": "P",
                    "strType": "C",
                    "subcategory": "",
                },
                timeout=20,
            )
            resp.raise_for_status()
            payload = resp.json()
            table = payload.get("Table") or payload.get("Table1") or []
            if not table:
                break
            announcements.extend(table)

        isin_by_scrip: dict[str, str] = {}
        for offset in range(8):
            bhav_date = latest_date - timedelta(days=offset)
            if bhav_date.weekday() >= 5:
                continue
            bhav_url = (
                "https://www.bseindia.com/download/BhavCopy/Equity/"
                f"BhavCopy_BSE_CM_0_0_0_{bhav_date.strftime('%Y%m%d')}_F_0000.CSV"
            )
            try:
                bhav_resp = requests.get(bhav_url, headers=headers, timeout=20)
                if bhav_resp.status_code != 200:
                    continue
                bhav = pd.read_csv(io.BytesIO(bhav_resp.content), low_memory=False)
                if "FinInstrmId" not in bhav.columns or "ISIN" not in bhav.columns:
                    continue
                bhav["scrip"] = bhav["FinInstrmId"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
                bhav["ISIN"] = bhav["ISIN"].astype(str).str.strip().str.upper()
                isin_by_scrip = bhav.set_index("scrip")["ISIN"].drop_duplicates().to_dict()
                if isin_by_scrip:
                    break
            except (requests.RequestException, pd.errors.ParserError, UnicodeDecodeError):
                continue

        if nse_history is not None and not nse_history.empty and "isin" in nse_history.columns:
            symbol_by_isin = (
                nse_history[nse_history["date"] == latest_date_str]
                .dropna(subset=["isin"])
                .drop_duplicates("isin")
                .set_index("isin")["symbol"]
                .to_dict()
            )
        else:
            symbol_by_isin = {}

        matches: dict[str, dict] = {}
        lookback_days = 3 if latest_date.weekday() == 0 else 1
        valid_dates = {latest_date - timedelta(days=i) for i in range(lookback_days + 1)}
        for item in announcements:
            scrip = str(item.get("SCRIP_CD", "")).strip().replace(".0", "")
            isin = isin_by_scrip.get(scrip)
            symbol = symbol_by_isin.get(isin) if isin else None
            if not symbol:
                continue

            news_date = pd.to_datetime(item.get("NEWS_DT"), errors="coerce")
            if pd.isna(news_date):
                continue
            news_date_obj = news_date.date()
            if news_date_obj not in valid_dates:
                continue

            attachment = str(item.get("ATTACHMENTNAME") or "").strip()
            pdf_url = (
                "https://www.bseindia.com/xml-data/corpfiling/AttachLive/" + attachment
                if attachment and attachment.lower() != "nan"
                else None
            )
            matches[str(symbol)] = {
                "earnings_headline": str(item.get("NEWSSUB") or "").strip(),
                "earnings_date": news_date_obj.strftime("%Y-%m-%d"),
                "earnings_pdf_url": pdf_url,
            }

        available = bool(isin_by_scrip)
        return matches, available
    except Exception as exc:
        log.warning("BSE earnings fetch unavailable: %s", exc)
        return {}, False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NSE Cash Market EOD Screener")
    parser.add_argument(
        "--backfill",
        type=int,
        default=0,
        help="Calendar days to backfill (use 400 on first run for full 260 trading-day history).",
    )
    parser.add_argument(
        "--date",
        type=str,
        default="",
        help="Specific date to fetch in YYYY-MM-DD format (defaults to today / latest available).",
    )
    parser.add_argument(
        "--series",
        type=str,
        default="EQ",
        help="Comma-separated NSE series to include (default: EQ; use EQ,BE to include T2T).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory for historical Parquet storage.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("docs"),
        help="Directory for JSON/CSV output consumed by GitHub Pages.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    allowed_series = [s.strip().upper() for s in args.series.split(",") if s.strip()]
    history_path = args.data_dir / "nse_history.parquet"

    history = load_history(history_path)
    existing_dates = set(history["date"].unique()) if not history.empty else set()
    session = create_nse_session()

    target_dates: list[date] = []
    if args.date:
        target_dates = [datetime.strptime(args.date, "%Y-%m-%d").date()]
    elif args.backfill > 0:
        today = date.today()
        target_dates = [
            today - timedelta(days=offset)
            for offset in range(args.backfill, -1, -1)
        ]
    else:
        today = date.today()
        target_dates = [today - timedelta(days=offset) for offset in range(4, -1, -1)]

    fetched_frames: list[pd.DataFrame] = []
    for d in target_dates:
        d_str = d.strftime("%Y-%m-%d")
        if d_str in existing_dates and not args.date:
            continue
        frame = fetch_bhavcopy(session, d, allowed_series=allowed_series)
        if frame is not None and not frame.empty:
            log.info("Fetched %s (%d stocks)", d_str, len(frame))
            fetched_frames.append(frame)
            time.sleep(0.6)

    if fetched_frames:
        history = pd.concat([history, *fetched_frames], ignore_index=True)
        history = save_history(history, history_path)
    elif history.empty:
        raise SystemExit("No data fetched and no local history exists. Run with --backfill 400 first.")
    else:
        log.info("No new trading day found; re-running screener on latest stored date.")

    latest_date, daily_matched, timeframe_universe, movers_1500, ep_candidates, bse_available = run_screener(history)
    write_outputs(latest_date, daily_matched, timeframe_universe, movers_1500, ep_candidates, bse_available, args.out_dir)


if __name__ == "__main__":
    main()
