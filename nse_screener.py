#!/usr/bin/env python3
"""
NSE Cash Market End-of-Day (EOD) Stock Screener
-----------------------------------------------
Downloads official NSE UDiFF Cash Market Bhavcopy files, maintains a rolling
historical dataset (up to 300 trading days), and outputs scanner datasets to JSON/CSV:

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

  5. Weekly 9/21 EMA Reclaim (`weekly_ema_reclaim`):
     - Completed weekly bars reclaiming the weekly 9 EMA or 21 EMA
     - Requires 21 weekly bars and 10D average turnover above INR 2 Crore

  6. Anticipation Watchlist (`anticipation_universe`):
     - TI65: Average Close 7 / Average Close 65 > 1.05
     - Double Trouble: Close / 252-Day Low >= 1.8
     - MDT: Close / Average Close 126 > 1.19
     - Minimum 10D average volume > 1,00,000 shares (1 lakh)
     - Quiet-today flag (`is_quiet`): daily change between -2% and +2%
       (filtered by default in the UI)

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
from zoneinfo import ZoneInfo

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
INDEX_CLOSE_URL = (
    "https://nsearchives.nseindia.com/content/indices/ind_close_all_{dmy}.csv"
)
TRADINGVIEW_SCAN_URL = "https://scanner.tradingview.com/india/scan"
NIFTY_TOTAL_MARKET_URL = (
    "https://nsearchives.nseindia.com/content/indices/ind_niftytotalmarket_list.csv"
)
MARKET_REGIME_INDEX = "Nifty MidSmallcap 400"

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
ADR_WINDOW = 20
DEFAULT_MIN_ADR_PCT = 3.0
MIN_AVG_TURNOVER_INR = 20_000_000.0  # INR 2 Crore
WEEKLY_EMA_FAST = 9
WEEKLY_EMA_SLOW = 21
WEEKLY_MIN_BARS = 21
WEEKLY_AVG_VOL_WINDOW = 10

# Trading-day lookbacks
TRADING_DAYS_5D = 5
TRADING_DAYS_1M = 21
TRADING_DAYS_3M = 63
TRADING_DAYS_6M = 126
LOOKBACK_1500_DAYS = 260
MIN_MOVE_1500_PCT = 100.0
MAX_OFF_HIGH_1500_PCT = 25.0
HISTORY_TRADING_DAYS_KEEP = 300      # Keeps >= 260 trading days + buffer

# Anticipation Watchlist (Route B - Bonde's anticipation scan)
ANTICIPATION_FAST_CLOSE_WINDOW = 7
ANTICIPATION_MID_CLOSE_WINDOW = 65
ANTICIPATION_LONG_CLOSE_WINDOW = 126
ANTICIPATION_LOW_WINDOW = 252
ANTICIPATION_MIN_TI65 = 1.05
ANTICIPATION_MIN_DOUBLE_TROUBLE = 1.8
ANTICIPATION_MIN_MDT = 1.19
ANTICIPATION_QUIET_MIN_PCT = -2.0
ANTICIPATION_QUIET_MAX_PCT = 2.0
ANTICIPATION_MIN_AVG_VOL = 100_000   # 1 lakh shares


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
                "adr_20": float(row_today["adr_20"]) if pd.notna(row_today["adr_20"]) else None,
                "tradingview_url": row_today["tradingview_url"],
            })

    if not records:
        return pd.DataFrame(columns=[
            "symbol", "series", "close", "pct_change", "low_260d", "move_high",
            "peak_growth_pct", "cur_growth_pct", "off_high_pct", "days_used",
            "volume", "avg_vol_10d", "avg_turnover_cr", "adr_20", "tradingview_url",
        ])

    return (
        pd.DataFrame(records)
        .sort_values("pct_change", ascending=False)
        .reset_index(drop=True)
    )


def _compute_weekly_ema_reclaim(
    df: pd.DataFrame,
    latest_date_str: str,
) -> tuple[str | None, pd.DataFrame]:
    """Find liquid stocks whose latest completed weekly bar reclaims a weekly EMA."""
    if df.empty:
        return None, pd.DataFrame()

    latest_date = datetime.strptime(str(latest_date_str), "%Y-%m-%d").date()
    ist_now = datetime.now(ZoneInfo("Asia/Kolkata"))
    latest_completed_week = max(
        (
            pd.Timestamp(day).date() + timedelta(days=4 - pd.Timestamp(day).weekday())
            for day in pd.to_datetime(df["date"]).dt.date
            if pd.Timestamp(day).weekday() < 5
            and (
                latest_date >= pd.Timestamp(day).date() + timedelta(days=4 - pd.Timestamp(day).weekday())
                or ist_now.date() > pd.Timestamp(day).date() + timedelta(days=4 - pd.Timestamp(day).weekday())
                or (
                    ist_now.date() == pd.Timestamp(day).date() + timedelta(days=4 - pd.Timestamp(day).weekday())
                    and ist_now.hour >= 16
                )
            )
        ),
        default=None,
    )
    if latest_completed_week is None:
        return None, pd.DataFrame()

    daily = df.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily[daily["date"].dt.date <= latest_date].copy()
    daily["week_ending"] = daily["date"].dt.normalize() + pd.to_timedelta(
        4 - daily["date"].dt.weekday, unit="D"
    )
    daily = daily[daily["week_ending"].dt.date <= latest_completed_week]
    daily = daily.sort_values(["symbol", "date"])
    weekly = (
        daily.groupby(["symbol", "week_ending"], sort=False)
        .agg(
            series=("series", "last"),
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            avg_vol_10d=("avg_vol_10d", "last"),
            week_last_date=("date", "max"),
        )
        .reset_index()
        .sort_values(["symbol", "week_ending"])
    )
    grouped = weekly.groupby("symbol", sort=False)
    weekly["w_ema_9"] = grouped["close"].transform(
        lambda values: values.ewm(span=WEEKLY_EMA_FAST, adjust=False).mean()
    )
    weekly["w_ema_21"] = grouped["close"].transform(
        lambda values: values.ewm(span=WEEKLY_EMA_SLOW, adjust=False).mean()
    )
    weekly["w_avg_vol_10w"] = grouped["volume"].transform(
        lambda values: values.shift(1).rolling(
            WEEKLY_AVG_VOL_WINDOW, min_periods=WEEKLY_AVG_VOL_WINDOW
        ).mean()
    )
    weekly["prev_week_close"] = grouped["close"].shift(1)
    weekly["weeks_used"] = grouped["close"].cumcount() + 1
    last_weeks = weekly[
        weekly["week_ending"].dt.date == latest_completed_week
    ].groupby("symbol", sort=False).tail(1).copy()

    hit_9 = (
        (last_weeks["open"] > last_weeks["w_ema_9"])
        & (last_weeks["low"] <= last_weeks["w_ema_9"])
        & (last_weeks["close"] > last_weeks["w_ema_9"])
    )
    hit_21 = (
        (last_weeks["open"] > last_weeks["w_ema_21"])
        & (last_weeks["low"] <= last_weeks["w_ema_21"])
        & (last_weeks["close"] > last_weeks["w_ema_21"])
    )
    last_weeks["ema_hit"] = ""
    last_weeks.loc[hit_9 & hit_21, "ema_hit"] = "9 & 21 EMA"
    last_weeks.loc[hit_9 & ~hit_21, "ema_hit"] = "9 EMA"
    last_weeks.loc[hit_21 & ~hit_9, "ema_hit"] = "21 EMA"
    matched_ema = last_weeks["w_ema_9"].where(hit_9 & ~hit_21, last_weeks["w_ema_21"])
    last_weeks["squat_pct"] = (matched_ema - last_weeks["low"]) / matched_ema * 100.0
    last_weeks["week_pct_change"] = (
        (last_weeks["close"] - last_weeks["prev_week_close"])
        / last_weeks["prev_week_close"] * 100.0
    )
    last_weeks["w_vol_ratio"] = last_weeks["volume"] / last_weeks["w_avg_vol_10w"]
    last_weeks["avg_turnover_cr"] = last_weeks["avg_vol_10d"] * last_weeks["close"] / 1e7
    last_weeks["tradingview_url"] = last_weeks["symbol"].map(
        lambda sym: f"https://www.tradingview.com/chart/?symbol=NSE:{sym}"
    )
    matched = last_weeks[
        (last_weeks["weeks_used"] >= WEEKLY_MIN_BARS)
        & (last_weeks["w_ema_9"] > last_weeks["w_ema_21"])
        & (last_weeks["avg_vol_10d"] * last_weeks["close"] > MIN_AVG_TURNOVER_INR)
        & (last_weeks["w_avg_vol_10w"] > 0)
        & (hit_9 | hit_21)
    ]
    columns = [
        "symbol", "series", "open", "high", "low", "close", "week_pct_change",
        "w_ema_9", "w_ema_21", "w_avg_vol_10w", "w_vol_ratio", "squat_pct",
        "ema_hit", "weeks_used", "avg_turnover_cr", "volume", "week_last_date",
        "tradingview_url",
    ]
    return latest_completed_week.strftime("%Y-%m-%d"), matched[columns].sort_values(
        "week_pct_change", ascending=False, na_position="last"
    ).reset_index(drop=True)


def run_screener(
    history: pd.DataFrame,
) -> tuple[
    str,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    bool,
    str | None,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Compute indicators across all stocks and return each scanner's dataset."""
    if history.empty:
        raise ValueError("Historical dataset is empty. Run with --backfill 400 first.")

    df = history.sort_values(["symbol", "date"]).copy()
    grouped = df.groupby("symbol", sort=False)

    df["avg_vol_10d"] = grouped["volume"].transform(
        lambda s: s.shift(1).rolling(AVG_VOL_WINDOW, min_periods=AVG_VOL_WINDOW).mean()
    )
    df["daily_range_pct"] = (df["high"] - df["low"]) / df["close"].where(df["close"] > 0) * 100.0
    df["adr_20"] = grouped["daily_range_pct"].transform(
        lambda s: s.rolling(ADR_WINDOW, min_periods=ADR_WINDOW).mean()
    )
    df["ema_9"] = grouped["close"].transform(lambda s: s.ewm(span=EMA_FAST, adjust=False).mean())
    df["ema_20"] = grouped["close"].transform(lambda s: s.ewm(span=EMA_SLOW, adjust=False).mean())

    df["avg_close_7"] = grouped["close"].transform(
        lambda s: s.rolling(
            ANTICIPATION_FAST_CLOSE_WINDOW, min_periods=ANTICIPATION_FAST_CLOSE_WINDOW
        ).mean()
    )
    df["avg_close_65"] = grouped["close"].transform(
        lambda s: s.rolling(
            ANTICIPATION_MID_CLOSE_WINDOW, min_periods=ANTICIPATION_MID_CLOSE_WINDOW
        ).mean()
    )
    df["avg_close_126"] = grouped["close"].transform(
        lambda s: s.rolling(
            ANTICIPATION_LONG_CLOSE_WINDOW, min_periods=ANTICIPATION_LONG_CLOSE_WINDOW
        ).mean()
    )
    df["low_252d"] = grouped["low"].transform(
        lambda s: s.rolling(
            ANTICIPATION_LOW_WINDOW, min_periods=ANTICIPATION_LOW_WINDOW
        ).min()
    )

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
        "avg_turnover_cr", "adr_20", "ret_5d", "ret_1m", "ret_3m", "ret_6m", "tradingview_url",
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
        "avg_turnover_cr", "adr_20", "ret_5d", "ret_1m", "ret_3m", "ret_6m", "tradingview_url",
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
        "volume", "avg_vol_10d", "vol_ratio", "avg_turnover_cr", "adr_20", "tradingview_url",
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

    # Scan 5: completed-week 9/21 EMA reclaim
    weekly_end_date, weekly_reclaim = _compute_weekly_ema_reclaim(df, str(latest_date))
    if not weekly_reclaim.empty:
        adr_by_symbol = today_df.set_index("symbol")["adr_20"]
        weekly_reclaim["adr_20"] = weekly_reclaim["symbol"].map(adr_by_symbol)
    else:
        weekly_reclaim["adr_20"] = pd.Series(dtype="float64")

    # Scan 6: Anticipation Watchlist (Route B - TI65 + Double Trouble + MDT)
    today_df["ti65"] = today_df["avg_close_7"] / today_df["avg_close_65"].where(
        today_df["avg_close_65"] > 0
    )
    today_df["double_trouble"] = today_df["close"] / today_df["low_252d"].where(
        today_df["low_252d"] > 0
    )
    today_df["mdt"] = today_df["close"] / today_df["avg_close_126"].where(
        today_df["avg_close_126"] > 0
    )
    today_df["is_quiet"] = today_df["pct_change"].between(
        ANTICIPATION_QUIET_MIN_PCT, ANTICIPATION_QUIET_MAX_PCT
    )

    anticipation_mask = (
        (today_df["bars"] >= ANTICIPATION_LOW_WINDOW)
        & (today_df["ti65"] > ANTICIPATION_MIN_TI65)
        & (today_df["double_trouble"] >= ANTICIPATION_MIN_DOUBLE_TROUBLE)
        & (today_df["mdt"] > ANTICIPATION_MIN_MDT)
        & (today_df["avg_vol_10d"] > ANTICIPATION_MIN_AVG_VOL)
    )
    anticipation_cols = [
        "symbol", "series", "close", "pct_change", "ti65", "double_trouble", "mdt",
        "avg_close_7", "avg_close_65", "avg_close_126", "low_252d", "is_quiet",
        "volume", "avg_vol_10d", "vol_ratio", "avg_turnover_cr", "adr_20", "tradingview_url",
    ]
    anticipation_universe = (
        today_df[anticipation_mask][anticipation_cols]
        .sort_values(["is_quiet", "ti65"], ascending=[False, False])
        .reset_index(drop=True)
    )

    return (
        latest_date, daily_matched, timeframe_universe, movers_1500,
        ep_candidates, bse_available, weekly_end_date, weekly_reclaim,
        anticipation_universe,
    )


def _clean_records(
    df: pd.DataFrame,
    float_cols: Iterable[str],
    ratio_cols: Iterable[str] = (),
) -> list[dict]:
    """Round numeric columns and convert NaN to JSON-safe None."""
    if df.empty:
        return []
    out = df.copy()
    for col in float_cols:
        if col in out.columns:
            out[col] = out[col].round(2)
    for col in ratio_cols:
        if col in out.columns:
            out[col] = out[col].round(3)
    for col in ("volume", "avg_vol_10d", "w_avg_vol_10w", "days_used", "weeks_used"):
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
    weekly_end_date: str | None,
    weekly_reclaim: pd.DataFrame,
    anticipation_universe: pd.DataFrame,
    market_regime: dict | None,
    out_dir: Path,
) -> None:
    """Write all screener datasets to JSON (for frontend) and CSV."""
    out_dir.mkdir(parents=True, exist_ok=True)

    float_cols = (
        "close", "open", "high", "low", "prev_close", "gap_pct", "pct_change", "vol_ratio",

        "ema_9", "ema_20", "avg_turnover_cr", "ret_5d", "ret_1m", "ret_3m", "ret_6m",
        "low_260d", "move_high", "peak_growth_pct", "cur_growth_pct", "off_high_pct",
        "week_pct_change", "w_ema_9", "w_ema_21", "w_vol_ratio", "squat_pct",
        "avg_close_7", "avg_close_65", "avg_close_126", "low_252d", "adr_20",
    )
    ratio_cols = ("ti65", "double_trouble", "mdt")
    daily_records = _clean_records(daily_matched, float_cols)
    tf_records = _clean_records(timeframe_universe, float_cols)
    m1500_records = _clean_records(movers_1500, float_cols)
    weekly_records = _clean_records(weekly_reclaim, float_cols)
    anticipation_records = _clean_records(anticipation_universe, float_cols, ratio_cols)
    anticipation_quiet_count = (
        int(anticipation_universe["is_quiet"].sum())
        if not anticipation_universe.empty and "is_quiet" in anticipation_universe.columns
        else 0
    )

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
            "anticipation_min_ti65": ANTICIPATION_MIN_TI65,
            "anticipation_min_double_trouble": ANTICIPATION_MIN_DOUBLE_TROUBLE,
            "anticipation_min_mdt": ANTICIPATION_MIN_MDT,
            "anticipation_quiet_min_pct": ANTICIPATION_QUIET_MIN_PCT,
            "anticipation_quiet_max_pct": ANTICIPATION_QUIET_MAX_PCT,
            "anticipation_min_avg_vol": ANTICIPATION_MIN_AVG_VOL,
            "adr_window": ADR_WINDOW,
            "default_min_adr_pct": DEFAULT_MIN_ADR_PCT,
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
        "weekly_ema_reclaim_week_ending": weekly_end_date,
        "weekly_ema_reclaim_count": len(weekly_records),
        "weekly_ema_reclaim": weekly_records,
        "anticipation_count": len(anticipation_records),
        "anticipation_quiet_count": anticipation_quiet_count,
        "anticipation_universe": anticipation_records,
        "market_regime": market_regime,
    }

    json_path = out_dir / "screener_results.json"
    csv_path = out_dir / "screener_results.csv"

    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    daily_matched.round(2).to_csv(csv_path, index=False)
    log.info(
        "Wrote %d daily breakouts, %d liquid stocks, %d potential 1500%% movers, %d anticipation (%d quiet) for %s -> %s",
        len(daily_records),
        len(tf_records),
        len(m1500_records),
        len(anticipation_records),
        anticipation_quiet_count,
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


def fetch_sector_map(session: requests.Session) -> dict[str, dict[str, str | None]]:
    """Fetch NSE symbol -> {sector, industry} from TradingView, with NSE CSV fallback."""
    try:
        resp = requests.post(
            TRADINGVIEW_SCAN_URL,
            json={
                "filter": [{"left": "exchange", "operation": "equal", "right": "NSE"}],
                "options": {"lang": "en"},
                "columns": ["name", "sector", "industry"],
                "range": [0, 6000],
            },
            headers={
                "User-Agent": NSE_HEADERS["User-Agent"],
                "Content-Type": "application/json",
            },
            timeout=20,
        )
        if resp.status_code == 200:
            rows = resp.json().get("data") or []
            sector_map: dict[str, dict[str, str | None]] = {}
            for row in rows:
                vals = row.get("d") or []
                if len(vals) >= 2 and vals[0] and vals[1]:
                    sym = str(vals[0]).strip().upper()
                    sector = str(vals[1]).strip()
                    industry = str(vals[2]).strip() if len(vals) >= 3 and vals[2] else None
                    sector_map[sym] = {"sector": sector, "industry": industry}
            if sector_map:
                log.info("Fetched sector/industry metadata for %d NSE symbols (TradingView).", len(sector_map))
                return sector_map
    except Exception as exc:
        log.warning("TradingView sector fetch unavailable: %s", exc)

    try:
        resp = session.get(NIFTY_TOTAL_MARKET_URL, timeout=20)
        if resp.status_code == 200:
            tm = pd.read_csv(io.StringIO(resp.text))
            if "Symbol" in tm.columns and "Industry" in tm.columns:
                sector_map = {}
                for _, r in tm.dropna(subset=["Symbol", "Industry"]).iterrows():
                    sym = str(r["Symbol"]).strip().upper()
                    ind = str(r["Industry"]).strip()
                    if sym and ind:
                        sector_map[sym] = {"sector": ind, "industry": None}
                if sector_map:
                    log.info("Fetched sector metadata for %d NSE symbols (Nifty Total Market fallback).", len(sector_map))
                    return sector_map
    except Exception as exc:
        log.warning("Nifty Total Market sector fallback unavailable: %s", exc)

    log.warning("Sector metadata unavailable; continuing without sector labels.")
    return {}


def _attach_sectors(df: pd.DataFrame, sector_map: dict[str, dict[str, str | None]]) -> pd.DataFrame:
    """Attach sector and sub-industry columns to a screener DataFrame."""
    out = df.copy()
    if out.empty or "symbol" not in out.columns:
        out["sector"] = pd.Series(dtype="object")
        out["industry"] = pd.Series(dtype="object")
        return out
    syms = out["symbol"].astype(str).str.strip().str.upper()
    out["sector"] = syms.map(lambda s: sector_map.get(s, {}).get("sector"))
    out["industry"] = syms.map(lambda s: sector_map.get(s, {}).get("industry"))
    return out


def fetch_index_close(
    session: requests.Session,
    trade_date: date,
    index_name: str = MARKET_REGIME_INDEX,
) -> dict | None:
    """Fetch a single day's closing value for the given NSE index."""
    if trade_date.weekday() >= 5:
        return None
    url = INDEX_CLOSE_URL.format(dmy=trade_date.strftime("%d%m%Y"))
    try:
        resp = session.get(url, timeout=15)
        if resp.status_code != 200:
            return None
        df = pd.read_csv(io.BytesIO(resp.content))
        df.columns = [c.strip() for c in df.columns]
        if "Index Name" not in df.columns or "Closing Index Value" not in df.columns:
            return None
        row = df[df["Index Name"].astype(str).str.strip().str.upper() == index_name.upper()]
        if row.empty:
            return None
        r = row.iloc[0]
        close_val = pd.to_numeric(r["Closing Index Value"], errors="coerce")
        pct_col = next((c for c in df.columns if c.upper() in {"CHANGE(%)", "CHANGE %"}), None)
        pct_val = pd.to_numeric(r[pct_col], errors="coerce") if pct_col else None
        if pd.isna(close_val) or close_val <= 0:
            return None
        return {
            "date": trade_date.strftime("%Y-%m-%d"),
            "close": float(close_val),
            "pct_change": float(pct_val) if pct_val is not None and pd.notna(pct_val) else None,
        }
    except Exception as exc:
        log.warning("Index fetch failed for %s: %s", trade_date, exc)
        return None


def compute_market_regime(
    session: requests.Session,
    latest_date_str: str,
    data_dir: Path,
) -> dict | None:
    """Update Nifty MidSmallcap 400 history and compute 10/20 EMA market regime."""
    index_path = data_dir / "index_history.parquet"
    if index_path.exists():
        try:
            idx_df = pd.read_parquet(index_path)
        except Exception as exc:
            log.warning("Could not read index history: %s", exc)
            idx_df = pd.DataFrame(columns=["date", "close", "pct_change"])
    else:
        idx_df = pd.DataFrame(columns=["date", "close", "pct_change"])

    latest_dt = datetime.strptime(latest_date_str, "%Y-%m-%d").date()
    existing = set(idx_df["date"].astype(str)) if not idx_df.empty else set()

    lookback_cal_days = 100 if len(existing) < 60 else 7
    new_rows: list[dict] = []
    for offset in range(lookback_cal_days, -1, -1):
        d = latest_dt - timedelta(days=offset)
        d_str = d.strftime("%Y-%m-%d")
        if d_str in existing or d.weekday() >= 5:
            continue
        rec = fetch_index_close(session, d)
        if rec:
            new_rows.append(rec)
            time.sleep(0.25)

    if new_rows:
        idx_df = pd.concat([idx_df, pd.DataFrame(new_rows)], ignore_index=True)
        idx_df = (
            idx_df.drop_duplicates(subset=["date"], keep="last")
            .sort_values("date")
            .tail(HISTORY_TRADING_DAYS_KEEP)
            .reset_index(drop=True)
        )
        index_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            idx_df.to_parquet(index_path, index=False)
        except Exception as exc:
            log.warning("Could not save index history: %s", exc)

    if len(idx_df) < 20:
        return None

    idx_df = idx_df.sort_values("date").reset_index(drop=True)
    idx_df["ema_10"] = idx_df["close"].ewm(span=10, adjust=False).mean()
    idx_df["ema_20"] = idx_df["close"].ewm(span=20, adjust=False).mean()

    last = idx_df.iloc[-1]
    close_val = float(last["close"])
    ema_10 = float(last["ema_10"])
    ema_20 = float(last["ema_20"])
    ema_10_above_20 = ema_10 > ema_20
    above_10 = close_val > ema_10
    above_20 = close_val > ema_20

    if above_10 and ema_10_above_20 and above_20:
        status = "BEST_PERIOD"
        label = "Best Period"
        reason = "Closed above 10 EMA, and 10 EMA is above 20 EMA"
    elif above_20:
        status = "BETTER"
        label = "Better"
        reason = "Closed above 20 EMA, showing a comparatively stronger period"
    elif above_10:
        status = "MODERATE_BUY"
        label = "Moderate Buy"
        reason = "Closed above 10 EMA, but not yet above 20 EMA"
    elif not ema_10_above_20 and not above_10:
        status = "DANGER_PERIOD"
        label = "Danger Period"
        reason = "10 EMA is below 20 EMA and the index closed below 10 EMA"
    else:
        status = "SIT_OUT"
        label = "Sit Out"
        reason = "Index close and EMA alignment do not meet the buy-period criteria"

    pct_change = last.get("pct_change")
    return {
        "index_name": MARKET_REGIME_INDEX,
        "date": str(last["date"]),
        "close": round(close_val, 2),
        "pct_change": round(float(pct_change), 2) if pd.notna(pct_change) else None,
        "ema_10": round(ema_10, 2),
        "ema_20": round(ema_20, 2),
        "above_ema_10": bool(above_10),
        "above_ema_20": bool(above_20),
        "ema_10_above_20": bool(ema_10_above_20),
        "pct_vs_ema_10": round((close_val - ema_10) / ema_10 * 100.0, 2),
        "pct_vs_ema_20": round((close_val - ema_20) / ema_20 * 100.0, 2),
        "status": status,
        "label": label,
        "reason": reason,
        "bars_used": int(len(idx_df)),
    }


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

    (
        latest_date, daily_matched, timeframe_universe, movers_1500,
        ep_candidates, bse_available, weekly_end_date, weekly_reclaim,
        anticipation_universe,
    ) = run_screener(history)
    sector_map = fetch_sector_map(session)
    daily_matched = _attach_sectors(daily_matched, sector_map)
    timeframe_universe = _attach_sectors(timeframe_universe, sector_map)
    movers_1500 = _attach_sectors(movers_1500, sector_map)
    ep_candidates = _attach_sectors(ep_candidates, sector_map)
    weekly_reclaim = _attach_sectors(weekly_reclaim, sector_map)
    anticipation_universe = _attach_sectors(anticipation_universe, sector_map)
    market_regime = compute_market_regime(session, str(latest_date), args.data_dir)
    write_outputs(
        latest_date,
        daily_matched,
        timeframe_universe,
        movers_1500,
        ep_candidates,
        bse_available,
        weekly_end_date,
        weekly_reclaim,
        anticipation_universe,
        market_regime,
        args.out_dir,
    )


if __name__ == "__main__":
    main()
