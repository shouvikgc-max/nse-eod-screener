#!/usr/bin/env python3
"""
Live 5/9/21 EMA Reclaim Scanner (NSE Official CM Market MCP)
------------------------------------------------------------
Queries NSE's official stateless Streamable HTTP MCP server
(https://mcp.nseindia.in/cmmkt/mcp) via `cm_get_equity_stocks`, combines live
intraday quotes with prior daily closing EMAs from `data/nse_history.parquet`,
and writes `docs/live_results.json`.

Per-EMA reclaim condition (for N in 5, 9, 21):
  - Prior closing EMA_N computed from trading days strictly before the live date
  - Live EMA_N = ltp * k + ema_prev * (1 - k), where k = 2 / (N + 1)
  - open > ema_prev AND low <= ema_live AND ltp > ema_live
  - avg_vol_10d * ltp > INR 2 Crore
  - At least 21 prior daily bars

Usage:
  # Single snapshot (for GitHub Actions or manual check)
  python live_ema_scanner.py --once

  # Local live server: polls every 60s and serves docs/ on http://localhost:8000
  python live_ema_scanner.py --serve
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import logging
import socketserver
import string
import threading
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

import nse_screener

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("live_ema_scanner")

MCP_URL = "https://mcp.nseindia.in/cmmkt/mcp"
MCP_HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json, text/event-stream",
    "User-Agent": nse_screener.NSE_HEADERS["User-Agent"],
}
EMA_SPANS = (5, 9, 21)
MIN_PRIOR_BARS = 21
AVG_VOL_WINDOW = 10
ADR_WINDOW = 20
MIN_AVG_TURNOVER_INR = 20_000_000.0  # INR 2 Crore
MCP_LIMIT = 500
IST = ZoneInfo("Asia/Kolkata")


def _mcp_call(
    session: requests.Session,
    tool_name: str,
    arguments: dict,
    req_id: int = 1,
    retries: int = 2,
) -> dict:
    """Invoke a tool on NSE's stateless Streamable HTTP MCP endpoint."""
    payload = {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": arguments},
    }
    for attempt in range(1, retries + 1):
        try:
            resp = session.post(MCP_URL, json=payload, headers=MCP_HEADERS, timeout=20)
            resp.raise_for_status()
            body = resp.json()
            if "error" in body:
                raise RuntimeError(f"MCP error for {tool_name}: {body['error']}")
            content = body.get("result", {}).get("content", [])
            if not content:
                return {}
            text = content[0].get("text", "")
            return json.loads(text) if text else {}
        except Exception as exc:
            if attempt >= retries:
                raise
            log.warning("MCP attempt %d/%d failed for %s: %s", attempt, retries, tool_name, exc)
            time.sleep(1.5 * attempt)
    return {}


def fetch_live_eq_quotes(session: requests.Session) -> tuple[dict[str, dict], str | None]:
    """Fetch live EQ-series quotes across A-Z and 0-9 symbol prefixes."""
    quotes: dict[str, dict] = {}
    updated_at: str | None = None
    req_id = 1
    queue = list(string.ascii_uppercase + string.digits)
    visited: set[str] = set()

    while queue:
        prefix = queue.pop(0)
        if prefix in visited:
            continue
        visited.add(prefix)

        data = _mcp_call(
            session,
            "cm_get_equity_stocks",
            {"symbolFilter": prefix, "limit": MCP_LIMIT},
            req_id=req_id,
        )
        req_id += 1

        if not updated_at and data.get("updatedAt"):
            updated_at = str(data["updatedAt"])

        stocks = data.get("stocks") or []
        if len(stocks) >= MCP_LIMIT and len(prefix) < 2:
            # Subdivide prefix so no stocks are silently truncated by the 500 cap.
            for ch in string.ascii_uppercase + string.digits:
                queue.append(prefix + ch)
            continue

        for st in stocks:
            if str(st.get("series", "")).strip().upper() != "EQ":
                continue
            sym = str(st.get("symbol", "")).strip().upper()
            if sym:
                quotes[sym] = st

    log.info("Fetched %d live EQ symbols from NSE MCP (updatedAt=%s)", len(quotes), updated_at)
    return quotes, updated_at


def _detect_live_date(quotes: dict[str, dict], updated_at: str | None) -> str:
    """Determine the live trading date (YYYY-MM-DD) from quote timestamps."""
    dates: list[str] = []
    for st in quotes.values():
        ts = str(st.get("latestTimestamp") or "").strip()
        if len(ts) >= 10 and ts[4] == "-" and ts[7] == "-":
            dates.append(ts[:10])
    if dates:
        return max(dates)
    if updated_at and len(updated_at) >= 10:
        try:
            dt = datetime.fromisoformat(updated_at.replace("Z", "+00:00")).astimezone(IST)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            pass
    return datetime.now(IST).strftime("%Y-%m-%d")


def compute_prior_indicators(history: pd.DataFrame, live_date: str) -> tuple[str | None, pd.DataFrame]:
    """Compute prior closing 5/9/21 EMAs, 10D avg volume, and ADR 20 strictly before live_date."""
    if history.empty:
        return None, pd.DataFrame()

    df = history[history["date"].astype(str) < live_date].copy()
    if df.empty:
        # Fallback if history only contains live_date (should not happen normally).
        return None, pd.DataFrame()

    df = df.sort_values(["symbol", "date"])
    grouped = df.groupby("symbol", sort=False)

    df["ema_5_prev"] = grouped["close"].transform(lambda s: s.ewm(span=5, adjust=False).mean())
    df["ema_9_prev"] = grouped["close"].transform(lambda s: s.ewm(span=9, adjust=False).mean())
    df["ema_21_prev"] = grouped["close"].transform(lambda s: s.ewm(span=21, adjust=False).mean())
    df["avg_vol_10d"] = grouped["volume"].transform(
        lambda s: s.rolling(AVG_VOL_WINDOW, min_periods=AVG_VOL_WINDOW).mean()
    )
    df["daily_range_pct"] = (df["high"] - df["low"]) / df["close"].where(df["close"] > 0) * 100.0
    df["adr_20"] = grouped["daily_range_pct"].transform(
        lambda s: s.rolling(ADR_WINDOW, min_periods=ADR_WINDOW).mean()
    )
    # Prior rolling sums/min so live LTP/low produce exact 7/65/126-day averages and 252-day low.
    df["sum_close_6_prev"] = grouped["close"].transform(
        lambda s: s.rolling(6, min_periods=6).sum()
    )
    df["sum_close_64_prev"] = grouped["close"].transform(
        lambda s: s.rolling(64, min_periods=64).sum()
    )
    df["sum_close_125_prev"] = grouped["close"].transform(
        lambda s: s.rolling(125, min_periods=125).sum()
    )
    df["low_251_prev"] = grouped["low"].transform(
        lambda s: s.rolling(251, min_periods=251).min()
    )
    df["bars"] = grouped["close"].cumcount() + 1

    latest = grouped.tail(1).copy()
    prior_date = str(df["date"].max())
    return prior_date, latest.set_index("symbol")


def _format_as_of_ist(quotes: dict[str, dict], updated_at: str | None) -> str:
    """Format the freshest NSE MCP timestamp cleanly in IST."""
    timestamps = [
        str(st.get("latestTimestamp") or "").strip()
        for st in quotes.values()
        if st.get("latestTimestamp")
    ]
    if timestamps:
        return f"{max(timestamps)} IST"
    if updated_at:
        try:
            dt = datetime.fromisoformat(updated_at.replace("Z", "+00:00")).astimezone(IST)
            return dt.strftime("%Y-%m-%d %H:%M:%S IST")
        except ValueError:
            return updated_at
    return datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")


def scan_live_ema(
    history_path: Path,
    out_path: Path,
    sector_map: dict[str, dict[str, str | None]] | None = None,
) -> dict:
    """Run one live 5/9/21 EMA reclaim scan and write docs/live_results.json."""
    history = nse_screener.load_history(history_path)
    if history.empty:
        raise RuntimeError(f"Historical data missing at {history_path}.")

    session = requests.Session()
    quotes, updated_at = fetch_live_eq_quotes(session)
    live_date = _detect_live_date(quotes, updated_at)
    prior_date, prior_df = compute_prior_indicators(history, live_date)

    if sector_map is None:
        nse_sess = nse_screener.create_nse_session()
        sector_map = nse_screener.fetch_sector_map(nse_sess)

    matched: list[dict] = []
    if not prior_df.empty:
        for sym, q in quotes.items():
            if sym not in prior_df.index:
                continue
            p = prior_df.loc[sym]
            bars = int(p["bars"])
            if bars < MIN_PRIOR_BARS:
                continue

            avg_vol_10d = p["avg_vol_10d"]
            if pd.isna(avg_vol_10d) or avg_vol_10d <= 0:
                continue

            open_p = float(q.get("openPrice") or 0.0)
            high_p = float(q.get("highPrice") or 0.0)
            low_p = float(q.get("lowPrice") or 0.0)
            ltp = float(q.get("lastTradedPrice") or 0.0)
            prev_close = float(q.get("preClosePrice") or 0.0)
            volume = float(q.get("volume") or 0.0)
            if open_p <= 0 or low_p <= 0 or ltp <= 0:
                continue

            avg_turnover_inr = float(avg_vol_10d) * ltp
            if avg_turnover_inr <= MIN_AVG_TURNOVER_INR:
                continue

            pct_change = (
                float(q["perChange"])
                if q.get("perChange") is not None
                else ((ltp - prev_close) / prev_close * 100.0 if prev_close > 0 else 0.0)
            )

            ema_lives: dict[int, float] = {}
            hits: list[str] = []
            for span in EMA_SPANS:
                ema_prev = p[f"ema_{span}_prev"]
                if pd.isna(ema_prev) or ema_prev <= 0:
                    continue
                ema_prev_f = float(ema_prev)
                k = 2.0 / (span + 1.0)
                ema_live = ltp * k + ema_prev_f * (1.0 - k)
                ema_lives[span] = ema_live
                if open_p > ema_prev_f and low_p <= ema_live and ltp > ema_live:
                    hits.append(str(span))

            if not hits:
                continue

            primary_span = int(hits[-1])  # Slowest reclaimed EMA (21 > 9 > 5)
            primary_ema = ema_lives[primary_span]
            squat_pct = (primary_ema - low_p) / primary_ema * 100.0
            vol_ratio = volume / float(avg_vol_10d)
            adr_20 = round(float(p["adr_20"]), 2) if pd.notna(p["adr_20"]) else None

            ti65 = None
            if pd.notna(p["sum_close_6_prev"]) and pd.notna(p["sum_close_64_prev"]):
                avg_7 = (float(p["sum_close_6_prev"]) + ltp) / 7.0
                avg_65 = (float(p["sum_close_64_prev"]) + ltp) / 65.0
                if avg_65 > 0:
                    ti65 = round(avg_7 / avg_65, 3)

            double_trouble = None
            if pd.notna(p["low_251_prev"]):
                low_252d = min(float(p["low_251_prev"]), low_p)
                if low_252d > 0:
                    double_trouble = round(ltp / low_252d, 3)

            mdt = None
            if pd.notna(p["sum_close_125_prev"]):
                avg_126 = (float(p["sum_close_125_prev"]) + ltp) / 126.0
                if avg_126 > 0:
                    mdt = round(ltp / avg_126, 3)

            sec_info = sector_map.get(sym, {}) if sector_map else {}

            matched.append({
                "symbol": sym,
                "sector": sec_info.get("sector"),
                "industry": sec_info.get("industry"),
                "ltp": round(ltp, 2),
                "pct_change": round(pct_change, 2),
                "open": round(open_p, 2),
                "high": round(high_p, 2),
                "low": round(low_p, 2),
                "prev_close": round(prev_close, 2),
                "live_ema": round(primary_ema, 2),
                "ema_5_live": round(ema_lives[5], 2) if 5 in ema_lives else None,
                "ema_9_live": round(ema_lives[9], 2) if 9 in ema_lives else None,
                "ema_21_live": round(ema_lives[21], 2) if 21 in ema_lives else None,
                "squat_pct": round(squat_pct, 2),
                "volume": int(round(volume)),
                "avg_vol_10d": int(round(float(avg_vol_10d))),
                "vol_ratio": round(vol_ratio, 2),
                "adr_20": adr_20,
                "ti65": ti65,
                "double_trouble": double_trouble,
                "mdt": mdt,
                "ema_hit": " & ".join(hits) + " EMA",
                "ema_hits": hits,
                "avg_turnover_cr": round(avg_turnover_inr / 1e7, 2),
                "tradingview_url": f"https://www.tradingview.com/chart/?symbol=NSE:{sym}",
            })

    matched.sort(key=lambda r: (r["pct_change"], r["vol_ratio"]), reverse=True)

    payload = {
        "updated_at_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST"),
        "data_as_of": _format_as_of_ist(quotes, updated_at),
        "live_trade_date": live_date,
        "prior_trade_date": prior_date,
        "universe_scanned": len(quotes),
        "count": len(matched),
        "stocks": matched,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(out_path)
    log.info(
        "Wrote %d live 5/9/21 EMA reclaims (from %d EQ quotes, prior=%s) -> %s",
        len(matched),
        len(quotes),
        prior_date,
        out_path,
    )
    return payload


def serve_live(
    history_path: Path,
    out_dir: Path,
    port: int = 8000,
    interval: int = 60,
) -> None:
    """Serve docs/ locally and refresh live_results.json in a background loop."""
    out_path = out_dir / "live_results.json"
    nse_sess = nse_screener.create_nse_session()
    sector_map = nse_screener.fetch_sector_map(nse_sess)

    # Initial scan before accepting traffic.
    try:
        scan_live_ema(history_path, out_path, sector_map=sector_map)
    except Exception as exc:
        log.warning("Initial live scan failed: %s", exc)

    stop_event = threading.Event()

    def poll_loop() -> None:
        while not stop_event.wait(interval):
            try:
                scan_live_ema(history_path, out_path, sector_map=sector_map)
            except Exception as exc:
                log.warning("Periodic live scan failed: %s", exc)

    thread = threading.Thread(target=poll_loop, daemon=True)
    thread.start()

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(out_dir))
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", port), handler) as httpd:
        log.info("Serving %s on http://localhost:%d (polling every %ds)", out_dir, port, interval)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            log.info("Shutting down live EMA server.")
        finally:
            stop_event.set()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live 5/9/21 EMA Reclaim Scanner via NSE MCP")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="Run a single live scan and exit.")
    mode.add_argument(
        "--serve",
        action="store_true",
        help="Poll NSE MCP periodically and serve docs/ on localhost.",
    )
    parser.add_argument("--port", type=int, default=8000, help="Port for --serve (default: 8000).")
    parser.add_argument(
        "--interval",
        type=int,
        default=60,
        help="Polling interval in seconds for --serve (default: 60).",
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=Path("data/nse_history.parquet"),
        help="Path to historical OHLCV Parquet file.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("docs"),
        help="Directory to write live_results.json (and serve in --serve mode).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.serve:
        serve_live(args.history, args.out_dir, port=args.port, interval=args.interval)
    else:
        scan_live_ema(args.history, args.out_dir / "live_results.json")


if __name__ == "__main__":
    main()
