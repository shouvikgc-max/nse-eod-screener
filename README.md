# NSE Cash EOD Momentum Screener

Free, automated NSE cash-market stock screener hosted on GitHub Pages and updated daily via GitHub Actions.

## Included Scans
1. **Daily Breakout Scan:** Daily gain > 4%, Volume > 2x previous 10-day avg, Close > 9 & 20 EMA, 10-day avg turnover > INR 2 Cr.
2. **5D / 1M / 3M / 6M Top Gainers:** Scans separately for **5 Days (1W)**, **1 Month (21D)**, **3 Months (63D)**, **6 Months (126D)**, or **All 4 Combined**, with editable minimum % thresholds and 10-day avg turnover > INR 2 Cr.
3. **Potential 1500% Movers:** Finds stocks up >= 100% from their lowest close in the last 260 trading days (or available history if <260 days) that are currently within 25% of the move's highest price, filtered by 10-day avg turnover > INR 2 Cr and an interactive 1-day move filter (default >= 5%).
4. **EP Scanner (Episodic Pivot):** Finds liquid stocks gapping up at least 2%, closing at least 4% higher, and trading at least 2x their previous 10-day average volume. It matches same-day/yesterday BSE Result announcements to NSE symbols through ISIN, and provides Earnings EP and All Gap-Up EP views.
5. **Anticipation Watchlist (Route B):** Bonde-style anticipation scan for established-momentum stocks moving quietly: **TI65** (Avg Close 7 / Avg Close 65 > 1.05), **Double Trouble** (Close / 252-Day Low >= 1.8), **MDT** (Close / Avg Close 126 > 1.19), 10D avg volume > 1 lakh shares, and a default **Quiet Today** filter (-2% to +2%) with a toggle to view all setup stocks.

## Quick Setup
1. Push all files in this folder to a new **public** GitHub repository (keeping `.github/workflows/daily_screener.yml` intact).
2. Go to **Settings -> Actions -> General -> Workflow permissions**, choose **Read and write permissions**, and save.
3. Go to **Settings -> Pages**, set Source to **Deploy from a branch**, select **main** and **/docs**, and save.
4. Go to **Actions -> Daily NSE EOD Screener -> Run workflow**, enter **`400`** in `backfill_days` (covers 260+ NSE trading days for the Potential 1500% Movers scan), and click **Run workflow**.
5. Open your GitHub Pages URL to use all four scans and copy comma-separated watchlists (`BEL, ASIANPAINTS` or `NSE:BEL, NSE:ASIANPAINTS`).
