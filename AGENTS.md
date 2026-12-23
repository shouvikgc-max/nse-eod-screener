---
description: Operational guardrails and workflow preferences for nse-eod-screener
---

# Repository Rules — nse-eod-screener

## GitHub Actions & Backfill
- When the user says **"run backfill"** (or asks to run `daily_screener.yml` without specifying a number), **always** pass `backfill_days=0`. Only pass `400` (or another value) when the user explicitly requests it.
- Do not trigger workflow runs unless the user asks for it.

## Git & GitHub Plugin
- Before pushing to `origin/main`, always integrate remote commits with `git pull --rebase origin main` because `github-actions[bot]` commits daily data updates (`data/*.parquet`, `docs/screener_results.*`) directly to `main`.
- Stage only task-related files; never commit `.idea/`.
- Prefer the GitHub plugin's `gh` CLI for inspecting or triggering GitHub Actions runs, checking deployments, and reading repository metadata/files on GitHub. Never chain `gh` and `git` in the same shell command line.

## Data Pipeline Safety
- Sector lookups (TradingView scanner / NSE Total Market fallback) must remain non-fatal: if a source fails, times out, or omits a symbol, all scans must still complete and export cleanly with the sector left empty (`null` in JSON, `""` in CSV, `-` in the UI).
