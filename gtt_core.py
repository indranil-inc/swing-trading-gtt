"""
gtt_core.py - Shared Foundation for ICICI Direct GTT Swing System (v2.1-Expert-Clean)
- Cold/warm NIFTY 100 JSON cache (cache/nifty100_cache.json)
- Monthly NSE tick-size rounding (prior month-end close)
- ICICI Direct Buy/Sell GTT spread guards (>= 0.25% of max(trigger, LTP))
- Split/demerger adjustment (preserving unadjusted dividend scale)
- Strict 4:00 PM IST EOD settlement guard (before 16:00 IST -> drops today/future bars, uses previous settled day)
- Local LM Studio Qwen client (temperature=0.0, hard-fail exit(1) if offline)
- JSON-only persistence (strict CRLF) and full execution trace telemetry
"""

import datetime
import json
import math
import re
import sys
import time
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30), name="IST")
BASE_DIR = Path(__file__).resolve().parent

DIRS = {
    "cache": BASE_DIR / "cache",
    "state": BASE_DIR / "state",
    "outputs": BASE_DIR / "outputs",
    "traces": BASE_DIR / "traces",
    "audits": BASE_DIR / "audits",
}

CORE_CONFIG: dict[str, Any] = {
    "version": "v2.1-Expert-Clean",
    "nifty100_url": "https://archives.nseindia.com/content/indices/ind_nifty100list.csv",
    "headers": {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    },
    "universe_cache_file": "nifty100_cache.json",
    "portfolio_state_file": "portfolio_state.json",
    "total_capital_inr": 100000.0,
    "broker_min_ltp_gap_pct": 0.0025,  # ICICI Direct >= 0.25% of LTP/trigger
    "buy_limit_buffer_pct": 0.0025,
    "sell_target_limit_slip_pct": 0.0020,
    "stop_limit_gap_pct": 0.0075,      # Wider -0.75% stop-limit buffer against gap-through
    "max_initial_stop_pct": 0.0375,    # Strictly < 4.0% initial stop cap
    "dp_sell_charge_inr": 23.60,
    "est_round_trip_pct": 0.0065,      # ~0.65% brokerage/STT/stamp/GST estimate
    "corp_action_jump_pct": 0.15,
    "state_stale_hours": 36.0,         # Warn if portfolio_state.json hasn't been updated in >36h
    "llm_base_url": "http://127.0.0.1:1234/v1",
    "llm_model": "qwen/qwen3.5-9b",
    "llm_timeout_sec": 60,
}


def ensure_dirs() -> None:
    for p in DIRS.values():
        p.mkdir(parents=True, exist_ok=True)


def now_ist() -> datetime.datetime:
    return datetime.datetime.now(IST)


def is_pre_settlement(dt: datetime.datetime | None = None) -> bool:
    """
    Returns True if running before 16:00 IST on any day (including early morning,
    market hours, or pre-market testing) so the script strictly uses the previous
    settled trading day's EOD bar.
    """
    cur = dt or now_ist()
    return cur.time() < datetime.time(16, 0)


def filter_settled_history(hist: pd.DataFrame, dt: datetime.datetime | None = None) -> tuple[pd.DataFrame, bool]:
    """
    If run before 16:00 IST, drops any bar dated >= today (IST) so all indicators
    and signals use the previous settled trading day.
    """
    cur = dt or now_ist()
    pre = is_pre_settlement(cur)
    if hist is None or hist.empty:
        return hist, pre
    if pre:
        today_d = cur.date()
        mask = [ts.date() < today_d for ts in hist.index]
        filtered = hist.iloc[mask]
        return filtered, True
    return hist, False


def write_json_crlf(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    crlf = re.sub(r"\r\n|\r|\n", "\r\n", text) + "\r\n"
    path.write_bytes(crlf.encode("utf-8"))
    return path


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _num(v: Any) -> float | None:
    if isinstance(v, (int, float, np.number)) and v is not None and math.isfinite(float(v)):
        return float(v)
    return None


def nse_tick_size(price: float) -> float:
    if price < 250.0:
        return 0.01
    if price <= 1000.0:
        return 0.05
    if price <= 5000.0:
        return 0.10
    if price <= 10000.0:
        return 0.50
    if price <= 20000.0:
        return 1.00
    return 5.00


def calc_monthly_tick(hist: pd.DataFrame | None, fallback_price: float) -> float:
    """Monthly tick fixed from prior month-end close."""
    if hist is not None and not hist.empty and "Close" in hist.columns:
        s = hist["Close"].dropna()
        if not s.empty:
            last_ym = (s.index[-1].year, s.index[-1].month)
            prior = s[[(ts.year, ts.month) < last_ym for ts in s.index]]
            if not prior.empty and float(prior.iloc[-1]) > 0:
                return nse_tick_size(float(prior.iloc[-1]))
    return nse_tick_size(fallback_price)


def snap_tick(val: float | None, mode: str = "nearest", tick: float | None = None) -> float | None:
    if val is None or not math.isfinite(val) or val <= 0:
        return None
    step = tick if (tick and tick > 0) else nse_tick_size(val)
    steps = val / step
    if mode == "up":
        out = math.ceil(steps - 1e-9) * step
    elif mode == "down":
        out = math.floor(steps + 1e-9) * step
    else:
        out = round(steps) * step
    return round(out, 2)


def snap_buy_gtt(raw_trig: float, ltp: float, tick: float) -> tuple[float, float]:
    """ICICI Direct Buy GTT: trigger below LTP and limit >= trigger + max(tick, 0.25% of max(trig, LTP))."""
    gap_pct = CORE_CONFIG["broker_min_ltp_gap_pct"]
    trig = snap_tick(raw_trig, "nearest", tick) or snap_tick(ltp * 0.99, "down", tick)
    max_trig = snap_tick(ltp - max(tick, ltp * gap_pct), "down", tick)
    if max_trig is not None and trig > max_trig:
        trig = max_trig
    min_spread = max(tick, max(trig, ltp) * CORE_CONFIG["buy_limit_buffer_pct"])
    lim = snap_tick(trig + min_spread, "up", tick) or round(trig + tick, 2)
    if lim <= trig:
        lim = round(trig + tick, 2)
    return float(trig), float(lim)


def snap_sell_target(raw_trig: float, tick: float) -> tuple[float, float]:
    trig = snap_tick(raw_trig, "up", tick) or round(raw_trig, 2)
    lim = snap_tick(trig * (1.0 - CORE_CONFIG["sell_target_limit_slip_pct"]), "down", tick) or round(trig - tick, 2)
    if lim >= trig:
        lim = round(trig - tick, 2)
    return float(trig), float(lim)


def snap_stop_loss(raw_trig: float, tick: float) -> tuple[float, float]:
    """Wider -0.75% stop-limit buffer reduces overnight gap-through non-fills."""
    trig = snap_tick(raw_trig, "down", tick) or round(raw_trig, 2)
    lim = snap_tick(trig * (1.0 - CORE_CONFIG["stop_limit_gap_pct"]), "down", tick) or round(trig - tick, 2)
    if lim >= trig:
        lim = round(trig - tick, 2)
    return float(trig), float(lim)


def estimate_round_trip_cost_inr(buy_value: float, sell_value: float) -> float:
    base = (buy_value + sell_value) * 0.5 * CORE_CONFIG["est_round_trip_pct"]
    return round(base + CORE_CONFIG["dp_sell_charge_inr"], 2)


def adjust_splits_and_demergers(hist: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Adjust only splits/demergers (keeps unadjusted dividend scale for real chart alignment)."""
    if hist is None or hist.empty or len(hist) < 5:
        return hist, False
    df = hist.copy()
    ohlc = [c for c in ("Open", "High", "Low", "Close") if c in df.columns]
    if not ohlc:
        return df, False
    n = len(df)
    cum = np.ones(n, dtype=float)
    adjusted = False
    jump_thresh = float(CORE_CONFIG["corp_action_jump_pct"])
    close_v = df["Close"].astype(float).values
    adj_v = df["Adj Close"].astype(float).values if "Adj Close" in df.columns else None
    splits_v = df["Stock Splits"].astype(float).values if "Stock Splits" in df.columns else None

    for i in range(1, n):
        factor = 1.0
        if adj_v is not None and close_v[i] > 0 and close_v[i - 1] > 0 and adj_v[i] > 0 and adj_v[i - 1] > 0:
            r_prev = adj_v[i - 1] / close_v[i - 1]
            r_curr = adj_v[i] / close_v[i]
            if r_curr > 0:
                step = r_prev / r_curr
                if abs(step - 1.0) >= jump_thresh:
                    factor = step
        if factor == 1.0 and splits_v is not None and splits_v[i] > 0 and abs(splits_v[i] - 1.0) > 1e-6:
            if close_v[i - 1] > 0 and close_v[i] > 0:
                raw_ratio = close_v[i - 1] / close_v[i]
                if abs(raw_ratio - splits_v[i]) / splits_v[i] < 0.25:
                    factor = 1.0 / splits_v[i]
        if factor != 1.0 and 0.05 <= factor <= 20.0:
            cum[:i] *= factor
            adjusted = True

    if adjusted:
        for col in ohlc:
            df[col] = df[col].astype(float) * cum
    return df, adjusted


def check_upcoming_events(ticker_obj: Any, ref_date: datetime.date, window_days: int = 12) -> dict[str, Any]:
    """
    Best-effort check via yfinance calendar for upcoming earnings or ex-dividend dates
    within `window_days` of `ref_date`.
    """
    flags: list[str] = []
    details: dict[str, str | None] = {"earnings_date": None, "ex_dividend_date": None}
    try:
        cal = getattr(ticker_obj, "calendar", None)
        if isinstance(cal, dict):
            ed = cal.get("Earnings Date")
            if isinstance(ed, list) and ed:
                ed = ed[0]
            if hasattr(ed, "date"):
                ed = ed.date()
            if isinstance(ed, datetime.date):
                details["earnings_date"] = ed.isoformat()
                delta = (ed - ref_date).days
                if 0 <= delta <= window_days:
                    flags.append(f"earnings_in_{delta}d({ed.isoformat()})")

            exd = cal.get("Ex-Dividend Date")
            if hasattr(exd, "date"):
                exd = exd.date()
            if isinstance(exd, datetime.date):
                details["ex_dividend_date"] = exd.isoformat()
                delta = (exd - ref_date).days
                if 0 <= delta <= window_days:
                    flags.append(f"ex_div_in_{delta}d({exd.isoformat()})")
    except Exception:
        pass
    return {"has_event_risk": bool(flags), "event_flags": flags, **details}


def load_nifty100_universe(refresh: bool = False) -> tuple[list[dict[str, str]], str]:
    """Cold cache downloads from NSE once; warm cache loads directly from cache/nifty100_cache.json."""
    ensure_dirs()
    cache_path = DIRS["cache"] / CORE_CONFIG["universe_cache_file"]
    if cache_path.exists() and not refresh:
        data = read_json(cache_path)
        return data["constituents"], f"cache({cache_path.name})"

    r = requests.get(CORE_CONFIG["nifty100_url"], headers=CORE_CONFIG["headers"], timeout=25, allow_redirects=True)
    if r.status_code != 200 or "<html" in r.text[:2000].lower():
        raise RuntimeError(f"Failed to download NIFTY 100 list (HTTP {r.status_code}).")
    df = pd.read_csv(StringIO(r.text))
    sym_col = next((c for c in df.columns if c.strip().lower() == "symbol"), None)
    name_col = next((c for c in df.columns if c.strip().lower() == "company name"), None)
    ind_col = next((c for c in df.columns if c.strip().lower() in ("industry", "industry name")), None)
    if sym_col is None:
        raise RuntimeError("Symbol column missing from NIFTY 100 CSV.")

    items: list[dict[str, str]] = []
    for _, row in df.iterrows():
        sym = str(row[sym_col]).strip().upper()
        if not sym or sym == "NAN" or "NIFTY" in sym:
            continue
        items.append({
            "symbol": sym,
            "yf_ticker": f"{sym}.NS",
            "company_name": str(row[name_col]).strip() if name_col else sym,
            "industry": str(row[ind_col]).strip() if ind_col else "Unknown",
        })

    payload = {
        "cached_at_ist": now_ist().isoformat(),
        "source_url": CORE_CONFIG["nifty100_url"],
        "count": len(items),
        "constituents": items,
    }
    write_json_crlf(cache_path, payload)
    return items, "NSE-live-cached"


def _extract_json_dict(raw: str) -> dict[str, Any]:
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE).strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not m:
        raise ValueError(f"LLM did not return valid JSON object: {cleaned[:200]!r}")
    return json.loads(m.group(0))


def check_lm_studio_online() -> None:
    """Hard-fail check: verifies LM Studio is online and serving before running pipeline."""
    url = f"{CORE_CONFIG['llm_base_url']}/models"
    try:
        r = requests.get(url, timeout=8)
        r.raise_for_status()
        models = [m.get("id", "") for m in r.json().get("data", [])]
        if not models:
            raise RuntimeError("LM Studio is running but no model is loaded.")
    except Exception as exc:
        print(f"[FATAL] LM Studio offline or unreachable at {url}: {exc}", file=sys.stderr)
        sys.exit(1)


def call_qwen_json(system_prompt: str, user_prompt: str, max_tokens: int = 220) -> tuple[dict[str, Any], float]:
    """Calls local Qwen at temperature=0.0; hard-fails with exit(1) on connection/server error."""
    url = f"{CORE_CONFIG['llm_base_url']}/chat/completions"
    t0 = time.perf_counter()
    try:
        resp = requests.post(
            url,
            json={
                "model": CORE_CONFIG["llm_model"],
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.0,
                "max_tokens": max_tokens,
            },
            timeout=CORE_CONFIG["llm_timeout_sec"],
        )
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        elapsed = round(time.perf_counter() - t0, 3)
        return _extract_json_dict(content), elapsed
    except Exception as exc:
        print(f"[FATAL] LM Studio Qwen call failed: {exc}", file=sys.stderr)
        sys.exit(1)


def print_action_table(title: str, rows: list[dict[str, Any]]) -> None:
    print("\n" + "=" * 108)
    print(title)
    print("=" * 108)
    print(f"{'Company Name':<34} {'Trigger':>10} {'Limit Price':>12} {'Quantity':>9}  Remarks")
    print("-" * 108)
    if not rows:
        print("  (No actionable items for this session.)")
    for r in rows:
        print(
            f"{str(r['company_name'])[:33]:<34} "
            f"{float(r['trigger']):>10.2f} "
            f"{float(r['limit_price']):>12.2f} "
            f"{int(r['quantity']):>9d}  "
            f"{r['remarks']}"
        )
    print("=" * 108 + "\n")
