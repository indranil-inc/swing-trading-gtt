"""
opportunity_discovery.py - Independent NIFTY 100 Swing Buy GTT Discovery Engine.
- Evaluates cached NIFTY 100 stocks independently (no broker portfolio_state coupling).
- Targets +5.0% to +6.0% gross swing velocity within the 1.8% to 2.6% ATR% corridor,
  with <4.0% initial stop risk, 12-day event lockouts, and Rs. 1,00,000 slot sizing.
- Sits out (empty candidate list) when no quality setups clear the rules.
- Writes strict CRLF JSON output and feed/execution trace files.
"""
import argparse
import datetime
import json
import math
from pathlib import Path
from typing import Any

from gtt_core import (
    BASE_DIR,
    is_post_settlement,
    now_ist,
    nse_tick_size,
    snap_buy_gtt,
    snap_sell_gtt,
    snap_to_tick,
    write_json_crlf,
)

DEFAULT_CACHE_PATH = BASE_DIR / "cache" / "nifty100_cache.json"
DEFAULT_OUT_DIR = BASE_DIR / "outputs"
DEFAULT_TRACE_DIR = BASE_DIR / "traces"

TOTAL_CAPITAL_INR = 100000.0
MAX_SLOTS = 4
MIN_ATR_PCT = 1.80
MAX_ATR_PCT = 2.60
MAX_INITIAL_STOP_PCT = 4.00
EVENT_LOCKOUT_DAYS = 12


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _num_or_default(val: Any, default: float) -> float:
    if val is None:
        return default
    parsed = float(val)
    return parsed if math.isfinite(parsed) else default


def _extract_universe_items(cache_data: dict[str, Any]) -> list[dict[str, Any]]:
    raw = (
        cache_data.get("constituents")
        if cache_data.get("constituents") is not None
        else (cache_data.get("stocks") if cache_data.get("stocks") is not None else cache_data.get("items"))
    )
    if not isinstance(raw, list):
        return []
    items: list[dict[str, Any]] = []
    for entry in raw:
        if isinstance(entry, dict):
            merged: dict[str, Any] = dict(entry)
            for nested_key in ("metrics", "quant", "indicators", "bar"):
                nested = entry.get(nested_key)
                if isinstance(nested, dict):
                    for k, v in nested.items():
                        merged.setdefault(k, v)
            items.append(merged)
        elif isinstance(entry, str) and entry.strip():
            items.append({"symbol": entry.strip().upper(), "company_name": entry.strip().upper()})
    return items


def _compute_slot_size(
    limit_price: float | None,
    total_capital_inr: float = TOTAL_CAPITAL_INR,
    max_slots: int = MAX_SLOTS,
) -> tuple[int, float]:
    if limit_price is None or not math.isfinite(limit_price) or limit_price <= 0:
        return 0, 0.0
    slot_budget = total_capital_inr / max(1, max_slots)
    qty = int(slot_budget // limit_price)
    if qty < 1:
        return 0, 0.0
    return qty, round(qty * limit_price, 2)


def evaluate_candidate(
    item: dict[str, Any],
    total_capital_inr: float = TOTAL_CAPITAL_INR,
    max_slots: int = MAX_SLOTS,
) -> tuple[dict[str, Any] | None, str | None]:
    symbol = str(item.get("symbol") or "").strip().upper()
    company_name = str(item.get("company_name") or item.get("companyName") or symbol).strip()
    if not symbol:
        return None, "missing_symbol"

    raw_close = item.get("close") if item.get("close") is not None else item.get("ref_close")
    close_px = _num_or_default(raw_close, 0.0)
    if close_px <= 0:
        return None, "invalid_close"

    atr_pct = _num_or_default(item.get("atr_pct"), 0.0)
    if atr_pct < MIN_ATR_PCT:
        return None, f"slow_atr({atr_pct:.2f}%)"
    if atr_pct > MAX_ATR_PCT:
        return None, f"high_atr_whipsaw({atr_pct:.2f}%)"

    sma50 = item.get("sma50")
    if sma50 is not None and _num_or_default(sma50, 0.0) > 0 and close_px < _num_or_default(sma50, 0.0):
        return None, "below_50dma"

    days_to_event = item.get("days_to_event")
    if days_to_event is not None:
        d_val = _num_or_default(days_to_event, -1.0)
        if 0 <= d_val <= EVENT_LOCKOUT_DAYS:
            return None, f"event_lockout({int(d_val)}d)"

    tick = nse_tick_size(close_px)
    fallback_buy_trig = snap_to_tick(close_px * 0.992, tick, "down") or close_px
    raw_buy_trig = _num_or_default(item.get("trigger"), fallback_buy_trig)
    trig, lim, note = snap_buy_gtt(raw_buy_trig, ltp=close_px)
    if trig is None or lim is None:
        return None, "invalid_buy_gtt"

    stop_tick = nse_tick_size(lim)
    fallback_stop_trig = snap_to_tick(lim * 0.965, stop_tick, "down") or (lim * 0.965)
    raw_stop_trig = _num_or_default(item.get("initial_stop_trigger"), fallback_stop_trig)
    snapped_stop_trig = snap_to_tick(raw_stop_trig, stop_tick, "down")
    if snapped_stop_trig is None or snapped_stop_trig <= 0 or snapped_stop_trig >= lim:
        return None, "invalid_stop_trigger"

    stop_pct = round(max(0.0, (lim - snapped_stop_trig) / lim * 100.0), 2)
    if stop_pct >= MAX_INITIAL_STOP_PCT:
        return None, f"stop_risk_too_high({stop_pct:.2f}%)"

    qty, slot_val = _compute_slot_size(lim, total_capital_inr=total_capital_inr, max_slots=max_slots)
    if qty < 1:
        return None, "price_exceeds_slot_budget"

    t55_trig, t55_lim, _ = snap_sell_gtt(lim * 1.055, ltp=close_px, side="TARGET_SELL")
    quant_score = _num_or_default(item.get("quant_score"), 90.0)
    est_days = round(max(1.0, 5.5 / max(0.5, atr_pct)), 1)

    remarks = (
        f"Score {quant_score:.1f} | ~{est_days:.1f}d to +5.5% | "
        f"ATR {atr_pct:.2f}% | Stop {stop_pct:.2f}% ({snapped_stop_trig:.2f})"
    )
    if note:
        remarks += f" | {note}"

    return {
        "symbol": symbol,
        "company_name": company_name,
        "ref_close": round(close_px, 2),
        "atr_pct": round(atr_pct, 2),
        "quant_score": quant_score,
        "est_days_to_target": est_days,
        "trigger": trig,
        "limit_price": lim,
        "quantity": qty,
        "slot_value_inr": slot_val,
        "initial_stop_trigger": snapped_stop_trig,
        "initial_stop_pct": stop_pct,
        "target_55_trigger": t55_trig,
        "target_55_limit": t55_lim,
        "remarks": remarks,
    }, None


def _compute_rsi14_series(close_s: Any) -> float:
    try:
        import numpy as np
        import pandas as pd
        delta = close_s.diff()
        gain = delta.clip(lower=0.0)
        loss = -delta.clip(upper=0.0)
        avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        val = rsi.iloc[-1]
        return float(val) if pd.notna(val) else 50.0
    except Exception:
        return 50.0


def _compute_atr14_df(df: Any) -> float:
    try:
        import pandas as pd
        prev_close = df["Close"].shift(1)
        tr = pd.concat(
            [
                df["High"] - df["Low"],
                (df["High"] - prev_close).abs(),
                (df["Low"] - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr = tr.rolling(14).mean().iloc[-1]
        return float(atr) if pd.notna(atr) else float((df["High"] - df["Low"]).tail(14).mean())
    except Exception:
        return 0.0


def _extract_days_to_event_from_ticker(tkr_obj: Any, ref_date: datetime.date) -> int | None:
    """Best-effort upcoming event calendar hook (earnings/ex-dividend) returning non-negative days or None."""
    candidate_dates: list[datetime.date] = []
    try:
        cal = getattr(tkr_obj, "calendar", None)
        if isinstance(cal, dict):
            for k in ("Earnings Date", "Ex-Dividend Date", "Dividend Date"):
                vals = cal.get(k)
                if isinstance(vals, (list, tuple)):
                    for v in vals:
                        if hasattr(v, "date"):
                            candidate_dates.append(v.date())
                        elif isinstance(v, datetime.date):
                            candidate_dates.append(v)
                elif hasattr(vals, "date"):
                    candidate_dates.append(vals.date())
                elif isinstance(vals, datetime.date):
                    candidate_dates.append(vals)
        elif cal is not None and getattr(cal, "empty", True) is False:
            # DataFrame calendar fallback
            for _, row in cal.iterrows():
                for v in row.values:
                    if hasattr(v, "date"):
                        candidate_dates.append(v.date())
                    elif isinstance(v, datetime.date):
                        candidate_dates.append(v)
    except Exception:
        pass

    future_days = [
        (d - ref_date).days
        for d in candidate_dates
        if isinstance(d, datetime.date) and (d - ref_date).days >= 0
    ]
    return min(future_days) if future_days else None


def enrich_with_yfinance(
    items: list[dict[str, Any]],
    drop_today_bar: bool = False,
    today_date: Any = None,
) -> tuple[list[dict[str, Any]], str | None, str, dict[str, str]]:
    """Optional EOD bar, indicator & event-calendar enrichment from yfinance (<SYMBOL>.NS)."""
    failures: dict[str, str] = {}
    needs_enrichment = [
        it for it in items
        if _num_or_default(it.get("close") if it.get("close") is not None else it.get("ref_close"), 0.0) <= 0
    ]
    if not needs_enrichment:
        return items, None, "cache_only", failures

    try:
        import pandas as pd
        import yfinance as yf
    except Exception as exc:
        msg = f"yfinance_unavailable({exc})"
        for it in needs_enrichment:
            sym = str(it.get("symbol") or "").strip().upper()
            if sym:
                failures[sym] = msg
        return items, None, msg, failures

    symbols = [str(it.get("symbol") or "").strip().upper() for it in needs_enrichment if it.get("symbol")]
    tickers = [f"{s}.NS" for s in symbols]
    if not tickers:
        return items, None, "no_symbols", failures

    try:
        raw = yf.download(
            tickers=tickers,
            period="4mo",
            interval="1d",
            group_by="ticker",
            auto_adjust=False,
            progress=False,
            threads=True,
        )
    except Exception as exc:
        msg = f"yfinance_error({exc})"
        for sym in symbols:
            failures[sym] = msg
        return items, None, msg, failures

    if raw is None or getattr(raw, "empty", True):
        msg = "yfinance_empty"
        for sym in symbols:
            failures[sym] = msg
        return items, None, msg, failures

    is_multi = isinstance(raw.columns, pd.MultiIndex)
    top_level = set(raw.columns.get_level_values(0)) if is_multi else set()
    enriched_map: dict[str, dict[str, Any]] = {}
    latest_bar_dt = None
    ref_dt = today_date if isinstance(today_date, datetime.date) else now_ist().date()

    for sym in symbols:
        tkr = f"{sym}.NS"
        try:
            df = raw[tkr] if is_multi and tkr in top_level else (raw if not is_multi else None)
            if df is None or getattr(df, "empty", True):
                failures[sym] = "no_bar_data"
                continue
            df = df.dropna(subset=["Close", "High", "Low"]).copy()
            if drop_today_bar and today_date is not None:
                bar_dates = pd.Index([ts.date() for ts in df.index])
                df = df.loc[bar_dates < today_date]
            if len(df) < 15:
                failures[sym] = f"insufficient_bars({len(df)}<15)"
                continue
            close_s = df["Close"].astype(float)
            close_px = float(close_s.iloc[-1])
            if close_px <= 0 or not math.isfinite(close_px):
                failures[sym] = "invalid_close_bar"
                continue
            bar_dt = df.index[-1].date()
            if latest_bar_dt is None or bar_dt > latest_bar_dt:
                latest_bar_dt = bar_dt
            atr_val = _compute_atr14_df(df)
            atr_pct = round((atr_val / close_px) * 100.0, 2) if close_px > 0 else 0.0
            sma50_val = float(close_s.rolling(min(50, len(close_s))).mean().iloc[-1])

            days_to_ev: int | None = None
            try:
                days_to_ev = _extract_days_to_event_from_ticker(yf.Ticker(tkr), ref_dt)
            except Exception:
                days_to_ev = None

            rec_fields: dict[str, Any] = {
                "close": round(close_px, 2),
                "ref_close": round(close_px, 2),
                "atr_pct": atr_pct,
                "sma50": round(sma50_val, 2),
                "rsi14": round(_compute_rsi14_series(close_s), 1),
                "eod_bar_date": bar_dt.isoformat(),
            }
            if days_to_ev is not None:
                rec_fields["days_to_event"] = days_to_ev
            enriched_map[sym] = rec_fields
        except Exception as exc:
            failures[sym] = f"parse_error({exc})"
            continue

    merged_items: list[dict[str, Any]] = []
    for it in items:
        sym = str(it.get("symbol") or "").strip().upper()
        copy_it = dict(it)
        if sym in enriched_map:
            for k, v in enriched_map[sym].items():
                if k == "days_to_event":
                    if copy_it.get("days_to_event") is None:
                        copy_it["days_to_event"] = v
                elif copy_it.get(k) is None or _num_or_default(copy_it.get(k), 0.0) <= 0:
                    copy_it[k] = v
        merged_items.append(copy_it)

    return (
        merged_items,
        (latest_bar_dt.isoformat() if latest_bar_dt else None),
        f"yfinance_ok({len(enriched_map)}/{len(symbols)})",
        failures,
    )

def discover_opportunities(
    cache_data: dict[str, Any],
    total_capital_inr: float = TOTAL_CAPITAL_INR,
    max_slots: int = MAX_SLOTS,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    raw_items = _extract_universe_items(cache_data)
    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []

    for item in raw_items:
        rec, reason = evaluate_candidate(item, total_capital_inr=total_capital_inr, max_slots=max_slots)
        if rec is not None:
            candidates.append(rec)
        elif reason:
            rejected.append({"symbol": str(item.get("symbol") or "").upper(), "reason": reason})

    candidates.sort(key=lambda x: (-x["quant_score"], x["est_days_to_target"], x["initial_stop_pct"], x["symbol"]))
    selected = candidates[:max_slots]
    return selected, rejected


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent NIFTY 100 Swing Buy GTT Opportunity Discovery")
    parser.add_argument("--cache", type=str, default=str(DEFAULT_CACHE_PATH))
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--trace-dir", type=str, default=str(DEFAULT_TRACE_DIR))
    parser.add_argument("--capital", type=float, default=TOTAL_CAPITAL_INR)
    parser.add_argument("--max-slots", type=int, default=MAX_SLOTS)
    parser.add_argument("--enrich-yfinance", action="store_true", help="Fetch daily NSE bars/indicators via yfinance when close is missing")
    args = parser.parse_args()

    cur = now_ist()
    cache_data = load_json(Path(args.cache))
    raw_items = _extract_universe_items(cache_data)
    yf_bar_date: str | None = None
    yf_status = "cache_only"
    yf_failures: dict[str, str] = {}
    if getattr(args, "enrich_yfinance", False):
        raw_items, yf_bar_date, yf_status, yf_failures = enrich_with_yfinance(
            raw_items,
            drop_today_bar=not is_post_settlement(cur),
            today_date=cur.date(),
        )
    enriched_cache = dict(cache_data)
    enriched_cache["constituents"] = raw_items
    selected, rejected = discover_opportunities(
        enriched_cache,
        total_capital_inr=args.capital,
        max_slots=args.max_slots,
    )

    stamp = cur.strftime("%Y%m%d_%H%M")
    eod_date = str(yf_bar_date or cache_data.get("latest_eod_bar_date") or cur.date().isoformat())

    feed_freshness = {
        "executed_at_ist": cur.isoformat(),
        "pre_4pm_previous_day_mode": not is_post_settlement(cur),
        "latest_eod_bar_date": eod_date,
        "universe_source": f"cache({Path(args.cache).name})",
        "independent_mode": True,
        "enrichment_status": yf_status,
        "enrichment_failures_count": len(yf_failures),
    }

    summary_actions = [
        {
            "company_name": c["company_name"],
            "trigger": c["trigger"],
            "limit_price": c["limit_price"],
            "quantity": c["quantity"],
            "remarks": c["remarks"],
        }
        for c in selected
    ]

    output_payload = {
        "script": "opportunity_discovery.py",
        "version": "v2.3-Independent",
        "generated_at_ist": cur.isoformat(),
        "total_capital_inr": args.capital,
        "max_slots": args.max_slots,
        "sit_out": len(selected) == 0,
        "feed_freshness": feed_freshness,
        "top_buy_gtt_candidates": selected,
        "summary_actions": summary_actions,
    }

    trace_payload = {
        "script": "opportunity_discovery.py",
        "generated_at_ist": cur.isoformat(),
        "feed_freshness": feed_freshness,
        "universe_count": len(_extract_universe_items(cache_data)),
        "selected_count": len(selected),
        "rejected_count": len(rejected),
        "enrichment_failures": yf_failures,
        "rejected": rejected,
    }

    out_path = write_json_crlf(Path(args.out_dir) / f"opportunity_discovery_{stamp}.json", output_payload)
    trace_path = write_json_crlf(Path(args.trace_dir) / f"opportunity_trace_{stamp}.json", trace_payload)
    print(f"OK: {len(selected)} buy GTT candidates (sit_out={len(selected) == 0}) -> {out_path}")
    print(f"TRACE: {trace_path}")


if __name__ == "__main__":
    main()
