"""
opportunity_discovery.py - Script 1 (Pure NIFTY 100 Opportunity Discovery for Next-Day Buy GTTs)
- Runs daily at/after 4:00 PM IST on settled EOD candles
- Pre-4:00 PM IST testing mode: automatically drops today's incomplete bar and evaluates previous settled day
- Reads cache/nifty100_cache.json (downloads on Run 1, reads from cache thereafter)
- Screens for +5% to +6% gross swing velocity within ATR% corridor [1.8%, 2.6%]
- Checks upcoming earnings / ex-dividend dates (next 12 days) to avoid mechanical event gaps
- Enforces initial stop-loss strictly < 4.0% from Buy Limit
- Calls local Qwen in LM Studio (hard-fails with exit(1) if offline)
- Outputs JSON plan + feed freshness + full execution trace ending with: company_name, trigger, limit_price, quantity, remarks
"""

import argparse
import datetime
import logging
import time
from collections import Counter
from typing import Any

import pandas as pd
import yfinance as yf

from gtt_core import (
    CORE_CONFIG,
    DIRS,
    _num,
    adjust_splits_and_demergers,
    calc_monthly_tick,
    call_qwen_json,
    check_lm_studio_online,
    check_upcoming_events,
    ensure_dirs,
    filter_settled_history,
    load_nifty100_universe,
    now_ist,
    print_action_table,
    snap_buy_gtt,
    snap_stop_loss,
    snap_tick,
    write_json_crlf,
)

logging.getLogger("yfinance").setLevel(logging.ERROR)

DISC_CONFIG: dict[str, Any] = {
    "history_period": "1y",
    "price_upper_cut": 5000.0,
    "min_atr_pct": 1.80,
    "max_atr_pct": 2.60,
    "min_room_to_52w_high_pct": 2.0,
    "event_lockout_days": 12,
    "entry_atr_mult": 0.50,
    "target_primary_pct": 0.055,
    "stop_atr_mult": 1.40,
    "max_finalists_for_llm": 6,
    "max_shortlist": 4,
    "sector_max": 2,
    "default_slot_inr": 24500.0,
}


def calc_atr14(hist: pd.DataFrame) -> float | None:
    if hist is None or len(hist) < 16:
        return None
    h, l, c = hist["High"], hist["Low"], hist["Close"]
    prev = c.shift(1)
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    v = tr.rolling(14).mean().iloc[-1]
    return float(v) if pd.notna(v) else None


def calc_rsi14(close: pd.Series) -> float | None:
    if close is None or len(close) < 16:
        return None
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean().iloc[-1]
    loss = (-delta.clip(upper=0)).rolling(14).mean().iloc[-1]
    if pd.isna(gain) or pd.isna(loss) or loss == 0:
        return None
    rs = gain / loss
    return round(float(100.0 - (100.0 / (1.0 + rs))), 1)


def score_candidate(item: dict[str, str], hist: pd.DataFrame) -> tuple[dict[str, Any] | None, str]:
    close_s = hist["Close"].dropna()
    if len(close_s) < 60:
        return None, "insufficient_history"
    px = float(close_s.iloc[-1])
    if px <= 0 or px > DISC_CONFIG["price_upper_cut"]:
        return None, "price_ceiling"

    atr = calc_atr14(hist)
    if not atr or atr <= 0:
        return None, "missing_atr"
    atr_pct = round((atr / px) * 100.0, 2)
    if atr_pct < DISC_CONFIG["min_atr_pct"]:
        return None, f"slow_atr({atr_pct}%)"
    if atr_pct > DISC_CONFIG["max_atr_pct"]:
        return None, f"high_atr_whipsaw({atr_pct}%)"

    dma20 = float(close_s.tail(20).mean())
    dma50 = float(close_s.tail(50).mean())
    dma200 = float(close_s.tail(200).mean()) if len(close_s) >= 200 else dma50
    high_52w = float(hist["High"].tail(252).max())
    room_52w = round(((high_52w - px) / high_52w) * 100.0, 2) if high_52w > 0 else 0.0
    rsi14 = calc_rsi14(close_s)

    if px < dma50 * 0.98:
        return None, "below_50dma"
    if room_52w < DISC_CONFIG["min_room_to_52w_high_pct"]:
        return None, f"pinned_at_high({room_52w}%)"

    score = 50.0
    if px > dma20 > dma50:
        score += 14.0
    elif px > dma50:
        score += 6.0
    if px > dma200:
        score += 8.0
    score += 10.0
    if rsi14 is not None:
        if 48.0 <= rsi14 <= 66.0:
            score += 8.0
        elif rsi14 > 72.0:
            score -= 8.0
    if 3.0 <= room_52w <= 18.0:
        score += 6.0

    tick = calc_monthly_tick(hist, px)
    raw_trig = min(px - DISC_CONFIG["entry_atr_mult"] * atr, px * 0.996)
    trig, lim = snap_buy_gtt(raw_trig, px, tick)

    raw_stop = max(lim * (1.0 - CORE_CONFIG["max_initial_stop_pct"]), lim - DISC_CONFIG["stop_atr_mult"] * atr)
    stop_trig, stop_lim = snap_stop_loss(raw_stop, tick)
    stop_dist_pct = round(((lim - stop_trig) / lim) * 100.0, 2)

    est_days_to_55 = round(((px * DISC_CONFIG["target_primary_pct"]) / atr) * 1.35, 1)
    qty = max(1, int(DISC_CONFIG["default_slot_inr"] // lim))

    return {
        "symbol": item["symbol"],
        "company_name": item["company_name"],
        "industry": item["industry"],
        "ref_close": round(px, 2),
        "ref_date": hist.index[-1].date().isoformat(),
        "nse_tick_size": tick,
        "atr": round(atr, 2),
        "atr_pct": atr_pct,
        "rsi14": rsi14,
        "room_to_52w_high_pct": room_52w,
        "quant_score": round(score, 2),
        "est_days_to_target": est_days_to_55,
        "trigger": trig,
        "limit_price": lim,
        "quantity": qty,
        "slot_value_inr": round(qty * lim, 2),
        "initial_stop_trigger": stop_trig,
        "initial_stop_limit": stop_lim,
        "initial_stop_pct": stop_dist_pct,
        "target_55_ref": snap_tick(lim * (1.0 + DISC_CONFIG["target_primary_pct"]), "up", tick),
    }, "passed"


def main() -> None:
    parser = argparse.ArgumentParser(description="Opportunity Discovery (NIFTY 100 Buy GTT Planner)")
    parser.add_argument("--refresh-universe", action="store_true", help="Refresh cache/nifty100_cache.json from NSE")
    args = parser.parse_args()

    t_start = time.perf_counter()
    ensure_dirs()
    check_lm_studio_online()

    ts = now_ist()
    stamp = ts.strftime("%Y%m%d_%H%M")
    pre_mkt_mode = ts.time() < datetime.time(16, 0)
    if pre_mkt_mode:
        print(f"[INFO] Running before 16:00 IST ({ts.strftime('%H:%M IST')}) — using previous settled trading day.")

    universe, uni_src = load_nifty100_universe(refresh=args.refresh_universe)
    passed: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    ref_dates_seen: list[str] = []
    t_dl0 = time.perf_counter()

    for item in universe:
        try:
            t_obj = yf.Ticker(item["yf_ticker"])
            hist = t_obj.history(period=DISC_CONFIG["history_period"], auto_adjust=False)
            hist, _ = filter_settled_history(hist, ts)
            if hist is None or hist.empty:
                rejected.append({"symbol": item["symbol"], "reason": "empty_history"})
                continue
            hist, _ = adjust_splits_and_demergers(hist)
            rec, reason = score_candidate(item, hist)
            if rec is None:
                rejected.append({"symbol": item["symbol"], "reason": reason})
                continue

            ref_d = datetime.date.fromisoformat(rec["ref_date"])
            ev = check_upcoming_events(t_obj, ref_d, window_days=DISC_CONFIG["event_lockout_days"])
            rec["event_check"] = ev
            if ev["has_event_risk"]:
                rejected.append({"symbol": item["symbol"], "reason": f"event_lockout:{','.join(ev['event_flags'])}"})
                continue

            ref_dates_seen.append(rec["ref_date"])
            passed.append(rec)
        except Exception as exc:
            rejected.append({"symbol": item["symbol"], "reason": f"error:{exc}"})

    dl_sec = round(time.perf_counter() - t_dl0, 2)
    latest_bar_date = max(ref_dates_seen) if ref_dates_seen else None
    passed.sort(key=lambda x: (-x["quant_score"], x["est_days_to_target"], x["initial_stop_pct"]))

    finalists = passed[: DISC_CONFIG["max_finalists_for_llm"]]
    llm_timings: list[dict[str, Any]] = []
    for cand in finalists:
        sys_p = 'Reply ONLY with JSON: {"verdict": "APPROVE"|"CAUTION"|"SKIP", "score_adj": -8..5, "note": "<=12 words"}'
        usr_p = (
            f"Stock: {cand['company_name']} ({cand['symbol']}), Close: {cand['ref_close']}, "
            f"ATR%: {cand['atr_pct']}, RSI14: {cand['rsi14']}, RoomTo52WHigh%: {cand['room_to_52w_high_pct']}, "
            f"QuantScore: {cand['quant_score']}, EstDaysTo+5.5%: {cand['est_days_to_target']}, Stop%: {cand['initial_stop_pct']}"
        )
        verdict, elapsed = call_qwen_json(sys_p, usr_p, max_tokens=120)
        adj = max(-8.0, min(5.0, float(_num(verdict.get("score_adj")) or 0.0)))
        cand["llm_verdict"] = str(verdict.get("verdict", "APPROVE")).upper()
        cand["llm_note"] = str(verdict.get("note", "")).strip()
        cand["final_score"] = round(cand["quant_score"] + adj, 2)
        llm_timings.append({"symbol": cand["symbol"], "sec": elapsed, "verdict": cand["llm_verdict"]})

    eligible = [c for c in finalists if c.get("llm_verdict") != "SKIP"]
    eligible.sort(key=lambda x: (-x["final_score"], x["est_days_to_target"], x["initial_stop_pct"]))
    selected: list[dict[str, Any]] = []
    sec_cnt: Counter = Counter()
    for c in eligible:
        if len(selected) >= DISC_CONFIG["max_shortlist"]:
            break
        if sec_cnt[c["industry"]] >= DISC_CONFIG["sector_max"]:
            continue
        c["remarks"] = (
            f"Score {c['final_score']:.1f} | ~{c['est_days_to_target']}d to +5.5% | "
            f"Stop {c['initial_stop_pct']:.2f}% ({c['initial_stop_trigger']}) | {c['llm_verdict']}: {c['llm_note']}"
        )
        selected.append(c)
        sec_cnt[c["industry"]] += 1

    action_rows = [
        {
            "company_name": c["company_name"],
            "trigger": c["trigger"],
            "limit_price": c["limit_price"],
            "quantity": c["quantity"],
            "remarks": c["remarks"],
        }
        for c in selected
    ]

    feed_freshness = {
        "executed_at_ist": ts.isoformat(),
        "pre_4pm_previous_day_mode": pre_mkt_mode,
        "latest_eod_bar_date": latest_bar_date,
        "universe_source": uni_src,
        "yfinance_status": "ok" if latest_bar_date else "no_data",
    }

    out_path = DIRS["outputs"] / f"opportunity_discovery_{stamp}.json"
    write_json_crlf(out_path, {
        "script": "opportunity_discovery.py",
        "version": CORE_CONFIG["version"],
        "generated_at_ist": ts.isoformat(),
        "feed_freshness": feed_freshness,
        "top_buy_gtt_candidates": selected,
        "summary_actions": action_rows,
    })

    trace_path = DIRS["traces"] / f"opportunity_trace_{stamp}.json"
    write_json_crlf(trace_path, {
        "script": "opportunity_discovery.py",
        "total_runtime_sec": round(time.perf_counter() - t_start, 2),
        "yfinance_scan_sec": dl_sec,
        "feed_freshness": feed_freshness,
        "llm_timings": llm_timings,
        "universe_count": len(universe),
        "passed_quant_count": len(passed),
        "rejected": rejected,
    })

    print_action_table(
        f"OPPORTUNITY DISCOVERY — TOP BUY GTT CANDIDATES (EOD {latest_bar_date or 'N/A'} | Run {ts.strftime('%Y-%m-%d %H:%M IST')})",
        action_rows,
    )
    print(f"Saved JSON: {out_path}")
    print(f"Saved Trace: {trace_path}")


if __name__ == "__main__":
    main()
