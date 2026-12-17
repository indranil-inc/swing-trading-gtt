"""
rotation_suggestion.py - Script 2 (OCO Sell Leg Management & Exception-Based Rotation)
- Runs daily at/after 4:00 PM IST on settled EOD candles
- Pre-4:00 PM IST testing mode: automatically drops today's incomplete bar and evaluates previous settled day
- Reads state/portfolio_state.json (holdings + existing Buy/Sell GTTs), checks state freshness and Rs. 1,00,000 exposure
- Reads latest outputs/opportunity_discovery_*.json
- Anchors OCO profit target (+5% to +6% gross) & trailing stop (< 4.0% initial) strictly to actual fill price
- Ratchets stop-loss upward on strong EOD closes without ever moving downward
- Treats exit-and-rotate as an exception based on cost-cleared net velocity advantage (no forced loss on healthy holds)
- Hard-fails with exit(1) if LM Studio is offline
- Outputs JSON plan + feed/state audit + trace ending with: company_name, trigger, limit_price, quantity, remarks
"""

import datetime
import logging
import time
from pathlib import Path
from typing import Any

import yfinance as yf

from gtt_core import (
    CORE_CONFIG,
    DIRS,
    _num,
    adjust_splits_and_demergers,
    calc_monthly_tick,
    call_qwen_json,
    check_lm_studio_online,
    ensure_dirs,
    estimate_round_trip_cost_inr,
    filter_settled_history,
    now_ist,
    print_action_table,
    read_json,
    snap_sell_target,
    snap_stop_loss,
    write_json_crlf,
)

logging.getLogger("yfinance").setLevel(logging.ERROR)

ROT_CONFIG: dict[str, Any] = {
    "target_profit_pct": 0.055,       # +5.5% gross OCO target anchored to fill
    "strong_close_pct": 0.015,        # >= +1.5% above fill triggers trailing check
    "breakeven_lock_pct": 0.025,      # Once >= +2.5% above fill, lock stop >= breakeven + buffer
    "trail_atr_mult": 1.25,
    "min_green_buffer_pct": 0.010,    # Must clear round-trip costs before situational rotation
}


def find_latest_discovery() -> Path:
    files = sorted(DIRS["outputs"].glob("opportunity_discovery_*.json"))
    if not files:
        raise FileNotFoundError("No opportunity_discovery_*.json found in outputs/. Run opportunity_discovery.py first.")
    return files[-1]


def audit_portfolio_state(state: dict[str, Any], ts: datetime.datetime) -> dict[str, Any]:
    """Validates state freshness and total committed exposure against Rs. 1,00,000 cap."""
    warnings_list: list[str] = []
    last_upd_raw = state.get("last_updated_ist")
    age_hours: float | None = None
    if last_upd_raw:
        try:
            last_upd = datetime.datetime.fromisoformat(str(last_upd_raw))
            if last_upd.tzinfo is None:
                last_upd = last_upd.replace(tzinfo=ts.tzinfo)
            age_hours = round((ts - last_upd).total_seconds() / 3600.0, 2)
            if age_hours > CORE_CONFIG["state_stale_hours"]:
                warnings_list.append(
                    f"portfolio_state.json is {age_hours:.1f}h old (>{CORE_CONFIG['state_stale_hours']}h) — confirm fills/cancels"
                )
        except Exception:
            warnings_list.append(f"Unparseable last_updated_ist: {last_upd_raw}")
    else:
        warnings_list.append("Missing last_updated_ist timestamp in portfolio_state.json")

    cap = float(_num(state.get("total_capital_inr")) or CORE_CONFIG["total_capital_inr"])
    holdings_cost = round(
        sum(float(h.get("fill_price", 0.0)) * int(h.get("quantity", 0)) for h in state.get("holdings", [])),
        2,
    )
    open_buy_val = round(
        sum(float(b.get("limit_price", 0.0)) * int(b.get("quantity", 0)) for b in state.get("open_buy_gtts", [])),
        2,
    )
    total_committed = round(holdings_cost + open_buy_val, 2)
    remaining_cash = round(cap - total_committed, 2)
    if total_committed > cap:
        warnings_list.append(
            f"Committed exposure Rs.{total_committed:,.2f} exceeds capital cap Rs.{cap:,.2f} by Rs.{total_committed - cap:,.2f}"
        )

    for w in warnings_list:
        print(f"[STATE WARN] {w}")

    return {
        "last_updated_ist": last_upd_raw,
        "state_age_hours": age_hours,
        "total_capital_inr": cap,
        "holdings_cost_basis_inr": holdings_cost,
        "open_buy_gtts_value_inr": open_buy_val,
        "total_committed_inr": total_committed,
        "remaining_cash_inr": remaining_cash,
        "over_cap": bool(total_committed > cap),
        "warnings": warnings_list,
    }


def compute_oco_levels(holding: dict[str, Any], close_px: float, atr: float, tick: float) -> dict[str, Any]:
    fill_px = float(holding["fill_price"])
    qty = int(holding["quantity"])
    prev_stop = float(_num(holding.get("active_oco_stop_trigger")) or 0.0)
    prev_high_close = float(_num(holding.get("highest_close_since_entry")) or fill_px)
    high_close = max(prev_high_close, close_px)

    tgt_trig, tgt_lim = snap_sell_target(fill_px * (1.0 + ROT_CONFIG["target_profit_pct"]), tick)

    init_stop_raw = fill_px * (1.0 - CORE_CONFIG["max_initial_stop_pct"])
    new_stop_raw = init_stop_raw

    gain_from_fill = (close_px - fill_px) / fill_px
    trailed = False
    if gain_from_fill >= ROT_CONFIG["breakeven_lock_pct"]:
        new_stop_raw = max(new_stop_raw, fill_px * 1.007)
        trailed = True
    if gain_from_fill >= ROT_CONFIG["strong_close_pct"] and atr > 0:
        new_stop_raw = max(new_stop_raw, high_close - ROT_CONFIG["trail_atr_mult"] * atr)
        trailed = True

    final_stop_raw = max(new_stop_raw, prev_stop) if prev_stop > 0 else new_stop_raw
    stop_trig, stop_lim = snap_stop_loss(final_stop_raw, tick)

    return {
        "fill_price": fill_px,
        "quantity": qty,
        "close_px": round(close_px, 2),
        "unrealized_pct": round(gain_from_fill * 100.0, 2),
        "highest_close_since_entry": round(high_close, 2),
        "target_trigger": tgt_trig,
        "target_limit": tgt_lim,
        "stop_trigger": stop_trig,
        "stop_limit": stop_lim,
        "stop_trailed_up": bool(prev_stop > 0 and stop_trig > prev_stop),
        "trailed_rule_active": trailed,
    }


def main() -> None:
    t_start = time.perf_counter()
    ensure_dirs()
    check_lm_studio_online()

    ts = now_ist()
    stamp = ts.strftime("%Y%m%d_%H%M")
    pre_mkt_mode = ts.time() < datetime.time(16, 0)
    if pre_mkt_mode:
        print(f"[INFO] Running before 16:00 IST ({ts.strftime('%H:%M IST')}) — using previous settled trading day.")

    state_path = DIRS["state"] / CORE_CONFIG["portfolio_state_file"]
    if not state_path.exists():
        raise FileNotFoundError(f"Missing {state_path}. Create it from the template before running.")

    state = read_json(state_path)
    state_audit = audit_portfolio_state(state, ts)

    disc_path = find_latest_discovery()
    disc = read_json(disc_path)
    top_new = disc.get("top_buy_gtt_candidates", [])
    holdings = state.get("holdings", [])

    suggestions: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    ref_dates_seen: list[str] = []

    for h in holdings:
        sym = h["symbol"]
        hist = yf.Ticker(f"{sym}.NS").history(period="6mo", auto_adjust=False)
        hist, _ = filter_settled_history(hist, ts)
        if hist is None or hist.empty:
            continue
        hist, _ = adjust_splits_and_demergers(hist)

        ref_date_str = hist.index[-1].date().isoformat()
        ref_dates_seen.append(ref_date_str)

        close_s = hist["Close"].dropna()
        close_px = float(close_s.iloc[-1])
        dma20 = float(close_s.tail(20).mean())
        dma50 = float(close_s.tail(50).mean())
        tr = (hist["High"] - hist["Low"]).rolling(14).mean().iloc[-1]
        atr = float(tr) if tr and tr > 0 else close_px * 0.02
        tick = calc_monthly_tick(hist, close_px)

        oco = compute_oco_levels(h, close_px, atr, tick)
        cost_basis = oco["fill_price"] * oco["quantity"]
        cur_val = close_px * oco["quantity"]
        rt_cost = estimate_round_trip_cost_inr(cost_basis, cur_val)
        net_unreal_inr = round(cur_val - cost_basis - rt_cost, 2)
        structurally_broken = bool(close_px < dma50 and close_px < dma20 * 0.985)

        best_upgrade = top_new[0] if top_new else None
        rot_decision = "KEEP_OCO"
        remark_parts = [f"Unreal {oco['unrealized_pct']:+.2f}%", f"Stop {oco['stop_trigger']}"]

        if structurally_broken:
            rot_decision = "EXIT_BREAKDOWN"
            remark_parts.append("Structural breakdown below 50-DMA")
        elif best_upgrade and oco["unrealized_pct"] >= (ROT_CONFIG["min_green_buffer_pct"] * 100.0) and net_unreal_inr > 0:
            sys_p = 'Reply ONLY with JSON: {"action": "KEEP_OCO"|"ROTATE_EXCEPTION", "note": "<=14 words"}'
            usr_p = (
                f"Held: {h['company_name']} ({sym}), Unreal%: {oco['unrealized_pct']}%, NetINR: {net_unreal_inr}, "
                f"ATR: {round(atr/close_px*100,2)}%. Candidate: {best_upgrade['company_name']} ({best_upgrade['symbol']}), "
                f"EstDaysTo+5.5%: {best_upgrade['est_days_to_target']}, Stop%: {best_upgrade['initial_stop_pct']}. "
                "Rotate ONLY as an exception if candidate is clearly faster with equal/lower risk."
            )
            llm_out, _ = call_qwen_json(sys_p, usr_p, max_tokens=100)
            if str(llm_out.get("action", "")).upper() == "ROTATE_EXCEPTION":
                rot_decision = "ROTATE_EXCEPTION"
                remark_parts.append(f"Swap-> {best_upgrade['symbol']} ({llm_out.get('note', '')}) [PLACE_AFTER_SELL_FILL]")
            else:
                remark_parts.append("Keep OCO active")
        else:
            if oco["stop_trailed_up"]:
                remark_parts.append("TRAIL_UP stop")
            else:
                remark_parts.append("Keep OCO active")

        if rot_decision in ("ROTATE_EXCEPTION", "EXIT_BREAKDOWN"):
            out_trig, out_lim = snap_sell_target(close_px * 0.998, tick)
        else:
            out_trig, out_lim = oco["target_trigger"], oco["target_limit"]

        item = {
            "company_name": h["company_name"],
            "symbol": sym,
            "ref_date": ref_date_str,
            "decision": rot_decision,
            "trigger": out_trig,
            "limit_price": out_lim,
            "quantity": oco["quantity"],
            "oco_details": oco,
            "remarks": " | ".join(remark_parts),
        }
        suggestions.append(item)
        action_rows.append({
            "company_name": item["company_name"],
            "trigger": item["trigger"],
            "limit_price": item["limit_price"],
            "quantity": item["quantity"],
            "remarks": item["remarks"],
        })

    latest_bar_date = max(ref_dates_seen) if ref_dates_seen else None
    feed_freshness = {
        "executed_at_ist": ts.isoformat(),
        "pre_4pm_previous_day_mode": pre_mkt_mode,
        "latest_eod_bar_date": latest_bar_date,
        "discovery_source": disc_path.name,
    }

    out_path = DIRS["outputs"] / f"rotation_suggestion_{stamp}.json"
    write_json_crlf(out_path, {
        "script": "rotation_suggestion.py",
        "version": CORE_CONFIG["version"],
        "generated_at_ist": ts.isoformat(),
        "feed_freshness": feed_freshness,
        "state_audit": state_audit,
        "suggestions": suggestions,
        "summary_actions": action_rows,
    })

    trace_path = DIRS["traces"] / f"rotation_trace_{stamp}.json"
    write_json_crlf(trace_path, {
        "script": "rotation_suggestion.py",
        "total_runtime_sec": round(time.perf_counter() - t_start, 2),
        "feed_freshness": feed_freshness,
        "state_audit": state_audit,
        "holdings_evaluated": len(holdings),
        "open_buy_gtts_tracked": len(state.get("open_buy_gtts", [])),
        "open_sell_gtts_tracked": len(state.get("open_sell_gtts", [])),
    })

    print_action_table(
        f"ROTATION SUGGESTION — OCO SELL / ROTATION PLAN (EOD {latest_bar_date or 'N/A'} | Run {ts.strftime('%Y-%m-%d %H:%M IST')})",
        action_rows,
    )
    print(f"Saved JSON: {out_path}")
    print(f"Saved Trace: {trace_path}")


if __name__ == "__main__":
    main()
