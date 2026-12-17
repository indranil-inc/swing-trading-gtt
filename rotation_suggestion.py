"""
rotation_suggestion.py - Full-portfolio audit and GTT guardrail engine.
- Reads state/portfolio_state.json and evaluates every holding in state["holdings"].
- Prioritizes holding-level active_sell_gtt when present and indexes open_sell_gtts.
- Validates Sell/Stop/Buy GTT triggers against ICICI Direct LTP-side and 0.25% rules.
- Writes strict CRLF JSON output and state_audit trace.
"""
import argparse
import datetime
import json
from pathlib import Path
from typing import Any

from gtt_core import (
    BASE_DIR,
    IST,
    enforce_ltp_trigger_rule,
    is_post_settlement,
    now_ist,
    nse_tick_size,
    snap_sell_gtt,
    snap_to_tick,
    write_json_crlf,
)

DEFAULT_STATE_PATH = BASE_DIR / "state" / "portfolio_state.json"
DEFAULT_OUT_DIR = BASE_DIR / "outputs"
DEFAULT_TRACE_DIR = BASE_DIR / "traces"


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _is_active_status(raw_status: Any) -> bool:
    return str(raw_status if raw_status is not None else "Active").strip().lower() in (
        "active",
        "open",
        "",
    )


def index_open_sell_gtts(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for h in state.get("holdings") or []:
        if not isinstance(h, dict):
            continue
        active = h.get("active_sell_gtt")
        if isinstance(active, dict) and _is_active_status(active.get("status")):
            for key in (
                h.get("symbol"),
                h.get("icici_code"),
                active.get("symbol"),
                active.get("icici_code"),
            ):
                if key:
                    indexed.setdefault(str(key).strip().upper(), active)
    for gtt in state.get("open_sell_gtts") or []:
        if not isinstance(gtt, dict) or not _is_active_status(gtt.get("status")):
            continue
        for key in (gtt.get("symbol"), gtt.get("icici_code")):
            if key:
                indexed.setdefault(str(key).strip().upper(), gtt)
    return indexed


def count_unique_open_sell_gtts(state: dict[str, Any]) -> int:
    seen_ids: set[int] = set()
    seen_keys: set[tuple[str, str, float, float, int]] = set()
    unique_count = 0

    def _register(gtt: Any, fallback_sym: str = "", fallback_code: str = "") -> None:
        nonlocal unique_count
        if not isinstance(gtt, dict) or not _is_active_status(gtt.get("status")):
            return
        obj_id = id(gtt)
        if obj_id in seen_ids:
            return
        seen_ids.add(obj_id)
        sym = str(gtt.get("symbol") or fallback_sym).strip().upper()
        code = str(gtt.get("icici_code") or fallback_code).strip().upper()
        trig = float(gtt.get("trigger_price") or 0.0)
        lim = float(gtt.get("limit_price") or 0.0)
        qty = int(gtt.get("qty") or 0)
        dedup_key = (sym or code, code or sym, trig, lim, qty)
        if dedup_key not in seen_keys:
            seen_keys.add(dedup_key)
            unique_count += 1

    for h in state.get("holdings") or []:
        if not isinstance(h, dict):
            continue
        sym = str(h.get("symbol") or "").strip().upper()
        code = str(h.get("icici_code") or "").strip().upper()
        _register(h.get("active_sell_gtt"), fallback_sym=sym, fallback_code=code)
    for gtt in state.get("open_sell_gtts") or []:
        _register(gtt)

    return unique_count


def compute_state_age_hours(state: dict[str, Any], cur: datetime.datetime) -> float | None:
    raw = state.get("last_updated_ist")
    if not raw:
        return None
    try:
        dt = datetime.datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=IST)
        return round((cur - dt.astimezone(IST)).total_seconds() / 3600.0, 2)
    except Exception:
        return None


def _holding_cost_basis(h: dict[str, Any]) -> float:
    explicit = h.get("cost_basis_inr")
    if explicit is not None:
        return float(explicit)
    qty = float(h.get("qty") or 0.0)
    fill = float(h.get("fill_price") or 0.0)
    return qty * fill


def _classify_sell_side(gtt: dict[str, Any], trig: float, ltp: float) -> str:
    explicit = str(gtt.get("side") or gtt.get("order_side") or gtt.get("leg_type") or "").strip().upper()
    if explicit in ("TARGET_SELL", "STOP_SELL"):
        return explicit
    return "TARGET_SELL" if trig >= ltp else "STOP_SELL"


def _adjusted_limit_for_trigger(
    orig_trig: float,
    orig_lim: float,
    adj_trig: float,
    side: str,
) -> float | None:
    if orig_lim <= 0:
        return None
    tick = nse_tick_size(adj_trig)
    if side == "TARGET_SELL":
        ratio = (orig_lim / orig_trig) if orig_trig > 0 else 0.998
        cand = snap_to_tick(min(adj_trig - tick, adj_trig * ratio), tick, "down")
        return cand if cand is not None and cand > 0 else round(adj_trig - tick, 2)
    if orig_trig > 0:
        spread = max(tick, orig_trig - orig_lim)
        cand = snap_to_tick(adj_trig - spread, tick, "down")
    else:
        cand = snap_to_tick(adj_trig * 0.9925, tick, "down")
    return cand if cand is not None and cand > 0 else round(adj_trig - tick, 2)


def audit_full_portfolio(
    state: dict[str, Any],
    cur_dt: datetime.datetime | None = None,
    max_stale_hours: float = 24.0,
) -> dict[str, Any]:
    cur = cur_dt or now_ist()
    holdings = [h for h in (state.get("holdings") or []) if isinstance(h, dict)]
    sell_gtts = index_open_sell_gtts(state)
    unique_sell_gtts = count_unique_open_sell_gtts(state)
    total_cap = float(state.get("total_capital_inr") or 100000.0)
    cost_basis = round(sum(_holding_cost_basis(h) for h in holdings), 2)

    open_buys_list = [o for o in (state.get("open_buy_gtts") or []) if isinstance(o, dict)]
    open_buys_val = 0.0
    warnings_list: list[str] = []

    for o in open_buys_list:
        o_qty = float(o.get("qty") or 0.0)
        o_lim = float(o.get("limit_price") or o.get("limit") or 0.0)
        o_trig = float(o.get("trigger_price") or o.get("trigger") or o_lim)
        o_ltp = o.get("ltp")
        open_buys_val += o_qty * o_lim
        if o_ltp is not None and o_trig > 0:
            _, was_adj, adj_note = enforce_ltp_trigger_rule(
                o_trig, float(o_ltp), side="BUY", tick=nse_tick_size(o_trig)
            )
            if was_adj:
                warnings_list.append(f"Open BUY GTT {o.get('symbol', '')}: {adj_note}")

    open_buys_val = round(open_buys_val, 2)
    committed = round(cost_basis + open_buys_val, 2)
    age_hrs = compute_state_age_hours(state, cur)

    if len(holdings) == 0:
        warnings_list.append("No holdings found in portfolio_state.json.")
    if age_hrs is not None and age_hrs > max_stale_hours:
        warnings_list.append(f"State is stale ({age_hrs:.2f}h > {max_stale_hours:.1f}h threshold).")
    if committed > total_cap:
        warnings_list.append(f"Committed Rs.{committed:,.2f} exceeds capital cap Rs.{total_cap:,.2f}.")

    return {
        "state_age_hours": age_hrs,
        "post_settlement": is_post_settlement(cur),
        "holdings_evaluated": len(holdings),
        "open_buy_gtts_tracked": len(open_buys_list),
        "open_sell_gtts_tracked": unique_sell_gtts,
        "open_sell_gtt_aliases_indexed": len(sell_gtts),
        "total_capital_inr": total_cap,
        "holdings_cost_basis_inr": cost_basis,
        "open_buy_gtts_value_inr": open_buys_val,
        "total_committed_inr": committed,
        "remaining_cash_inr": round(total_cap - committed, 2),
        "over_cap": committed > total_cap,
        "warnings": warnings_list,
    }


def _compute_trailing_stop_signal(
    fill: float,
    ltp: float,
    high_close: float | None = None,
    max_stop_pct: float = 4.0,
) -> dict[str, Any] | None:
    """Computes a ratcheting stop-loss trigger (<4.0% from reference/high) and rotation signal."""
    ref_px = max(v for v in (fill, ltp, high_close or 0.0) if v > 0) if (fill > 0 or ltp > 0) else 0.0
    if ref_px <= 0 or ltp <= 0:
        return None
    gain_pct = round(((ltp - fill) / fill) * 100.0, 2) if fill > 0 else 0.0
    tick = nse_tick_size(ltp)
    # Initial / ratcheted stop floor clamped within max_stop_pct (<4.0% default) below reference/peak
    cushion_factor = max(0.005, (max_stop_pct - 0.5) / 100.0)
    raw_stop = ref_px * (1.0 - cushion_factor)
    if fill > 0 and ltp >= fill * 1.03:
        # Ratchet stop up toward breakeven / locked gain once position is >= +3% green
        raw_stop = max(raw_stop, fill * 1.01)
    stop_trig, stop_lim, stop_note = snap_sell_gtt(raw_stop, ltp=ltp, side="STOP_SELL")
    stop_dist_pct = round(max(0.0, ((ltp - (stop_trig or raw_stop)) / ltp) * 100.0), 2)

    if gain_pct >= 5.0:
        rotation_signal = "CONSIDER_TARGET_ROTATION"
    elif gain_pct >= 1.5 and stop_dist_pct <= 2.5:
        rotation_signal = "RATCHET_STOP_HOLD"
    elif gain_pct < -max_stop_pct:
        rotation_signal = "BREACH_STOP_REVIEW"
    else:
        rotation_signal = "HOLD_WITH_STOP"

    return {
        "unrealized_gain_pct": gain_pct,
        "ratcheted_stop_trigger": stop_trig,
        "ratcheted_stop_limit": stop_lim,
        "stop_distance_pct": stop_dist_pct,
        "rotation_signal": rotation_signal,
        "stop_note": stop_note,
    }

def evaluate_holdings(state: dict[str, Any]) -> list[dict[str, Any]]:
    sell_gtts = index_open_sell_gtts(state)
    evaluations: list[dict[str, Any]] = []

    for h in state.get("holdings") or []:
        if not isinstance(h, dict):
            continue
        sym = str(h.get("symbol", "")).strip().upper()
        icici = str(h.get("icici_code") or sym).strip().upper()
        qty = int(h.get("qty") or 0)
        fill = float(h.get("fill_price") or 0.0)
        ltp = float(h.get("ltp") if h.get("ltp") is not None else fill)
        active = sell_gtts.get(sym) or sell_gtts.get(icici)
        notes: list[str] = []

        if active:
            trig = float(active.get("trigger_price") or 0.0)
            lim = float(active.get("limit_price") or 0.0)
            side = _classify_sell_side(active, trig, ltp)
            adj_trig, was_adj, adj_note = enforce_ltp_trigger_rule(
                trig, ltp, side=side, tick=nse_tick_size(trig or ltp)
            )
            adj_lim = _adjusted_limit_for_trigger(trig, lim, adj_trig, side) if was_adj else lim
            if was_adj:
                notes.append(adj_note)
            status = "ACTIVE_GTT_VALID" if not was_adj else "ACTIVE_GTT_NEEDS_LTP_ADJUST"
            high_c = float(h.get("highest_close_since_entry") or 0.0) or None
            sig = _compute_trailing_stop_signal(fill, ltp, high_close=high_c)
            evaluations.append({
                "symbol": sym,
                "icici_code": icici,
                "qty": qty,
                "fill_price": fill,
                "ltp": ltp,
                "active_sell_trigger": trig,
                "active_sell_limit": lim,
                "validated_trigger": adj_trig,
                "validated_limit": adj_lim,
                "side": side,
                "status": status,
                "trailing_stop": sig,
                "rotation_signal": sig["rotation_signal"] if sig else "HOLD_WITH_STOP",
                "notes": notes,
            })
        else:
            raw_tgt = fill * 1.06 if fill > 0 else ltp * 1.06
            s_trig, s_lim, note = snap_sell_gtt(raw_tgt, ltp=ltp, side="TARGET_SELL")
            if note:
                notes.append(note)
            high_c = float(h.get("highest_close_since_entry") or 0.0) or None
            sig = _compute_trailing_stop_signal(fill, ltp, high_close=high_c)
            evaluations.append({
                "symbol": sym,
                "icici_code": icici,
                "qty": qty,
                "fill_price": fill,
                "ltp": ltp,
                "active_sell_trigger": None,
                "active_sell_limit": None,
                "suggested_target_trigger": s_trig,
                "suggested_target_limit": s_lim,
                "side": "TARGET_SELL",
                "status": "NO_ACTIVE_SELL_GTT",
                "trailing_stop": sig,
                "rotation_signal": sig["rotation_signal"] if sig else "SET_TARGET_AND_STOP",
                "notes": notes,
            })

    return evaluations


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-portfolio rotation and GTT guardrail audit")
    parser.add_argument("--state", type=str, default=str(DEFAULT_STATE_PATH))
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--trace-dir", type=str, default=str(DEFAULT_TRACE_DIR))
    args = parser.parse_args()

    cur = now_ist()
    state = load_json(Path(args.state))
    audit = audit_full_portfolio(state, cur_dt=cur)
    evaluations = evaluate_holdings(state)

    stamp = cur.strftime("%Y%m%d_%H%M")
    payload = {
        "generated_at_ist": cur.isoformat(),
        "state_audit": audit,
        "holdings_evaluated": evaluations,
    }
    out_path = write_json_crlf(Path(args.out_dir) / f"rotation_suggestion_{stamp}.json", payload)
    trace_path = write_json_crlf(Path(args.trace_dir) / f"rotation_trace_{stamp}.json", audit)
    print(
        f"OK: {audit['holdings_evaluated']} holdings | {audit['open_sell_gtts_tracked']} open Sell GTTs | -> {out_path}"
    )
    print(f"TRACE: {trace_path}")


if __name__ == "__main__":
    main()
