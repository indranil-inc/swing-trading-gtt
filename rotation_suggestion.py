

"""
rotation_suggestion.py - Dual-Leg OCO Portfolio Audit & Stepped Ratchet Engine (v3.0.2)
- Zero-flag deterministic routine mode: runs portfolio OCO audit and stepped ratchet directly.
- Audits state/portfolio_state.json for capital exposure, sector concentration, and state age.
- Tracks BOTH Target and Stop OCO legs; uses fill-anchored classification so gap-down stops stay STOP_SELL.
- Canonicalizes symbol/icici_code aliases when deduplicating open Sell GTT counts.
- Uses NaN-safe split-adjusted OHLC for ATR-14, 50-SMA, and 5-day low in yfinance enrichment.
- Computes true net breakeven & net P&L using ICICI Direct plan-aware charges (default: MSAVER @ 0.29%/side).
- Flags initial-floor breach (-3.5% to -4.0%), razor-close stops, tight stop-limit buffers, and missing entry_date.
- Writes strict CRLF JSON output and trace files.
"""
import datetime
import json
from pathlib import Path
from typing import Any

from gtt_core import (
    BASE_DIR,
    DEFAULT_BROKERAGE_PLAN,
    EST_DP_DEBIT_INR,
    IST,
    as_dict_list,
    as_str_dict,
    calc_delivery_roundtrip_pct,
    compute_prev_month_close,
    enforce_ltp_trigger_rule,
    is_post_settlement,
    monthly_nse_tick_size,
    normalize_sector,
    now_ist,
    opt_float,
    safe_float,
    snap_sell_gtt,
    snap_to_tick,
    split_adjust_ohlc,
    trading_days_between,
    write_json_crlf,
)

DEFAULT_STATE_PATH = BASE_DIR / "state" / "portfolio_state.json"
DEFAULT_OUT_DIR = BASE_DIR / "outputs"
DEFAULT_TRACE_DIR = BASE_DIR / "traces"
TIME_STOP_TRADING_DAYS = 15
MAX_STOP_PCT = 4.0
ENRICH_YFINANCE_BY_DEFAULT = True


def _load_pandas() -> Any:
    import pandas as pd  # type: ignore[import-untyped]

    return pd


def _load_yfinance() -> Any:
    import yfinance as yf  # type: ignore[import-untyped]

    return yf


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    return as_str_dict(raw)


def _is_active_status(raw_status: object) -> bool:
    return str(raw_status if raw_status is not None else "Active").strip().lower() in (
        "active",
        "open",
        "",
    )


def _classify_sell_side(gtt: dict[str, Any], trig: float, ltp: float, fill: float = 0.0) -> str:
    """Uses explicit side first, then fill-price anchor (prevents gap-down stops turning into TARGET_SELL)."""
    explicit = str(gtt.get("side") or gtt.get("order_side") or gtt.get("leg_type") or "").strip().upper()
    if explicit in ("TARGET_SELL", "STOP_SELL"):
        return explicit
    if fill > 0:
        if trig < fill:
            return "STOP_SELL"
        if trig >= fill * 1.005:
            return "TARGET_SELL"
    return "TARGET_SELL" if trig >= ltp else "STOP_SELL"


def _collect_holding_sell_legs(
    holding: dict[str, Any],
    state: dict[str, Any],
    ltp: float,
    fill: float,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Extracts both TARGET_SELL and STOP_SELL legs from active_oco_gtt, active_sell_gtt, and open_sell_gtts."""
    sym = str(holding.get("symbol") or "").strip().upper()
    icici = str(holding.get("icici_code") or sym).strip().upper()
    candidates: list[dict[str, Any]] = []

    oco = as_str_dict(holding.get("active_oco_gtt"))
    if oco and _is_active_status(oco.get("status")):
        for leg_key, forced_side in (("target_leg", "TARGET_SELL"), ("stop_leg", "STOP_SELL")):
            leg = as_str_dict(oco.get(leg_key))
            if leg and safe_float(leg.get("trigger_price")) > 0:
                leg_copy: dict[str, Any] = dict(leg)
                leg_copy.setdefault("side", forced_side)
                candidates.append(leg_copy)

    single = as_str_dict(holding.get("active_sell_gtt"))
    if single and _is_active_status(single.get("status")):
        candidates.append(single)

    for gtt in as_dict_list(state.get("open_sell_gtts")):
        if not _is_active_status(gtt.get("status")):
            continue
        g_sym = str(gtt.get("symbol") or "").strip().upper()
        g_code = str(gtt.get("icici_code") or "").strip().upper()
        if (sym and g_sym == sym) or (icici and g_code == icici) or (sym and g_code == sym):
            candidates.append(gtt)

    target_leg: dict[str, Any] | None = None
    stop_leg: dict[str, Any] | None = None
    for leg in candidates:
        trig = safe_float(leg.get("trigger_price"))
        if trig <= 0:
            continue
        side = _classify_sell_side(leg, trig, ltp, fill=fill)
        if side == "TARGET_SELL" and target_leg is None:
            target_leg = leg
        elif side == "STOP_SELL" and stop_leg is None:
            stop_leg = leg
    return target_leg, stop_leg


def count_unique_open_sell_gtts(state: dict[str, Any]) -> int:
    """Deduplicates open Sell GTTs across holdings & open_sell_gtts by canonicalizing symbol/icici_code aliases."""
    alias_to_canon: dict[str, str] = {}
    holdings = as_dict_list(state.get("holdings"))
    for h in holdings:
        sym = str(h.get("symbol") or "").strip().upper()
        code = str(h.get("icici_code") or "").strip().upper()
        canon = sym or code
        if canon:
            if sym:
                alias_to_canon[sym] = canon
            if code:
                alias_to_canon[code] = canon

    seen_keys: set[tuple[str, float, float, int]] = set()

    def _register(gtt: object, fallback_sym: str = "", fallback_code: str = "") -> None:
        gtt_dict = as_str_dict(gtt)
        if not gtt_dict or not _is_active_status(gtt_dict.get("status")):
            return
        trig = safe_float(gtt_dict.get("trigger_price"))
        if trig <= 0:
            return
        raw_sym = str(gtt_dict.get("symbol") or fallback_sym).strip().upper()
        raw_code = str(gtt_dict.get("icici_code") or fallback_code).strip().upper()
        canon = alias_to_canon.get(raw_sym) or alias_to_canon.get(raw_code) or raw_sym or raw_code
        lim = safe_float(gtt_dict.get("limit_price"))
        qty = int(safe_float(gtt_dict.get("qty")))
        seen_keys.add((canon, round(trig, 2), round(lim, 2), qty))

    for h in holdings:
        sym = str(h.get("symbol") or "").strip().upper()
        code = str(h.get("icici_code") or "").strip().upper()
        h_qty = int(safe_float(h.get("qty")))
        single = as_str_dict(h.get("active_sell_gtt"))
        if single:
            s_copy: dict[str, Any] = dict(single)
            s_copy.setdefault("qty", h_qty)
            _register(s_copy, fallback_sym=sym, fallback_code=code)
        oco = as_str_dict(h.get("active_oco_gtt"))
        if oco and _is_active_status(oco.get("status")):
            for leg_key in ("target_leg", "stop_leg"):
                leg = as_str_dict(oco.get(leg_key))
                if leg:
                    l_copy: dict[str, Any] = dict(leg)
                    l_copy.setdefault("qty", h_qty)
                    _register(l_copy, fallback_sym=sym, fallback_code=code)
    for gtt in as_dict_list(state.get("open_sell_gtts")):
        _register(gtt)

    return len(seen_keys)


def compute_state_age_hours(state: dict[str, Any], cur: datetime.datetime) -> float | None:
    raw: object = state.get("last_updated_ist")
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
    explicit: object = h.get("cost_basis_inr")
    if explicit is not None:
        return safe_float(explicit)
    return safe_float(h.get("qty")) * safe_float(h.get("fill_price"))


def _preserve_spread_limit(orig_trig: float, orig_lim: float, adj_trig: float, tick: float, side: str) -> float | None:
    """Preserves original trigger-limit spread when adjusting a trigger, instead of hardcoding ratio."""
    if orig_lim <= 0:
        return None
    if orig_trig > 0 and orig_trig > orig_lim:
        spread = max(tick, orig_trig - orig_lim)
        cand = snap_to_tick(adj_trig - spread, tick, "down")
    else:
        buf_pct = 0.0020 if side == "TARGET_SELL" else 0.0035
        cand = snap_to_tick(adj_trig - max(tick, adj_trig * buf_pct), tick, "down")
    if cand is None or cand >= adj_trig:
        cand = snap_to_tick(adj_trig - tick, tick, "down")
    return cand


def enrich_holdings_with_yfinance(
    holdings: list[dict[str, Any]],
    drop_today_bar: bool = False,
    today_date: datetime.date | None = None,
) -> tuple[dict[str, dict[str, Any]], str]:
    """Optional EOD quote/ATR/50-SMA/5d-low/monthly-tick fetch using NaN-safe split-adjusted indicators."""
    syms = [str(h.get("symbol") or "").strip().upper() for h in holdings if h.get("symbol")]
    if not syms:
        return {}, "no_holdings"
    try:
        pd = _load_pandas()
        yf = _load_yfinance()
    except Exception as exc:
        return {}, f"yfinance_unavailable({exc})"

    tickers = [f"{s}.NS" for s in syms]
    try:
        raw: Any = yf.download(
            tickers=tickers,
            period="4mo",
            interval="1d",
            group_by="ticker",
            auto_adjust=False,
            progress=False,
            threads=True,
        )
    except Exception as exc:
        return {}, f"yfinance_error({exc})"

    if raw is None or getattr(raw, "empty", True):
        return {}, "yfinance_empty"

    is_multi = isinstance(raw.columns, pd.MultiIndex)
    top_level: set[Any] = set(raw.columns.get_level_values(0)) if is_multi else set()
    ref_dt = today_date if today_date is not None else now_ist().date()
    out: dict[str, dict[str, Any]] = {}

    for sym in syms:
        tkr = f"{sym}.NS"
        try:
            df_raw: Any = raw[tkr] if is_multi and tkr in top_level else (raw if not is_multi else None)
            if df_raw is None or getattr(df_raw, "empty", True):
                continue
            df_raw = df_raw.dropna(subset=["Close", "High", "Low"]).copy()
            if drop_today_bar and today_date is not None:
                bar_dates: Any = pd.Index([ts.date() for ts in df_raw.index])
                df_raw = df_raw.loc[bar_dates < today_date]
            if len(df_raw) < 15:
                continue

            raw_c: Any = df_raw["Close"].astype(float)
            close_px = float(raw_c.iloc[-1])

            df_adj: Any = split_adjust_ohlc(df_raw)
            adj_c: Any = df_adj["Close"].astype(float)
            adj_close_px = float(adj_c.iloc[-1])
            scale_to_raw = (close_px / adj_close_px) if adj_close_px > 0 else 1.0

            prev_c: Any = adj_c.shift(1)
            tr: Any = pd.concat(
                [df_adj["High"] - df_adj["Low"], (df_adj["High"] - prev_c).abs(), (df_adj["Low"] - prev_c).abs()],
                axis=1,
            ).max(axis=1)
            atr14_adj = float(tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean().iloc[-1])
            sma50_adj = float(adj_c.rolling(min(50, len(adj_c))).mean().iloc[-1])
            low_5d_adj = float(df_adj["Low"].astype(float).tail(5).min())

            out[sym] = {
                "eod_close": round(close_px, 2),
                "atr14": round(atr14_adj * scale_to_raw, 2),
                "sma50": round(sma50_adj * scale_to_raw, 2),
                "low_5d": round(low_5d_adj * scale_to_raw, 2),
                "prev_month_close": compute_prev_month_close(raw_c, ref_dt),
                "eod_bar_date": df_raw.index[-1].date().isoformat(),
            }
        except Exception:
            continue

    return out, f"yfinance_ok({len(out)}/{len(syms)})"


def _compute_stepped_oco_plan(
    fill: float,
    ltp: float,
    qty: int,
    tick: float,
    high_close: float | None = None,
    existing_stop_trigger: float | None = None,
    atr14: float | None = None,
    low_5d: float | None = None,
    sma50: float | None = None,
    holding_days: int | None = None,
    has_target_leg: bool = False,
    has_stop_leg: bool = False,
    max_stop_pct: float = MAX_STOP_PCT,
    brokerage_plan: str = DEFAULT_BROKERAGE_PLAN,
) -> dict[str, Any]:
    """Computes stepped profit-protect stop ratchet (monotonic) using exact brokerage plan costs."""
    gain_pct = round(((ltp - fill) / fill) * 100.0, 2) if fill > 0 else 0.0
    slot_val = max(1.0, qty * fill)
    rt_ex_dp_pct = calc_delivery_roundtrip_pct(brokerage_plan)
    dp_pct = (EST_DP_DEBIT_INR / slot_val) * 100.0
    total_cost_pct = rt_ex_dp_pct + dp_pct
    net_gain_pct = round(gain_pct - total_cost_pct, 2)
    peak_px = max((v for v in (fill, ltp, high_close or 0.0) if v > 0), default=ltp) if (fill > 0 or ltp > 0) else ltp
    initial_floor_pct = max_stop_pct - 0.5
    initial_floor = fill * (1.0 - initial_floor_pct / 100.0) if fill > 0 else ltp * 0.965
    net_breakeven_factor = 1.0 + (total_cost_pct + 0.10) / 100.0

    tier: str
    raw_stop: float
    if gain_pct >= 5.0:
        tier = "TIER2_PROFIT_PROTECT(>=+5%)"
        atr_trail = (peak_px - 1.0 * atr14) if (atr14 is not None and atr14 > 0) else (peak_px * 0.978)
        candidates_floor: list[float] = [fill * 1.035, atr_trail]
        if low_5d is not None and low_5d > 0 and low_5d < ltp:
            candidates_floor.append(low_5d - tick)
        raw_stop = min(max(candidates_floor), ltp * 0.995)
    elif gain_pct >= 3.0:
        tier = "TIER1_NET_BREAKEVEN(+3%_to_+5%)"
        raw_stop = max(fill * net_breakeven_factor, peak_px * 0.970)
    else:
        tier = "TIER0_INITIAL_RISK(<+3%)"
        raw_stop = max(initial_floor, ltp - 1.5 * atr14) if (atr14 is not None and atr14 > 0) else initial_floor

    if existing_stop_trigger is not None and existing_stop_trigger > 0 and existing_stop_trigger < ltp:
        raw_stop = max(raw_stop, existing_stop_trigger)

    stop_trig, stop_lim, stop_note = snap_sell_gtt(raw_stop, ltp=ltp, side="STOP_SELL", tick=tick)
    stop_dist_pct = round(max(0.0, ((ltp - (stop_trig or raw_stop)) / ltp) * 100.0), 2) if ltp > 0 else 0.0

    raw_tgt = max(fill * 1.055 if fill > 0 else ltp * 1.055, ltp * 1.015)
    tgt_trig, tgt_lim, _ = snap_sell_gtt(raw_tgt, ltp=ltp, side="TARGET_SELL", tick=tick)

    below_50dma = sma50 is not None and sma50 > 0 and ltp < sma50
    stop_breached = existing_stop_trigger is not None and existing_stop_trigger > 0 and ltp <= existing_stop_trigger
    initial_floor_breached = (not has_stop_leg) and fill > 0 and ltp <= initial_floor

    signal: str
    if gain_pct <= -max_stop_pct or stop_breached or initial_floor_breached:
        signal = "BREACH_STOP_REVIEW"
    elif below_50dma and gain_pct < 0.0:
        signal = "STRUCTURAL_BREAKDOWN_EXIT"
    elif gain_pct >= 5.0:
        signal = "PROFIT_PROTECT_OR_BOOK_TARGET"
    elif holding_days is not None and holding_days >= TIME_STOP_TRADING_DAYS and gain_pct < 2.0:
        signal = "TIME_STOP_ROTATE_REVIEW"
    elif gain_pct >= 3.0 and (not has_stop_leg or (existing_stop_trigger or 0.0) < fill * (net_breakeven_factor - 0.001)):
        signal = "RATCHET_STOP_TO_BREAKEVEN"
    elif not has_stop_leg or not has_target_leg:
        signal = "CONVERT_TO_OCO_PROTECT"
    else:
        signal = "HOLD_OCO_VALID"

    return {
        "ratchet_tier": tier,
        "brokerage_plan": brokerage_plan,
        "est_roundtrip_cost_pct": round(total_cost_pct, 2),
        "net_breakeven_price": snap_to_tick(fill * net_breakeven_factor, tick, "up") if fill > 0 else None,
        "unrealized_gain_pct": gain_pct,
        "est_net_gain_pct": net_gain_pct,
        "below_50dma": below_50dma,
        "holding_trading_days": holding_days,
        "recommended_oco_stop_trigger": stop_trig,
        "recommended_oco_stop_limit": stop_lim,
        "stop_distance_pct": stop_dist_pct,
        "recommended_oco_target_trigger": tgt_trig,
        "recommended_oco_target_limit": tgt_lim,
        "rotation_signal": signal,
        "stop_note": stop_note,
    }


def audit_and_evaluate(
    state: dict[str, Any],
    cur_dt: datetime.datetime | None = None,
    market_map: dict[str, dict[str, Any]] | None = None,
    max_stale_hours: float = 24.0,
    brokerage_plan: str = DEFAULT_BROKERAGE_PLAN,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cur = cur_dt or now_ist()
    mkt = market_map or {}
    holdings = as_dict_list(state.get("holdings"))
    total_cap = safe_float(state.get("total_capital_inr")) or 100000.0
    cost_basis = round(sum(_holding_cost_basis(h) for h in holdings), 2)

    open_buys_list = as_dict_list(state.get("open_buy_gtts"))
    open_buys_val = 0.0
    warnings_list: list[str] = []

    for o in open_buys_list:
        o_qty = safe_float(o.get("qty"))
        o_lim = safe_float(o.get("limit_price") or o.get("limit"))
        o_trig = safe_float(o.get("trigger_price") or o.get("trigger") or o_lim)
        o_ltp = opt_float(o.get("ltp"))
        open_buys_val += o_qty * o_lim
        if o_ltp is not None and o_trig > 0:
            tick, _ = monthly_nse_tick_size(o.get("prev_month_close"), o_ltp)
            _, was_adj, adj_note = enforce_ltp_trigger_rule(o_trig, o_ltp, side="BUY", tick=tick)
            if was_adj and adj_note:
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

    sector_exposure: dict[str, int] = {}
    evaluations: list[dict[str, Any]] = []
    unprotected_count = 0
    missing_entry_date_count = 0

    for h in holdings:
        sym = str(h.get("symbol") or "").strip().upper()
        icici = str(h.get("icici_code") or sym).strip().upper()
        sec = normalize_sector(sym, h.get("sector"))
        sector_exposure[sec] = sector_exposure.get(sec, 0) + 1

        qty = int(safe_float(h.get("qty")))
        fill = safe_float(h.get("fill_price"))
        m_info: dict[str, Any] = mkt.get(sym, {})
        ltp = safe_float(m_info.get("eod_close") or h.get("ltp") or fill)
        tick, tick_src = monthly_nse_tick_size(
            m_info.get("prev_month_close") if m_info.get("prev_month_close") is not None else h.get("prev_month_close"),
            fallback_price=ltp,
        )

        target_leg, stop_leg = _collect_holding_sell_legs(h, state, ltp=ltp, fill=fill)
        notes: list[str] = []

        val_tgt_trig: float | None = None
        val_tgt_lim: float | None = None
        if target_leg is not None:
            t_tr = safe_float(target_leg.get("trigger_price"))
            t_lm = safe_float(target_leg.get("limit_price"))
            adj_t, was_adj_t, note_t = enforce_ltp_trigger_rule(t_tr, ltp=ltp, side="TARGET_SELL", tick=tick)
            val_tgt_trig = adj_t
            val_tgt_lim = _preserve_spread_limit(t_tr, t_lm, adj_t, tick, "TARGET_SELL") if was_adj_t else t_lm
            if was_adj_t and note_t:
                notes.append(note_t)

        val_stp_trig: float | None = None
        val_stp_lim: float | None = None
        if stop_leg is not None:
            s_tr = safe_float(stop_leg.get("trigger_price"))
            s_lm = safe_float(stop_leg.get("limit_price"))
            adj_s, was_adj_s, note_s = enforce_ltp_trigger_rule(s_tr, ltp=ltp, side="STOP_SELL", tick=tick)
            val_stp_trig = adj_s
            val_stp_lim = _preserve_spread_limit(s_tr, s_lm, adj_s, tick, "STOP_SELL") if was_adj_s else s_lm
            if was_adj_s and note_s:
                notes.append(note_s)
            if s_tr > 0 and s_lm > 0:
                buf_pct = ((s_tr - s_lm) / s_tr) * 100.0
                if buf_pct < 0.25:
                    notes.append(
                        f"Tight STOP_SELL limit buffer ({buf_pct:.2f}% < 0.25%); consider widening limit to avoid gap-down skip."
                    )
            if ltp > 0 and 0 < s_tr < ltp:
                prox_pct = ((ltp - s_tr) / ltp) * 100.0
                if prox_pct <= 0.35:
                    notes.append(
                        f"Active STOP_SELL trigger is razor-close to LTP ({prox_pct:.2f}%); monitor open closely."
                    )

        if target_leg is not None and stop_leg is not None:
            oco_status = "OCO_PROTECTED"
        elif target_leg is not None and stop_leg is None:
            oco_status = "CRITICAL_UNPROTECTED_NO_STOP"
            unprotected_count += 1
            warnings_list.append(
                f"{sym}: Active TARGET_SELL only (no exchange STOP_SELL leg). Convert to OCO GTT."
            )
        elif stop_leg is not None and target_leg is None:
            oco_status = "MISSING_TARGET_LEG"
            notes.append("Active STOP_SELL only; consider converting to dual-leg OCO with upside target.")
        else:
            oco_status = "CRITICAL_NO_SELL_GTT"
            unprotected_count += 1
            warnings_list.append(f"{sym}: No active Sell/OCO GTT on exchange.")

        raw_entry: object = h.get("entry_date") or h.get("buy_date")
        entry_iso = str(raw_entry) if (raw_entry is not None and str(raw_entry).strip()) else None
        h_days = trading_days_between(entry_iso, cur.date())
        if h_days is None:
            missing_entry_date_count += 1
            notes.append("Missing entry_date in portfolio_state.json; 15-session time-stop inactive.")
        high_c = opt_float(h.get("highest_close_since_entry"))
        high_close = high_c if (high_c is not None and high_c > 0) else None
        existing_stop_val = safe_float(stop_leg.get("trigger_price")) if stop_leg is not None else None
        plan = _compute_stepped_oco_plan(
            fill=fill,
            ltp=ltp,
            qty=qty,
            tick=tick,
            high_close=high_close,
            existing_stop_trigger=existing_stop_val,
            atr14=opt_float(m_info.get("atr14")),
            low_5d=opt_float(m_info.get("low_5d")),
            sma50=opt_float(m_info.get("sma50")),
            holding_days=h_days,
            has_target_leg=target_leg is not None,
            has_stop_leg=stop_leg is not None,
            brokerage_plan=brokerage_plan,
        )

        evaluations.append({
            "symbol": sym,
            "icici_code": icici,
            "sector": sec,
            "qty": qty,
            "fill_price": fill,
            "ltp": ltp,
            "tick_size": tick,
            "tick_source": tick_src,
            "oco_protection_status": oco_status,
            "active_target_leg": (
                {
                    "trigger_price": safe_float(target_leg.get("trigger_price")),
                    "limit_price": safe_float(target_leg.get("limit_price")),
                    "validated_trigger": val_tgt_trig,
                    "validated_limit": val_tgt_lim,
                }
                if target_leg is not None
                else None
            ),
            "active_stop_leg": (
                {
                    "trigger_price": safe_float(stop_leg.get("trigger_price")),
                    "limit_price": safe_float(stop_leg.get("limit_price")),
                    "validated_trigger": val_stp_trig,
                    "validated_limit": val_stp_lim,
                }
                if stop_leg is not None
                else None
            ),
            "oco_plan": plan,
            "rotation_signal": plan["rotation_signal"],
            "notes": notes,
        })

    for sec_name, cnt in sector_exposure.items():
        if cnt > 2:
            warnings_list.append(f"High sector concentration: {cnt} holdings in {sec_name}.")

    audit: dict[str, Any] = {
        "state_age_hours": age_hrs,
        "post_settlement": is_post_settlement(cur),
        "brokerage_plan": brokerage_plan,
        "est_roundtrip_ex_dp_pct": calc_delivery_roundtrip_pct(brokerage_plan),
        "holdings_evaluated": len(holdings),
        "unprotected_holdings_count": unprotected_count,
        "missing_entry_date_count": missing_entry_date_count,
        "open_buy_gtts_tracked": len(open_buys_list),
        "open_sell_gtts_tracked": count_unique_open_sell_gtts(state),
        "sector_exposure": sector_exposure,
        "total_capital_inr": total_cap,
        "holdings_cost_basis_inr": cost_basis,
        "open_buy_gtts_value_inr": open_buys_val,
        "total_committed_inr": committed,
        "remaining_cash_inr": round(total_cap - committed, 2),
        "over_cap": committed > total_cap,
        "warnings": warnings_list,
    }
    return audit, evaluations


def main() -> None:
    cur = now_ist()
    state = load_json(DEFAULT_STATE_PATH)
    market_map: dict[str, dict[str, Any]] = {}
    yf_status = "state_only"
    if ENRICH_YFINANCE_BY_DEFAULT:
        market_map, yf_status = enrich_holdings_with_yfinance(
            as_dict_list(state.get("holdings")),
            drop_today_bar=not is_post_settlement(cur),
            today_date=cur.date(),
        )

    audit, evaluations = audit_and_evaluate(
        state,
        cur_dt=cur,
        market_map=market_map,
        brokerage_plan=DEFAULT_BROKERAGE_PLAN,
    )
    audit["enrichment_status"] = yf_status

    stamp = cur.strftime("%Y%m%d_%H%M")
    payload: dict[str, Any] = {
        "script": "rotation_suggestion.py",
        "version": "v3.0.2",
        "generated_at_ist": cur.isoformat(),
        "state_audit": audit,
        "holdings_evaluated": evaluations,
    }
    out_path = write_json_crlf(DEFAULT_OUT_DIR / f"rotation_suggestion_{stamp}.json", payload)
    trace_path = write_json_crlf(DEFAULT_TRACE_DIR / f"rotation_trace_{stamp}.json", audit)
    print(
        f"OK: Plan={DEFAULT_BROKERAGE_PLAN} | {audit['holdings_evaluated']} holdings | "
        f"{audit['unprotected_holdings_count']} unprotected (no stop) | "
        f"cash Rs.{audit['remaining_cash_inr']:,.2f} -> {out_path}"
    )
    print(f"TRACE: {trace_path}")


if __name__ == "__main__":
    main()
