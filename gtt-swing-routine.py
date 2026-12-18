"""
gtt-swing-routine.py - Daily Runner for ICICI Direct GTT Swing System (v3.0.2)
- Zero-flag deterministic routine mode: sequentially runs opportunity_discovery.py and rotation_suggestion.py.
- Filters timestamped JSON outputs strictly via regex so non-timestamped files never hijack the brief.
- Strictly deterministic (no LLM dependency) and writes strict CRLF JSON logs to traces/.
"""
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, cast

from gtt_core import (
    BASE_DIR,
    DEFAULT_BROKERAGE_PLAN,
    as_dict_list,
    as_str_dict,
    is_post_settlement,
    now_ist,
    safe_float,
    write_json_crlf,
)

DEFAULT_STATE_PATH = BASE_DIR / "state" / "portfolio_state.json"
DEFAULT_CACHE_PATH = BASE_DIR / "cache" / "nifty100_cache.json"
DEFAULT_OUT_DIR = BASE_DIR / "outputs"
DEFAULT_TRACE_DIR = BASE_DIR / "traces"
MIN_NET_RR_RATIO = 1.00
ENRICH_YFINANCE_BY_DEFAULT = True
IGNORE_REGIME_BY_DEFAULT = False


def build_child_args(script_name: str) -> list[str]:
    script_path = BASE_DIR / script_name
    return [sys.executable, str(script_path)]


def _latest_json(directory: Path, prefix: str) -> dict[str, Any]:
    if not directory.exists():
        return {}
    pat = re.compile(rf"^{re.escape(prefix)}\d{{8}}_\d{{4}}\.json$")
    files = sorted(f for f in directory.glob(f"{prefix}*.json") if pat.match(f.name))
    if not files:
        return {}
    try:
        data: object = json.loads(files[-1].read_text(encoding="utf-8"))
        return as_str_dict(data)
    except Exception:
        return {}


def _print_console_brief(out_dir: Path) -> None:
    opp = _latest_json(out_dir, "opportunity_discovery_")
    rot = _latest_json(out_dir, "rotation_suggestion_")
    regime = as_str_dict(opp.get("market_regime"))
    cands = as_dict_list(opp.get("top_buy_gtt_candidates"))
    audit = as_str_dict(rot.get("state_audit"))
    holds = as_dict_list(rot.get("holdings_evaluated"))

    print("\n" + "=" * 92)
    print(
        f"EXECUTIVE BRIEF | Plan: {opp.get('brokerage_plan', DEFAULT_BROKERAGE_PLAN)} | "
        f"Regime: {regime.get('label', 'N/A')} (Slots: {opp.get('effective_max_slots', 'N/A')}) | "
        f"Remaining Cash: Rs.{safe_float(audit.get('remaining_cash_inr')):,.2f}"
    )
    print("=" * 92)

    if cands:
        print("Top Buy GTT Candidates:")
        for c in cands:
            can_fund: object = c.get("can_fund_with_current_cash")
            cash_tag = "OK" if can_fund is True else ("NEEDS_CASH" if can_fund is False else "UNKNOWN")
            print(
                f"  - {str(c.get('symbol', '')):<11} [{str(c.get('sector', '')):<11}] "
                f"Trig {safe_float(c.get('trigger')):>8.2f} | Lim {safe_float(c.get('limit_price')):>8.2f} | "
                f"Qty {int(safe_float(c.get('quantity'))):>3} | "
                f"Stop {safe_float(c.get('initial_stop_trigger')):>8.2f} ({safe_float(c.get('initial_stop_pct')):.2f}%) | "
                f"NetR:R {safe_float(c.get('net_rr_ratio')):.2f} | Score {safe_float(c.get('quant_score')):>5.1f} | {cash_tag}"
            )
    else:
        print("Top Buy GTT Candidates: NONE (sit_out=True)")

    if holds:
        print("\nPortfolio OCO & Rotation Signals:")
        for h in holds:
            plan = as_str_dict(h.get("oco_plan"))
            print(
                f"  - {str(h.get('symbol', '')):<11} [{str(h.get('oco_protection_status', ''))}] "
                f"Gain {safe_float(plan.get('unrealized_gain_pct')):+6.2f}% "
                f"(Net {safe_float(plan.get('est_net_gain_pct')):+6.2f}%) | "
                f"Rec Stop {plan.get('recommended_oco_stop_trigger')} | "
                f"Signal: {h.get('rotation_signal')}"
            )

    raw_warnings: object = audit.get("warnings")
    warnings = cast(list[object], raw_warnings) if isinstance(raw_warnings, list) else []
    if warnings:
        print("\nWarnings:")
        for w in warnings:
            print(f"  ! {w}")


def main() -> None:
    t0 = time.perf_counter()
    ts = now_ist()
    stamp = ts.strftime("%Y%m%d_%H%M")
    post_settlement = is_post_settlement(ts)
    mode_label = "POST-4PM (Settled EOD)" if post_settlement else "PRE-4PM (Previous Settled Day)"

    print("=" * 92)
    print(
        f"GTT SWING ROUTINE v3.0.2 | Plan: {DEFAULT_BROKERAGE_PLAN} | "
        f"IST: {ts.strftime('%Y-%m-%d %H:%M')} | Mode: {mode_label}"
    )
    print("=" * 92)

    steps: list[dict[str, Any]] = []
    for script_name in ("opportunity_discovery.py", "rotation_suggestion.py"):
        script_path = BASE_DIR / script_name
        if not script_path.exists():
            log_path = DEFAULT_TRACE_DIR / f"routine_trace_{stamp}.json"
            steps.append({"script": script_name, "exit_code": 1, "elapsed_sec": 0.0, "error": "missing_script"})
            write_json_crlf(
                log_path,
                {
                    "routine": "gtt-swing-routine.py",
                    "version": "v3.0.2",
                    "brokerage_plan": DEFAULT_BROKERAGE_PLAN,
                    "generated_at_ist": ts.isoformat(),
                    "mode": mode_label,
                    "post_settlement": post_settlement,
                    "enrich_yfinance": ENRICH_YFINANCE_BY_DEFAULT,
                    "status": "FAILED",
                    "failed_script": script_name,
                    "total_elapsed_sec": round(time.perf_counter() - t0, 2),
                    "steps": steps,
                },
            )
            print(f"[FATAL] Missing required script: {script_path}. Trace: {log_path}", file=sys.stderr)
            sys.exit(1)

        s_t0 = time.perf_counter()
        print(f"\n--- Running {script_name} ---")
        cmd = build_child_args(script_name)
        proc = subprocess.run(cmd, cwd=str(BASE_DIR), check=False)
        s_sec = round(time.perf_counter() - s_t0, 2)
        steps.append({"script": script_name, "exit_code": proc.returncode, "elapsed_sec": s_sec})

        if proc.returncode != 0:
            log_path = DEFAULT_TRACE_DIR / f"routine_trace_{stamp}.json"
            write_json_crlf(
                log_path,
                {
                    "routine": "gtt-swing-routine.py",
                    "version": "v3.0.2",
                    "brokerage_plan": DEFAULT_BROKERAGE_PLAN,
                    "generated_at_ist": ts.isoformat(),
                    "mode": mode_label,
                    "post_settlement": post_settlement,
                    "enrich_yfinance": ENRICH_YFINANCE_BY_DEFAULT,
                    "status": "FAILED",
                    "failed_script": script_name,
                    "total_elapsed_sec": round(time.perf_counter() - t0, 2),
                    "steps": steps,
                },
            )
            print(f"[FATAL] {script_name} exited with code {proc.returncode}. Trace: {log_path}", file=sys.stderr)
            sys.exit(proc.returncode)

    _print_console_brief(DEFAULT_OUT_DIR)

    total_sec = round(time.perf_counter() - t0, 2)
    log_path = DEFAULT_TRACE_DIR / f"routine_trace_{stamp}.json"
    write_json_crlf(
        log_path,
        {
            "routine": "gtt-swing-routine.py",
            "version": "v3.0.2",
            "brokerage_plan": DEFAULT_BROKERAGE_PLAN,
            "generated_at_ist": ts.isoformat(),
            "mode": mode_label,
            "post_settlement": post_settlement,
            "enrich_yfinance": ENRICH_YFINANCE_BY_DEFAULT,
            "status": "OK",
            "total_elapsed_sec": total_sec,
            "steps": steps,
        },
    )
    print(f"\nGTT SWING ROUTINE COMPLETE in {total_sec:.2f}s | Trace: {log_path}")


if __name__ == "__main__":
    main()
