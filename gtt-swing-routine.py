"""
gtt-swing-routine.py - Daily Runner for ICICI Direct GTT Swing System (v3.0.2)
- Sequentially runs opportunity_discovery.py and rotation_suggestion.py (default plan: MSAVER).
- Forwards state, cache, yfinance enrichment, regime toggle, brokerage plan, output, and trace args.
- Filters timestamped JSON outputs strictly via regex so non-timestamped files never hijack the brief.
- Strictly deterministic (no LLM dependency) and writes strict CRLF JSON logs to traces/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

from gtt_core import (
    BASE_DIR,
    BROKERAGE_PLAN_RATES_PCT,
    DEFAULT_BROKERAGE_PLAN,
    is_post_settlement,
    now_ist,
    write_json_crlf,
)

DEFAULT_STATE_PATH = BASE_DIR / "state" / "portfolio_state.json"
DEFAULT_CACHE_PATH = BASE_DIR / "cache" / "nifty100_cache.json"
DEFAULT_OUT_DIR = BASE_DIR / "outputs"
DEFAULT_TRACE_DIR = BASE_DIR / "traces"


def build_child_args(
    script_name: str,
    state_path: Path,
    cache_path: Path,
    out_dir: Path,
    trace_dir: Path,
    enrich_yfinance: bool = True,
    ignore_regime: bool = False,
    brokerage_plan: str = DEFAULT_BROKERAGE_PLAN,
    min_net_rr: float = 1.00,
) -> list[str]:
    script_path = BASE_DIR / script_name
    cmd = [
        sys.executable,
        str(script_path),
        "--out-dir",
        str(out_dir),
        "--trace-dir",
        str(trace_dir),
        "--brokerage-plan",
        str(brokerage_plan),
    ]
    if script_name == "opportunity_discovery.py":
        cmd.extend(["--cache", str(cache_path), "--state", str(state_path), "--min-net-rr", str(min_net_rr)])
        if enrich_yfinance:
            cmd.append("--enrich-yfinance")
        if ignore_regime:
            cmd.append("--ignore-regime")
    elif script_name == "rotation_suggestion.py":
        cmd.extend(["--state", str(state_path)])
        if enrich_yfinance:
            cmd.append("--enrich-yfinance")
    return cmd


def _latest_json(directory: Path, prefix: str) -> dict[str, Any]:
    if not directory.exists():
        return {}
    pat = re.compile(rf"^{re.escape(prefix)}\d{{8}}_\d{{4}}\.json$")
    files = sorted(f for f in directory.glob(f"{prefix}*.json") if pat.match(f.name))
    if not files:
        return {}
    try:
        data = json.loads(files[-1].read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _print_console_brief(out_dir: Path) -> None:
    opp = _latest_json(out_dir, "opportunity_discovery_")
    rot = _latest_json(out_dir, "rotation_suggestion_")
    regime = opp.get("market_regime") or {}
    cands = opp.get("top_buy_gtt_candidates") or []
    audit = rot.get("state_audit") or {}
    holds = rot.get("holdings_evaluated") or []

    print("\n" + "=" * 92)
    print(
        f"EXECUTIVE BRIEF | Plan: {opp.get('brokerage_plan', DEFAULT_BROKERAGE_PLAN)} | "
        f"Regime: {regime.get('label', 'N/A')} (Slots: {opp.get('effective_max_slots', 'N/A')}) | "
        f"Remaining Cash: Rs.{float(audit.get('remaining_cash_inr') or 0.0):,.2f}"
    )
    print("=" * 92)

    if cands:
        print("Top Buy GTT Candidates:")
        for c in cands:
            can_fund = c.get("can_fund_with_current_cash")
            cash_tag = "OK" if can_fund is True else ("NEEDS_CASH" if can_fund is False else "UNKNOWN")
            print(
                f"  - {c['symbol']:<11} [{c.get('sector',''):<11}] "
                f"Trig {c['trigger']:>8.2f} | Lim {c['limit_price']:>8.2f} | Qty {c['quantity']:>3} | "
                f"Stop {c['initial_stop_trigger']:>8.2f} ({c['initial_stop_pct']:.2f}%) | "
                f"NetR:R {c.get('net_rr_ratio', 0):.2f} | Score {c['quant_score']:>5.1f} | {cash_tag}"
            )
    else:
        print("Top Buy GTT Candidates: NONE (sit_out=True)")

    if holds:
        print("\nPortfolio OCO & Rotation Signals:")
        for h in holds:
            plan = h.get("oco_plan") or {}
            print(
                f"  - {h['symbol']:<11} [{h.get('oco_protection_status','')}] "
                f"Gain {float(plan.get('unrealized_gain_pct') or 0.0):+6.2f}% "
                f"(Net {float(plan.get('est_net_gain_pct') or 0.0):+6.2f}%) | "
                f"Rec Stop {plan.get('recommended_oco_stop_trigger')} | "
                f"Signal: {h.get('rotation_signal')}"
            )

    warnings = audit.get("warnings") or []
    if warnings:
        print("\nWarnings:")
        for w in warnings:
            print(f"  ! {w}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Daily deterministic runner for GTT swing discovery and OCO audit")
    parser.add_argument("--state", type=str, default=str(DEFAULT_STATE_PATH))
    parser.add_argument("--cache", type=str, default=str(DEFAULT_CACHE_PATH))
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--trace-dir", type=str, default=str(DEFAULT_TRACE_DIR))
    parser.add_argument(
        "--brokerage-plan",
        type=str,
        default=DEFAULT_BROKERAGE_PLAN,
        choices=sorted(BROKERAGE_PLAN_RATES_PCT.keys()),
        help="ICICI Direct brokerage plan (default: MSAVER @ 0.29%/side)",
    )
    parser.add_argument(
        "--min-net-rr",
        type=float,
        default=1.00,
        help="Minimum net R:R ratio after plan charges for Buy GTT candidates (default: 1.00)",
    )
    parser.add_argument(
        "--no-enrich-yfinance",
        action="store_true",
        help="Skip yfinance EOD bar/indicator enrichment and evaluate cached/state fields only",
    )
    parser.add_argument(
        "--ignore-regime",
        action="store_true",
        help="Ignore NIFTY 50 / VIX / breadth regime slot throttle during discovery",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    ts = now_ist()
    stamp = ts.strftime("%Y%m%d_%H%M")
    post_settlement = is_post_settlement(ts)
    mode_label = "POST-4PM (Settled EOD)" if post_settlement else "PRE-4PM (Previous Settled Day)"
    enrich_yf = not bool(args.no_enrich_yfinance)

    state_path = Path(args.state)
    cache_path = Path(args.cache)
    out_dir = Path(args.out_dir)
    trace_dir = Path(args.trace_dir)

    print("=" * 92)
    print(
        f"GTT SWING ROUTINE v3.0.2 | Plan: {args.brokerage_plan} | "
        f"IST: {ts.strftime('%Y-%m-%d %H:%M')} | Mode: {mode_label}"
    )
    print("=" * 92)

    steps: list[dict[str, Any]] = []
    for script_name in ("opportunity_discovery.py", "rotation_suggestion.py"):
        script_path = BASE_DIR / script_name
        if not script_path.exists():
            log_path = trace_dir / f"routine_trace_{stamp}.json"
            steps.append({"script": script_name, "exit_code": 1, "elapsed_sec": 0.0, "error": "missing_script"})
            write_json_crlf(
                log_path,
                {
                    "routine": "gtt-swing-routine.py",
                    "version": "v3.0.2",
                    "brokerage_plan": args.brokerage_plan,
                    "generated_at_ist": ts.isoformat(),
                    "mode": mode_label,
                    "post_settlement": post_settlement,
                    "enrich_yfinance": enrich_yf,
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
        cmd = build_child_args(
            script_name=script_name,
            state_path=state_path,
            cache_path=cache_path,
            out_dir=out_dir,
            trace_dir=trace_dir,
            enrich_yfinance=enrich_yf,
            ignore_regime=bool(args.ignore_regime),
            brokerage_plan=args.brokerage_plan,
            min_net_rr=args.min_net_rr,
        )
        proc = subprocess.run(cmd, cwd=str(BASE_DIR))
        s_sec = round(time.perf_counter() - s_t0, 2)
        steps.append({"script": script_name, "exit_code": proc.returncode, "elapsed_sec": s_sec})

        if proc.returncode != 0:
            log_path = trace_dir / f"routine_trace_{stamp}.json"
            write_json_crlf(
                log_path,
                {
                    "routine": "gtt-swing-routine.py",
                    "version": "v3.0.2",
                    "brokerage_plan": args.brokerage_plan,
                    "generated_at_ist": ts.isoformat(),
                    "mode": mode_label,
                    "post_settlement": post_settlement,
                    "enrich_yfinance": enrich_yf,
                    "status": "FAILED",
                    "failed_script": script_name,
                    "total_elapsed_sec": round(time.perf_counter() - t0, 2),
                    "steps": steps,
                },
            )
            print(f"[FATAL] {script_name} exited with code {proc.returncode}. Trace: {log_path}", file=sys.stderr)
            sys.exit(proc.returncode)

    _print_console_brief(out_dir)

    total_sec = round(time.perf_counter() - t0, 2)
    log_path = trace_dir / f"routine_trace_{stamp}.json"
    write_json_crlf(
        log_path,
        {
            "routine": "gtt-swing-routine.py",
            "version": "v3.0.2",
            "brokerage_plan": args.brokerage_plan,
            "generated_at_ist": ts.isoformat(),
            "mode": mode_label,
            "post_settlement": post_settlement,
            "enrich_yfinance": enrich_yf,
            "status": "OK",
            "total_elapsed_sec": total_sec,
            "steps": steps,
        },
    )
    print(f"\nGTT SWING ROUTINE COMPLETE in {total_sec:.2f}s | Trace: {log_path}")


if __name__ == "__main__":
    main()
