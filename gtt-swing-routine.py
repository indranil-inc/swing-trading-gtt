"""
gtt-swing-routine.py - Daily Runner for ICICI Direct GTT Swing System (v2.3-Clean)
- Runs opportunity_discovery.py and rotation_suggestion.py in sequence.
- Forwards state, cache, optional yfinance enrichment, output, and trace arguments cleanly.
- Checks step exit codes, logs pre/post-16:00 IST settlement mode, and exits non-zero on failure.
- Writes strict CRLF JSON status logs to traces/.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from gtt_core import BASE_DIR, is_post_settlement, now_ist, write_json_crlf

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
) -> list[str]:
    script_path = BASE_DIR / script_name
    cmd = [
        sys.executable,
        str(script_path),
        "--out-dir",
        str(out_dir),
        "--trace-dir",
        str(trace_dir),
    ]
    if script_name == "opportunity_discovery.py":
        cmd.extend(["--cache", str(cache_path)])
        if enrich_yfinance:
            cmd.append("--enrich-yfinance")
    elif script_name == "rotation_suggestion.py":
        cmd.extend(["--state", str(state_path)])
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description="Daily runner for GTT swing discovery and portfolio audit")
    parser.add_argument("--state", type=str, default=str(DEFAULT_STATE_PATH))
    parser.add_argument("--cache", type=str, default=str(DEFAULT_CACHE_PATH))
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--trace-dir", type=str, default=str(DEFAULT_TRACE_DIR))
    parser.add_argument(
        "--no-enrich-yfinance",
        action="store_true",
        help="Skip yfinance EOD bar/indicator enrichment and evaluate cached fields only",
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
    print(f"GTT SWING ROUTINE | IST: {ts.strftime('%Y-%m-%d %H:%M')} | Mode: {mode_label}")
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

    total_sec = round(time.perf_counter() - t0, 2)
    log_path = trace_dir / f"routine_trace_{stamp}.json"
    write_json_crlf(
        log_path,
        {
            "routine": "gtt-swing-routine.py",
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
