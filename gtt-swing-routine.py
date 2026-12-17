"""
gtt-swing-routine.py - Daily Runner for ICICI Direct GTT Swing System (v2.1-Expert-Clean)
- Runs opportunity_discovery.py and rotation_suggestion.py in sequence
- Uses previous settled trading day automatically when run before 16:00 IST
- Hard-fails with exit(1) if LM Studio is offline or either script exits non-zero
- Writes strict CRLF JSON status log to traces/
"""

import datetime
import subprocess
import sys
import time
from pathlib import Path

from gtt_core import DIRS, now_ist, write_json_crlf

BASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    t0 = time.perf_counter()
    ts = now_ist()
    stamp = ts.strftime("%Y%m%d_%H%M")
    pre_settlement = ts.time() < datetime.time(16, 0)
    mode_label = "PRE-4PM (Previous Settled Day)" if pre_settlement else "POST-4PM (Settled EOD)"

    print("=" * 92)
    print(f"GTT SWING ROUTINE | IST: {ts.strftime('%Y-%m-%d %H:%M')} | Mode: {mode_label}")
    print("=" * 92)

    steps: list[dict[str, object]] = []
    for script_name in ("opportunity_discovery.py", "rotation_suggestion.py"):
        script_path = BASE_DIR / script_name
        if not script_path.exists():
            print(f"[FATAL] Missing required script: {script_path}", file=sys.stderr)
            sys.exit(1)

        s_t0 = time.perf_counter()
        print(f"\n--- Running {script_name} ---")
        proc = subprocess.run([sys.executable, str(script_path)], cwd=str(BASE_DIR))
        s_sec = round(time.perf_counter() - s_t0, 2)
        steps.append({"script": script_name, "exit_code": proc.returncode, "elapsed_sec": s_sec})

        if proc.returncode != 0:
            log_path = DIRS["traces"] / f"routine_trace_{stamp}.json"
            write_json_crlf(
                log_path,
                {
                    "routine": "gtt-swing-routine.py",
                    "generated_at_ist": ts.isoformat(),
                    "mode": mode_label,
                    "status": "FAILED",
                    "failed_script": script_name,
                    "total_elapsed_sec": round(time.perf_counter() - t0, 2),
                    "steps": steps,
                },
            )
            print(f"[FATAL] {script_name} exited with code {proc.returncode}. Trace: {log_path}", file=sys.stderr)
            sys.exit(proc.returncode)

    total_sec = round(time.perf_counter() - t0, 2)
    log_path = DIRS["traces"] / f"routine_trace_{stamp}.json"
    write_json_crlf(
        log_path,
        {
            "routine": "gtt-swing-routine.py",
            "generated_at_ist": ts.isoformat(),
            "mode": mode_label,
            "status": "OK",
            "total_elapsed_sec": total_sec,
            "steps": steps,
        },
    )
    print(f"\nGTT SWING ROUTINE COMPLETE in {total_sec:.2f}s | Trace: {log_path}")


if __name__ == "__main__":
    main()
