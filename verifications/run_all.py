"""Fail-closed Local Pre-Flight Audit Runner.

Exit code 0 ONLY when EVERY hard gate passes (zero FAILs).
ADVISORY items are printed prominently for human review (e.g. physical scene clusters),
never hiding code/protocol/math FAILs.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from time import perf_counter

START = perf_counter()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import preflight_data_audit
import preflight_judge_audit
import preflight_safety_mining_audit
import preflight_training_audit


def main() -> int:
    summary: list[tuple[str, str]] = []
    suites = (
        preflight_data_audit,
        preflight_judge_audit,
        preflight_safety_mining_audit,
        preflight_training_audit,
    )
    for suite in suites:
        t0 = perf_counter()
        print(f"\n{'=' * 72}\n=== {suite.__name__} ===\n{'=' * 72}")
        summary.extend(suite.run())
        print(f"Elapsed {perf_counter() - t0:.2f}s")

    fails = [m for s, m in summary if s == "FAIL"]
    advisories = [m for s, m in summary if s == "ADVISORY"]
    passes = [m for s, m in summary if s == "PASS"]

    print(f"\n{'=' * 72}\n=== PRE-FLIGHT LOCAL AUDIT SUMMARY ===\n{'=' * 72}")
    for status, finding in summary:
        print(f"[{status:8s}] {finding}")

    verdict = "PREFLIGHT_LOCAL_PASS" if not fails else "PREFLIGHT_LOCAL_FAIL"
    print(f"\nCounts: PASS={len(passes)} | FAIL={len(fails)} | ADVISORY={len(advisories)}")
    print(f"Verdict: {verdict} (elapsed {perf_counter() - START:.2f}s)")

    report_path = HERE / "artifacts/preflight_local_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            dict(
                verdict=verdict,
                counts=dict(pass_=len(passes), fail=len(fails), advisory=len(advisories)),
                checks=[dict(status=s, message=m) for s, m in summary],
            ),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
