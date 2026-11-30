# -*- coding: utf-8 -*-
"""Build a compact JSON summary from the missing-experiment outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(path: Path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="outputs/ch4_missing_summary.json")
    args = ap.parse_args()
    output = ROOT / args.output
    summary = {"tmm_fresh": {}, "rmt_all_types": {}, "efficiency": None}

    for arm in ("M1", "TCER"):
        data = read_json(ROOT / f"outputs/ch4_tmm_{arm}_fresh.json")
        if data:
            summary["tmm_fresh"][arm] = data.get("summary", {})

    for tag in ("M1", "A", "B", "ApB"):
        data = read_json(ROOT / f"outputs/ch4_rmt_v11_alltypes_{tag}.json")
        if data:
            summary["rmt_all_types"][tag] = data.get("summary", {})

    efficiency = read_json(ROOT / "outputs/ch4_efficiency_selection.json")
    if efficiency:
        summary["efficiency"] = {
            "n": efficiency.get("n"),
            "candidate_budgets": efficiency.get("candidate_budgets"),
            "qa_measured": efficiency.get("qa_measured"),
            "measurements": efficiency.get("measurements", []),
        }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
