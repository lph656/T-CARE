#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate and summarize all 9 Chapter 4 comparison baselines on TMM & TMR."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

METHODS = [
    ("dynamic_rag", "Dynamic-RAG (AAAI 2025)"),
    ("hoprag", "HopRAG (ACL 2025)"),
    ("hypergraphrag", "HyperGraphRAG (NeurIPS 2025)"),
    ("medgraphrag", "MedGraphRAG (ACL 2025)"),
    ("memgraphrag", "MemGraphRAG (KDD 2026)"),
    ("memorag", "MemoRAG (WWW 2025)"),
    ("remindrag", "ReMindRAG (NeurIPS 2025)"),
    ("t2rag", "T2RAG (ACL 2026)"),
    ("kirag", "KiRAG (ACL 2025)"),
]


def validate_one(path: Path, expected_min_n: int) -> tuple[bool, str, dict[str, Any] | None]:
    if not path.is_file():
        return False, "MISSING", None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return False, f"INVALID_JSON: {e}", None
    records = data.get("records", [])
    overall = (data.get("summary") or {}).get("overall") or {}
    if len(records) < expected_min_n:
        return False, f"INCOMPLETE ({len(records)}/{expected_min_n})", data
    non_empty = sum(1 for r in records if str(r.get("prediction", "")).strip())
    has_docs = sum(1 for r in records if len(r.get("selected_document_ids") or []) > 0)
    if non_empty == 0 or has_docs < len(records):
        return False, f"EMPTY_PRED_OR_DOCS (pred={non_empty}, docs={has_docs})", data
    if "F1" not in overall or "GoldCov" not in overall:
        return False, "MISSING_SUMMARY_KEYS", data
    return True, "PASS", data


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate and summarize all 9 baseline runs.")
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-md", default="")
    ap.add_argument("--out-csv", default="")
    args = ap.parse_args()

    res_dir = Path(args.results_dir)
    min_tmm = 5 if args.smoke else 1000
    min_tmr = 5 if args.smoke else 321

    all_ok = True
    rows_md: list[str] = []
    csv_rows: list[dict[str, Any]] = []

    print("\n================ CHAPTER 4 BASELINE SUMMARY ================")
    for ds, min_n in (("tmm", min_tmm), ("tmr", min_tmr)):
        print(f"\n--- Dataset: {ds.upper()} (expected n >= {min_n}) ---")
        if ds == "tmm":
            header = "| Method | Status | n | F1 | EM | SlotAcc | LabelRecall | GoldCov | Ret(s) | QA(s) | Index(s) |"
            sep = "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        else:
            header = "| Method | Status | n | F1 | EM | GoldCov | Cur-F1 | Hist-F1 | Ret(s) | QA(s) | Index(s) |"
            sep = "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        print(header)
        print(sep)
        rows_md.extend([f"\n### {ds.upper()}\n", header, sep])

        for slug, label in METHODS:
            p = res_dir / f"{slug}_{ds}.json"
            ok, status, data = validate_one(p, min_n)
            if not ok:
                all_ok = False
                line = f"| {label} | {status} | - | - | - | - | - | - | - | - | - |"
                print(line)
                rows_md.append(line)
                continue
            ov = data["summary"]["overall"]
            idx_s = data["summary"].get("index_time_s", 0.0)
            if ds == "tmm":
                line = (
                    f"| {label} | {status} | {ov['n']} | {ov['F1']:.4f} | {ov['ExactMatch']:.4f} | "
                    f"{ov.get('SlotAcc', 0.0):.4f} | {ov.get('LabelRecall', 0.0):.4f} | {ov['GoldCov']:.4f} | "
                    f"{ov.get('avg_retrieval_s', 0.0):.2f} | {ov.get('avg_qa_s', 0.0):.2f} | {idx_s:.1f} |"
                )
                csv_rows.append({"dataset": ds, "method": slug, "label": label, "status": status, "index_time_s": idx_s, **ov})
            else:
                bi = data["summary"].get("by_intent", {})
                cur_f1 = bi.get("current", {}).get("F1", 0.0)
                hist_f1 = bi.get("historical", {}).get("F1", 0.0)
                line = (
                    f"| {label} | {status} | {ov['n']} | {ov['F1']:.4f} | {ov['ExactMatch']:.4f} | "
                    f"{ov['GoldCov']:.4f} | {cur_f1:.4f} | {hist_f1:.4f} | "
                    f"{ov.get('avg_retrieval_s', 0.0):.2f} | {ov.get('avg_qa_s', 0.0):.2f} | {idx_s:.1f} |"
                )
                csv_rows.append({
                    "dataset": ds, "method": slug, "label": label, "status": status,
                    "current_F1": cur_f1, "historical_F1": hist_f1, "index_time_s": idx_s, **ov
                })
            print(line)
            rows_md.append(line)

    if args.out_md:
        Path(args.out_md).write_text("\n".join(rows_md) + "\n", encoding="utf-8")
    if args.out_csv and csv_rows:
        keys = sorted({k for r in csv_rows for k in r.keys()})
        with Path(args.out_csv).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(csv_rows)

    print("\nOVERALL STATUS:", "ALL_PASSED" if all_ok else "SOME_FAILED")
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
