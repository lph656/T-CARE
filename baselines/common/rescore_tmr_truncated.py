#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Re-run QA generation ONLY (reusing frozen selected_document_ids) for TMR records
that were affected by the old max_input_tokens=8192 right-truncation setting.

Zero re-indexing and zero re-retrieval: preserves every method's exact retrieved
documents and retrieval_time_s, re-answers only records whose 5-doc prompt exceeded
22,000 chars or whose raw_response lacked 'Answer:', then recomputes exact official
F1 / EM / GoldCov / by_intent summaries atomically. Fully resumable via rec['rescored_32k'].
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import sys
from pathlib import Path

COMMON_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(COMMON_DIR))

from ch4_eval_harness import (  # noqa: E402
    LocalOpenAIClient,
    compute_em,
    compute_f1,
    load_benchmark,
    save_experiment_output,
)


def rescore_file(
    json_path: Path,
    client: LocalOpenAIClient,
    by_id: dict[str, str],
    char_threshold: int,
    workers: int = 3,
) -> None:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    records = data.get("records", [])
    if not records:
        print(f"[Rescore] SKIP empty {json_path.name}", flush=True)
        return

    old_f1 = data.get("summary", {}).get("overall", {}).get("F1", 0.0)
    to_fix = []
    for idx, rec in enumerate(records):
        if rec.get("rescored_32k"):
            continue
        docs = [by_id[did] for did in rec.get("selected_document_ids", []) if did in by_id]
        prompt_chars = sum(len(d) for d in docs)
        missing_ans = "answer:" not in str(rec.get("raw_response", "")).lower()
        if missing_ans or prompt_chars >= char_threshold:
            to_fix.append((idx, docs))

    print(
        f"[Rescore] {json_path.name}: {len(to_fix)}/{len(records)} records need 32k QA re-eval "
        f"(old F1={old_f1*100:.2f}%, workers={workers})",
        flush=True,
    )
    if not to_fix:
        return

    def _run_one(item):
        idx, docs = item
        rec = records[idx]
        pred, raw, qa_s = client.answer_qa("tmr", rec["question"], docs, max_tokens=256)
        return idx, pred, raw, qa_s

    def _apply_and_maybe_save(done_cnt: int, idx: int, pred: str, raw: str, qa_s: float) -> None:
        rec = records[idx]
        rec["prediction"] = pred
        rec["raw_response"] = raw
        rec["ExactMatch"] = compute_em(rec.get("gold_answers", []), pred)
        rec["F1"] = compute_f1(rec.get("gold_answers", []), pred)
        rec["qa_time_s"] = round(qa_s, 4)
        rec["total_time_s"] = round(float(rec.get("retrieval_time_s", 0.0)) + qa_s, 4)
        rec["rescored_32k"] = True
        if done_cnt % 25 == 0 or done_cnt == len(to_fix):
            cfg = dict(data.get("config", {}))
            cfg["tmr_32k_rescored"] = True
            out = save_experiment_output(
                json_path,
                data.get("method", json_path.stem),
                "tmr",
                data.get("dataset_name", "rmt_v1"),
                records,
                cfg,
                index_time_s=float(data.get("index_time_s", 0.0)),
            )
            cur_f1 = out.get("summary", {}).get("overall", {}).get("F1", 0.0)
            print(
                f"  [{json_path.name}] {done_cnt}/{len(to_fix)} | cur F1={cur_f1*100:.2f}%",
                flush=True,
            )

    if workers <= 1:
        for k, item in enumerate(to_fix, 1):
            idx, pred, raw, qa_s = _run_one(item)
            _apply_and_maybe_save(k, idx, pred, raw, qa_s)
    else:
        done_cnt = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_one, item) for item in to_fix]
            for fut in as_completed(futs):
                idx, pred, raw, qa_s = fut.result()
                done_cnt += 1
                _apply_and_maybe_save(done_cnt, idx, pred, raw, qa_s)


def main() -> None:
    ap = argparse.ArgumentParser(description="Re-evaluate truncated TMR QA records at 32k context")
    ap.add_argument("--results-dir", default=str(Path(__file__).resolve().parents[1] / "results_full"))
    ap.add_argument("--base-url", default="http://127.0.0.1:8010/v1")
    ap.add_argument("--files", nargs="*", default=None, help="Optional specific *_tmr.json filenames")
    ap.add_argument("--char-threshold", type=int, default=22000)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    bench = load_benchmark("tmr")
    by_id = {c["document_id"]: c["full_text"] for c in bench["corpus"]}
    client = LocalOpenAIClient(base_url=args.base_url)

    res_dir = Path(args.results_dir)
    targets = [res_dir / fn for fn in args.files] if args.files else sorted(res_dir.glob("*_tmr.json"))
    for p in targets:
        if p.is_file():
            rescore_file(p, client, by_id, args.char_threshold, workers=args.workers)


if __name__ == "__main__":
    main()
