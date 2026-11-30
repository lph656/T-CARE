# -*- coding: utf-8 -*-
"""Two-GPU driver for Bridge-Anchored Temporal Expansion.

Splits a deterministic question list into two shards, runs one copy of
run_anchored_expansion.py per GPU in parallel, streams each log to
outputs/anchored_expansion_gpu<i>.log, merges per-record reports and reports
overall + per-target metrics with a paired bootstrap CI for delta-F1.

Usage (server, project root):
  # full benchmark
  cd /hy-tmp/HippoRAG-main && HF_HOME=/hy-tmp/huggingface_cache \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -u reproduce/tcer2/run_dual_gpu.py \
  --all --output outputs/anchored_expansion_full.json --gpus 0,1 --batch-size 5
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reproduce"))
sys.path.insert(0, str(ROOT / "reproduce" / "tcer2"))

from run_anchored_expansion import pick_ids  # noqa: E402

TARGETS = ("population_chain", "alias_chain", "interaction_chain", "lab_chain", "program_chain")


def bootstrap_ci(values, rounds=2000, seed=0):
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(rounds):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return round(means[int(0.025 * rounds)], 4), round(means[int(0.975 * rounds) - 1], 4)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="synthetic_chain_temporal_v5_200_final")
    ap.add_argument("--index-dir", default="outputs/qwen14b_hipporag_v5_final_synthetic_chain_temporal_v5_200_final")
    ap.add_argument("--baseline-results", default="outputs/qwen14b_hipporag_v5_temporal_prompt_detailed.json")
    ap.add_argument("--tcer-results", default="outputs/tcer_v5_full.json")
    ap.add_argument("--output", required=True)
    ap.add_argument("--ids", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mode", choices=("tcer", "m1-expand"), default="tcer")
    ap.add_argument("--scope", choices=("on", "off"), default="on")
    ap.add_argument("--label-policy", choices=("newest", "oldest"), default="newest")
    ap.add_argument("--pin", choices=("both", "bridge", "label", "none"), default="both")
    ap.add_argument("--anchor", choices=("bridge", "question-drug"), default="bridge")
    ap.add_argument("--no-expansion", action="store_true")
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--batch-size", type=int, default=5)
    ap.add_argument("--llm-name", default="Transformers/Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--embedding-name", default="Transformers/BAAI/bge-m3")
    args = ap.parse_args()

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if len(gpus) != 2:
        raise SystemExit("--gpus must name exactly two devices, e.g. 0,1")

    tcer = json.loads((ROOT / args.tcer_results).read_text(encoding="utf-8"))
    if args.ids:
        ids = [x.strip() for x in args.ids.split(",") if x.strip()]
    elif args.all:
        ids = [row["id"] for row in tcer["records"]]
    else:
        ids = pick_ids(tcer, args.n, args.seed)
    print(f"questions: {len(ids)}", flush=True)

    shards = [ids[0::2], ids[1::2]]
    runner = ROOT / "reproduce/tcer2/run_anchored_expansion.py"
    procs, logs = [], []
    started = time.time()
    for i, gpu in enumerate(gpus):
        out = ROOT / f"{args.output}.gpu{i}.json"
        log_path = ROOT / f"outputs/anchored_expansion_gpu{i}.log"
        log = open(log_path, "w", encoding="utf-8")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
        cmd = [
            sys.executable, "-u", str(runner),
            "--dataset", args.dataset, "--index-dir", args.index_dir,
            "--baseline-results", args.baseline_results, "--tcer-results", args.tcer_results,
            "--output", str(out), "--ids", ",".join(shards[i]),
            "--batch-size", str(args.batch_size), "--llm-name", args.llm_name,
            "--embedding-name", args.embedding_name,
            "--mode", args.mode, "--scope", args.scope, "--label-policy", args.label_policy,
            "--pin", args.pin, "--anchor", args.anchor,
        ]
        if args.no_expansion:
            cmd.append("--no-expansion")
        print(f"[gpu {gpu}] {len(shards[i])} questions -> {out}", flush=True)
        procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT)))
        logs.append((log, log_path))

    codes = [p.wait() for p in procs]
    for log, _ in logs:
        log.close()
    elapsed = time.time() - started
    if any(c != 0 for c in codes):
        for i, (_, lp) in enumerate(logs):
            tail = "".join(lp.read_text(encoding="utf-8", errors="ignore").splitlines(keepends=True)[-15:])
            print(f"--- gpu{i} log tail ---\n{tail}", flush=True)
        raise SystemExit(f"shard failures: {codes}")

    merged, reasons = [], {}
    for i in range(2):
        rep = json.loads((ROOT / f"{args.output}.gpu{i}.json").read_text(encoding="utf-8"))
        merged.extend(rep["records"])
        for k, v in rep.get("expansion_reasons", {}).items():
            reasons[k] = reasons.get(k, 0) + v
    merged.sort(key=lambda r: r["id"])

    def agg(rows):
        n = len(rows)
        return {
            "n": n,
            "baseline_F1": round(sum(r["baseline_score"]["F1"] for r in rows) / n, 4),
            "expanded_F1": round(sum(r["expanded_score"]["F1"] for r in rows) / n, 4),
            "delta_F1": round(sum(r["expanded_score"]["F1"] - r["baseline_score"]["F1"] for r in rows) / n, 4),
            "baseline_slots": round(sum(all(r["baseline_slots"].values()) for r in rows) / n, 4),
            "expanded_slots": round(sum(all(r["expanded_slots"].values()) for r in rows) / n, 4),
            "baseline_label_recall": round(sum(
                f"synthetic:chain:v5:event:{r['id'].split(':')[4]}:v3" in r["baseline_selected_ids"] for r in rows) / n, 4),
            "expanded_label_recall": round(sum(
                f"synthetic:chain:v5:event:{r['id'].split(':')[4]}:v3" in r["expanded_selected_ids"] for r in rows) / n, 4),
            "expanded_count": sum(r["expansion"]["expanded"] for r in rows),
        }

    report = {
        "method": "T-CER + Bridge-Anchored Temporal Expansion",
        "mode": args.mode, "scope": args.scope, "label_policy": args.label_policy,
        "pin": args.pin, "anchor": args.anchor,
        "selection_uses_gold": False,
        "design": {"stage": "recall expansion", "temporal_operator": True, "context_budget": 5},
        "n": len(merged), "gpus": gpus, "wall_seconds": round(elapsed, 1),
        "overall": agg(merged),
        "by_target": {t: agg([r for r in merged if r["target"] == t]) for t in TARGETS},
        "delta_F1_CI95": bootstrap_ci([r["expanded_score"]["F1"] - r["baseline_score"]["F1"] for r in merged]),
        "expansion_reasons": reasons,
        "records": merged,
    }
    (ROOT / args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("ANCHORED_EXPANSION_DUAL_OK=true", flush=True)
    print(json.dumps({k: report[k] for k in ("n", "mode", "scope", "label_policy", "pin", "anchor",
                                             "overall", "by_target", "delta_F1_CI95",
                                             "expansion_reasons", "wall_seconds")},
                     ensure_ascii=False, indent=2), flush=True)
    print(f"Output: {ROOT / args.output}", flush=True)


if __name__ == "__main__":
    main()
