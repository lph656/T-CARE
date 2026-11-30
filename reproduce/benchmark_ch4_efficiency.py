# -*- coding: utf-8 -*-
"""Measure the additional selection cost of TCER and TEA on TMM.

This benchmark deliberately measures retrieval-plus-selection and selection
only.  It does not call the generation model, because TCER and TEA are
post-retrieval evidence operations and introduce no additional online LLM call.
The output records wall time, per-question latency, process RSS and GPU peak
memory under one hardware configuration.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reproduce"))
sys.path.insert(0, str(ROOT / "reproduce" / "tcer2"))

from run_tcer_v5_full import document, make_config, route_context  # noqa: E402
from anchored_expansion import expand_candidates, scope_anchor  # noqa: E402


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def memory_snapshot():
    rss_mb = None
    try:
        import psutil
        rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:
        pass
    gpu_allocated_mb = None
    gpu_reserved_mb = None
    try:
        import torch
        if torch.cuda.is_available():
            gpu_allocated_mb = torch.cuda.memory_allocated() / (1024 * 1024)
            gpu_reserved_mb = torch.cuda.memory_reserved() / (1024 * 1024)
    except Exception:
        pass
    return {
        "rss_mb": round(rss_mb, 2) if rss_mb is not None else None,
        "gpu_allocated_mb": round(gpu_allocated_mb, 2) if gpu_allocated_mb is not None else None,
        "gpu_reserved_mb": round(gpu_reserved_mb, 2) if gpu_reserved_mb is not None else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="synthetic_chain_temporal_v5_200_final")
    ap.add_argument("--index-dir", default="outputs/qwen14b_hipporag_v5_final_synthetic_chain_temporal_v5_200_final")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--candidate-budgets", default="50,100,200")
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--output", required=True)
    ap.add_argument("--llm-name", default="Transformers/Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--embedding-name", default="Transformers/BAAI/bge-m3")
    ap.add_argument("--linking-top-k", type=int, default=5)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    output = ROOT / args.output
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    budgets = sorted({int(value) for value in args.candidate_budgets.split(",") if value.strip()})
    if not budgets or min(budgets) <= 0 or max(budgets) > 200:
        raise ValueError("candidate budgets must be integers in 1..200")

    dataset_root = ROOT / "reproduce" / "dataset"
    samples = json.loads((dataset_root / f"{args.dataset}.json").read_text(encoding="utf-8"))[:args.limit]
    corpus = json.loads((dataset_root / f"{args.dataset}_corpus.json").read_text(encoding="utf-8"))
    by_id = {row.get("document_id", row.get("id")): document(row) for row in corpus}
    doc_to_id = {doc: doc_id for doc_id, doc in by_id.items()}
    manifest = json.loads(
        (dataset_root / "synthetic_chain_temporal_v5_200_final" / "synthetic_chain_temporal_v5_manifest.json").read_text(encoding="utf-8")
    )
    known_drugs = {entry["spec"]["drug"] for entry in manifest}

    if args.dry_run:
        print(json.dumps({"dataset": args.dataset, "limit": len(samples), "candidate_budgets": budgets, "qa_measured": False}, ensure_ascii=False, indent=2))
        return

    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.setdefault(name, "1")
    os.environ.setdefault("HF_HOME", "/hy-tmp/huggingface_cache")
    from src.hipporag.HippoRAG import HippoRAG

    config = make_config(args, ROOT / args.index_dir)
    memory_before = memory_snapshot()
    with HippoRAG(global_config=config) as rag:
        warmup = samples[: min(2, len(samples))]
        if warmup:
            rag.retrieve([sample["question"] for sample in warmup], num_to_retrieve=max(budgets))
        retrieval_start = time.perf_counter()
        solutions = rag.retrieve([sample["question"] for sample in samples], num_to_retrieve=max(budgets))
        retrieval_seconds = time.perf_counter() - retrieval_start
        retrieval_memory = memory_snapshot()

        measurements = []
        for budget in budgets:
            candidate_sets = [solution.docs[:budget] for solution in solutions]

            tcer_latencies = []
            tcer_start = time.perf_counter()
            for sample, candidates in zip(samples, candidate_sets):
                route_start = time.perf_counter()
                route_context(sample["question"], sample["metadata"]["target"], candidates, known_drugs)
                tcer_latencies.append((time.perf_counter() - route_start) * 1000)
            tcer_seconds = time.perf_counter() - tcer_start
            tcer_memory = memory_snapshot()

            tea_latencies = []
            tea_start = time.perf_counter()
            for sample, candidates in zip(samples, candidate_sets):
                route_start = time.perf_counter()
                target = sample["metadata"]["target"]
                scoped, scope = scope_anchor(sample["question"], target, candidates, by_id, doc_to_id, known_drugs)
                routing0 = route_context(sample["question"], target, scoped, known_drugs)
                drug = (routing0[1].get("resolved") or {}).get("drug")
                expanded, _ = expand_candidates(scoped, drug, corpus, by_id, doc_to_id, scope=scope, policy="newest")
                route_context(sample["question"], target, expanded, known_drugs)
                tea_latencies.append((time.perf_counter() - route_start) * 1000)
            tea_seconds = time.perf_counter() - tea_start
            tea_memory = memory_snapshot()

            measurements.append({
                "candidate_budget": budget,
                "context_budget": 5,
                "n": len(samples),
                "retrieval_total_seconds": round(retrieval_seconds, 4),
                "retrieval_avg_ms": round(retrieval_seconds * 1000 / len(samples), 4),
                "tcer_route_total_seconds": round(tcer_seconds, 4),
                "tcer_route_avg_ms": round(statistics.mean(tcer_latencies), 4),
                "tcer_route_p95_ms": round(percentile(tcer_latencies, 0.95), 4),
                "tea_tcer_route_total_seconds": round(tea_seconds, 4),
                "tea_tcer_route_avg_ms": round(statistics.mean(tea_latencies), 4),
                "tea_tcer_route_p95_ms": round(percentile(tea_latencies, 0.95), 4),
                "memory_before": memory_before,
                "memory_after_retrieval": retrieval_memory,
                "memory_after_tcer": tcer_memory,
                "memory_after_tea_tcer": tea_memory,
            })

    payload = {
        "experiment": "ch4_selection_efficiency",
        "dataset": args.dataset,
        "n": len(samples),
        "candidate_budgets": budgets,
        "context_budget": 5,
        "qa_measured": False,
        "selection_uses_gold": False,
        "notes": "Measures retrieval and post-retrieval selection only. No additional online LLM call is made by TCER or TEA.",
        "config": vars(args),
        "measurements": measurements,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
