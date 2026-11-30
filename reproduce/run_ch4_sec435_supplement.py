#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chapter 4 Section 4.3.5 supplementary benchmark on TMM:
  1. Context budget sensitivity curve: B in {3, 5, 8} for HippoRAG 2 (M1) vs TCER+TEA
  2. Complete end-to-end per-query latency breakdown:
     - retrieval_ms (HippoRAG 2 PPR top-200)
     - routing_ms (Scope + TEA + TCER)
     - qa_ms (Qwen2.5-14B-Instruct generation)
     - total_ms (end-to-end)

Single-GPU, offline, reuses existing HippoRAG 2 TMM index.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reproduce"))
sys.path.insert(0, str(ROOT / "reproduce" / "tcer2"))

from run_tcer_v5_full import (  # noqa: E402
    atomic_write,
    document,
    label_metadata,
    make_config,
    metrics,
    route_context,
)
from anchored_expansion import expand_candidates, scope_anchor  # noqa: E402
from run_ch4_tmm_unified import label_recall, slot_hits, slots_for  # noqa: E402


def stratified_subset(samples: list[dict], limit: int) -> list[dict]:
    if not limit or limit >= len(samples):
        return samples
    by_t: dict[str, list[dict]] = {}
    for s in samples:
        by_t.setdefault(s["metadata"]["target"], []).append(s)
    out = []
    pos = 0
    targets = sorted(by_t.keys())
    while len(out) < limit:
        progressed = False
        for t in targets:
            if pos < len(by_t[t]) and len(out) < limit:
                out.append(by_t[t][pos])
                progressed = True
        if not progressed:
            break
        pos += 1
    return out


def select_with_budget(
    arm: str,
    budget: int,
    question: str,
    target: str,
    candidates: list[str],
    corpus: list[dict],
    by_id: dict[str, str],
    doc_to_id: dict[str, str],
    known_drugs: set[str],
) -> tuple[list[str], float]:
    t0 = time.perf_counter()
    if arm == "M1":
        selected = candidates[:budget]
        return selected, (time.perf_counter() - t0) * 1000.0

    scoped, scope = scope_anchor(question, target, candidates, by_id, doc_to_id, known_drugs)
    routing0 = route_context(question, target, scoped, known_drugs)
    drug = (routing0[1].get("resolved") or {}).get("drug")
    expanded, _ = expand_candidates(
        scoped, drug, corpus, by_id, doc_to_id, scope=scope, policy="newest"
    )
    routed5, _ = route_context(question, target, expanded, known_drugs)
    if budget <= len(routed5):
        selected = routed5[:budget]
    else:
        selected = list(routed5)
        for d in expanded:
            if len(selected) >= budget:
                break
            if d not in selected:
                selected.append(d)
    return selected[:budget], (time.perf_counter() - t0) * 1000.0


def main() -> None:
    ap = argparse.ArgumentParser(description="Ch4 4.3.5 B=3/5/8 & End-to-End Latency Supplement")
    ap.add_argument("--dataset", default="synthetic_chain_temporal_v5_200_final")
    ap.add_argument("--index-dir", default="outputs/qwen14b_hipporag_v5_final_synthetic_chain_temporal_v5_200_final")
    ap.add_argument("--budgets", default="3,5,8")
    ap.add_argument("--arms", default="M1,TCER+TEA")
    ap.add_argument("--limit", type=int, default=200, help="0=all 1000; 200=stratified 40/type")
    ap.add_argument("--output", default="outputs/ch4_sec435_budget_latency.json")
    ap.add_argument("--llm-name", default="Transformers/Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--embedding-name", default="Transformers/BAAI/bge-m3")
    ap.add_argument("--linking-top-k", type=int, default=5)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    budgets = [int(x.strip()) for x in args.budgets.split(",") if x.strip()]
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]

    ds_root = ROOT / "reproduce" / "dataset"
    samples = json.loads((ds_root / f"{args.dataset}.json").read_text(encoding="utf-8"))
    samples = stratified_subset(samples, args.limit)
    corpus = json.loads((ds_root / f"{args.dataset}_corpus.json").read_text(encoding="utf-8"))
    by_id = {row.get("document_id", row.get("id")): document(row) for row in corpus}
    doc_to_id = {doc: did for did, doc in by_id.items()}
    manifest = json.loads(
        (ds_root / "synthetic_chain_temporal_v5_200_final" / "synthetic_chain_temporal_v5_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    spec_by_event = {entry["spec"]["event_id"]: entry["spec"] for entry in manifest}
    known_drugs = {drug for drug, _ in map(label_metadata, by_id.values()) if drug}

    if args.dry_run:
        print(json.dumps({
            "samples": len(samples),
            "budgets": budgets,
            "arms": arms,
            "output": str(ROOT / args.output),
        }, ensure_ascii=False))
        return

    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.setdefault(k, "1")
    os.environ.setdefault("HF_HOME", "/hy-tmp/huggingface_cache")

    from src.hipporag.HippoRAG import HippoRAG  # noqa: E402
    from src.hipporag.utils.eval_utils import normalize_answer  # noqa: E402
    from src.hipporag.utils.misc_utils import QuerySolution  # noqa: E402

    config = make_config(args, ROOT / args.index_dir)
    config.qa_top_k = max(budgets)

    results_table: dict[str, dict] = {}
    with HippoRAG(global_config=config) as rag:
        # Measure single-query retrieval latency accurately
        cached_candidates = []
        retrieval_ms_list = []
        for idx, sample in enumerate(samples, start=1):
            t0 = time.perf_counter()
            sol = rag.retrieve([sample["question"]], num_to_retrieve=200)[0]
            ret_ms = (time.perf_counter() - t0) * 1000.0
            cached_candidates.append(sol.docs)
            retrieval_ms_list.append(ret_ms)
            if idx % 50 == 0 or idx == len(samples):
                print(f"[4.3.5] Retrieved {idx}/{len(samples)} (avg {sum(retrieval_ms_list)/len(retrieval_ms_list):.1f} ms/q)", flush=True)

        for arm in arms:
            for b in budgets:
                key = f"{arm}_B{b}"
                config.qa_top_k = b
                rag.global_config.qa_top_k = b
                rows = []
                for idx, (sample, cands, ret_ms) in enumerate(zip(samples, cached_candidates, retrieval_ms_list), start=1):
                    target = sample["metadata"]["target"]
                    event_id = sample["metadata"]["event_id"]
                    sel_docs, route_ms = select_with_budget(
                        arm, b, sample["question"], target, cands, corpus, by_id, doc_to_id, known_drugs
                    )
                    sel_ids = [doc_to_id[d] for d in sel_docs]
                    t_qa = time.perf_counter()
                    answered, _, _ = rag.qa([QuerySolution(question=sample["question"], docs=sel_docs)])
                    qa_ms = (time.perf_counter() - t_qa) * 1000.0
                    pred = answered[0].answer
                    slots = slots_for(target, spec_by_event[event_id])
                    gold_ids = [p["document_id"] for p in sample["paragraphs"] if p.get("is_supporting")]
                    rows.append({
                        "id": sample["id"],
                        "target": target,
                        "gold_answers": sample["answer"] if isinstance(sample["answer"], list) else [sample["answer"]],
                        "prediction": pred,
                        "gold_document_ids": gold_ids,
                        "selected_document_ids": sel_ids,
                        "slot_hits": slot_hits(pred, slots, normalize_answer),
                        "label_recall": label_recall(sel_ids, event_id),
                        "gold_cov": set(gold_ids) <= set(sel_ids),
                        "retrieval_ms": round(ret_ms, 2),
                        "routing_ms": round(route_ms, 2),
                        "qa_ms": round(qa_ms, 2),
                        "total_ms": round(ret_ms + route_ms + qa_ms, 2),
                    })
                    if idx % 50 == 0 or idx == len(samples):
                        print(f"[4.3.5/{key}] {idx}/{len(samples)}", flush=True)

                sc = metrics([r["gold_answers"] for r in rows], [r["prediction"] for r in rows], config)
                n = len(rows)
                results_table[key] = {
                    "arm": arm,
                    "budget": b,
                    "n": n,
                    "ExactMatch": sc["ExactMatch"],
                    "F1": sc["F1"],
                    "SlotAcc": round(sum(all(r["slot_hits"].values()) for r in rows) / n, 4),
                    "LabelRecall": round(sum(r["label_recall"] for r in rows) / n, 4),
                    "GoldCov": round(sum(r["gold_cov"] for r in rows) / n, 4),
                    "avg_retrieval_ms": round(sum(r["retrieval_ms"] for r in rows) / n, 2),
                    "avg_routing_ms": round(sum(r["routing_ms"] for r in rows) / n, 2),
                    "avg_qa_ms": round(sum(r["qa_ms"] for r in rows) / n, 2),
                    "avg_total_ms": round(sum(r["total_ms"] for r in rows) / n, 2),
                    "records": rows,
                }
                atomic_write(ROOT / args.output, {"config": vars(args), "results": results_table})

    summary = {k: {mk: mv for mk, mv in v.items() if mk != "records"} for k, v in results_table.items()}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
