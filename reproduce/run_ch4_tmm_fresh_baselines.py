# -*- coding: utf-8 -*-
"""Fresh-answer TMM baselines for Chapter 4.

The historical formal M1/TCER files keep saved answers, while the TEA and
TCER+TEA arms regenerate answers.  This runner evaluates M1 and TCER through
the same retrieval-and-generation path as the new arms so that the four main
methods can be compared under one answer-generation protocol.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reproduce"))
sys.path.insert(0, str(ROOT / "reproduce" / "tcer2"))

from run_tcer_v5_full import (  # noqa: E402
    atomic_write,
    document,
    make_config,
    metrics,
    route_context,
)


def slots_for(target: str, spec: dict) -> dict:
    facts = spec["facts"]["v3"]
    return {
        "population_chain": {"drug": spec["drug"], "indication": facts["indication"], "monitoring": facts["routine_monitoring"]},
        "alias_chain": {"drug": spec["drug"], "dose": facts["dose"]},
        "interaction_chain": {"class": spec["interaction_class"], "action": facts["interaction_action"]},
        "lab_chain": {"category": spec["risk_category"], "monitoring": facts["high_risk_monitoring"]},
        "program_chain": {"drug": spec["drug"], "indication": facts["indication"], "monitoring": facts["routine_monitoring"]},
    }[target]


def slot_hits(prediction: str, slots: dict, normalize) -> dict:
    text = normalize(prediction)
    return {name: normalize(value) in text for name, value in slots.items()}


def label_recall(document_ids: list[str], event_id: str) -> bool:
    return f"{event_id}:v3" in document_ids


def summarize(records: list[dict], config: object) -> dict:
    scores = metrics(
        [row["gold_answers"] for row in records],
        [row["prediction"] for row in records],
        config,
    )
    return {
        "n": len(records),
        "ExactMatch": scores["ExactMatch"],
        "F1": scores["F1"],
        "SlotAcc": round(sum(all(row["slot_hits"].values()) for row in records) / len(records), 4),
        "LabelRecall": round(sum(row["label_recall"] for row in records) / len(records), 4),
        "GoldCov": round(sum(set(row["gold_document_ids"]) <= set(row["selected_document_ids"]) for row in records) / len(records), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("M1-fresh", "TCER-fresh"), required=True)
    parser.add_argument("--dataset", default="synthetic_chain_temporal_v5_200_final")
    parser.add_argument("--index-dir", default="outputs/qwen14b_hipporag_v5_final_synthetic_chain_temporal_v5_200_final")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--llm-name", default="Transformers/Qwen/Qwen2.5-14B-Instruct")
    parser.add_argument("--embedding-name", default="Transformers/BAAI/bge-m3")
    parser.add_argument("--linking-top-k", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    output = ROOT / args.output
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")

    dataset_root = ROOT / "reproduce" / "dataset"
    samples = json.loads((dataset_root / f"{args.dataset}.json").read_text(encoding="utf-8"))
    corpus = json.loads((dataset_root / f"{args.dataset}_corpus.json").read_text(encoding="utf-8"))
    by_id = {row.get("document_id", row.get("id")): document(row) for row in corpus}
    doc_to_id = {doc: doc_id for doc_id, doc in by_id.items()}
    manifest = json.loads(
        (dataset_root / "synthetic_chain_temporal_v5_200_final" / "synthetic_chain_temporal_v5_manifest.json").read_text(encoding="utf-8")
    )
    spec_by_event = {entry["spec"]["event_id"]: entry["spec"] for entry in manifest}
    known_drugs = {spec["drug"] for spec in spec_by_event.values()}

    if args.dry_run:
        print(json.dumps({
            "arm": args.arm,
            "dataset": args.dataset,
            "sample_count": len(samples),
            "candidate_budget": 200,
            "context_budget": 5,
            "selection_uses_gold": False,
            "answer_generation": "fresh_unified_rag_qa",
        }, ensure_ascii=False, indent=2))
        return

    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.setdefault(name, "1")
    os.environ.setdefault("HF_HOME", "/hy-tmp/huggingface_cache")
    from src.hipporag.HippoRAG import HippoRAG
    from src.hipporag.utils.eval_utils import normalize_answer
    from src.hipporag.utils.misc_utils import QuerySolution

    config = make_config(args, ROOT / args.index_dir)
    records = []
    sample_by_id = {sample["id"]: sample for sample in samples}

    with HippoRAG(global_config=config) as rag:
        for start in range(0, len(samples), args.batch_size):
            batch = samples[start:start + args.batch_size]
            solutions = rag.retrieve([sample["question"] for sample in batch], num_to_retrieve=200)
            for sample, solution in zip(batch, solutions):
                candidates = solution.docs
                if len(candidates) != 200 or any(doc not in doc_to_id for doc in candidates):
                    raise RuntimeError(f"Expected 200 known candidates for {sample['id']}")
                target = sample["metadata"]["target"]
                if args.arm == "M1-fresh":
                    selected = candidates[:5]
                    routing = {"target": target, "selection_uses_gold": False, "route": "top5"}
                else:
                    selected, routing = route_context(sample["question"], target, candidates, known_drugs)
                records.append({
                    "id": sample["id"],
                    "target": target,
                    "question": sample["question"],
                    "gold_answers": sample["answer"] if isinstance(sample["answer"], list) else [sample["answer"]],
                    "gold_document_ids": [p["document_id"] for p in sample["paragraphs"] if p.get("is_supporting")],
                    "candidate_document_ids": [doc_to_id[d] for d in candidates],
                    "selected_document_ids": [doc_to_id[d] for d in selected],
                    "routing": routing,
                    "selection_uses_gold": False,
                })

        for start in range(0, len(records), args.batch_size):
            batch = records[start:start + args.batch_size]
            solutions = [
                QuerySolution(question=row["question"], docs=[by_id[doc_id] for doc_id in row["selected_document_ids"]])
                for row in batch
            ]
            answered, raws, metas = rag.qa(solutions)
            for row, solution, raw, meta in zip(batch, answered, raws, metas):
                row["prediction"] = solution.answer
                row["raw_response"] = raw
                row["response_metadata"] = meta
            print(f"[{args.arm}] answered {min(start + len(batch), len(records))}/{len(records)}", flush=True)

    for row in records:
        sample = sample_by_id[row["id"]]
        spec = spec_by_event[sample["metadata"]["event_id"]]
        slots = slots_for(sample["metadata"]["target"], spec)
        row["slot_hits"] = slot_hits(row["prediction"], slots, normalize_answer)
        row["label_recall"] = label_recall(row["selected_document_ids"], spec["event_id"])

    payload = {
        "method": args.arm,
        "dataset": args.dataset,
        "selection_uses_gold": False,
        "answer_generation": "fresh_unified_rag_qa",
        "config": vars(args),
        "summary": summarize(records, config),
        "records": records,
    }
    atomic_write(output, payload)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
