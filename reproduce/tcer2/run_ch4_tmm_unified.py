from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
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
    known_drug_in_question,
)
from anchored_expansion import expand_candidates, scope_anchor  # noqa: E402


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


def summarize_generated(records: list[dict], config: object) -> dict:
    gold_answers = [row["gold_answers"] for row in records]
    predictions = [row["prediction"] for row in records]
    scores = metrics(gold_answers, predictions, config)
    return {
        "n": len(records),
        "ExactMatch": scores["ExactMatch"],
        "F1": scores["F1"],
        "SlotAcc": round(sum(all(row["slot_hits"].values()) for row in records) / len(records), 4),
        "LabelRecall": round(sum(row["label_recall"] for row in records) / len(records), 4),
        "GoldCov": round(sum(set(row["gold_document_ids"]) <= set(row["selected_document_ids"]) for row in records) / len(records), 4),
    }


def build_cached_arm(arm: str, baseline: dict, tcer: dict, doc_to_id: dict[str, str]) -> dict:
    source = baseline["records"] if arm == "M1" else tcer["records"]
    records = []
    for row in source:
        if arm == "M1":
            selected = [doc_to_id[doc] for doc in row["retrieved_docs"]]
            gold_document_ids = [doc_to_id[doc] for doc in row["gold_docs"]]
            prediction = row["predicted_answer"]
        else:
            selected = row.get("original_document_ids") or row.get("selected_document_ids")
            gold_document_ids = row["gold_document_ids"]
            prediction = row.get("baseline_prediction") or row.get("prediction")
        records.append({
            "id": row["id"],
            "target": row["target"],
            "question": row["question"],
            "gold_answers": row["gold_answers"],
            "gold_document_ids": gold_document_ids,
            "selected_document_ids": selected,
            "prediction": prediction,
            "slot_hits": {},
            "label_recall": label_recall(selected, row["metadata"]["event_id"]),
            "selection_uses_gold": False,
        })
    return {"records": records, "saved_source": True}


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified TMM evaluation for Chapter 4")
    parser.add_argument("--arm", choices=("M1", "TCER", "TEA", "TCER+TEA"), required=True)
    parser.add_argument("--dataset", default="synthetic_chain_temporal_v5_200_final")
    parser.add_argument("--index-dir", default="outputs/qwen14b_hipporag_v5_final_synthetic_chain_temporal_v5_200_final")
    parser.add_argument("--baseline-results", default="outputs/qwen14b_hipporag_v5_temporal_prompt_detailed.json")
    parser.add_argument("--tcer-results", default="outputs/tcer_v5_full.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--scope", choices=("on", "off"), default="on")
    parser.add_argument("--label-policy", choices=("newest", "oldest"), default="newest")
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
    baseline = json.loads((ROOT / args.baseline_results).read_text(encoding="utf-8"))
    tcer = json.loads((ROOT / args.tcer_results).read_text(encoding="utf-8"))

    if args.arm in ("M1", "TCER"):
        cached = build_cached_arm(args.arm, baseline, tcer, doc_to_id)
        # Cached records intentionally retain the saved predictions. Slot-level
        # metrics are supplied by the original detailed outputs when available.
        payload = {
            "method": args.arm,
            "dataset": args.dataset,
            "selection_uses_gold": False,
            "answer_generation": "cached_saved_output",
            "config": vars(args),
            "records": cached["records"],
            "summary": (baseline.get("overall_qa") if args.arm == "M1" else tcer.get("summary", {}).get("all")),
            "note": "Use the saved formal output. Do not compare this arm to a regenerated answer on the same context.",
        }
        atomic_write(output, payload)
        print(json.dumps({"arm": args.arm, "output": str(output), "records": len(cached["records"])}, ensure_ascii=False))
        return

    manifest_path = dataset_root / "synthetic_chain_temporal_v5_200_final" / "synthetic_chain_temporal_v5_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    spec_by_event = {entry["spec"]["event_id"]: entry["spec"] for entry in manifest}
    known_drugs = {drug for drug, _ in map(label_metadata, by_id.values()) if drug}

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
    from src.hipporag.utils.misc_utils import QuerySolution
    from src.hipporag.utils.eval_utils import normalize_answer

    config = make_config(args, ROOT / args.index_dir)
    records = []
    with HippoRAG(global_config=config) as rag:
        for start in range(0, len(samples), args.batch_size):
            batch = samples[start:start + args.batch_size]
            solutions = rag.retrieve([sample["question"] for sample in batch], num_to_retrieve=200)
            for sample, solution in zip(batch, solutions):
                candidates = solution.docs
                if len(candidates) != 200 or any(doc not in doc_to_id for doc in candidates):
                    raise RuntimeError(f"Expected 200 known candidates for {sample['id']}")
                target = sample["metadata"]["target"]
                scope = None
                scoped = candidates
                if args.scope == "on":
                    scoped, scope = scope_anchor(sample["question"], target, candidates, by_id, doc_to_id, known_drugs)
                routing0 = route_context(sample["question"], target, scoped, known_drugs)
                drug = (routing0[1].get("resolved") or {}).get("drug")
                expansion_input = scoped if args.arm == "TCER+TEA" else candidates
                expanded, expansion = expand_candidates(
                    expansion_input, drug, corpus, by_id, doc_to_id, scope=scope, policy=args.label_policy,
                )
                if args.arm == "TCER+TEA":
                    selected, routing = route_context(sample["question"], target, expanded, known_drugs)
                else:
                    selected = expanded[:5]
                    routing = {"target": target, "selection_uses_gold": False, "route": target}
                records.append({
                    "id": sample["id"],
                    "target": target,
                    "question": sample["question"],
                    "gold_answers": sample["answer"] if isinstance(sample["answer"], list) else [sample["answer"]],
                    "gold_document_ids": [p["document_id"] for p in sample["paragraphs"] if p.get("is_supporting")],
                    "candidate_document_ids": [doc_to_id[d] for d in candidates],
                    "selected_document_ids": [doc_to_id[d] for d in selected],
                    "expansion": expansion,
                    "routing": routing,
                    "selection_uses_gold": False,
                })

        pending = records
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start:start + args.batch_size]
            solutions = [QuerySolution(question=row["question"], docs=[by_id[doc_id] for doc_id in row["selected_document_ids"]]) for row in batch]
            answered, raws, metas = rag.qa(solutions)
            for row, solution, raw, meta in zip(batch, answered, raws, metas):
                row["prediction"] = solution.answer
                row["raw_response"] = raw
                row["response_metadata"] = meta
            print(f"Answered {min(start + len(batch), len(pending))}/{len(pending)}", flush=True)

    for row in records:
        spec = spec_by_event[samples[[s["id"] for s in samples].index(row["id"])]["metadata"]["event_id"]]
        slots = slots_for(samples[[s["id"] for s in samples].index(row["id"])]["metadata"]["target"], spec)
        row["slot_hits"] = slot_hits(row["prediction"], slots, normalize_answer)
        row["label_recall"] = label_recall(row["selected_document_ids"], spec["event_id"])

    payload = {
        "method": args.arm,
        "dataset": args.dataset,
        "selection_uses_gold": False,
        "answer_generation": "fresh_unified_rag_qa",
        "config": vars(args),
        "summary": summarize_generated(records, config),
        "records": records,
    }
    atomic_write(output, payload)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
