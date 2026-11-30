# -*- coding: utf-8 -*-
"""Bridge-Anchored Temporal Expansion: 40-question / full-benchmark validation.

Modes
-----
``tcer``      baseline = saved T-CER prediction; expanded = T-CER routing on the
              expanded candidate list (default, the actual M2 method).
``m1-expand`` orthogonality control: baseline = saved HippoRAG (M1) prediction;
              expanded context = first five of the expanded candidates, with NO
              T-CER role routing.

Guards / ablations
------------------
``--scope on|off``         restrict anchored labels to the bridge document's event
``--label-policy newest``  temporal operator (default)
``--label-policy oldest``  ablation: pick the oldest label instead of the newest

Selection never reads gold evidence or answers.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reproduce"))
sys.path.insert(0, str(ROOT / "reproduce" / "tcer2"))

from run_tcer_v5_full import (  # noqa: E402
    document, label_metadata, route_context, make_config, atomic_write,
    compose_context, known_drug_in_question,
)
from anchored_expansion import expand_candidates, scope_anchor  # noqa: E402


def pick_ids(tcer: dict, n: int, seed: int) -> list[str]:
    fail = []
    for row in tcer["records"]:
        if row["target"] != "alias_chain":
            continue
        if f"{row['metadata']['event_id']}:v3" not in row["candidate_document_ids"]:
            fail.append(row["id"])
    random.seed(seed)
    return random.sample(fail, n)


def slots_for(target: str, spec: dict) -> dict:
    f = spec["facts"]["v3"]
    return {
        "population_chain": {"drug": spec["drug"], "indication": f["indication"], "monitoring": f["routine_monitoring"]},
        "alias_chain": {"drug": spec["drug"], "dose": f["dose"]},
        "interaction_chain": {"class": spec["interaction_class"], "action": f["interaction_action"]},
        "lab_chain": {"category": spec["risk_category"], "monitoring": f["high_risk_monitoring"]},
        "program_chain": {"drug": spec["drug"], "indication": f["indication"], "monitoring": f["routine_monitoring"]},
    }[target]


def slot_hits(pred: str, slots: dict, norm) -> dict:
    p = norm(pred)
    return {k: (norm(v) in p) for k, v in slots.items()}


def sample_scores(pred: str, golds: list[str], norm) -> dict:
    best_f1, best_em = 0.0, 0.0
    for g in golds:
        p, q = norm(pred).split(), norm(g).split()
        if p and q:
            same = sum((Counter(p) & Counter(q)).values())
            if same:
                pr, rc = same / len(p), same / len(q)
                best_f1 = max(best_f1, 2 * pr * rc / (pr + rc))
        best_em = max(best_em, float(norm(pred) == norm(g)))
    return {"F1": round(best_f1, 4), "EM": best_em}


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
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--mode", choices=("tcer", "m1-expand"), default="tcer")
    ap.add_argument("--scope", choices=("on", "off"), default="on")
    ap.add_argument("--label-policy", choices=("newest", "oldest"), default="newest")
    ap.add_argument("--pin", choices=("both", "bridge", "label", "none"), default="both",
                    help="A ablation: which T-CER evidence roles to pin")
    ap.add_argument("--anchor", choices=("bridge", "question-drug"), default="bridge",
                    help="B ablation: where the expansion drug comes from")
    ap.add_argument("--no-expansion", action="store_true",
                    help="A ablation: disable B (expansion) entirely")
    ap.add_argument("--llm-name", default="Transformers/Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--embedding-name", default="Transformers/BAAI/bge-m3")
    ap.add_argument("--linking-top-k", type=int, default=5)
    args = ap.parse_args()

    dataset_root = ROOT / "reproduce/dataset"
    samples = {s["id"]: s for s in json.loads((dataset_root / f"{args.dataset}.json").read_text(encoding="utf-8"))}
    corpus = json.loads((dataset_root / f"{args.dataset}_corpus.json").read_text(encoding="utf-8"))
    manifest = json.loads(
        (dataset_root / "synthetic_chain_temporal_v5_200_final" / "synthetic_chain_temporal_v5_manifest.json").read_text(encoding="utf-8")
    )
    spec_by_event = {e["spec"]["event_id"]: e["spec"] for e in manifest}
    baseline = json.loads((ROOT / args.baseline_results).read_text(encoding="utf-8"))
    tcer = json.loads((ROOT / args.tcer_results).read_text(encoding="utf-8"))
    baseline_by_id = {row["id"]: row for row in baseline["records"]}
    tcer_by_id = {row["id"]: row for row in tcer["records"]}

    if args.ids:
        ids = [x.strip() for x in args.ids.split(",") if x.strip()]
    elif args.all:
        ids = [row["id"] for row in tcer["records"]]
    else:
        ids = pick_ids(tcer, args.n, args.seed)
    ids = [i for i in ids if i in samples]
    gold_docs = {i: [document(p) for p in samples[i]["paragraphs"] if p.get("is_supporting")] for i in ids}
    gold_answers = {i: samples[i]["answer"] if isinstance(samples[i]["answer"], list) else [samples[i]["answer"]] for i in ids}

    by_id = {row["id"]: document(row) for row in corpus}
    doc_to_id = {doc: did for did, doc in by_id.items()}
    known_drugs = {drug for drug, _ in map(label_metadata, by_id.values()) if drug}

    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.setdefault(name, "1")
    os.environ.setdefault("HF_HOME", "/hy-tmp/huggingface_cache")
    from src.hipporag.HippoRAG import HippoRAG
    from src.hipporag.utils.misc_utils import QuerySolution
    from src.hipporag.utils.eval_utils import normalize_answer

    config = make_config(args, ROOT / args.index_dir)
    with HippoRAG(global_config=config) as rag:
        records = []
        for start in range(0, len(ids), args.batch_size):
            batch_ids = ids[start:start + args.batch_size]
            solutions = rag.retrieve([samples[i]["question"] for i in batch_ids], num_to_retrieve=200)
            for qid, solution in zip(batch_ids, solutions):
                candidates = solution.docs
                if len(candidates) != 200 or any(doc not in doc_to_id for doc in candidates):
                    raise RuntimeError(f"Expected 200 known candidates for {qid}")
                if candidates[:5] != baseline_by_id[qid]["retrieved_docs"]:
                    raise RuntimeError(f"Top-five replay mismatch for {qid}")

                target = samples[qid]["metadata"]["target"]
                if args.scope == "on":
                    scoped, scope = scope_anchor(samples[qid]["question"], target, candidates, by_id, doc_to_id, known_drugs)
                else:
                    scoped, scope = candidates, None
                _, routing0 = route_context(samples[qid]["question"], target, scoped, known_drugs)
                drug = (routing0.get("resolved") or {}).get("drug")
                if args.anchor == "question-drug":
                    drug = known_drug_in_question(samples[qid]["question"], known_drugs)
                expand_input = scoped if args.mode == "tcer" else candidates
                if args.no_expansion:
                    expanded, info = expand_input, {"expanded": False, "reason": "disabled"}
                else:
                    expanded, info = expand_candidates(expand_input, drug, corpus, by_id, doc_to_id,
                                                       scope=scope, policy=args.label_policy)

                if args.mode == "tcer":
                    selected0, _ = route_context(samples[qid]["question"], target, scoped, known_drugs)
                    selected1, details1 = route_context(samples[qid]["question"], target, expanded, known_drugs)
                    if args.pin != "both":
                        pinned = list(details1.get("pinned_documents") or [])
                        if args.pin == "bridge":
                            pinned = pinned[:-1]
                        elif args.pin == "label":
                            pinned = pinned[-1:]
                        else:
                            pinned = []
                        selected1 = compose_context(expanded[:5], pinned)
                    base_pred = tcer_by_id[qid]["prediction"]
                else:
                    selected0 = candidates[:5]
                    selected1 = expanded[:5]
                    base_pred = baseline_by_id[qid]["predicted_answer"]

                records.append({
                    "id": qid, "target": target,
                    "question": samples[qid]["question"],
                    "gold_document_ids": [doc_to_id[d] for d in gold_docs[qid]],
                    "baseline_selected_ids": [doc_to_id[d] for d in selected0],
                    "expanded_selected_ids": [doc_to_id[d] for d in selected1],
                    "expansion": info,
                    "scoped_anchor": scope,
                    "baseline_prediction": base_pred,
                })

        pending = [r for r in records if "expanded_prediction" not in r]
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start:start + args.batch_size]
            sols = [QuerySolution(question=r["question"], docs=[by_id[d] for d in r["expanded_selected_ids"]]) for r in batch]
            answered, raws, metas = rag.qa(sols)
            for r, sol, raw, meta in zip(batch, answered, raws, metas):
                r.update({"expanded_prediction": sol.answer, "raw_response": raw, "response_metadata": meta})
            print(f"Answered {min(start + len(batch), len(pending))}/{len(pending)}", flush=True)

    for r in records:
        spec = spec_by_event[samples[r["id"]]["metadata"]["event_id"]]
        slots = slots_for(r["target"], spec)
        g = gold_answers[r["id"]]
        r["baseline_score"] = sample_scores(r["baseline_prediction"], g, normalize_answer)
        r["expanded_score"] = sample_scores(r["expanded_prediction"], g, normalize_answer)
        r["baseline_slots"] = slot_hits(r["baseline_prediction"], slots, normalize_answer)
        r["expanded_slots"] = slot_hits(r["expanded_prediction"], slots, normalize_answer)

    def label_recall(get_ids):
        hits = 0
        for r in records:
            event = r["id"].split(":")[4]
            if f"synthetic:chain:v5:event:{event}:v3" in get_ids(r):
                hits += 1
        return hits / len(records)

    reasons = {}
    for r in records:
        reasons[r["expansion"]["reason"]] = reasons.get(r["expansion"]["reason"], 0) + 1

    report = {
        "method": "T-CER + Bridge-Anchored Temporal Expansion",
        "mode": args.mode, "scope": args.scope, "label_policy": args.label_policy,
        "selection_uses_gold": False,
        "n": len(records), "seed": args.seed,
        "baseline": {
            "F1": round(sum(r["baseline_score"]["F1"] for r in records) / len(records), 4),
            "EM": round(sum(r["baseline_score"]["EM"] for r in records) / len(records), 4),
            "all_slots_accuracy": round(sum(all(r["baseline_slots"].values()) for r in records) / len(records), 4),
            "label_recall": round(label_recall(lambda r: r["baseline_selected_ids"]), 4),
            "gold_context_coverage": round(sum(set(r["gold_document_ids"]) <= set(r["baseline_selected_ids"]) for r in records) / len(records), 4),
        },
        "expanded": {
            "F1": round(sum(r["expanded_score"]["F1"] for r in records) / len(records), 4),
            "EM": round(sum(r["expanded_score"]["EM"] for r in records) / len(records), 4),
            "all_slots_accuracy": round(sum(all(r["expanded_slots"].values()) for r in records) / len(records), 4),
            "label_recall": round(label_recall(lambda r: r["expanded_selected_ids"]), 4),
            "gold_context_coverage": round(sum(set(r["gold_document_ids"]) <= set(r["expanded_selected_ids"]) for r in records) / len(records), 4),
        },
        "expanded_count": sum(r["expansion"]["expanded"] for r in records),
        "expansion_reasons": reasons,
        "records": records,
    }
    report["delta_F1"] = round(report["expanded"]["F1"] - report["baseline"]["F1"], 4)
    report["delta_slot_accuracy"] = round(report["expanded"]["all_slots_accuracy"] - report["baseline"]["all_slots_accuracy"], 4)

    atomic_write(ROOT / args.output, report)
    print("ANCHORED_EXPANSION_OK=true")
    print(json.dumps({k: report[k] for k in ("n", "mode", "scope", "label_policy", "baseline", "expanded",
                                             "delta_F1", "delta_slot_accuracy", "expanded_count", "expansion_reasons")},
                     ensure_ascii=False, indent=2))
    print(f"Output: {ROOT / args.output}")


if __name__ == "__main__":
    main()
