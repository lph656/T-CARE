"""Full no-gold evaluation of Temporal Chain-aware Evidence Routing (T-CER).

T-CER is a post-retrieval evidence-routing method for the V5 temporal-chain
benchmark.  It only inspects a question and HippoRAG's own top-200 candidates:
it resolves bridge records, locates the latest compatible label, and selects a
five-document evidence set with explicit role coverage.  Gold evidence and
answers are read only after selection for evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TARGETS = ("population_chain", "alias_chain", "interaction_chain", "lab_chain", "program_chain")
RETRIEVAL_KS = (1, 2, 5, 10, 20, 30, 50, 100, 150, 200)


def document(row: dict) -> str:
    return row["title"] + "\n" + row["text"]


def label_metadata(doc: str) -> tuple[str | None, str | None]:
    match = re.fullmatch(r"(.+?) label effective (\d{4}-\d{2}-\d{2})", doc.split("\n", 1)[0], re.I)
    return (match.group(1), match.group(2)) if match else (None, None)


def sentence_contains(value: str, text: str) -> bool:
    return bool(value) and value.casefold() in text.casefold()


def known_drug_in_question(question: str, known_drugs: set[str]) -> str | None:
    matches = [
        drug for drug in known_drugs
        if re.search(r"(?<![A-Za-z0-9])" + re.escape(drug) + r"(?![A-Za-z0-9])", question, re.I)
    ]
    return max(matches, key=len) if matches else None


def latest_label(candidates: list[str], drug: str | None) -> str | None:
    if not drug:
        return None
    matches = [
        (date, doc) for doc in candidates
        for candidate_drug, date in [label_metadata(doc)]
        if candidate_drug and candidate_drug.casefold() == drug.casefold()
    ]
    return max(matches, default=(None, None))[1]


def parse_population(doc: str) -> tuple[str | None, str | None]:
    match = re.search(r"The group '([^']+)' is eligible for ([A-Za-z][A-Za-z0-9-]*)\.", doc, re.I)
    return (match.group(1), match.group(2)) if match else (None, None)


def parse_alias(doc: str) -> tuple[str |None, str | None]:
    match = re.search(r"(ALIAS-[A-Z]{4}-\d{3}) refers to ([A-Za-z][A-Za-z0-9-]*)\.", doc, re.I)
    return (match.group(1).upper(), match.group(2)) if match else (None, None)


def parse_profile(doc: str) -> tuple[str | None, str | None, str | None]:
    match = re.search(
        r"For ([A-Za-z][A-Za-z0-9-]*), ([A-Za-z][A-Za-z0-9-]*) is a (.+?)\.", doc, re.I,
    )
    return (match.group(1), match.group(2), match.group(3)) if match else (None, None, None)


def parse_lab(doc: str) -> tuple[str | None, str | None]:
    match = re.search(r"The laboratory pattern '([^']+)' maps to ([^.]+)\.", doc, re.I)
    return (match.group(1), match.group(2)) if match else (None, None)


def parse_program(doc: str) -> tuple[str | None, str | None]:
    match = re.search(r"(PATH-[A-Z]{4}-\d{3}) identifies (.+?)\.", doc, re.I)
    return (match.group(1).upper(), match.group(2)) if match else (None, None)


def role_document(candidates: list[str], parser, predicate) -> str | None:
    for doc in candidates:
        fields = parser(doc)
        if all(fields) and predicate(*fields):
            return doc
    return None


def compose_context(original: list[str], pinned: list[str | None]) -> list[str]:
    output: list[str] = []
    for doc in list(pinned) + list(original):
        if doc is not None and doc not in output:
            output.append(doc)
        if len(output) == 5:
            break
    if len(output) != 5:
        raise RuntimeError("Expected five unique candidate documents")
    return output


def route_context(question: str, target: str, candidates: list[str], known_drugs: set[str]) -> tuple[list[str], dict]:
    """Select bridge/current-label evidence only from ``candidates``."""
    original = candidates[:5]
    details = {"target": target, "selection_uses_gold": False, "route": target, "roles": {}}
    pinned: list[str | None] = []

    if target == "population_chain":
        bridge = role_document(candidates, parse_population, lambda group, drug: sentence_contains(group, question))
        group, drug = parse_population(bridge) if bridge else (None, None)
        current = latest_label(candidates, drug)
        pinned = [bridge, current]
        details["roles"] = {"population_advisory": bridge is not None, "current_label": current is not None}
        details["resolved"] = {"risk_group": group, "drug": drug}

    elif target == "alias_chain":
        alias = next((value.upper() for value in re.findall(r"ALIAS-[A-Z]{4}-\d{3}", question, re.I)), None)
        bridge = role_document(candidates, parse_alias, lambda code, drug: code == alias)
        _, drug = parse_alias(bridge) if bridge else (None, None)
        current = latest_label(candidates, drug)
        pinned = [bridge, current]
        details["roles"] = {"alias_registry": bridge is not None, "current_label": current is not None}
        details["resolved"] = {"alias": alias, "drug": drug}

    elif target == "interaction_chain":
        drug = known_drug_in_question(question, known_drugs)
        bridge = role_document(
            candidates, parse_profile,
            lambda profile_drug, agent, interaction_class: drug is not None and profile_drug.casefold() == drug.casefold(),
        )
        _, agent, interaction_class = parse_profile(bridge) if bridge else (None, None, None)
        current = latest_label(candidates, drug)
        pinned = [bridge, current]
        details["roles"] = {"therapy_profile": bridge is not None, "current_label": current is not None}
        details["resolved"] = {"drug": drug, "concomitant_agent": agent, "interaction_class": interaction_class}

    elif target == "lab_chain":
        drug = known_drug_in_question(question, known_drugs)
        bridge = role_document(candidates, parse_lab, lambda pattern, category: sentence_contains(pattern, question))
        pattern, category = parse_lab(bridge) if bridge else (None, None)
        current = latest_label(candidates, drug)
        pinned = [bridge, current]
        details["roles"] = {"laboratory_bulletin": bridge is not None, "current_label": current is not None}
        details["resolved"] = {"drug": drug, "laboratory_pattern": pattern, "risk_category": category}

    elif target == "program_chain":
        code = next((value.upper() for value in re.findall(r"PATH-[A-Z]{4}-\d{3}", question, re.I)), None)
        memo = role_document(candidates, parse_program, lambda program, group: program == code)
        _, group = parse_program(memo) if memo else (None, None)
        advisory = role_document(candidates, parse_population, lambda population, drug: population.casefold() == group.casefold() if group else False)
        _, drug = parse_population(advisory) if advisory else (None, None)
        current = latest_label(candidates, drug)
        pinned = [memo, advisory, current]
        details["roles"] = {
            "program_memo": memo is not None,
            "population_advisory": advisory is not None,
            "current_label": current is not None,
        }
        details["resolved"] = {"program_code": code, "risk_group": group, "drug": drug}
    else:
        raise ValueError(f"Unsupported target {target!r}")

    selected = compose_context(original, pinned)
    details["context_changed"] = selected != original
    details["pinned_count"] = sum(doc is not None for doc in pinned)
    details["pinned_documents"] = [doc for doc in pinned if doc is not None]
    return selected, details


def get_gold_docs(samples: list[dict]) -> list[list[str]]:
    return [[document(p) for p in sample["paragraphs"] if p.get("is_supporting")] for sample in samples]


def get_gold_answers(samples: list[dict]) -> list[list[str]]:
    return [sample["answer"] if isinstance(sample["answer"], list) else [sample["answer"]] for sample in samples]


def metrics(golds, predictions, config):
    from src.hipporag.evaluation.qa_eval import QAExactMatch, QAF1Score
    em, _ = QAExactMatch(global_config=config).calculate_metric_scores(golds, predictions, aggregation_fn=np.max)
    f1, _ = QAF1Score(global_config=config).calculate_metric_scores(golds, predictions, aggregation_fn=np.max)
    return {"ExactMatch": round(float(em["ExactMatch"]), 4), "F1": round(float(f1["F1"]), 4)}


def atomic_write(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def make_config(args, index_root: Path):
    from src.hipporag.utils.config_utils import BaseConfig
    return BaseConfig(
        save_dir=str(index_root), dataset=args.dataset, llm_name=args.llm_name,
        embedding_model_name=args.embedding_name, openie_mode="Transformers-offline",
        retrieval_top_k=200, qa_top_k=5, linking_top_k=args.linking_top_k,
        embedding_batch_size=8, force_index_from_scratch=False, force_openie_from_scratch=False,
        rerank_dspy_file_path=str(ROOT / "src/hipporag/prompts/dspy_prompts/filter_llama3.3-70B-Instruct.json"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="synthetic_chain_temporal_v5_200_final")
    parser.add_argument("--index-dir", default="outputs/qwen14b_hipporag_v5_final_synthetic_chain_temporal_v5_200_final")
    parser.add_argument("--baseline-results", default="outputs/qwen14b_hipporag_v5_temporal_prompt_detailed.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--llm-name", default="Transformers/Qwen/Qwen2.5-14B-Instruct")
    parser.add_argument("--embedding-name", default="Transformers/BAAI/bge-m3")
    parser.add_argument("--linking-top-k", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument(
        "--limit-per-target", type=int,
        help="Run a balanced diagnostic subset with this many questions from each target.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    index_root, output = ROOT / args.index_dir, ROOT / args.output
    graph_paths = list(index_root.glob("*/graph.pickle"))
    if len(graph_paths) != 1:
        raise ValueError(f"Expected one graph.pickle below {index_root}, found {len(graph_paths)}")
    expected_model_dir = args.llm_name.replace("/", "_") + "_" + args.embedding_name.replace("/", "_")
    if graph_paths[0].parent.name != expected_model_dir:
        raise ValueError("Index graph model identity does not match requested models")
    for folder in ("chunk_embeddings", "entity_embeddings", "fact_embeddings"):
        if not list((graph_paths[0].parent / folder).glob("*.parquet")):
            raise ValueError(f"Missing cached {folder}")

    dataset_root = ROOT / "reproduce/dataset"
    all_samples = json.loads((dataset_root / f"{args.dataset}.json").read_text(encoding="utf-8"))
    corpus = json.loads((dataset_root / f"{args.dataset}_corpus.json").read_text(encoding="utf-8"))
    baseline_file = ROOT / args.baseline_results
    baseline = json.loads(baseline_file.read_text(encoding="utf-8"))
    if len(all_samples) != 1000 or len(corpus) != 2200:
        raise ValueError(f"Expected 1,000 QA/2,200 docs, got {len(all_samples)}/{len(corpus)}")
    if baseline.get("dataset") != args.dataset or baseline.get("rag_type") != "hipporag":
        raise ValueError("Baseline detailed result is not HippoRAG on the requested dataset")
    baseline_by_id = {row["id"]: row for row in baseline["records"]}
    if len(baseline_by_id) != len(all_samples) or any(sample["id"] not in baseline_by_id for sample in all_samples):
        raise ValueError("Baseline records do not cover the dataset exactly")
    if args.limit_per_target is not None:
        if args.limit_per_target < 1 or args.limit_per_target > 200:
            parser.error("--limit-per-target must be between 1 and 200")
        samples = [
            sample for target in TARGETS
            for sample in [row for row in all_samples if row["metadata"]["target"] == target][:args.limit_per_target]
        ]
    else:
        samples = all_samples
    if args.preflight_only:
        print("TCER_PREFLIGHT_OK=true", flush=True)
        print("SELECTION_USES_GOLD=false", flush=True)
        print("NO_INDEX_REBUILD=true", flush=True)
        print(f"QA_COUNT={len(samples)}; FULL_QA_COUNT={len(all_samples)}; CORPUS_COUNT={len(corpus)}; BATCH_SIZE={args.batch_size}", flush=True)
        return
    if output.exists() and not args.resume:
        raise FileExistsError(f"Refusing to overwrite {output}; use --resume or a new output path")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        report = json.loads(output.read_text(encoding="utf-8"))
        if report.get("method_id") != "T-CER_v1":
            raise ValueError("Existing output belongs to a different method")
    else:
        report = {
            "method_id": "T-CER_v1",
            "dataset": args.dataset,
            "selection_uses_gold": False,
            "evaluation_uses_gold_after_selection": True,
            "qa_context_budget": 5,
            "retrieval_candidate_budget": 200,
            "full_dataset_sample_count": len(all_samples),
            "evaluation_sample_count": len(samples),
            "source_baseline_sha256": hashlib.sha256(baseline_file.read_bytes()).hexdigest(),
            "settings": vars(args), "phase": "retrieval", "records": [],
            "baseline_overall_qa": baseline.get("overall_qa"),
        }
        atomic_write(output, report)
    record_by_id = {row["id"]: row for row in report["records"]}
    if len(record_by_id) != len(report["records"]):
        raise RuntimeError("Duplicate IDs in resumable output")

    by_id = {row["id"]: document(row) for row in corpus}
    doc_to_id = {doc: doc_id for doc_id, doc in by_id.items()}
    if len(doc_to_id) != len(by_id):
        raise RuntimeError("Duplicate corpus document texts make identity ambiguous")
    # ``by_id`` iterates document identifiers.  Route parsing needs the
    # document *text* so that label titles contribute canonical drug names.
    # Iterating IDs left interaction/lab routes unable to resolve their drug.
    known_drugs = {drug for drug, _ in map(label_metadata, by_id.values()) if drug}
    gold_docs, gold_answers = get_gold_docs(samples), get_gold_answers(samples)
    sample_index = {sample["id"]: index for index, sample in enumerate(samples)}

    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.setdefault(name, "1")
    os.environ.setdefault("HF_HOME", "/hy-tmp/huggingface_cache")
    from src.hipporag.HippoRAG import HippoRAG
    from src.hipporag.evaluation.retrieval_eval import RetrievalRecall
    from src.hipporag.utils.misc_utils import QuerySolution
    config = make_config(args, index_root)

    with HippoRAG(global_config=config) as rag:
        pending = [sample for sample in samples if sample["id"] not in record_by_id]
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start:start + args.batch_size]
            solutions = rag.retrieve([sample["question"] for sample in batch], num_to_retrieve=200)
            for sample, solution in zip(batch, solutions):
                candidates = solution.docs
                if len(candidates) != 200 or any(doc not in doc_to_id for doc in candidates):
                    raise RuntimeError(f"Expected 200 known unique candidates for {sample['id']}")
                baseline_row = baseline_by_id[sample["id"]]
                if candidates[:5] != baseline_row["retrieved_docs"]:
                    raise RuntimeError(f"Top-five replay mismatch for {sample['id']}")
                selected, routing = route_context(sample["question"], sample["metadata"]["target"], candidates, known_drugs)
                report["records"].append({
                    "id": sample["id"], "target": sample["metadata"]["target"], "metadata": sample["metadata"],
                    "question": sample["question"], "routing": routing,
                    "candidate_document_ids": [doc_to_id[doc] for doc in candidates],
                    "original_document_ids": [doc_to_id[doc] for doc in candidates[:5]],
                    "selected_document_ids": [doc_to_id[doc] for doc in selected],
                    "baseline_prediction": baseline_row["predicted_answer"],
                    "gold_answers": gold_answers[sample_index[sample["id"]]],
                    "gold_document_ids": [doc_to_id[doc] for doc in gold_docs[sample_index[sample["id"]]]],
                })
            atomic_write(output, report)
            print(f"Routed {min(start + len(batch), len(pending))}/{len(pending)} pending queries", flush=True)

        record_by_id = {row["id"]: row for row in report["records"]}
        pending_answers = [sample for sample in samples if "prediction" not in record_by_id[sample["id"]]]
        for start in range(0, len(pending_answers), args.batch_size):
            batch = pending_answers[start:start + args.batch_size]
            solutions = [QuerySolution(question=sample["question"], docs=[by_id[doc_id] for doc_id in record_by_id[sample["id"]]["selected_document_ids"]]) for sample in batch]
            answered, raw_responses, metadata = rag.qa(solutions)
            for sample, solution, raw, response_metadata in zip(batch, answered, raw_responses, metadata):
                record_by_id[sample["id"]].update({"prediction": solution.answer, "raw_response": raw, "response_metadata": response_metadata})
            atomic_write(output, report)
            print(f"Answered {min(start + len(batch), len(pending_answers))}/{len(pending_answers)} pending queries", flush=True)

    ordered = [record_by_id[sample["id"]] for sample in samples]
    candidate_docs = [[by_id[doc_id] for doc_id in row["candidate_document_ids"]] for row in ordered]
    selected_docs = [[by_id[doc_id] for doc_id in row["selected_document_ids"]] for row in ordered]
    retrieval, _ = RetrievalRecall(global_config=config).calculate_metric_scores(gold_docs, candidate_docs, RETRIEVAL_KS)
    context_recall, _ = RetrievalRecall(global_config=config).calculate_metric_scores(gold_docs, selected_docs, (1, 2, 5))
    report.update({"phase": "complete", "overall_retrieval_top200": retrieval, "selected_context_recall": context_recall, "top5_replay_matches": len(ordered), "summary": {}})
    for group in ("all",) + tuple(target for target in TARGETS if any(sample["metadata"]["target"] == target for sample in samples)):
        indices = [index for index, sample in enumerate(samples) if group == "all" or sample["metadata"]["target"] == group]
        rows = [ordered[index] for index in indices]
        report["summary"][group] = {
            "count": len(indices),
            "baseline": metrics([gold_answers[index] for index in indices], [row["baseline_prediction"] for row in rows], config),
            "tcer": metrics([gold_answers[index] for index in indices], [row["prediction"] for row in rows], config),
            "contexts_changed": sum(row["routing"]["context_changed"] for row in rows),
            "mean_pinned_roles": round(sum(row["routing"]["pinned_count"] for row in rows) / len(rows), 4),
        }
    report["routing_role_coverage"] = dict(Counter(
        role for row in ordered for role, found in row["routing"]["roles"].items() if found
    ))
    atomic_write(output, report)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2), flush=True)
    print("ROUTING_ROLE_COVERAGE=" + json.dumps(report["routing_role_coverage"], ensure_ascii=False), flush=True)
    print(f"Output: {output}", flush=True)


if __name__ == "__main__":
    main()
