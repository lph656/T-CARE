# -*- coding: utf-8 -*-
"""Evaluate TempoMed-Revision across current, historical, version-diff and conflict questions.

The question classifier is used for routing and never reads the benchmark type
or gold evidence.  The metadata type is copied only after selection so results
can be reported by the frozen benchmark categories.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reproduce"))

from run_tcer_v5_full import atomic_write, make_config, metrics  # noqa: E402

HISTORY_HINTS = (
    "earlier", "prior", "previous", "before the", "old label", "no longer",
    "previously", "superseded", "before the update", "prior to the update",
)
CONFLICT_HINTS = (
    "which table numbering is current", "which description is current",
    "which statement is current", "which wording is current", "which version is current",
    "which is current", "which one is current",
)
VERSION_DIFF_HINTS = (
    "newly", "added", "no longer includes", "compare", "compared", "difference",
    "prior version", "later version", "updated version", "label update", "label update",
    "what did the prior", "what did the earlier", "what changed", "change to",
    "introduced", "removed from", "current label and the prior", "current and prior",
)
SECTION_HINTS = [
    ("boxed warning", "boxed_warning"),
    ("adverse reaction", "adverse_reactions"),
    ("dosage form", "dosage_forms"),
    ("drug interaction", "drug_interactions"),
    ("how supplied", "how_supplied"),
    ("contraindication", "contraindications"),
    ("indication", "indications"),
    ("interaction", "drug_interactions"),
    ("overdose", "overdosage"),
    ("pregnancy", "specific_populations"),
    ("pediatric", "specific_populations"),
    ("renal", "specific_populations"),
    ("hepatic", "specific_populations"),
    ("geriatric", "specific_populations"),
    ("warning", "warnings"),
    ("dosage", "dosage"),
    ("dosing", "dosage"),
    ("dose", "dosage"),
    ("storage", "how_supplied"),
    ("store", "how_supplied"),
]
DOSAGE_FORMS = (
    "tablet", "capsule", "injection", "solution", "suspension", "cream", "gel",
    "film coated", "kit", "aerosol", "patch", "liquid", "powder", "lotion",
    "spray", "emulsion", "suppository",
)


def document(row: dict) -> str:
    return row["title"] + "\n" + row["text"]


def normalize_drug(name: str) -> str:
    value = (name or "").split("[")[0]
    for form in DOSAGE_FORMS:
        value = re.sub(rf"\b{re.escape(form)}\b.*$", "", value, flags=re.I)
    return re.sub(r"\s+", " ", value).strip(" ,.-").lower()


def build_drug_lexicon(samples) -> list[tuple[str, str]]:
    lexicon = {}
    for sample in samples:
        metadata = sample.get("metadata", {})
        drug = normalize_drug(metadata.get("drug", ""))
        setid = metadata.get("setid")
        if len(drug) >= 4 and setid and drug not in lexicon:
            lexicon[drug] = setid
    return sorted(lexicon.items(), key=lambda item: -len(item[0]))


def parse_doc_id(doc_id: str):
    parts = (doc_id or "").split(":")
    if len(parts) < 4 or not parts[1].startswith("v"):
        return None
    try:
        version = int(parts[1][1:])
    except ValueError:
        return None
    return parts[0], version, parts[2]


def infer_intent(question: str) -> str:
    text = (question or "").lower()
    if any(hint in text for hint in CONFLICT_HINTS):
        return "conflict"
    if any(hint in text for hint in VERSION_DIFF_HINTS):
        return "version_diff"
    if any(hint in text for hint in HISTORY_HINTS):
        return "historical_state"
    return "current_state"


def infer_anchor(question: str, lexicon, anchor: dict | None):
    text = (question or "").lower()

    def drug_in(value: str):
        low = (value or "").lower()
        for name, setid in lexicon:
            if re.search(rf"\b{re.escape(name)}\b", low):
                return setid
        return None

    section = None
    source = None
    if anchor and anchor.get("section") and anchor["section"] != "unknown":
        section = anchor["section"]
        source = "classifier"
    if section is None:
        for phrase, key in SECTION_HINTS:
            if phrase in text:
                section = key
                source = "question"
                break
    setid = drug_in((anchor or {}).get("drug", "")) or drug_in(question)
    return setid, section, infer_intent(question), source


def build_catalog(corpus: list[dict]):
    catalog = defaultdict(list)
    for row in corpus:
        parsed = parse_doc_id(row["document_id"])
        if parsed:
            setid, version, section = parsed
            catalog[(setid, section)].append((version, row["document_id"]))
    for key in catalog:
        catalog[key].sort()
    return catalog


def target_ids(catalog, setid: str | None, section: str | None, intent: str) -> list[str]:
    if not setid or not section:
        return []
    versions = catalog.get((setid, section), [])
    if not versions:
        return []
    if intent in ("version_diff", "conflict"):
        return [doc_id for _, doc_id in versions[-2:]]
    if intent == "historical_state":
        return [versions[-2][1] if len(versions) > 1 else versions[-1][1]]
    return [versions[-1][1]]


def build_context(arm: str, docs: list[str], doc_to_id: dict[str, str], catalog,
                  setid: str | None, section: str | None, intent: str) -> tuple[list[str], dict]:
    top5 = docs[:5]
    target = target_ids(catalog, setid, section, intent)
    same_section = [d for d in docs if (parse_doc_id(doc_to_id.get(d, "")) or (None, None, None))[:1] == (setid,)]
    same_section = [
        d for d in same_section
        if (parse_doc_id(doc_to_id.get(d, "")) or (None, None, None))[2] == section
    ]
    anchor_found = bool(same_section)
    if arm == "M1" or not target:
        return top5, {
            "context_changed": False,
            "target_versions": target,
            "anchor_found": anchor_found,
        }

    expanded = list(docs)
    if arm in ("B", "A+B") and anchor_found:
        for doc_id in target:
            text = next((text for text, did in doc_to_id.items() if did == doc_id), None)
            if text is not None and text not in expanded:
                expanded.insert(0, text)

    if arm in ("A", "A+B"):
        target_set = set(target)
        pinned = [
            text for text in expanded
            if doc_to_id.get(text) in target_set
        ]
        remainder = []
        for text in expanded:
            parsed = parse_doc_id(doc_to_id.get(text, ""))
            if parsed and parsed[0] == setid and parsed[2] == section:
                if doc_to_id.get(text) not in target_set:
                    continue
            if text not in pinned and text not in remainder:
                remainder.append(text)
        expanded = pinned + remainder

    context = expanded[:5]
    return context, {
        "context_changed": context != top5,
        "target_versions": target,
        "anchor_found": anchor_found,
    }


def summarize(records: list[dict], config: object) -> dict:
    def group(rows: list[dict]) -> dict:
        scores = metrics([r["gold_answers"] for r in rows], [r["prediction"] for r in rows], config)
        return {
            "n": len(rows),
            "ExactMatch": scores["ExactMatch"],
            "F1": scores["F1"],
            "GoldCov": round(sum(set(r["gold_document_ids"]) <= set(r["selected_document_ids"]) for r in rows) / len(rows), 4),
            "ContextChanged": round(sum(r["context_changed"] for r in rows) / len(rows), 4),
            "AnchorFound": round(sum(r["anchor_found"] for r in rows) / len(rows), 4),
        }

    by_type = {}
    grouped = defaultdict(list)
    for row in records:
        grouped[row["gold_type"]].append(row)
    for key in ("current_state", "historical_state", "version_diff", "conflict"):
        if grouped.get(key):
            by_type[key] = group(grouped[key])
    return {
        "n": len(records),
        "overall": group(records),
        "by_type": by_type,
        "gold_type_counts": dict(Counter(row["gold_type"] for row in records)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=("M1", "A", "B", "A+B"), required=True)
    ap.add_argument("--dataset", default="rmt_v1_1")
    ap.add_argument("--index-dir", default="outputs/rmt_v1_hipporag_rmt_v1")
    ap.add_argument("--anchors", default="outputs/rmt_v1_1_anchors.json")
    ap.add_argument("--limit", type=int, default=0, help="smoke test limit, 0 means all frozen questions")
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=5)
    ap.add_argument("--llm-name", default="Transformers/Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--embedding-name", default="Transformers/BAAI/bge-m3")
    ap.add_argument("--linking-top-k", type=int, default=5)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    output = ROOT / args.output
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    dataset_root = ROOT / "reproduce" / "dataset"
    samples = json.loads((dataset_root / f"{args.dataset}.json").read_text(encoding="utf-8"))
    if args.limit:
        samples = samples[: args.limit]
    corpus = json.loads((dataset_root / f"{args.dataset}_corpus.json").read_text(encoding="utf-8"))
    by_id = {row["document_id"]: document(row) for row in corpus}
    doc_to_id = {doc: doc_id for doc_id, doc in by_id.items()}
    catalog = build_catalog(corpus)
    lexicon = build_drug_lexicon(samples)
    anchors = {}
    anchors_path = ROOT / args.anchors
    if anchors_path.is_file():
        anchors = json.loads(anchors_path.read_text(encoding="utf-8"))

    if args.dry_run:
        print(json.dumps({"arm": args.arm, "dataset": args.dataset, "n": len(samples), "selection_uses_gold": False}, ensure_ascii=False, indent=2))
        return

    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.setdefault(name, "1")
    os.environ.setdefault("HF_HOME", "/hy-tmp/huggingface_cache")
    from src.hipporag.HippoRAG import HippoRAG
    from src.hipporag.utils.misc_utils import QuerySolution

    config = make_config(args, ROOT / args.index_dir)
    records = []
    with HippoRAG(global_config=config) as rag:
        for start in range(0, len(samples), args.batch_size):
            batch = samples[start:start + args.batch_size]
            solutions = rag.retrieve([s["question"] for s in batch], num_to_retrieve=200)
            for sample, solution in zip(batch, solutions):
                setid, section, inferred_intent, anchor_source = infer_anchor(
                    sample["question"], lexicon, anchors.get(sample["id"]),
                )
                context, diag = build_context(
                    args.arm, solution.docs, doc_to_id, catalog, setid, section, inferred_intent,
                )
                records.append({
                    "id": sample["id"],
                    "question": sample["question"],
                    "gold_answers": sample["answer"] if isinstance(sample["answer"], list) else [sample["answer"]],
                    "gold_document_ids": [p["document_id"] for p in sample["paragraphs"] if p.get("is_supporting")],
                    "gold_type": sample.get("metadata", {}).get("type", "unknown"),
                    "intent": inferred_intent,
                    "anchor_source": anchor_source,
                    "setid": setid,
                    "section": section,
                    "target_versions": diag["target_versions"],
                    "anchor_found": diag["anchor_found"],
                    "selected_document_ids": [doc_to_id[d] for d in context if d in doc_to_id],
                    "raw_top5_document_ids": [doc_to_id[d] for d in solution.docs[:5] if d in doc_to_id],
                    "context_changed": diag["context_changed"],
                    "selection_uses_gold": False,
                })

        for start in range(0, len(records), args.batch_size):
            batch = records[start:start + args.batch_size]
            solutions = [
                QuerySolution(question=r["question"], docs=[by_id[d] for d in r["selected_document_ids"]])
                for r in batch
            ]
            answered, raws, _ = rag.qa(solutions)
            for row, solution, raw in zip(batch, answered, raws):
                row["prediction"] = solution.answer
                row["raw_response"] = raw
            print(f"[{args.arm}] answered {min(start + len(batch), len(records))}/{len(records)}", flush=True)

    payload = {
        "method": args.arm,
        "dataset": args.dataset,
        "selection_uses_gold": False,
        "intent_source": "question",
        "config": vars(args),
        "summary": summarize(records, config),
        "records": records,
    }
    atomic_write(output, payload)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
