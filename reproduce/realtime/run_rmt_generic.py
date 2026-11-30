# -*- coding: utf-8 -*-
"""RMT ablation runner (v2, intent-aware): M1 / A' / B' / A'+B'.

Definitions (real-label counterpart of the V5 methods):
  M1    raw HippoRAG top-5 context, untouched.
  A'    intent-conditioned version pinning (selection side): for the target
        (setid, section) keep only the version matching the question's temporal
        intent (current -> newest, historical -> the dated older version);
        other sections are left untouched.
  B'    intent-conditioned anchored completion (recall side): if the target
        version is in the top-200 but not in the top-5, insert it, replacing
        other versions of the same section first.
  A'+B' completion first, then pinning.

Intent: historical_state or question keywords (earlier/prior/previous/before/
old/no longer) -> historical (date_old); otherwise current (date_new).

Usage:
  python -u reproduce/realtime/run_rmt_generic.py --arm A --dataset rmt_v1 \
      --index-dir outputs/rmt_v1_hipporag_rmt_v1 --output outputs/rmt_v2_A.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reproduce"))

from run_tcer_v5_full import make_config, metrics, atomic_write  # noqa: E402

HISTORY_HINTS = ("earlier", "prior", "previous", "before the", "old label",
                 "no longer", "previously", "superseded")

# question-side section inference (longest phrase first)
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

DOSAGE_FORMS = ("tablet", "capsule", "injection", "solution", "suspension", "cream",
                "gel", "film coated", "kit", "aerosol", "patch", "liquid", "powder",
                "lotion", "spray", "emulsion", "suppository")


def document(row: dict) -> str:
    return row["title"] + "\n" + row["text"]


def normalize_drug(name: str) -> str:
    s = (name or "").split("[")[0]
    for form in DOSAGE_FORMS:
        s = re.sub(rf"\b{re.escape(form)}\b.*$", "", s, flags=re.I)
    return re.sub(r"\s+", " ", s).strip(" ,.-").lower()


def build_drug_lexicon(samples) -> list[tuple[str, str]]:
    """[(normalized drug name, setid)] sorted by name length, longest first."""
    lex = {}
    for s in samples:
        md = s.get("metadata", {})
        name = normalize_drug(md.get("drug", ""))
        setid = md.get("setid")
        if len(name) >= 4 and setid and name not in lex:
            lex[name] = setid
    return sorted(lex.items(), key=lambda kv: -len(kv[0]))


def infer_anchor(question: str, lexicon, forced_intent: str, anchor: dict | None = None):
    """Return (setid, section, intent, source).

    ``anchor`` comes from the query-side section classifier and is preferred when
    it names a section; otherwise only explicit question keywords are used.  No
    metadata and no retrieval fallback.
    """
    ql = (question or "").lower()

    def drug_in(text: str):
        low = (text or "").lower()
        for name, sid in lexicon:
            if re.search(rf"\b{re.escape(name)}\b", low):
                return sid
        return None

    setid = None
    section = None
    source = None
    if anchor and anchor.get("section") and anchor["section"] != "unknown":
        section = anchor["section"]
        setid = drug_in(anchor.get("drug") or "") or drug_in(question)
        source = "classifier"
    if section is None:
        for phrase, key in SECTION_HINTS:
            if phrase in ql:
                section = key
                source = "question"
                break
    if setid is None:
        setid = drug_in(question)

    if forced_intent in ("current", "historical"):
        intent = forced_intent
    elif any(h in ql for h in HISTORY_HINTS):
        intent = "historical"
    else:
        intent = "current"
    return setid, section, intent, source


def parse_doc_id(doc_id: str):
    if not doc_id:
        return None
    parts = doc_id.split(":")
    if len(parts) < 4 or not parts[1].startswith("v"):
        return None
    try:
        version = int(parts[1][1:])
    except ValueError:
        return None
    return parts[0], version, parts[2]


def build_context(arm, docs, doc_to_id, target, intent):
    """target=(setid, section) inferred from the question; None => no anchoring."""
    top5 = docs[:5]
    setid, section = target
    if arm == "M1" or not setid or not section:
        return top5, {"context_changed": False, "target_version": None, "anchor_found": False}

    parsed = [(doc, parse_doc_id(doc_to_id.get(doc, ""))) for doc in docs]
    versions = [p[1][1] for p in parsed if p[1] and p[1][0] == setid and p[1][2] == section]
    if not versions:
        return top5, {"context_changed": False, "target_version": None, "anchor_found": False}

    # current -> newest; historical -> the version immediately before it (if any)
    versions = sorted(set(versions))
    target_version = versions[-1] if intent == "current" else (versions[-2] if len(versions) > 1 else versions[0])

    tver_doc = next((d for d, p in parsed if p and p[0] == setid and p[2] == section
                     and p[1] == target_version), None)

    if tver_doc is None:
        return top5, {"context_changed": False, "target_version": target_version, "anchor_found": False}

    ordered = docs
    if arm in ("A", "A+B"):
        ordered = [d for d in docs
                   if not (lambda p: p and p[0] == setid and p[2] == section
                           and p[1] != target_version)(parse_doc_id(doc_to_id.get(d, "")))]

    context = ordered[:5]
    if arm in ("B", "A+B") and tver_doc not in context:
        same_section = [i for i, d in enumerate(context)
                        if (lambda p: p and p[0] == setid and p[2] == section)(
                            parse_doc_id(doc_to_id.get(d, "")))]
        if same_section:
            context[same_section[0]] = tver_doc
        else:
            context = [tver_doc] + context[:4]

    for doc in docs:
        if len(context) >= 5:
            break
        if doc not in context:
            context.append(doc)

    return context[:5], {"context_changed": context[:5] != top5,
                         "target_version": target_version, "anchor_found": True}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=("M1", "A", "B", "A+B"), required=True)
    ap.add_argument("--intent", choices=("auto", "current", "historical"), default="auto")
    ap.add_argument("--dataset", default="rmt_v1")
    ap.add_argument("--index-dir", default="outputs/rmt_v1_hipporag_rmt_v1")
    ap.add_argument("--data-dir", default="reproduce/medical_data/realtime_v4")
    ap.add_argument("--anchors", default="outputs/rmt_question_anchors.json",
                    help="query-side section classifier output (optional)")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N questions")
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=5)
    ap.add_argument("--llm-name", default="Transformers/Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--embedding-name", default="Transformers/BAAI/bge-m3")
    ap.add_argument("--linking-top-k", type=int, default=5)
    args = ap.parse_args()

    samples = json.loads((ROOT / "reproduce/dataset" / f"{args.dataset}.json").read_text(encoding="utf-8"))
    if args.limit:
        samples = samples[: args.limit]
    corpus = json.loads((ROOT / "reproduce/dataset" / f"{args.dataset}_corpus.json").read_text(encoding="utf-8"))
    by_id = {row["document_id"]: document(row) for row in corpus}
    doc_to_id = {doc: did for did, doc in by_id.items()}

    # question-side lexicon and optional query-side section classifier
    lexicon = build_drug_lexicon(samples)
    anchors = {}
    anchors_path = ROOT / args.anchors
    if anchors_path.is_file():
        anchors = json.loads(anchors_path.read_text(encoding="utf-8"))
        print(f"loaded anchors: {len(anchors)}", flush=True)

    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.setdefault(name, "1")
    os.environ.setdefault("HF_HOME", "/hy-tmp/huggingface_cache")
    from src.hipporag.HippoRAG import HippoRAG
    from src.hipporag.utils.misc_utils import QuerySolution

    config = make_config(args, ROOT / args.index_dir)
    with HippoRAG(global_config=config) as rag:
        records = []
        for start in range(0, len(samples), args.batch_size):
            batch = samples[start:start + args.batch_size]
            solutions = rag.retrieve([s["question"] for s in batch], num_to_retrieve=200)
            for sample, solution in zip(batch, solutions):
                setid, section, intent, anchor_source = infer_anchor(
                    sample["question"], lexicon, args.intent, anchors.get(sample["id"]))
                context, diag = build_context(args.arm, solution.docs, doc_to_id,
                                              (setid, section), intent)
                records.append({
                    "id": sample["id"],
                    "question": sample["question"],
                    "gold_answers": sample["answer"] if isinstance(sample["answer"], list) else [sample["answer"]],
                    "intent": intent,
                    "anchor_source": anchor_source,
                    "target_version": diag.get("target_version"),
                    "anchor_found": diag.get("anchor_found", False),
                    "selected_document_ids": [doc_to_id[d] for d in context if d in doc_to_id],
                    "raw_top5_document_ids": [doc_to_id[d] for d in solution.docs[:5] if d in doc_to_id],
                    "context_changed": diag["context_changed"],
                })

        pending = [r for r in records if "prediction" not in r]
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start:start + args.batch_size]
            sols = [QuerySolution(question=r["question"],
                                  docs=[by_id[d] for d in r["selected_document_ids"]]) for r in batch]
            answered, raws, _ = rag.qa(sols)
            for r, sol, raw in zip(batch, answered, raws):
                r.update({"prediction": sol.answer, "raw_response": raw})
            print(f"[{args.arm}] answered {min(start + len(batch), len(pending))}/{len(pending)}", flush=True)

    scores = metrics([r["gold_answers"] for r in records], [r["prediction"] for r in records], config)
    summary = {
        "arm": args.arm, "dataset": args.dataset, "n": len(records),
        "ExactMatch": scores["ExactMatch"], "F1": scores["F1"],
        "contexts_changed": sum(r["context_changed"] for r in records),
        "changed_ratio": round(sum(r["context_changed"] for r in records) / len(records), 4),
        "anchor_found": round(sum(r["anchor_found"] for r in records) / len(records), 4),
        "anchor_from_question": round(sum(1 for r in records if r["anchor_source"] == "question") / len(records), 4),
        "intent_forced": args.intent,
    }
    atomic_write(ROOT / args.output, {"summary": summary, "records": records})
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"Output: {ROOT / args.output}")


if __name__ == "__main__":
    main()
