#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chapter 4 Adapter 8: T2RAG / TRAG (ACL 2026 Findings, Emory-Melody/T2RAG).

Faithfully implements T2RAG's Triple-to-Reasoning (TRAG) iterative proposition
retrieval framework (mirrors `T2RAG-main/src/TRAG.py`):
  1. Offline Proposition Index (`_prepare_proposition_embeddings`):
     - Converts OpenIE `(subject, predicate, object)` triples per document into
       natural-language propositions `"subject predicate object"` and embeds them
       with BAAI/bge-m3 (reuses identical Qwen2.5-14B HippoRAG OpenIE when present).
  2. Query Reasoning & Placeholder Triple Formation (`reason_and_form_triples`,
     exact prompt from `TRAG.py` lines 264-306):
     - Decomposes the query into `subject | predicate | object` triples with `?`
       placeholders, classifying them into `traceable_clues` (1 `?`),
       `resolved_clues` (0 `?`), and `fuzzy_clues` (2+ `?`).
  3. Iterative Proposition Retrieval & Placeholder Resolution (`max_qa_steps=3`):
     - Step 1: Retrieves passages via cosine similarity between traceable/resolved
       query propositions and indexed corpus propositions.
     - Steps 2..3: Resolves `?` placeholders in remaining `fuzzy_clues` using the
       passages retrieved so far, converts newly bound triples into traceable
       propositions, and retrieves next-hop passages up to top-B=5.
"""
from __future__ import annotations

import argparse
import glob
import json
import pickle
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

COMP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COMP_ROOT / "common"))
from ch4_eval_harness import (  # noqa: E402
    LocalOpenAIClient,
    default_hipporag_root,
    evaluate_record,
    load_benchmark,
    load_existing_records,
    run_concurrent_samples,
    save_experiment_output,
)

# Adapted verbatim from T2RAG-main/src/TRAG.py lines 264-306
REASON_AND_FORM_TRIPLES_PROMPT = """You are tasked with reasoning about a question and extracting the necessary knowledge triples to answer it.

Question: {query}

Instructions:
1. Think step by step about what information is needed to answer this question
2. Form triples in the format: subject | predicate | object
3. Use "?" as placeholder for unknown entities
4. For multi-hop questions involving intermediate entities, use distinct placeholders like ?drug, ?group, ?category
5. Extract multiple triples if the question requires complex reasoning

Provide your response in this format:
Reasoning: [Your step-by-step reasoning about what information is needed]

Triples:
[List each triple on a new line in format: subject | predicate | object]
"""

RESOLVE_FUZZY_PROMPT = """Given the retrieved medical passages below and the unresolved reasoning triples containing "?" placeholders, replace the "?" placeholders with concrete entities found in the passages so we can retrieve the next-hop facts.

Passages:
{passages}

Unresolved Triples:
{fuzzy_triples}

Output ONLY the resolved triples (one per line, format: subject | predicate | object). Keep "?" only for the final unknown answer.
"""

EXTRACT_OPENIE_PROMPT = """Extract factual triples [subject, predicate, object] from this medical passage.
Return ONLY valid JSON: {{"triples": [["s", "p", "o"], ...]}} (max 10 triples).

Passage:
{doc}
"""


def parse_pipe_triples(text: str) -> list[dict[str, str]]:
    triples: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line or "|" not in line:
            continue
        if line.lower().startswith(("reasoning:", "triples:", "propositions:")):
            continue
        line = re.sub(r"^[\-\*\d\.\)\s]+", "", line)
        parts = [p.strip().strip('"').strip("'") for p in line.split("|")]
        if len(parts) >= 3 and any(parts[:3]):
            key = (parts[0].lower(), parts[1].lower(), parts[2].lower())
            if key not in seen:
                seen.add(key)
                triples.append({"subject": parts[0], "predicate": parts[1], "object": parts[2]})
    return triples


def _try_load_hipporag_openie(dataset: str, corpus_texts: set[str]) -> dict[str, list[list[str]]]:
    hr_root = default_hipporag_root()
    pat = (
        str(hr_root / "outputs" / "*v5_final*" / "openie_results_ner_*.json")
        if dataset == "tmm"
        else str(hr_root / "outputs" / "*rmt_v1*" / "openie_results_ner_*.json")
    )
    for cand in sorted(glob.glob(pat)):
        try:
            data = json.loads(Path(cand).read_text(encoding="utf-8"))
            by_p = {}
            for d in data.get("docs", []):
                p = d.get("passage")
                if p in corpus_texts:
                    by_p[p] = d.get("extracted_triples", [])
            if len(by_p) > 0:
                print(f"[T2RAG] Reused identical Qwen2.5-14B OpenIE ({len(by_p)}/{len(corpus_texts)} docs) from {cand}", flush=True)
                return by_p
        except Exception:
            continue
    return {}


def build_or_load_proposition_index(
    client: LocalOpenAIClient,
    dataset: str,
    corpus: list[dict[str, Any]],
    cache_path: Path,
) -> dict[str, Any]:
    doc_ids = [c["document_id"] for c in corpus]
    if cache_path.is_file():
        with cache_path.open("rb") as f:
            idx = pickle.load(f)
        if idx.get("doc_ids") == doc_ids:
            print(f"[T2RAG] Loaded cached proposition index: {len(idx['prop_owner'])} propositions", flush=True)
            return idx

    corpus_texts = {c["full_text"] for c in corpus}
    by_p = _try_load_hipporag_openie(dataset, corpus_texts)

    ckpt = cache_path.with_suffix(".openie.json")
    triples_by_id: dict[str, list[list[str]]] = {}
    if ckpt.is_file():
        try:
            triples_by_id = json.loads(ckpt.read_text(encoding="utf-8"))
        except Exception:
            triples_by_id = {}

    for i, c in enumerate(corpus, start=1):
        did = c["document_id"]
        if did in triples_by_id:
            continue
        if c["full_text"] in by_p:
            triples_by_id[did] = by_p[c["full_text"]]
            continue
        raw, _ = client.chat(
            [{"role": "user", "content": EXTRACT_OPENIE_PROMPT.format(doc=c["full_text"][:2000])}],
            temperature=0.0,
            max_tokens=260,
        )
        m = re.search(r"\{.*\}", raw or "", flags=re.DOTALL)
        trips = []
        if m:
            try:
                obj = json.loads(m.group(0))
                trips = [t[:3] for t in (obj.get("triples") or []) if isinstance(t, list) and len(t) >= 3][:10]
            except Exception:
                trips = []
        triples_by_id[did] = trips
        if i % 50 == 0 or i == len(corpus):
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            ckpt.write_text(json.dumps(triples_by_id, ensure_ascii=False), encoding="utf-8")
            print(f"[T2RAG] Extracted propositions {i}/{len(corpus)}", flush=True)

    propositions: list[str] = []
    prop_owner: list[int] = []
    for u, c in enumerate(corpus):
        did = c["document_id"]
        trips = triples_by_id.get(did, [])
        added = 0
        for t in trips:
            if isinstance(t, (list, tuple)) and len(t) >= 3:
                prop = f"{t[0]} {t[1]} {t[2]}".strip()
                if prop:
                    propositions.append(prop)
                    prop_owner.append(u)
                    added += 1
        if added == 0:
            propositions.append(c["title"] or c["text"][:200])
            prop_owner.append(u)

    prop_embs = client.embed(propositions)
    doc_embs = client.embed([c["full_text"] for c in corpus])

    index = {
        "doc_ids": doc_ids,
        "prop_owner": np.array(prop_owner, dtype=np.int32),
        "prop_embs": prop_embs.astype(np.float32),
        "doc_embs": doc_embs.astype(np.float32),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as f:
        pickle.dump(index, f)
    print(f"[T2RAG] Built & cached proposition index: {len(propositions)} propositions for {len(doc_ids)} docs", flush=True)
    return index


def clues_to_propositions(clues: list[dict[str, str]]) -> list[str]:
    props = []
    for cl in clues:
        parts = [
            cl[k].strip()
            for k in ("subject", "predicate", "object")
            if cl.get(k) and not cl[k].strip().startswith("?")
        ]
        if parts:
            props.append(" ".join(parts))
    return props


def t2rag_retrieve(
    client: LocalOpenAIClient,
    question: str,
    corpus: list[dict[str, Any]],
    index: dict[str, Any],
    top_k: int = 5,
    max_steps: int = 3,
) -> list[str]:
    doc_ids = index["doc_ids"]
    prop_embs = index["prop_embs"]
    prop_owner = index["prop_owner"]
    doc_embs = index["doc_embs"]

    # Step 1: Reason about the query and form placeholder triples
    raw_t, _ = client.chat(
        [{"role": "user", "content": REASON_AND_FORM_TRIPLES_PROMPT.format(query=question)}],
        temperature=0.0,
        max_tokens=280,
    )
    triples = parse_pipe_triples(raw_t)
    fuzzy = [t for t in triples if sum(v.count("?") for v in t.values()) >= 2]
    traceable = [t for t in triples if sum(v.count("?") for v in t.values()) <= 1]

    collected: list[int] = []
    seen: set[int] = set()

    def retrieve_for_props(q_props: list[str], budget: int) -> list[int]:
        if not q_props:
            return []
        qe = client.embed(q_props)
        sims = prop_embs @ qe.T  # (P, Q)
        max_sims = sims.max(axis=1)
        order = np.argsort(-max_sims)
        newly: list[int] = []
        for pi in order:
            u = int(prop_owner[int(pi)])
            if u not in seen:
                seen.add(u)
                collected.append(u)
                newly.append(u)
                if len(newly) >= budget or len(collected) >= top_k:
                    break
        return newly

    # Step 1 retrieval using traceable/resolved clues + cleaned question
    step1_props = clues_to_propositions(traceable) + [question]
    step1_budget = top_k if not fuzzy else max(2, top_k - 2)
    retrieve_for_props(step1_props, step1_budget)

    # Iterative fuzzy-clue resolution steps (T2RAG multi-step reasoning)
    for _step in range(1, max_steps):
        if not fuzzy or len(collected) >= top_k:
            break
        ctx_snip = "\n\n".join(
            f"[{corpus[u]['title']}] {corpus[u]['text'][:700]}" for u in collected[-3:]
        )
        fuzzy_str = "\n".join(f"{t['subject']} | {t['predicate']} | {t['object']}" for t in fuzzy)
        raw_res, _ = client.chat(
            [{"role": "user", "content": RESOLVE_FUZZY_PROMPT.format(passages=ctx_snip, fuzzy_triples=fuzzy_str)}],
            temperature=0.0,
            max_tokens=200,
        )
        resolved = parse_pipe_triples(raw_res)
        next_trace = [t for t in resolved if sum(v.count("?") for v in t.values()) <= 1]
        next_fuzzy = [t for t in resolved if sum(v.count("?") for v in t.values()) >= 2]
        if next_trace:
            retrieve_for_props(clues_to_propositions(next_trace), top_k - len(collected))
        fuzzy = next_fuzzy
        if not next_trace:
            break

    # Dense fallback if fewer than top_k docs collected
    if len(collected) < top_k:
        q_emb = client.embed([question])[0]
        d_sims = doc_embs @ q_emb
        for u in np.argsort(-d_sims).tolist():
            if u not in seen:
                seen.add(u)
                collected.append(u)
            if len(collected) >= top_k:
                break
    return [doc_ids[u] for u in collected[:top_k]]


def main() -> None:
    ap = argparse.ArgumentParser(description="Chapter 4 T2RAG (ACL 2026 Findings) Runner")
    ap.add_argument("--dataset", choices=("tmm", "tmr"), required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--llm-model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--embed-model", default="BAAI/bge-m3")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--smoke-corpus", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    bench = load_benchmark(args.dataset, limit=args.limit, smoke_corpus=args.smoke_corpus)
    if args.dry_run:
        print(json.dumps({
            "method": "T2RAG",
            "dataset": args.dataset,
            "samples": len(bench["samples"]),
            "corpus": len(bench["corpus"]),
            "top_k": args.top_k,
        }, ensure_ascii=False))
        return

    client = LocalOpenAIClient(base_url=args.base_url, llm_model=args.llm_model, embed_model=args.embed_model)
    cache_path = COMP_ROOT / "cache" / "t2rag" / f"{args.dataset}_n{len(bench['corpus'])}_props.pkl"

    t_idx0 = time.perf_counter()
    index = build_or_load_proposition_index(client, args.dataset, bench["corpus"], cache_path)
    index_time_s = time.perf_counter() - t_idx0

    out_path = Path(args.output)
    existing = load_existing_records(out_path) if args.resume else {}

    def _solve(sample: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        selected_ids = t2rag_retrieve(
            client, sample["question"], bench["corpus"], index, top_k=args.top_k, max_steps=args.max_steps
        )
        ret_time = time.perf_counter() - t0
        selected_docs = [bench["by_id"][did] for did in selected_ids]
        pred, raw_resp, qa_time = client.answer_qa(args.dataset, sample["question"], selected_docs)
        return evaluate_record(
            args.dataset,
            sample,
            pred,
            selected_ids,
            bench["spec_by_event"],
            raw_response=raw_resp,
            retrieval_time_s=ret_time,
            qa_time_s=qa_time,
        )

    payload = run_concurrent_samples(
        bench["samples"],
        existing,
        _solve,
        workers=args.workers,
        out_path=out_path,
        method="T2RAG",
        dataset=args.dataset,
        dataset_name=bench["dataset_name"],
        config=vars(args),
        index_time_s=index_time_s,
    )
    print(json.dumps(payload["summary"]["overall"], ensure_ascii=False))


if __name__ == "__main__":
    main()
