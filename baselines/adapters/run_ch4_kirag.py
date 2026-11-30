#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chapter 4 Adapter 9: KiRAG (ACL 2025 Main, jyfang6/kirag).

Faithfully implements KiRAG's Knowledge-Driven Iterative Retriever
(mirrors `kirag-main/retrieve.py` & `knowledge_graph/kg_generator.py`):
  1. Knowledge Triple Decomposition (`KGGenerator`, exact instruction from
     `kg_generator.py` lines 53-56):
     - Decomposes each corpus document into `<head entity; relation; tail entity>`
       triples (reusing Qwen2.5-14B HippoRAG OpenIE when available, or extracting fresh).
  2. Iterative Reasoning Chain Construction (max 3 hops):
     - Step t: retrieves top candidate documents using `query_t = question + reasoning_chain`.
     - Collects candidate knowledge triples from those documents and prompts the LLM
       to select the single most informative next triple `<h; r; t>` that bridges
       the remaining information gap (or STOP when sufficient).
     - Appends selected triple to `reasoning_chain` and updates `query_{t+1}`.
  3. Triple-Guided Document Ranking & Standardized QA:
     - Ranks documents by supporting selected reasoning-chain triples + dense
       similarity to the completed reasoning chain, keeping top-B=5 documents.
"""
from __future__ import annotations

import argparse
import glob
import json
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
    cached_embed_corpus,
    default_hipporag_root,
    evaluate_record,
    load_benchmark,
    load_existing_records,
    run_concurrent_samples,
    save_experiment_output,
)

# Exact instruction from kirag-main/knowledge_graph/kg_generator.py lines 53-56
KIRAG_KG_INSTRUCTION = (
    "You are a knowledge graph constructor tasked with extracting knowledge triples in the form of "
    "<head entity; relation; tail entity> from a document. Each triple denotes a specific relationship "
    "between entities or an event. Format your output ONLY as one triple per line in the form "
    "<head entity; relation; tail entity> (at most 10 triples).\n\nDocument:\n{doc}"
)

KIRAG_SELECT_PROMPT = """You are KiRAG's knowledge-driven iterative retriever.
Question: {question}
Current Reasoning Chain:
{chain}

Candidate Knowledge Triples (numbered):
{candidates}

Instructions:
- If the Current Reasoning Chain ALREADY contains all facts needed to answer the Question, reply ONLY: STOP
- Otherwise, select the ONE candidate triple index (1..{n_cand}) that best bridges the next missing step toward answering the Question. Reply ONLY with the integer index (e.g., 3).
"""


def _try_load_hipporag_openie(dataset: str, corpus_texts: set[str]) -> dict[str, list[str]]:
    hr_root = default_hipporag_root()
    pat = (
        str(hr_root / "outputs" / "*v5_final*" / "openie_results_ner_*.json")
        if dataset == "tmm"
        else str(hr_root / "outputs" / "*rmt_v1*" / "openie_results_ner_*.json")
    )
    for cand in sorted(glob.glob(pat)):
        try:
            data = json.loads(Path(cand).read_text(encoding="utf-8"))
            by_p: dict[str, list[str]] = {}
            for d in data.get("docs", []):
                p = d.get("passage")
                if p in corpus_texts:
                    fmt = []
                    for t in d.get("extracted_triples", []):
                        if isinstance(t, (list, tuple)) and len(t) >= 3:
                            fmt.append(f"<{t[0]}; {t[1]}; {t[2]}>")
                    by_p[p] = fmt[:12]
            if len(by_p) > 0:
                print(f"[KiRAG] Reused Qwen2.5-14B triples ({len(by_p)}/{len(corpus_texts)} docs) from {cand}", flush=True)
                return by_p
        except Exception:
            continue
    return {}


def build_or_load_kirag_triples(
    client: LocalOpenAIClient,
    dataset: str,
    corpus: list[dict[str, Any]],
    cache_path: Path,
) -> dict[str, list[str]]:
    if cache_path.is_file():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if all(c["document_id"] in data for c in corpus):
            print(f"[KiRAG] Loaded cached KG triples for {len(corpus)} docs", flush=True)
            return data

    corpus_texts = {c["full_text"] for c in corpus}
    by_p = _try_load_hipporag_openie(dataset, corpus_texts)

    triples_map: dict[str, list[str]] = {}
    if cache_path.is_file():
        try:
            triples_map = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            triples_map = {}

    for idx, c in enumerate(corpus, start=1):
        did = c["document_id"]
        if did in triples_map:
            continue
        if c["full_text"] in by_p:
            triples_map[did] = by_p[c["full_text"]]
            continue
        raw, _ = client.chat(
            [{"role": "user", "content": KIRAG_KG_INSTRUCTION.format(doc=c["full_text"][:2000])}],
            temperature=0.0,
            max_tokens=260,
        )
        found = re.findall(r"<[^<>]+;[^<>]+;[^<>]+>", raw or "")
        if not found:
            found = [f"<{c['title']}; states; {c['text'][:120]}>"]
        triples_map[did] = found[:10]
        if idx % 50 == 0 or idx == len(corpus):
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(triples_map, ensure_ascii=False), encoding="utf-8")
            print(f"[KiRAG] Extracted triples {idx}/{len(corpus)}", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(triples_map, ensure_ascii=False), encoding="utf-8")
    return triples_map


def kirag_iterative_retrieve(
    client: LocalOpenAIClient,
    question: str,
    doc_ids: list[str],
    doc_embs: np.ndarray,
    triples_map: dict[str, list[str]],
    top_k: int = 5,
    max_steps: int = 3,
) -> tuple[list[str], list[str]]:
    reasoning_chain: list[str] = []
    chain_doc_scores: dict[int, float] = {}
    used_triples: set[str] = set()

    for step in range(max_steps):
        cur_query = question if not reasoning_chain else f"{question} " + " ".join(reasoning_chain)
        q_emb = client.embed([cur_query])[0]
        sims = doc_embs @ q_emb
        cand_docs = np.argsort(-sims)[:6].tolist()

        # Gather candidate triples from top retrieved docs
        cand_triples: list[tuple[str, int, float]] = []
        for rank, u in enumerate(cand_docs):
            did = doc_ids[u]
            # Accumulate retrieval score across iterative steps
            chain_doc_scores[u] = chain_doc_scores.get(u, 0.0) + float(sims[u]) / (1.0 + 0.25 * rank)
            for t in triples_map.get(did, [])[:4]:
                if t not in used_triples:
                    cand_triples.append((t, u, float(sims[u])))
        if not cand_triples:
            break
        cand_triples = cand_triples[:12]

        chain_str = "\n".join(f"- {t}" for t in reasoning_chain) if reasoning_chain else "(empty)"
        cand_str = "\n".join(f"{i + 1}. {t}" for i, (t, _, _) in enumerate(cand_triples))
        raw, _ = client.chat(
            [{
                "role": "user",
                "content": KIRAG_SELECT_PROMPT.format(
                    question=question,
                    chain=chain_str,
                    candidates=cand_str,
                    n_cand=len(cand_triples),
                ),
            }],
            temperature=0.0,
            max_tokens=24,
        )
        ans = (raw or "").strip().upper()
        if "STOP" in ans:
            break
        nums = re.findall(r"\d+", ans)
        if not nums:
            break
        pick = int(nums[0])
        if 1 <= pick <= len(cand_triples):
            chosen_t, owner_u, _ = cand_triples[pick - 1]
            reasoning_chain.append(chosen_t)
            used_triples.add(chosen_t)
            # Strongly boost the supporting document of the selected reasoning triple
            chain_doc_scores[owner_u] = chain_doc_scores.get(owner_u, 0.0) + 2.0
        else:
            break

    # Final triple-guided document ranking
    final_q = question if not reasoning_chain else f"{question} " + " ".join(reasoning_chain)
    final_emb = client.embed([final_q])[0]
    final_sims = doc_embs @ final_emb
    for u in np.argsort(-final_sims)[:15].tolist():
        chain_doc_scores[u] = chain_doc_scores.get(u, 0.0) + float(final_sims[u])

    ranked = sorted(chain_doc_scores.items(), key=lambda x: -x[1])
    selected_idx = [u for u, _ in ranked[:top_k]]
    if len(selected_idx) < top_k:
        for u in np.argsort(-final_sims).tolist():
            if u not in selected_idx:
                selected_idx.append(u)
            if len(selected_idx) >= top_k:
                break
    return [doc_ids[u] for u in selected_idx[:top_k]], reasoning_chain


def main() -> None:
    ap = argparse.ArgumentParser(description="Chapter 4 KiRAG (ACL 2025 Main) Runner")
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
            "method": "KiRAG",
            "dataset": args.dataset,
            "samples": len(bench["samples"]),
            "corpus": len(bench["corpus"]),
            "top_k": args.top_k,
        }, ensure_ascii=False))
        return

    client = LocalOpenAIClient(base_url=args.base_url, llm_model=args.llm_model, embed_model=args.embed_model)
    cache_dir = COMP_ROOT / "cache" / "kirag"
    tag = f"{args.dataset}_n{len(bench['corpus'])}"

    t_idx0 = time.perf_counter()
    doc_ids, doc_embs = cached_embed_corpus(client, bench["corpus"], cache_dir / f"{tag}_docs.npz")
    triples_map = build_or_load_kirag_triples(
        client, args.dataset, bench["corpus"], cache_dir / f"{tag}_triples.json"
    )
    index_time_s = time.perf_counter() - t_idx0

    out_path = Path(args.output)
    existing = load_existing_records(out_path) if args.resume else {}

    def _solve(sample: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        selected_ids, chain = kirag_iterative_retrieve(
            client, sample["question"], doc_ids, doc_embs, triples_map, top_k=args.top_k, max_steps=args.max_steps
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
            extra={"reasoning_chain": chain},
        )

    payload = run_concurrent_samples(
        bench["samples"],
        existing,
        _solve,
        workers=args.workers,
        out_path=out_path,
        method="KiRAG",
        dataset=args.dataset,
        dataset_name=bench["dataset_name"],
        config=vars(args),
        index_time_s=index_time_s,
    )
    print(json.dumps(payload["summary"]["overall"], ensure_ascii=False))


if __name__ == "__main__":
    main()
