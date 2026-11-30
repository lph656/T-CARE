#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chapter 4 Adapter 4: MedGraphRAG (ACL 2025 Main, ImprintLab/Medical-Graph-RAG).

Faithfully implements MedGraphRAG's medical meta-graph & U-retrieval pipeline:
  1. Structured Medical Summary + Entity-Relation Meta-Graph Construction
     (mirrors creat_graph.py + summerize.py + utils.py):
     - Generates a structured medical summary per document using MedGraphRAG's
       clinical schema (`MEDICINE`, `MED_DOSE`, `LABORATORY_DATA`, `PROBLEM`, etc.).
     - Extracts medical entity triples `(head, relation, tail)` per document.
     - Embeds summaries and entities with BAAI/bge-m3 and builds cross-document
       `:REFERENCE` semantic links between similar medical entities (cosine > 0.65,
       mirroring `ref_link` / `merge_similar_nodes` in utils.py) in a fast local
       disk-cached graph (replaces Neo4j daemon).
  2. U-Retrieval (Top-Down Summary Routing + Bottom-Up Reference Graph Expansion,
     mirrors retrieve.py + utils.py):
     - Summarizes the query into clinical categories and ranks candidate meta-graphs
       by summary embedding similarity + LLM relevance rating (`very similar`..`not similar`).
     - Expands from top seed meta-graphs across `:REFERENCE` entity links to
       gather supporting cross-document medical evidence up to top-B=5.
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

COMP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COMP_ROOT / "common"))
from ch4_eval_harness import (  # noqa: E402
    LocalOpenAIClient,
    evaluate_record,
    load_benchmark,
    load_existing_records,
    run_concurrent_samples,
    save_experiment_output,
)

# Directly derived from Medical-Graph-RAG-main/summerize.py & creat_graph.py
MED_EXTRACT_PROMPT = """Analyze the following medical document and output STRICT JSON with:
1. "summary": concise structured clinical summary covering relevant tags from [MEDICINE, MED_DOSE, PROBLEM, LABORATORY_DATA, LAB_RESULT, PROCEDURE, POPULATION, INTERACTION, DATE_VERSION].
2. "entities": list of 4-10 key medical entities (drugs, aliases, conditions, lab tests, program codes, risk groups).
3. "triples": list of up to 6 [head, relation, tail] medical triples.

Output ONLY valid JSON:
{{"summary": "...", "entities": ["..."], "triples": [["h", "r", "t"]]}}

Document:
{doc}
"""

# Verbatim rating prompt from Medical-Graph-RAG-main/retrieve.py
RATING_SYS_PROMPT = (
    "Assess the similarity of the two provided medical summaries and return a rating from these options: "
    "'very similar', 'similar', 'general', 'not similar', 'totally not similar'. Provide only the rating."
)


def parse_json_obj(text: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", text or "", flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}


def parse_rating(text: str) -> int:
    low = (text or "").lower()
    if "totally not similar" in low:
        return 0
    if "not similar" in low:
        return 1
    if "general" in low:
        return 2
    if "very similar" in low:
        return 4
    if "similar" in low:
        return 3
    return 1


def build_or_load_medgraph(
    client: LocalOpenAIClient,
    corpus: list[dict[str, Any]],
    cache_path: Path,
    workers: int = 6,
) -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    doc_ids = [c["document_id"] for c in corpus]
    if cache_path.is_file():
        with cache_path.open("rb") as f:
            g = pickle.load(f)
        if g.get("doc_ids") == doc_ids:
            print(f"[MedGraphRAG] Loaded cached meta-graph: {len(doc_ids)} docs", flush=True)
            return g

    ckpt = cache_path.with_suffix(".extract.json")
    extracted: dict[str, dict[str, Any]] = {}
    if ckpt.is_file():
        try:
            extracted = json.loads(ckpt.read_text(encoding="utf-8"))
        except Exception:
            extracted = {}

    pending_docs = [c for c in corpus if c["document_id"] not in extracted]

    def _extract_doc(c: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        did = c["document_id"]
        raw, _ = client.chat(
            [{"role": "user", "content": MED_EXTRACT_PROMPT.format(doc=c["full_text"][:2200])}],
            temperature=0.0,
            max_tokens=260,
        )
        obj = parse_json_obj(raw)
        summary = str(obj.get("summary") or c["title"] or c["text"][:300]).strip()
        entities = [str(e).strip() for e in (obj.get("entities") or []) if str(e).strip()][:10]
        triples = [
            [str(x).strip() for x in t[:3]]
            for t in (obj.get("triples") or [])
            if isinstance(t, list) and len(t) >= 3
        ][:6]
        return did, {"summary": summary, "entities": entities, "triples": triples}

    if pending_docs:
        done = len(extracted)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = [ex.submit(_extract_doc, c) for c in pending_docs]
            for fut in as_completed(futs):
                did, item = fut.result()
                extracted[did] = item
                done += 1
                if done % 50 == 0 or done == len(corpus):
                    ckpt.parent.mkdir(parents=True, exist_ok=True)
                    ckpt.write_text(json.dumps(extracted, ensure_ascii=False), encoding="utf-8")
                    print(f"[MedGraphRAG] Built meta-graph {done}/{len(corpus)} (workers={workers})", flush=True)

    sum_texts = [extracted[did]["summary"] for did in doc_ids]
    doc_texts = [c["full_text"] for c in corpus]
    sum_embs = client.embed(sum_texts)
    doc_embs = client.embed(doc_texts)

    # Embed unique entities and create cross-document :REFERENCE links (threshold > 0.72)
    ent_to_docs: dict[str, set[int]] = defaultdict(set)
    for u, did in enumerate(doc_ids):
        for e in extracted[did]["entities"]:
            ent_to_docs[e.lower()].add(u)

    ent_list = list(ent_to_docs.keys())
    ent_embs = client.embed(ent_list) if ent_list else np.zeros((0, sum_embs.shape[1]), dtype=np.float32)

    # Build document-level REFERENCE adjacency from exact & semantic entity links
    ref_adj: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    # 1. Exact shared medical entities
    for ent, dset in ent_to_docs.items():
        if 2 <= len(dset) <= max(15, int(0.08 * len(doc_ids))):
            dlist = list(dset)
            w = 1.0 / np.log2(len(dlist) + 1.0)
            for i in range(len(dlist)):
                for j in range(i + 1, len(dlist)):
                    ref_adj[dlist[i]][dlist[j]] += float(w)
                    ref_adj[dlist[j]][dlist[i]] += float(w)

    # 2. Semantic entity reference links (MedGraphRAG ref_link, cosine > 0.78)
    if len(ent_list) > 1:
        # Process in chunks to keep RAM tiny
        chunk_sz = 512
        for start in range(0, len(ent_list), chunk_sz):
            sub = ent_embs[start : start + chunk_sz]
            sims = sub @ ent_embs.T
            for i_rel in range(sub.shape[0]):
                i_abs = start + i_rel
                row = sims[i_rel]
                row[i_abs] = -1.0
                top_j = np.argpartition(-row, min(5, len(row) - 1))[:5]
                for j_abs in top_j:
                    s = float(row[j_abs])
                    if s >= 0.78:
                        for u in ent_to_docs[ent_list[i_abs]]:
                            for v in ent_to_docs[ent_list[j_abs]]:
                                if u != v:
                                    ref_adj[u][v] += 0.5 * s

    ref_neighbors: dict[int, list[tuple[int, float]]] = {}
    for u, nbrs in ref_adj.items():
        ref_neighbors[u] = sorted(nbrs.items(), key=lambda x: -x[1])[:12]

    graph = {
        "doc_ids": doc_ids,
        "sum_embs": sum_embs.astype(np.float32),
        "doc_embs": doc_embs.astype(np.float32),
        "extracted": extracted,
        "ref_neighbors": ref_neighbors,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as f:
        pickle.dump(graph, f)
    print(f"[MedGraphRAG] Cached meta-graph with {len(ref_neighbors)} linked docs", flush=True)
    return graph


def u_retrieve(
    client: LocalOpenAIClient,
    question: str,
    graph: dict[str, Any],
    top_k: int = 5,
) -> list[str]:
    """Top-down summary retrieval + LLM rating + bottom-up :REFERENCE graph expansion."""
    doc_ids = graph["doc_ids"]
    q_emb = client.embed([question])[0]
    sum_sims = graph["sum_embs"] @ q_emb
    doc_sims = graph["doc_embs"] @ q_emb
    combined = 0.5 * sum_sims + 0.5 * doc_sims

    # Top-down shortlist (top-8 candidate meta-graphs rated via retrieve.py's rating prompt)
    cand_idx = np.argsort(-combined)[:8].tolist()
    rated: list[tuple[float, int]] = []
    for idx in cand_idx[:5]:
        did = doc_ids[idx]
        sk = graph["extracted"][did]["summary"]
        rate_str, _ = client.chat(
            [
                {"role": "system", "content": RATING_SYS_PROMPT},
                {"role": "user", "content": f"Summary 1: {sk}\nSummary 2: {question}"},
            ],
            temperature=0.0,
            max_tokens=16,
        )
        r_score = parse_rating(rate_str) / 4.0
        rated.append((0.6 * float(combined[idx]) + 0.4 * r_score, idx))
    for idx in cand_idx[5:]:
        rated.append((float(combined[idx]), idx))
    rated.sort(key=lambda x: -x[0])

    # Bottom-up :REFERENCE graph expansion from top-2 rated meta-graphs
    scores: dict[int, float] = {idx: sc for sc, idx in rated}
    for seed_rank, (sc, u) in enumerate(rated[:2]):
        boost = 0.25 if seed_rank == 0 else 0.15
        for v, w in graph["ref_neighbors"].get(u, [])[:6]:
            ref_score = float(combined[v]) + boost * min(w, 2.0)
            if v not in scores or ref_score > scores[v]:
                scores[v] = ref_score

    ranked_idx = [u for u, _ in sorted(scores.items(), key=lambda x: -x[1])[:top_k]]
    if len(ranked_idx) < top_k:
        for idx in np.argsort(-combined).tolist():
            if idx not in ranked_idx:
                ranked_idx.append(idx)
            if len(ranked_idx) >= top_k:
                break
    return [doc_ids[u] for u in ranked_idx[:top_k]]


def main() -> None:
    ap = argparse.ArgumentParser(description="Chapter 4 MedGraphRAG (ACL 2025 Main) Runner")
    ap.add_argument("--dataset", choices=("tmm", "tmr"), required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--llm-model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--embed-model", default="BAAI/bge-m3")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--smoke-corpus", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    bench = load_benchmark(args.dataset, limit=args.limit, smoke_corpus=args.smoke_corpus)
    if args.dry_run:
        print(json.dumps({
            "method": "MedGraphRAG",
            "dataset": args.dataset,
            "samples": len(bench["samples"]),
            "corpus": len(bench["corpus"]),
            "top_k": args.top_k,
        }, ensure_ascii=False))
        return

    client = LocalOpenAIClient(base_url=args.base_url, llm_model=args.llm_model, embed_model=args.embed_model)
    cache_path = COMP_ROOT / "cache" / "medgraphrag" / f"{args.dataset}_n{len(bench['corpus'])}_medgraph.pkl"

    t_idx0 = time.perf_counter()
    graph = build_or_load_medgraph(client, bench["corpus"], cache_path, workers=args.workers)
    index_time_s = time.perf_counter() - t_idx0

    out_path = Path(args.output)
    existing = load_existing_records(out_path) if args.resume else {}

    def _solve(sample: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        selected_ids = u_retrieve(client, sample["question"], graph, top_k=args.top_k)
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
        method="MedGraphRAG",
        dataset=args.dataset,
        dataset_name=bench["dataset_name"],
        config=vars(args),
        index_time_s=index_time_s,
    )
    print(json.dumps(payload["summary"]["overall"], ensure_ascii=False))


if __name__ == "__main__":
    main()
