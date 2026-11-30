#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chapter 4 Adapter 2: HopRAG (ACL 2025 Findings, LIU-Hao-2002/HopRAG).

Faithfully implements HopRAG's logic-aware passage graph & retrieve-reason-prune:
  1. Offline Graph Construction (HopBuilder.py):
     - For each passage node, uses LLM to generate `answerable_questions` (facts
       directly answered by this passage) and `pending_questions` (logical follow-up
       questions requiring another passage) + keywords.
     - Embeds passages, answerable questions, and pending questions with BGE-M3.
     - Connects directed logical edges u -> v by matching pending_q(u) to
       answerable_q(v) via dense cosine + sparse keyword similarity (top-2
       cross-document links per pending question, identical to HopBuilder.py).
     - Stores the graph in a fast local disk cache (replaces Neo4j daemon).
  2. Online Retrieve-Reason-Prune BFS Traversal (HopRetriever.py):
     - Starts from hybrid dense+sparse entry nodes.
     - Multi-hop BFS (`max_hop=3`) using HopRAG's `llm_choice_query` decision
       prompt (Not Needed / Lack Queries / Follow-up edge index) to hop across
       logical pseudo-query edges and prune unhelpful candidates down to top-B=5.
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
import time
from collections import deque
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


PSEUDO_QA_PROMPT = """You are building a HopRAG logic-aware passage graph. Read the medical passage below and output STRICT JSON with three fields:
1. "keywords": list of 4-8 concise key medical entities, drug names, program codes, or clinical terms in the passage.
2. "answerable": list of 2-3 specific factual questions whose answers are directly contained in this passage.
3. "pending": list of 2-3 follow-up questions raised by entities/references in this passage whose answers must come from OTHER related documents (e.g., current drug label, dosing, monitoring, or linked advisory).

Output ONLY valid JSON:
{{"keywords": ["..."], "answerable": ["..."], "pending": ["..."]}}

Passage:
{passage}
"""

# Adapted verbatim in structure from HopRAG-master/config.py (llm_choice_query)
LLM_CHOICE_PROMPT = """You are a question-answering bot performing multi-hop graph traversal.
Given a user Question, a Background Passage, and a numbered dictionary of Follow-up Questions (outgoing logical edges to other passages):
Step 1: If the Background Passage is NOT needed or irrelevant to the Question, reply: {{"Decision": "Not Needed"}}
Step 2: If the Background Passage IS relevant, check if one of the Follow-up Questions directly leads to missing information needed for the Question:
  - If YES, reply with its integer index: {{"Decision": "<index>"}}
  - If NONE of the follow-up questions help, reply: {{"Decision": "Lack Queries"}}

Respond strictly in JSON format.
Question: {query}
Background Passage: {node_content}
Follow-up Dictionary: {choices}
"""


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


def tokenize_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9][a-z0-9\-_]{1,}", (text or "").lower()))


def sparse_sim(set_a: set[str], set_b: set[str]) -> float:
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / float(len(set_a | set_b))


def build_or_load_hoprag_graph(
    client: LocalOpenAIClient,
    corpus: list[dict[str, Any]],
    cache_path: Path,
    workers: int = 6,
) -> dict[str, Any]:
    """Build or load cached HopRAG passage graph (nodes + pending->answerable logical edges)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    doc_ids = [c["document_id"] for c in corpus]
    if cache_path.is_file():
        with cache_path.open("rb") as f:
            g = pickle.load(f)
        if g.get("doc_ids") == doc_ids:
            print(f"[HopRAG] Loaded cached graph: {len(doc_ids)} nodes, {g['num_edges']} edges", flush=True)
            return g

    # Incremental checkpoint for per-doc pseudo-QA extraction so long builds resume safely
    qa_ckpt = cache_path.with_suffix(".pseudo_qa.json")
    qa_map: dict[str, dict[str, Any]] = {}
    if qa_ckpt.is_file():
        try:
            qa_map = json.loads(qa_ckpt.read_text(encoding="utf-8"))
        except Exception:
            qa_map = {}

    pending_docs = [c for c in corpus if c["document_id"] not in qa_map]

    def _extract_one(c: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        did = c["document_id"]
        snippet = c["full_text"][:2200]
        raw, _ = client.chat(
            [{"role": "user", "content": PSEUDO_QA_PROMPT.format(passage=snippet)}],
            temperature=0.0,
            max_tokens=240,
        )
        parsed = parse_json_obj(raw)
        kws = [str(x).strip() for x in (parsed.get("keywords") or []) if str(x).strip()][:8]
        ans_q = [str(x).strip() for x in (parsed.get("answerable") or []) if str(x).strip()][:3]
        pen_q = [str(x).strip() for x in (parsed.get("pending") or []) if str(x).strip()][:3]
        if not ans_q:
            ans_q = [f"What does {c['title'] or did} state?"]
        if not pen_q:
            pen_q = [f"What related label or guidance applies to {c['title'] or did}?"]
        return did, {"keywords": kws, "answerable": ans_q, "pending": pen_q}

    if pending_docs:
        done = len(qa_map)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = [ex.submit(_extract_one, c) for c in pending_docs]
            for fut in as_completed(futs):
                did, item = fut.result()
                qa_map[did] = item
                done += 1
                if done % 50 == 0 or done == len(corpus):
                    qa_ckpt.parent.mkdir(parents=True, exist_ok=True)
                    qa_ckpt.write_text(json.dumps(qa_map, ensure_ascii=False), encoding="utf-8")
                    print(f"[HopRAG] Extracted pseudo-QA {done}/{len(corpus)} (workers={workers})", flush=True)

    # Embed all passages, answerable questions, and pending questions
    node_embs = client.embed([c["full_text"] for c in corpus])
    node_kw_sets = [tokenize_set(" ".join(qa_map[did]["keywords"]) + " " + c["title"]) for did, c in zip(doc_ids, corpus)]

    ans_texts, ans_owner = [], []
    pen_texts, pen_owner = [], []
    for u, did in enumerate(doc_ids):
        for q in qa_map[did]["answerable"]:
            ans_texts.append(q)
            ans_owner.append(u)
        for q in qa_map[did]["pending"]:
            pen_texts.append(q)
            pen_owner.append(u)

    ans_embs = client.embed(ans_texts)
    pen_embs = client.embed(pen_texts)

    # Vectorized pending -> answerable edge matching (mirrors HopBuilder.py lines 197-235)
    # Match each pending question to top-2 answerable questions in OTHER documents
    adj: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(doc_ids))}
    edge_questions: list[str] = []
    edge_targets: list[int] = []
    edge_embs_list: list[np.ndarray] = []

    sim_mat = pen_embs @ ans_embs.T  # (P, A)
    ans_owner_arr = np.array(ans_owner, dtype=np.int32)
    for p_idx, u in enumerate(pen_owner):
        row_sims = sim_mat[p_idx].copy()
        row_sims[ans_owner_arr == u] = -1e9  # cross-doc edge
        cand_a = np.argsort(-row_sims)[:8]
        scored = []
        for a_idx in cand_a:
            v = int(ans_owner[a_idx])
            if v == u:
                continue
            sp = sparse_sim(node_kw_sets[u], node_kw_sets[v])
            total = float(row_sims[a_idx]) + 0.35 * sp
            scored.append((total, v, int(a_idx)))
        scored.sort(key=lambda x: -x[0])
        for score, v, a_idx in scored[:2]:
            adj[u].append({
                "target": v,
                "question": ans_texts[a_idx],
                "pending": pen_texts[p_idx],
                "score": round(score, 4),
                "emb_idx": len(edge_questions),
            })
            edge_questions.append(ans_texts[a_idx])
            edge_targets.append(v)
            edge_embs_list.append(pen_embs[p_idx])

    # Deduplicate parallel edges (u -> v) keeping highest score
    total_edges = 0
    for u in adj:
        best_by_v: dict[int, dict[str, Any]] = {}
        for e in adj[u]:
            v = e["target"]
            if v not in best_by_v or e["score"] > best_by_v[v]["score"]:
                best_by_v[v] = e
        adj[u] = sorted(best_by_v.values(), key=lambda x: -x["score"])[:10]
        total_edges += len(adj[u])

    edge_embs = np.stack(edge_embs_list, axis=0).astype(np.float32) if edge_embs_list else np.zeros((0, node_embs.shape[1]), dtype=np.float32)
    graph = {
        "doc_ids": doc_ids,
        "node_embs": node_embs.astype(np.float32),
        "node_kw_sets": node_kw_sets,
        "adj": adj,
        "edge_embs": edge_embs,
        "edge_targets": edge_targets,
        "num_edges": total_edges,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as f:
        pickle.dump(graph, f)
    print(f"[HopRAG] Built & cached graph: {len(doc_ids)} nodes, {total_edges} edges", flush=True)
    return graph


def hoprag_retrieve(
    client: LocalOpenAIClient,
    question: str,
    corpus: list[dict[str, Any]],
    graph: dict[str, Any],
    top_k: int = 5,
    max_hop: int = 3,
) -> list[str]:
    q_emb = client.embed([question])[0]
    q_toks = tokenize_set(question)
    doc_ids = graph["doc_ids"]
    node_sims = graph["node_embs"] @ q_emb

    # Hybrid dense + sparse entry node scoring (HopRetriever.py find_entry_node)
    sparse_scores = np.array([sparse_sim(q_toks, ks) for ks in graph["node_kw_sets"]], dtype=np.float32)
    hybrid_scores = node_sims + 0.25 * sparse_scores

    # Also boost nodes targeted by top query-matching logical edges
    if len(graph["edge_targets"]) > 0:
        e_sims = graph["edge_embs"] @ q_emb
        top_e = np.argsort(-e_sims)[:15]
        for ei in top_e:
            tgt = graph["edge_targets"][int(ei)]
            hybrid_scores[tgt] = max(float(hybrid_scores[tgt]), float(e_sims[ei]))

    entry_nodes = np.argsort(-hybrid_scores)[:3].tolist()
    visited: set[int] = set(entry_nodes)
    helpful: dict[int, float] = {}
    queue: deque[tuple[int, int]] = deque((u, 0) for u in entry_nodes)
    llm_calls = 0

    while queue and len(helpful) < top_k and llm_calls < 6:
        curr, hop = queue.popleft()
        out_edges = [e for e in graph["adj"].get(curr, []) if e["target"] not in visited]
        # Rank outgoing edges by similarity to query so LLM evaluates the most relevant follow-ups
        if out_edges and len(graph["edge_embs"]) > 0:
            out_edges = sorted(
                out_edges,
                key=lambda e: float(graph["edge_embs"][e["emb_idx"]] @ q_emb),
                reverse=True,
            )[:6]

        if not out_edges or hop >= max_hop:
            helpful.setdefault(curr, float(hybrid_scores[curr]))
            continue

        choices = {i + 1: e["question"] for i, e in enumerate(out_edges)}
        prompt = LLM_CHOICE_PROMPT.format(
            query=question,
            node_content=corpus[curr]["full_text"][:1400],
            choices=json.dumps(choices, ensure_ascii=False),
        )
        raw, _ = client.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=64)
        llm_calls += 1
        decision = str(parse_json_obj(raw).get("Decision", "")).strip()

        if decision.lower() == "not needed":
            # Prune non-helpful node
            continue
        # Otherwise current node is relevant/helpful
        helpful[curr] = float(hybrid_scores[curr]) + 0.5
        if decision.lower() != "lack queries":
            try:
                pick = int(re.findall(r"\d+", decision)[0])
                if 1 <= pick <= len(out_edges):
                    nxt = out_edges[pick - 1]["target"]
                    if nxt not in visited:
                        visited.add(nxt)
                        helpful[nxt] = float(hybrid_scores[nxt]) + 0.45
                        queue.append((nxt, hop + 1))
            except Exception:
                pass

    # Merge helpful nodes first, then backfill from hybrid dense+sparse ranking up to top_k
    ranked = sorted(helpful.items(), key=lambda x: -x[1])
    selected_idx = [u for u, _ in ranked[:top_k]]
    if len(selected_idx) < top_k:
        for u in np.argsort(-hybrid_scores).tolist():
            if u not in selected_idx:
                selected_idx.append(u)
            if len(selected_idx) >= top_k:
                break
    return [doc_ids[u] for u in selected_idx[:top_k]]


def main() -> None:
    ap = argparse.ArgumentParser(description="Chapter 4 HopRAG (ACL 2025 Findings) Runner")
    ap.add_argument("--dataset", choices=("tmm", "tmr"), required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--llm-model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--embed-model", default="BAAI/bge-m3")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--max-hop", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--smoke-corpus", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    bench = load_benchmark(args.dataset, limit=args.limit, smoke_corpus=args.smoke_corpus)
    if args.dry_run:
        print(json.dumps({
            "method": "HopRAG",
            "dataset": args.dataset,
            "samples": len(bench["samples"]),
            "corpus": len(bench["corpus"]),
            "top_k": args.top_k,
        }, ensure_ascii=False))
        return

    client = LocalOpenAIClient(base_url=args.base_url, llm_model=args.llm_model, embed_model=args.embed_model)
    cache_path = COMP_ROOT / "cache" / "hoprag" / f"{args.dataset}_n{len(bench['corpus'])}_graph.pkl"

    t_idx0 = time.perf_counter()
    graph = build_or_load_hoprag_graph(client, bench["corpus"], cache_path, workers=args.workers)
    index_time_s = time.perf_counter() - t_idx0

    out_path = Path(args.output)
    existing = load_existing_records(out_path) if args.resume else {}

    def _solve(sample: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        selected_ids = hoprag_retrieve(
            client, sample["question"], bench["corpus"], graph, top_k=args.top_k, max_hop=args.max_hop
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
        method="HopRAG",
        dataset=args.dataset,
        dataset_name=bench["dataset_name"],
        config=vars(args),
        index_time_s=index_time_s,
    )
    print(json.dumps(payload["summary"]["overall"], ensure_ascii=False))


if __name__ == "__main__":
    main()
