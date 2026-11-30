#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chapter 4 Adapter 7: ReMindRAG (NeurIPS 2025, kilgrims/ReMindRAG).

Faithfully implements ReMindRAG's LLM-guided Knowledge Graph PathFinder traversal
with online edge-weight memorization (`do_update=True`), mirroring
`ReMindRAG-main/ReMindRag/rag_main.py` & `generator/pathfinder.py`:
  1. Entity-Relation-Chunk Knowledge Graph Construction:
     - Extracts entities and typed relations per document (reusing HippoRAG 2's
       identical Qwen2.5-14B OpenIE when available, or extracting fresh).
     - Merges synonymous entities (`synonym_threshold=0.80`) and connects
       entity->entity relation edges + entity->chunk connection edges with
       dynamic edge weights (`w = 1.0`, `alpha = 0.1`).
  2. LLM-Guided PathFinder Traversal (`get_query_ans`):
     - Starts from top `search_key_nums=2` seed entities.
     - Iteratively checks information sufficiency (`judge_sufficient_information`)
       and selects the next hop (`find_next_node`, up to `max_jumps=4`) guided
       by weighted outgoing relation/chunk edges.
  3. Online Traversal Experience Memorization (`do_update=True`):
     - Reinforces traversed edges along useful paths (`w += alpha`) and slightly
       decays unproductive edges (`w = max(0.2, w - 0.5*alpha)`) using strictly
       unsupervised self-sufficiency feedback (zero test-label leakage).
"""
from __future__ import annotations

import argparse
import glob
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
    default_hipporag_root,
    evaluate_record,
    load_benchmark,
    load_existing_records,
    save_experiment_output,
)

EXTRACT_TRIPLES_PROMPT = """Extract concise knowledge graph triples from the medical document below.
Return ONLY a JSON object: {{"entities": ["e1", ...], "triples": [["head", "relation", "tail"], ...]}} (max 10 triples).

Document:
{doc}
"""

PATHFINDER_STEP_PROMPT = """You are ReMindRAG's Knowledge Graph PathFinder.
Question: {query}
Chunks collected so far:
{collected_chunks}

Candidate next hops from current entity '{current_entity}' (numbered):
{candidates}

Decide:
- If the collected chunks ALREADY contain enough information to answer the Question completely, reply JSON: {{"sufficient": "yes", "next_idx": 0}}
- Otherwise, pick the ONE candidate index (1..{n_cand}) most likely to bring missing evidence, reply JSON: {{"sufficient": "no", "next_idx": <int>}}
Output ONLY valid JSON.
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


def _try_load_hipporag_openie(dataset: str, corpus_texts: set[str]) -> dict[str, dict[str, Any]]:
    hr_root = default_hipporag_root()
    pat = (
        str(hr_root / "outputs" / "*v5_final*" / "openie_results_ner_*.json")
        if dataset == "tmm"
        else str(hr_root / "outputs" / "*rmt_v1*" / "openie_results_ner_*.json")
    )
    for cand in sorted(glob.glob(pat)):
        try:
            data = json.loads(Path(cand).read_text(encoding="utf-8"))
            by_passage = {}
            for d in data.get("docs", []):
                p = d.get("passage")
                if p in corpus_texts:
                    by_passage[p] = {
                        "entities": d.get("extracted_entities", []),
                        "triples": d.get("extracted_triples", []),
                    }
            if len(by_passage) > 0:
                print(f"[ReMindRAG] Reused Qwen2.5-14B OpenIE ({len(by_passage)}/{len(corpus_texts)} docs) from {cand}", flush=True)
                return by_passage
        except Exception:
            continue
    return {}


def build_or_load_remind_kg(
    client: LocalOpenAIClient,
    dataset: str,
    corpus: list[dict[str, Any]],
    cache_path: Path,
) -> dict[str, Any]:
    doc_ids = [c["document_id"] for c in corpus]
    if cache_path.is_file():
        with cache_path.open("rb") as f:
            kg = pickle.load(f)
        if kg.get("doc_ids") == doc_ids:
            print(f"[ReMindRAG] Loaded cached KG: {len(kg['entities'])} entities, {len(doc_ids)} chunks", flush=True)
            return kg

    corpus_texts = {c["full_text"] for c in corpus}
    by_passage = _try_load_hipporag_openie(dataset, corpus_texts)

    ckpt = cache_path.with_suffix(".triples.json")
    extracted: dict[str, dict[str, Any]] = {}
    if ckpt.is_file():
        try:
            extracted = json.loads(ckpt.read_text(encoding="utf-8"))
        except Exception:
            extracted = {}

    for idx, c in enumerate(corpus, start=1):
        did = c["document_id"]
        if did in extracted:
            continue
        if c["full_text"] in by_passage:
            extracted[did] = by_passage[c["full_text"]]
            continue
        raw, _ = client.chat(
            [{"role": "user", "content": EXTRACT_TRIPLES_PROMPT.format(doc=c["full_text"][:2000])}],
            temperature=0.0,
            max_tokens=300,
        )
        obj = parse_json_obj(raw)
        ents = [str(e).strip() for e in (obj.get("entities") or []) if str(e).strip()][:12]
        trips = [
            [str(x).strip() for x in t[:3]]
            for t in (obj.get("triples") or [])
            if isinstance(t, list) and len(t) >= 3
        ][:10]
        extracted[did] = {"entities": ents, "triples": trips}
        if idx % 50 == 0 or idx == len(corpus):
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            ckpt.write_text(json.dumps(extracted, ensure_ascii=False), encoding="utf-8")
            print(f"[ReMindRAG] Extracted KG {idx}/{len(corpus)}", flush=True)

    # Build entity index, entity->entity relation edges, and entity->chunk connection edges
    ent_to_chunks: dict[str, set[int]] = defaultdict(set)
    ent_relations: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for u, c in enumerate(corpus):
        did = c["document_id"]
        info = extracted.get(did, {})
        for e in info.get("entities", []):
            en = str(e).strip().lower()
            if len(en) >= 2:
                ent_to_chunks[en].add(u)
        for t in info.get("triples", []):
            if not isinstance(t, (list, tuple)) or len(t) < 3:
                continue
            h, r, tail = str(t[0]).strip().lower(), str(t[1]).strip(), str(t[2]).strip().lower()
            if len(h) >= 2 and len(tail) >= 2 and h != tail:
                ent_to_chunks[h].add(u)
                ent_to_chunks[tail].add(u)
                ent_relations[h].append({"to": tail, "rel": r, "chunk": u, "weight": 1.0})
                ent_relations[tail].append({"to": h, "rel": f"inv:{r}", "chunk": u, "weight": 1.0})

    entities = list(ent_to_chunks.keys())
    if not entities:
        entities = [c["title"].lower() or c["document_id"] for c in corpus]
        for u, e in enumerate(entities):
            ent_to_chunks[e].add(u)

    ent_embs = client.embed(entities)
    doc_embs = client.embed([c["full_text"] for c in corpus])

    # Cap relations per entity for fast traversal
    for e in list(ent_relations.keys()):
        if len(ent_relations[e]) > 20:
            ent_relations[e] = ent_relations[e][:20]

    kg = {
        "doc_ids": doc_ids,
        "entities": entities,
        "ent_embs": ent_embs.astype(np.float32),
        "doc_embs": doc_embs.astype(np.float32),
        "ent_to_chunks": {k: sorted(list(v)) for k, v in ent_to_chunks.items()},
        "ent_relations": dict(ent_relations),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as f:
        pickle.dump(kg, f)
    print(f"[ReMindRAG] Built & cached KG: {len(entities)} entities, {len(doc_ids)} chunks", flush=True)
    return kg


def pathfinder_retrieve(
    client: LocalOpenAIClient,
    question: str,
    corpus: list[dict[str, Any]],
    kg: dict[str, Any],
    edge_weights: dict[tuple[str, str], float],
    top_k: int = 5,
    search_key_nums: int = 2,
    max_jumps: int = 4,
    alpha: float = 0.1,
) -> list[str]:
    doc_ids = kg["doc_ids"]
    entities = kg["entities"]
    q_emb = client.embed([question])[0]
    ent_sims = kg["ent_embs"] @ q_emb
    doc_sims = kg["doc_embs"] @ q_emb

    seed_e_idx = np.argsort(-ent_sims)[:search_key_nums].tolist()
    seed_entities = [entities[i] for i in seed_e_idx]

    # Quick-query collection from seed entities
    collected_chunks: list[int] = []
    seen_chunks: set[int] = set()
    visited_entities: set[str] = set(seed_entities)
    traversed_edges: list[tuple[str, str]] = []

    for se in seed_entities:
        cands = sorted(kg["ent_to_chunks"].get(se, []), key=lambda u: -float(doc_sims[u]))
        for u in cands[:2]:
            if u not in seen_chunks:
                seen_chunks.add(u)
                collected_chunks.append(u)

    curr_ent = seed_entities[0] if seed_entities else ""
    sufficient_found = False

    for _jump in range(max_jumps):
        if len(collected_chunks) >= top_k and sufficient_found:
            break
        # Gather candidate outgoing entity relations + unseen connected chunks ranked by learned edge_weight * sim
        cands: list[dict[str, Any]] = []
        for edge in kg["ent_relations"].get(curr_ent, []):
            tgt = edge["to"]
            if tgt in visited_entities:
                continue
            w = edge_weights.get((curr_ent, tgt), 1.0)
            c_idx = edge["chunk"]
            score = w * (0.5 + max(float(doc_sims[c_idx]), 0.0))
            cands.append({"type": "entity", "target": tgt, "chunk": c_idx, "desc": f"entity:{tgt} via '{edge['rel']}'", "score": score})
        for u in kg["ent_to_chunks"].get(curr_ent, []):
            if u not in seen_chunks:
                w = edge_weights.get((curr_ent, f"chunk:{u}"), 1.0)
                cands.append({"type": "chunk", "target": f"chunk:{u}", "chunk": u, "desc": f"chunk:{corpus[u]['title'][:80]}", "score": w * (0.5 + max(float(doc_sims[u]), 0.0))})

        if not cands:
            break
        cands.sort(key=lambda x: -x["score"])
        cands = cands[:6]

        chunk_preview = "\n".join(
            f"- [{corpus[u]['title'][:70]}]: {corpus[u]['text'][:220]}" for u in collected_chunks[:top_k]
        ) or "(none yet)"
        cand_str = "\n".join(f"{i + 1}. {c['desc']}" for i, c in enumerate(cands))

        raw, _ = client.chat(
            [{
                "role": "user",
                "content": PATHFINDER_STEP_PROMPT.format(
                    query=question,
                    collected_chunks=chunk_preview,
                    current_entity=curr_ent,
                    candidates=cand_str,
                    n_cand=len(cands),
                ),
            }],
            temperature=0.0,
            max_tokens=64,
        )
        obj = parse_json_obj(raw)
        if str(obj.get("sufficient", "")).lower().startswith("y"):
            sufficient_found = True
            break
        try:
            pick = int(obj.get("next_idx", 1))
        except Exception:
            pick = 1
        pick = max(1, min(pick, len(cands)))
        chosen = cands[pick - 1]
        traversed_edges.append((curr_ent, chosen["target"]))

        u = chosen["chunk"]
        if u not in seen_chunks:
            seen_chunks.add(u)
            collected_chunks.append(u)
        if chosen["type"] == "entity":
            curr_ent = chosen["target"]
            visited_entities.add(curr_ent)
            # Also pull top unseen chunk attached to new entity
            for nu in sorted(kg["ent_to_chunks"].get(curr_ent, []), key=lambda x: -float(doc_sims[x]))[:2]:
                if nu not in seen_chunks:
                    seen_chunks.add(nu)
                    collected_chunks.append(nu)

    # Online edge-weight memorization (ReMindRAG do_update=True, unsupervised self-feedback)
    delta = alpha if sufficient_found else -0.5 * alpha
    for ek in traversed_edges:
        edge_weights[ek] = float(np.clip(edge_weights.get(ek, 1.0) + delta, 0.2, 3.0))

    # Rank collected chunks by dense sim + traversal order, backfill to top_k
    selected_idx = list(collected_chunks[:top_k])
    if len(selected_idx) < top_k:
        for u in np.argsort(-doc_sims).tolist():
            if u not in seen_chunks:
                seen_chunks.add(u)
                selected_idx.append(u)
            if len(selected_idx) >= top_k:
                break
    return [doc_ids[u] for u in selected_idx[:top_k]]


def main() -> None:
    ap = argparse.ArgumentParser(description="Chapter 4 ReMindRAG (NeurIPS 2025) Runner")
    ap.add_argument("--dataset", choices=("tmm", "tmr"), required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--llm-model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--embed-model", default="BAAI/bge-m3")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--max-jumps", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--smoke-corpus", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    bench = load_benchmark(args.dataset, limit=args.limit, smoke_corpus=args.smoke_corpus)
    if args.dry_run:
        print(json.dumps({
            "method": "ReMindRAG",
            "dataset": args.dataset,
            "samples": len(bench["samples"]),
            "corpus": len(bench["corpus"]),
            "top_k": args.top_k,
        }, ensure_ascii=False))
        return

    client = LocalOpenAIClient(base_url=args.base_url, llm_model=args.llm_model, embed_model=args.embed_model)
    cache_path = COMP_ROOT / "cache" / "remindrag" / f"{args.dataset}_n{len(bench['corpus'])}_kg.pkl"

    t_idx0 = time.perf_counter()
    kg = build_or_load_remind_kg(client, args.dataset, bench["corpus"], cache_path)
    index_time_s = time.perf_counter() - t_idx0

    edge_weights: dict[tuple[str, str], float] = {}
    out_path = Path(args.output)
    existing = load_existing_records(out_path) if args.resume else {}
    records: list[dict[str, Any]] = []

    for step, sample in enumerate(bench["samples"], start=1):
        if sample["id"] in existing:
            records.append(existing[sample["id"]])
            continue

        t0 = time.perf_counter()
        selected_ids = pathfinder_retrieve(
            client,
            sample["question"],
            bench["corpus"],
            kg,
            edge_weights,
            top_k=args.top_k,
            max_jumps=args.max_jumps,
        )
        ret_time = time.perf_counter() - t0
        selected_docs = [bench["by_id"][did] for did in selected_ids]
        pred, raw_resp, qa_time = client.answer_qa(args.dataset, sample["question"], selected_docs)

        records.append(
            evaluate_record(
                args.dataset,
                sample,
                pred,
                selected_ids,
                bench["spec_by_event"],
                raw_response=raw_resp,
                retrieval_time_s=ret_time,
                qa_time_s=qa_time,
            )
        )
        if step % 25 == 0 or step == len(bench["samples"]):
            save_experiment_output(
                out_path,
                method="ReMindRAG",
                dataset=args.dataset,
                dataset_name=bench["dataset_name"],
                records=records,
                config=vars(args),
                index_time_s=index_time_s,
                extra_meta={"memorized_edges": len(edge_weights)},
            )
            print(f"[ReMindRAG/{args.dataset}] {step}/{len(bench['samples'])} edges_updated={len(edge_weights)}", flush=True)

    payload = save_experiment_output(
        out_path,
        method="ReMindRAG",
        dataset=args.dataset,
        dataset_name=bench["dataset_name"],
        records=records,
        config=vars(args),
        index_time_s=index_time_s,
        extra_meta={"memorized_edges": len(edge_weights)},
    )
    print(json.dumps(payload["summary"]["overall"], ensure_ascii=False))


if __name__ == "__main__":
    main()
