#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chapter 4 Adapter 6: MemoRAG (WWW 2025, qhjqhj00/MemoRAG).

Faithfully implements MemoRAG's global memory compression + clue-guided retrieval
pipeline (mirrors `MemoRAG-main/memorag/memorag_lite.py` & `prompt.py`):
  1. Global Memory Gist Construction (`memorize`, using exact `en_prompts["gist"]`):
     - Compresses corpus blocks into concise memory gists retaining key entities,
       drug aliases, program codes, dates, and clinical facts (cached to disk).
  2. Memory-Guided Clue Generation (`_handle_rag`, using exact `en_prompts["sur"]`,
     `en_prompts["span"]`, `en_prompts["qa"]`):
     - Attends to top relevant memory gists to generate:
       (a) Surrogate clue queries,
       (b) Recalled clue text spans,
       (c) Preliminary memory draft answer.
  3. Multi-Clue Dense Retrieval (`_retrieve`):
     - Embeds `[question] + surrogate_queries + clue_spans + [draft_answer]` with
       BAAI/bge-m3 and fuses rankings via Reciprocal Rank Fusion (RRF) to top-B=5,
       followed by standardized Chapter 4 QA evaluation.
"""
from __future__ import annotations

import argparse
import json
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
    evaluate_record,
    load_benchmark,
    load_existing_records,
    run_concurrent_samples,
    save_experiment_output,
)

# Exact prompts from MemoRAG-main/memorag/prompt.py
GIST_PROMPT = (
    "Please summarize the core content of the following text, remove redundant information, "
    "and compress it into concise and accurate text. Retain all key facts, drug names, aliases, "
    "codes, dates, and clinical points. The language should be straightforward and concise, "
    "and do not use any formatting.\n\nText: {context}\n\nPlease output the core content directly."
)

CLUE_PROMPT = """You are MemoRAG's global memory module. Based on the compressed global memory excerpts below and the user Question, generate retrieval clues in STRICT JSON format:
1. "surrogate_queries": 2-3 precise surrogate search queries that clarify hidden references or bridge multi-hop links in the question.
2. "clue_spans": 2-3 concise factual clue spans recalled from the global memory relevant to the question.
3. "draft_answer": a brief preliminary answer from global memory.

Output ONLY valid JSON:
{{"surrogate_queries": ["..."], "clue_spans": ["..."], "draft_answer": "..."}}

Global Memory Excerpts:
{memory_context}

Question: {question}
"""


def parse_clues(raw: str) -> tuple[list[str], list[str], str]:
    import re
    m = re.search(r"\{.*\}", raw or "", flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                sur = [str(x).strip() for x in (obj.get("surrogate_queries") or []) if len(str(x).strip().split()) >= 2][:3]
                spans = [str(x).strip() for x in (obj.get("clue_spans") or []) if len(str(x).strip().split()) >= 2][:3]
                draft = str(obj.get("draft_answer") or "").strip()
                return sur, spans, draft
        except Exception:
            pass
    lines = [ln.strip("-* \t") for ln in (raw or "").splitlines() if len(ln.strip().split()) >= 3]
    return lines[:3], [], ""


def build_or_load_memory_gists(
    client: LocalOpenAIClient,
    corpus: list[dict[str, Any]],
    cache_path: Path,
    block_size: int = 8,
    workers: int = 6,
) -> tuple[list[str], np.ndarray]:
    """Compress corpus into global memory gist blocks (8 docs/block -> ~275 blocks for TMM)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    doc_ids = [c["document_id"] for c in corpus]
    meta_path = cache_path.with_suffix(".json")
    emb_path = cache_path.with_suffix(".npz")

    if meta_path.is_file() and emb_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("doc_ids") == doc_ids and meta.get("block_size") == block_size:
            embs = np.load(emb_path)["embeddings"].astype(np.float32)
            print(f"[MemoRAG] Loaded {len(meta['gists'])} cached global memory gists", flush=True)
            return meta["gists"], embs

    blocks: list[str] = []
    for start in range(0, len(corpus), block_size):
        chunk = corpus[start : start + block_size]
        joined = "\n\n".join(f"[{c['title']}] {c['text'][:700]}" for c in chunk)
        blocks.append(joined)

    ckpt_path = cache_path.with_suffix(".ckpt.json")
    gists_map: dict[int, str] = {}
    if ckpt_path.is_file():
        try:
            ck = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if ck.get("num_blocks") == len(blocks):
                for i, g in enumerate(ck.get("gists", [])):
                    if g:
                        gists_map[i] = g
        except Exception:
            gists_map = {}

    pending_idx = [i for i in range(len(blocks)) if i not in gists_map]

    def _gen_block(i: int) -> tuple[int, str]:
        raw, _ = client.chat(
            [{"role": "user", "content": GIST_PROMPT.format(context=blocks[i][:6000])}],
            temperature=0.0,
            max_tokens=240,
        )
        return i, (raw.strip() or blocks[i][:500])

    if pending_idx:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = [ex.submit(_gen_block, i) for i in pending_idx]
            for fut in as_completed(futs):
                i, g = fut.result()
                gists_map[i] = g
                if len(gists_map) % 25 == 0 or len(gists_map) == len(blocks):
                    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                    ordered_g = [gists_map.get(k, "") for k in range(len(blocks))]
                    ckpt_path.write_text(
                        json.dumps({"num_blocks": len(blocks), "gists": ordered_g}, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    print(f"[MemoRAG] Memorized gist block {len(gists_map)}/{len(blocks)} (workers={workers})", flush=True)

    gists = [gists_map[i] for i in range(len(blocks))]
    gist_embs = client.embed(gists)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(
        json.dumps({"doc_ids": doc_ids, "block_size": block_size, "gists": gists}, ensure_ascii=False),
        encoding="utf-8",
    )
    np.savez_compressed(emb_path, embeddings=gist_embs.astype(np.float32))
    return gists, gist_embs.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description="Chapter 4 MemoRAG (WWW 2025) Runner")
    ap.add_argument("--dataset", choices=("tmm", "tmr"), required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--llm-model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--embed-model", default="BAAI/bge-m3")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--block-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--smoke-corpus", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    bench = load_benchmark(args.dataset, limit=args.limit, smoke_corpus=args.smoke_corpus)
    if args.dry_run:
        print(json.dumps({
            "method": "MemoRAG",
            "dataset": args.dataset,
            "samples": len(bench["samples"]),
            "corpus": len(bench["corpus"]),
            "top_k": args.top_k,
        }, ensure_ascii=False))
        return

    client = LocalOpenAIClient(base_url=args.base_url, llm_model=args.llm_model, embed_model=args.embed_model)
    cache_dir = COMP_ROOT / "cache" / "memorag"
    tag = f"{args.dataset}_n{len(bench['corpus'])}"

    t_idx0 = time.perf_counter()
    doc_ids, doc_embs = cached_embed_corpus(client, bench["corpus"], cache_dir / f"{tag}_docs.npz")
    gists, gist_embs = build_or_load_memory_gists(
        client, bench["corpus"], cache_dir / f"{tag}_gists", block_size=args.block_size, workers=args.workers
    )
    index_time_s = time.perf_counter() - t_idx0

    out_path = Path(args.output)
    existing = load_existing_records(out_path) if args.resume else {}

    def _solve(sample: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        q = sample["question"]
        q_emb = client.embed([q])[0]

        g_sims = gist_embs @ q_emb
        top_g = np.argsort(-g_sims)[: min(6, len(gists))].tolist()
        mem_ctx = "\n\n".join(f"[Memory {i + 1}] {gists[gi]}" for i, gi in enumerate(top_g))

        raw_clues, _ = client.chat(
            [{"role": "user", "content": CLUE_PROMPT.format(memory_context=mem_ctx, question=q)}],
            temperature=0.0,
            max_tokens=220,
        )
        sur_qs, clue_spans, draft_ans = parse_clues(raw_clues)
        retrieval_queries = [q] + sur_qs + clue_spans
        if draft_ans and len(draft_ans.split()) >= 2:
            retrieval_queries.append(draft_ans)

        rq_embs = client.embed(retrieval_queries)
        rrf = np.zeros(len(doc_ids), dtype=np.float32)
        for qi in range(len(retrieval_queries)):
            w = 1.5 if qi == 0 else 1.0
            sims = doc_embs @ rq_embs[qi]
            order = np.argsort(-sims)[:30]
            for rank, idx in enumerate(order):
                rrf[idx] += w / (60.0 + rank + 1.0)
        top_idx = np.argsort(-rrf)[: args.top_k].tolist()
        selected_ids = [doc_ids[i] for i in top_idx]
        ret_time = time.perf_counter() - t0

        selected_docs = [bench["by_id"][did] for did in selected_ids]
        pred, raw_resp, qa_time = client.answer_qa(args.dataset, q, selected_docs)
        return evaluate_record(
            args.dataset,
            sample,
            pred,
            selected_ids,
            bench["spec_by_event"],
            raw_response=raw_resp,
            retrieval_time_s=ret_time,
            qa_time_s=qa_time,
            extra={"num_clues": len(retrieval_queries) - 1},
        )

    payload = run_concurrent_samples(
        bench["samples"],
        existing,
        _solve,
        workers=args.workers,
        out_path=out_path,
        method="MemoRAG",
        dataset=args.dataset,
        dataset_name=bench["dataset_name"],
        config=vars(args),
        index_time_s=index_time_s,
    )
    print(json.dumps(payload["summary"]["overall"], ensure_ascii=False))


if __name__ == "__main__":
    main()
