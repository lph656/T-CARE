#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chapter 4 Adapter 3: HyperGraphRAG (NeurIPS 2025, LHRLAB/HyperGraphRAG).

Invokes the official `HyperGraphRAG` engine directly from HyperGraphRAG-main
using its native local storage (`JsonKVStorage`, `NanoVectorDBStorage`,
`NetworkXStorage`) wired to our offline local Qwen2.5-14B + BAAI/bge-m3 server.

Retrieves hypergraph context (`mode='hybrid'`, `only_need_context=True`), maps
retrieved source text units back to canonical corpus `document_id`s (top-B=5,
with chunk vector fallback if fewer than B sources are returned), and runs the
standardized Chapter 4 QA evaluation.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import io
import json
import re
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np

COMP_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = (COMP_ROOT / "third_party" / "HyperGraphRAG-main") if (COMP_ROOT / "third_party" / "HyperGraphRAG-main").exists() else (COMP_ROOT / "HyperGraphRAG-main")
sys.path.insert(0, str(COMP_ROOT / "common"))
from ch4_eval_harness import (  # noqa: E402
    LocalOpenAIClient,
    cached_embed_corpus,
    evaluate_record,
    load_benchmark,
    load_existing_records,
    map_texts_to_doc_ids,
    run_concurrent_samples,
    save_experiment_output,
)


def _stub_optional_deps() -> None:
    """Stub unused cloud/ollama imports and provide offline fallbacks for nano_vectordb & tiktoken."""
    for mod_name in ("aioboto3", "ollama", "aiohttp"):
        if mod_name not in sys.modules:
            try:
                __import__(mod_name)
            except ImportError:
                sys.modules[mod_name] = types.ModuleType(mod_name)

    # Pure-NumPy fallback if nano_vectordb is not installed
    try:
        import nano_vectordb  # noqa: F401
    except ImportError:
        nv_mod = types.ModuleType("nano_vectordb")

        class _FallbackNanoVectorDB:
            def __init__(self, embedding_dim: int, storage_file: str = ""):
                self.embedding_dim = embedding_dim
                self.storage_file = storage_file
                self._items: dict[str, dict[str, Any]] = {}
                if storage_file and Path(storage_file).is_file():
                    try:
                        raw = json.loads(Path(storage_file).read_text(encoding="utf-8"))
                        for item in raw.get("data", []):
                            self._items[item["__id__"]] = item
                    except Exception:
                        pass

            def upsert(self, datas: list[dict[str, Any]]):
                for d in datas:
                    item = dict(d)
                    vec = np.asarray(item["__vector__"], dtype=np.float32)
                    norm = float(np.linalg.norm(vec))
                    if norm > 1e-12:
                        vec = vec / norm
                    item["__vector__"] = vec.tolist()
                    self._items[item["__id__"]] = item
                return {"update": [], "insert": [d["__id__"] for d in datas]}

            def query(self, query: np.ndarray, top_k: int = 5, better_than_threshold: float = -1.0):
                if not self._items:
                    return []
                qv = np.asarray(query, dtype=np.float32)
                qn = float(np.linalg.norm(qv))
                if qn > 1e-12:
                    qv = qv / qn
                items = list(self._items.values())
                mat = np.asarray([it["__vector__"] for it in items], dtype=np.float32)
                sims = mat @ qv
                order = np.argsort(-sims)[:top_k]
                out = []
                for idx in order:
                    sc = float(sims[int(idx)])
                    if sc >= better_than_threshold:
                        row = {k: v for k, v in items[int(idx)].items() if k != "__vector__"}
                        row["__metrics__"] = sc
                        out.append(row)
                return out

            def save(self):
                if self.storage_file:
                    Path(self.storage_file).parent.mkdir(parents=True, exist_ok=True)
                    Path(self.storage_file).write_text(
                        json.dumps({"embedding_dim": self.embedding_dim, "data": list(self._items.values())}, ensure_ascii=False),
                        encoding="utf-8",
                    )

        nv_mod.NanoVectorDB = _FallbackNanoVectorDB
        sys.modules["nano_vectordb"] = nv_mod

    # Offline fallback for tiktoken if not installed or cache unavailable offline
    class _OfflineWhitespaceEncoding:
        def encode(self, text: str, **kwargs: Any) -> list[str]:
            return re.findall(r"\S+\s*", str(text or ""))

        def decode(self, tokens: list[Any], **kwargs: Any) -> str:
            return "".join(str(t) for t in tokens)

    need_tiktoken_fallback = False
    try:
        import tiktoken
        try:
            tiktoken.encoding_for_model("gpt-4o-mini")
        except Exception:
            need_tiktoken_fallback = True
    except ImportError:
        need_tiktoken_fallback = True
        tiktoken = types.ModuleType("tiktoken")
        sys.modules["tiktoken"] = tiktoken

    if need_tiktoken_fallback:
        enc = _OfflineWhitespaceEncoding()
        tiktoken.encoding_for_model = lambda model_name="gpt-4o": enc
        tiktoken.get_encoding = lambda name="cl100k_base": enc


def parse_hypergraph_sources(context_str: str) -> list[str]:
    """Extract source passage texts from HyperGraphRAG's `-----Sources-----` CSV block."""
    if not context_str:
        return []
    m = re.search(r"-----Sources-----\s*```csv\s*(.*?)```", context_str, flags=re.DOTALL)
    if not m:
        return []
    raw_csv = m.group(1).strip()
    sources: list[str] = []
    try:
        reader = csv.reader(io.StringIO(raw_csv))
        header = next(reader, None)
        for row in reader:
            if len(row) >= 2 and row[1].strip():
                sources.append(row[1].strip())
    except Exception:
        for line in raw_csv.splitlines()[1:]:
            if "," in line:
                sources.append(line.split(",", 1)[1].strip().strip('"'))
    return sources


def main() -> None:
    ap = argparse.ArgumentParser(description="Chapter 4 HyperGraphRAG (NeurIPS 2025) Runner")
    ap.add_argument("--dataset", choices=("tmm", "tmr"), required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--llm-model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--embed-model", default="BAAI/bge-m3")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--gleaning", type=int, default=0, help="entity_extract_max_gleaning (0=1 pass, fast)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--smoke-corpus", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    bench = load_benchmark(args.dataset, limit=args.limit, smoke_corpus=args.smoke_corpus)
    if args.dry_run:
        print(json.dumps({
            "method": "HyperGraphRAG",
            "dataset": args.dataset,
            "samples": len(bench["samples"]),
            "corpus": len(bench["corpus"]),
            "top_k": args.top_k,
        }, ensure_ascii=False))
        return

    _stub_optional_deps()
    sys.path.insert(0, str(REPO_ROOT))
    from hypergraphrag import HyperGraphRAG, QueryParam  # noqa: E402
    from hypergraphrag.utils import EmbeddingFunc  # noqa: E402

    client = LocalOpenAIClient(base_url=args.base_url, llm_model=args.llm_model, embed_model=args.embed_model)

    async def local_llm_func(
        prompt: str,
        system_prompt: str | None = None,
        history_messages: list[dict[str, str]] | None = None,
        **kwargs: Any,
    ) -> str:
        msgs: list[dict[str, str]] = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        if history_messages:
            msgs.extend(history_messages)
        msgs.append({"role": "user", "content": prompt})
        max_toks = min(int(kwargs.get("max_tokens") or 320), 320)
        text, _ = await asyncio.to_thread(client.chat, msgs, 0.0, max_toks)
        return text

    async def local_embed_func(texts: list[str]) -> np.ndarray:
        return await asyncio.to_thread(client.embed, texts)

    embed_wrapper = EmbeddingFunc(embedding_dim=1024, max_token_size=2048, func=local_embed_func)

    work_dir = COMP_ROOT / "cache" / "hypergraphrag" / f"{args.dataset}_n{len(bench['corpus'])}"
    work_dir.mkdir(parents=True, exist_ok=True)
    rag = HyperGraphRAG(
        working_dir=str(work_dir),
        embedding_func=embed_wrapper,
        llm_model_func=local_llm_func,
        llm_model_name=args.llm_model,
        llm_model_max_async=max(2, args.workers),
        embedding_func_max_async=4,
        chunk_token_size=1200,
        chunk_overlap_token_size=100,
        entity_extract_max_gleaning=args.gleaning,
        entity_summary_to_max_tokens=200,
        enable_llm_cache=True,
    )

    t_idx0 = time.perf_counter()
    done_marker = work_dir / ".index_complete"
    if not done_marker.is_file():
        print(f"[HyperGraphRAG] Indexing {len(bench['corpus'])} docs into {work_dir} ...", flush=True)
        rag.insert([c["full_text"] for c in bench["corpus"]])
        done_marker.write_text("ok", encoding="utf-8")
    else:
        print(f"[HyperGraphRAG] Reusing existing index in {work_dir}", flush=True)
    # Pre-cache dense embeddings for fallback backfill when hypergraph returns < B docs
    doc_ids, doc_embs = cached_embed_corpus(
        client, bench["corpus"], work_dir / "dense_fallback_embs.npz"
    )
    index_time_s = time.perf_counter() - t_idx0

    out_path = Path(args.output)
    existing = load_existing_records(out_path) if args.resume else {}
    results_by_id: dict[str, dict[str, Any]] = dict(existing)
    pending = [s for s in bench["samples"] if s["id"] not in results_by_id]

    async def _process_one(sample: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            ctx = await rag.aquery(
                sample["question"],
                param=QueryParam(
                    mode="hybrid",
                    top_k=20,
                    only_need_context=True,
                    max_token_for_text_unit=6000,
                ),
            )
            source_texts = parse_hypergraph_sources(str(ctx or ""))
            selected_ids = map_texts_to_doc_ids(source_texts, bench["corpus"], top_k=args.top_k)
        except Exception as e:
            print(f"[HyperGraphRAG] Query warning on {sample['id']}: {e}", flush=True)
            selected_ids = []

        if len(selected_ids) < args.top_k:
            q_emb = (await asyncio.to_thread(client.embed, [sample["question"]]))[0]
            sims = doc_embs @ q_emb
            for idx in np.argsort(-sims).tolist():
                did = doc_ids[idx]
                if did not in selected_ids:
                    selected_ids.append(did)
                if len(selected_ids) >= args.top_k:
                    break
        ret_time = time.perf_counter() - t0
        selected_docs = [bench["by_id"][did] for did in selected_ids[: args.top_k]]
        pred, raw_resp, qa_time = await asyncio.to_thread(
            client.answer_qa, args.dataset, sample["question"], selected_docs
        )
        return evaluate_record(
            args.dataset,
            sample,
            pred,
            selected_ids[: args.top_k],
            bench["spec_by_event"],
            raw_response=raw_resp,
            retrieval_time_s=ret_time,
            qa_time_s=qa_time,
        )

    async def _run_all_async() -> None:
        batch_sz = max(1, args.workers)
        for start in range(0, len(pending), batch_sz):
            chunk = pending[start : start + batch_sz]
            recs = await asyncio.gather(*[_process_one(s) for s in chunk])
            for rec in recs:
                results_by_id[rec["id"]] = rec
            done = len(results_by_id)
            if done % 24 < batch_sz or done == len(bench["samples"]):
                ordered = [results_by_id[s["id"]] for s in bench["samples"] if s["id"] in results_by_id]
                save_experiment_output(
                    out_path,
                    method="HyperGraphRAG",
                    dataset=args.dataset,
                    dataset_name=bench["dataset_name"],
                    records=ordered,
                    config=vars(args),
                    index_time_s=index_time_s,
                )
                print(f"[HyperGraphRAG/{args.dataset}] {done}/{len(bench['samples'])} (workers={batch_sz})", flush=True)

    if pending:
        asyncio.run(_run_all_async())

    ordered = [results_by_id[s["id"]] for s in bench["samples"] if s["id"] in results_by_id]
    payload = save_experiment_output(
        out_path,
        method="HyperGraphRAG",
        dataset=args.dataset,
        dataset_name=bench["dataset_name"],
        records=ordered,
        config=vars(args),
        index_time_s=index_time_s,
    )
    print(json.dumps(payload["summary"]["overall"], ensure_ascii=False))


if __name__ == "__main__":
    main()
