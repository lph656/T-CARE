#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chapter 4 Adapter 5: MemGraphRAG (KDD 2026, XMUDeepLIT/MemGraphRAG).

Runs the official `MemGraphRAG` three-layer memory engine directly from
`MemGraphRAG-main/code/src/MemGraphRAG.py`:
  - Three-layer memory: Schema layer + Fact layer + Passage layer
  - Ontology induction & low-frequency filtering
  - Conflict-aware construction (detecting & resolving conflicting facts with passage evidence)
  - Memory-derived graph + Personalized PageRank (PPR) retrieval

Wires MemGraphRAG to our single offline RTX 4090 server (`local_openai_server.py`)
for BOTH Qwen2.5-14B-Instruct (`/v1/chat/completions`) and BAAI/bge-m3 (`/v1/embeddings`)
without loading a duplicate copy of the embedding model on GPU.
"""
from __future__ import annotations

import os
# MemGraphRAG client delegates all LLM & embedding calls to the HTTP server;
# hide CUDA from this client process so internal KNN matmul runs cleanly on CPU without OOM.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import glob
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

COMP_ROOT = Path(__file__).resolve().parents[1]
REPO_CODE = (COMP_ROOT / "third_party" / "MemGraphRAG-main" / "code") if (COMP_ROOT / "third_party" / "MemGraphRAG-main" / "code").exists() else (COMP_ROOT / "MemGraphRAG-main" / "code")
sys.path.insert(0, str(COMP_ROOT / "common"))
from ch4_eval_harness import (  # noqa: E402
    LocalOpenAIClient,
    default_hipporag_root,
    evaluate_record,
    load_benchmark,
    load_existing_records,
    map_texts_to_doc_ids,
    save_experiment_output,
)


def _seed_existing_openie(dataset: str, save_dir: Path, llm_name: str, corpus_texts: set[str]) -> bool:
    """Optionally seed MemGraphRAG's OpenIE cache from HippoRAG 2's identical Qwen2.5-14B OpenIE."""
    target = save_dir / f"openie_results_ner_{llm_name.replace('/', '_')}.json"
    if target.is_file():
        return True
    hr_root = default_hipporag_root()
    patterns = (
        [str(hr_root / "outputs" / "*v5_final*" / "openie_results_ner_*.json")]
        if dataset == "tmm"
        else [str(hr_root / "outputs" / "*rmt_v1*" / "openie_results_ner_*.json")]
    )
    for pat in patterns:
        for cand in sorted(glob.glob(pat)):
            try:
                data = json.loads(Path(cand).read_text(encoding="utf-8"))
                docs = data.get("docs", [])
                matched = [d for d in docs if d.get("passage") in corpus_texts]
                if len(matched) == len(corpus_texts) and len(matched) > 0:
                    save_dir.mkdir(parents=True, exist_ok=True)
                    payload = {
                        "docs": matched,
                        "avg_ent_chars": data.get("avg_ent_chars", 0),
                        "avg_ent_words": data.get("avg_ent_words", 0),
                    }
                    target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                    print(f"[MemGraphRAG] Reused identical Qwen2.5-14B OpenIE ({len(matched)} docs) from {cand}", flush=True)
                    return True
            except Exception:
                continue
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Chapter 4 MemGraphRAG (KDD 2026) Runner")
    ap.add_argument("--dataset", choices=("tmm", "tmr"), required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--llm-model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--embed-model", default="BAAI/bge-m3")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--smoke-corpus", action="store_true")
    ap.add_argument("--max-workers", "--workers", dest="max_workers", type=int, default=6)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    bench = load_benchmark(args.dataset, limit=args.limit, smoke_corpus=args.smoke_corpus)
    if args.dry_run:
        print(json.dumps({
            "method": "MemGraphRAG",
            "dataset": args.dataset,
            "samples": len(bench["samples"]),
            "corpus": len(bench["corpus"]),
            "top_k": args.top_k,
        }, ensure_ascii=False))
        return

    os.environ.setdefault("OPENAI_API_KEY", "EMPTY")
    sys.path.insert(0, str(REPO_CODE))

    # Stub unused optional GritLM package imported eagerly by embedding_model/__init__.py
    import types
    if "gritlm" not in sys.modules:
        try:
            __import__("gritlm")
        except ImportError:
            g_mod = types.ModuleType("gritlm")
            g_mod.GritLM = object
            sys.modules["gritlm"] = g_mod

    from src.MemGraphRAG import MemGraphRAG as MemGraphRAGCls  # noqa: E402
    mem_mod = sys.modules["src.MemGraphRAG"]
    import src.embedding_model as emb_pkg  # noqa: E402
    from src.embedding_model.base import BaseEmbeddingModel, EmbeddingConfig  # noqa: E402
    from src.utils.config_utils import BaseConfig  # noqa: E402

    client = LocalOpenAIClient(base_url=args.base_url, llm_model=args.llm_model, embed_model=args.embed_model)

    class RemoteServerEmbeddingModel(BaseEmbeddingModel):
        def __init__(self, global_config=None, embedding_model_name=None) -> None:
            super().__init__(global_config=global_config)
            self.embedding_model_name = embedding_model_name or args.embed_model
            self.embedding_dim = 1024
            self.embedding_config = EmbeddingConfig.from_dict({
                "embedding_model_name": self.embedding_model_name,
                "norm": True,
                "model_init_params": {},
                "encode_params": {"batch_size": 32, "instruction": ""},
            })

        def batch_encode(self, texts, **kwargs) -> np.ndarray:
            if isinstance(texts, str):
                texts = [texts]
            if not texts:
                return np.zeros((0, 1024), dtype=np.float32)
            instruction = kwargs.get("instruction", "")
            if instruction:
                texts = [f"{instruction}{t}" for t in texts]
            return client.embed(list(texts), batch_size=32)

    # Monkey-patch embedding factory so MemGraphRAG uses our running BGE-M3 HTTP server
    mem_mod._get_embedding_model_class = lambda embedding_model_name=None: RemoteServerEmbeddingModel
    emb_pkg._get_embedding_model_class = lambda embedding_model_name=None: RemoteServerEmbeddingModel

    save_dir = COMP_ROOT / "cache" / "memgraphrag" / f"{args.dataset}_n{len(bench['corpus'])}"
    save_dir.mkdir(parents=True, exist_ok=True)

    docs = [c["full_text"] for c in bench["corpus"]]
    _seed_existing_openie(args.dataset, save_dir, args.llm_model, set(docs))

    llm_label = args.llm_model.replace("/", "_")
    emb_label = args.embed_model.replace("/", "_")
    graph_file = save_dir / f"{llm_label}_{emb_label}" / "graph.graphml"

    config = BaseConfig(
        save_dir=str(save_dir),
        llm_name=args.llm_model,
        llm_base_url=args.base_url,
        embedding_model_name=args.embed_model,
        embedding_batch_size=32,
        openie_mode="online",
        force_index_from_scratch=False,
        force_openie_from_scratch=False,
        save_openie=True,
        corpus_len=len(docs),
        memory_artifact_mode="default",
        memory_max_workers=args.max_workers,
        schema_extraction_sample_facts=0,
        ontology_filter_mode="percentile",
        ontology_filter_low_percent=20.0,
        conflict_max_related_per_target=6,
        conflict_min_confidence=0.85,
        conflict_streaming_only_previous=True,
        conflict_resolution_max_component_size=10,
        synonymy_edge_topk=100,
        synonymy_edge_sim_threshold=0.8,
        retrieval_top_k=args.top_k,
        linking_top_k=20,
        passage_node_weight=0.05,
        damping=0.5,
        skip_fact_rerank=True,
        fact_similarity_threshold=0.4,
        use_raw_threshold_filter=True,
        retrieval_max_workers=1,
        qa_top_k=args.top_k,
        qa_max_workers=1,
    )

    rag = MemGraphRAGCls(global_config=config)

    # Patch 1: Fix upstream AssertionError in get_top_k_weights when conflict resolution
    # removes entities that still appear in linking_score_map or have weight 0.
    from src.utils.misc_utils import compute_mdhash_id  # noqa: E402
    from src.Memory import ThreeLayerMemory  # noqa: E402
    from collections import defaultdict  # noqa: E402
    import re  # noqa: E402

    def _safe_get_top_k_weights(self, link_top_k: int, all_phrase_weights: np.ndarray, linking_score_map: dict):
        valid_map = {}
        for phrase, score in linking_score_map.items():
            pkey = compute_mdhash_id(content=phrase, prefix="entity-")
            pid = self.node_name_to_vertex_idx.get(pkey, None)
            if pid is not None and all_phrase_weights[pid] != 0.0:
                valid_map[phrase] = score
        top_map = dict(sorted(valid_map.items(), key=lambda x: x[1], reverse=True)[:link_top_k])
        keep_keys = {compute_mdhash_id(content=p, prefix="entity-") for p in top_map.keys()}
        for pkey, pid in self.node_name_to_vertex_idx.items():
            if pkey not in keep_keys:
                all_phrase_weights[pid] = 0.0
        return all_phrase_weights, top_map

    rag.get_top_k_weights = types.MethodType(_safe_get_top_k_weights, rag)

    # Patch 2: Batched schema induction (15 facts/call -> ~12x faster, identical ThreeLayerMemory schema)
    # Also reuses cached initial_memory_with_schema.json if already saved from a previous run.
    def _batched_extract_memory_schema(self, memory):
        cached_schema_path = save_dir / "initial_memory_with_schema.json"
        if cached_schema_path.is_file():
            try:
                print(f"[MemGraphRAG] Reusing cached schema memory from {cached_schema_path}", flush=True)
                return ThreeLayerMemory.from_dict(json.loads(cached_schema_path.read_text(encoding="utf-8")))
            except Exception as e:
                print(f"[MemGraphRAG] Warning: failed to load cached schema ({e}), recomputing...", flush=True)
        data = self._memory_to_dict(memory)
        schemas = list(data.get("schema_layer", []))
        facts = data.get("fact_layer", [])
        passages = data.get("passage_layer", [])
        schema_to_idx = {
            tuple(s["content"]): int(s["idx"])
            for s in schemas
            if isinstance(s.get("content"), (list, tuple)) and len(s["content"]) == 3
        }
        pending = [f for f in facts if int(f.get("schema_idx", -1)) < 0]
        batch_sz = 15
        extracted = {}
        print(f"[MemGraphRAG] Batched schema extraction for {len(pending)} facts ({(len(pending)+batch_sz-1)//batch_sz} calls) ...", flush=True)
        for start in range(0, len(pending), batch_sz):
            batch = pending[start : start + batch_sz]
            lines = [
                f"{i + 1}. {f['content'][0]} | {f['content'][1]} | {f['content'][2]}"
                for i, f in enumerate(batch)
                if isinstance(f.get("content"), (list, tuple)) and len(f["content"]) >= 3
            ]
            prompt = (
                "Abstract each medical fact triple into a general ontology schema [\"<HeadType>\", \"relation\", \"<TailType>\"].\n"
                "Return ONLY a JSON array of arrays with the exact same count as input lines.\n\n"
                + "\n".join(lines)
                + "\n\nJSON:"
            )
            raw, _ = client.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=360)
            parsed_arr = []
            m = re.search(r"\[.*\]", raw or "", flags=re.DOTALL)
            if m:
                try:
                    arr = json.loads(m.group(0))
                    if isinstance(arr, list):
                        parsed_arr = arr
                except Exception:
                    parsed_arr = []
            for i, f in enumerate(batch):
                fidx = int(f["idx"])
                rel = str(f["content"][1]).strip().lower() if len(f.get("content", [])) >= 3 else "related_to"
                ont = ("<Entity>", rel, "<Entity>")
                if i < len(parsed_arr) and isinstance(parsed_arr[i], (list, tuple)) and len(parsed_arr[i]) >= 3:
                    h_t = str(parsed_arr[i][0]).strip() or "<Entity>"
                    r_t = str(parsed_arr[i][1]).strip() or rel
                    t_t = str(parsed_arr[i][2]).strip() or "<Entity>"
                    if not (h_t.startswith("<") and h_t.endswith(">")):
                        h_t = f"<{h_t}>"
                    if not (t_t.startswith("<") and t_t.endswith(">")):
                        t_t = f"<{t_t}>"
                    ont = (h_t, r_t, t_t)
                extracted[fidx] = ont

        for f in facts:
            ont = extracted.get(int(f.get("idx", -1)))
            if ont is None:
                continue
            if ont not in schema_to_idx:
                sidx = len(schemas)
                schema_to_idx[ont] = sidx
                schemas.append({"idx": sidx, "content": list(ont), "frequency": 0, "embedding": None, "fact_indices": []})
            f["schema_idx"] = schema_to_idx[ont]

        by_schema = defaultdict(list)
        fact_freq = {int(f["idx"]): int(f.get("frequency", 0) or 0) for f in facts}
        for f in facts:
            sidx = int(f.get("schema_idx", -1))
            if sidx >= 0:
                by_schema[sidx].append(int(f["idx"]))
        for s in schemas:
            fids = sorted(set(by_schema.get(int(s["idx"]), [])))
            s["fact_indices"] = fids
            s["frequency"] = sum(fact_freq.get(fid, 0) for fid in fids)
        data["schema_layer"] = schemas
        data["stats"] = {"num_schemas": len(schemas), "num_facts": len(facts), "num_passages": len(passages)}
        return ThreeLayerMemory.from_dict(data)

    rag.extract_memory_schema = types.MethodType(_batched_extract_memory_schema, rag)

    # Patch 3: Robust JSON parser tolerating unescaped control characters in LLM responses
    from src.utils.llm_utils import fix_broken_generated_json  # noqa: E402

    def _safe_memory_json(response: str):
        cleaned = str(response or "").strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        elif cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()
        # Strip illegal ASCII control chars except \t, \n, \r
        cleaned_ctrl = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", cleaned)
        for cand in (cleaned, cleaned_ctrl):
            try:
                return json.loads(cand, strict=False)
            except Exception:
                pass
        match = re.search(r"\{.*\}", cleaned_ctrl, re.DOTALL)
        candidate = match.group(0) if match else cleaned_ctrl
        for attempt in (candidate, fix_broken_generated_json(candidate)):
            try:
                return json.loads(attempt, strict=False)
            except Exception:
                try:
                    # Escape raw newlines inside strings as last resort
                    sanitized = attempt.replace("\r", " ").replace("\n", " ")
                    return json.loads(sanitized, strict=False)
                except Exception:
                    pass
        return {}

    rag._memory_json = _safe_memory_json

    t_idx0 = time.perf_counter()
    memory_file = save_dir / "memory.json"
    if not graph_file.is_file() and memory_file.is_file():
        print(f"[MemGraphRAG] Resuming from cached {memory_file} (skipping conflict detection!) ...", flush=True)
        rag.chunk_embedding_store.insert_strings(docs)
        final_memory = ThreeLayerMemory.from_dict(json.loads(memory_file.read_text(encoding="utf-8")))
        rag.memory = final_memory
        rag.memory_path = str(memory_file)
        memory_graph = rag.build_memory_graph(final_memory)
        rag.install_memory_graph(memory_graph)
        rag.save_memory_graph(memory_graph)
    elif not graph_file.is_file():
        print(f"[MemGraphRAG] Building 3-layer conflict-aware memory graph for {len(docs)} docs ...", flush=True)
        rag.index_with_memory(docs)
    else:
        print(f"[MemGraphRAG] Reusing existing memory graph at {graph_file}", flush=True)
    rag.prepare_retrieval_objects()
    index_time_s = time.perf_counter() - t_idx0

    out_path = Path(args.output)
    existing = load_existing_records(out_path) if args.resume else {}
    pending = [s for s in bench["samples"] if s["id"] not in existing]

    # Step 1: Fast PPR retrieval (0.05-0.12s/query) sequentially to keep igraph thread-safe
    ret_map: dict[str, tuple[list[str], float]] = {}
    for sample in pending:
        t0 = time.perf_counter()
        sols = rag.retrieve([sample["question"]], num_to_retrieve=args.top_k)
        ret_docs = sols[0].docs[: args.top_k] if sols else []
        selected_ids = map_texts_to_doc_ids(ret_docs, bench["corpus"], top_k=args.top_k)
        if len(selected_ids) < args.top_k:
            for c in bench["corpus"]:
                if c["document_id"] not in selected_ids:
                    selected_ids.append(c["document_id"])
                if len(selected_ids) >= args.top_k:
                    break
        ret_map[sample["id"]] = (selected_ids[: args.top_k], time.perf_counter() - t0)

    # Step 2: Concurrent QA feeding micro-batching server
    from ch4_eval_harness import run_concurrent_samples  # noqa: E402

    def _qa_one(sample: dict[str, Any]) -> dict[str, Any]:
        selected_ids, ret_time = ret_map[sample["id"]]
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
        _qa_one,
        workers=args.max_workers,
        out_path=out_path,
        method="MemGraphRAG",
        dataset=args.dataset,
        dataset_name=bench["dataset_name"],
        config=vars(args),
        index_time_s=index_time_s,
    )
    print(json.dumps(payload["summary"]["overall"], ensure_ascii=False))


if __name__ == "__main__":
    main()
