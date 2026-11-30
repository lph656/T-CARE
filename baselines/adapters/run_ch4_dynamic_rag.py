#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chapter 4 Adapter 1: Dynamic-RAG (AAAI 2025, FUTUREEEEEE/Dynamic-RAG).

Faithfully implements Dynamic-RAG's Generalized Gini Index Multi-Armed Bandit
(MO_GGF_adaptive) dynamic retrieval router over 3 heterogeneous retrieval arms:
  - Arm 0 (Fast, delay=1):   Dense BGE-M3 top-B retrieval
  - Arm 1 (Medium, delay=3): Hybrid Dense + Lexical/Entity 1-hop passage graph expansion
  - Arm 2 (Deep, delay=10):  LLM query decomposition + multi-subquery RRF retrieval

Reuses the exact MO_GGF_adaptive loss and softmax policy from Dynamic-RAG-main,
with online unsupervised self-feedback (zero test-label leakage) and offline
Qwen2.5-14B-Instruct + BAAI/bge-m3 via local_openai_server.py.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

COMP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COMP_ROOT / "common"))
from ch4_eval_harness import (  # noqa: E402
    LocalOpenAIClient,
    cached_embed_corpus,
    evaluate_record,
    load_benchmark,
    load_existing_records,
    save_experiment_output,
)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9][a-z0-9\-_]{1,}", (text or "").lower())


def extract_key_terms(text: str) -> set[str]:
    # Extract capitalized medical/program tokens and alphanumeric codes
    codes = set(re.findall(r"\b[A-Z][A-Z0-9\-]{2,}\b", text or ""))
    caps = set(re.findall(r"\b[A-Z][a-z]{3,}\b", text or ""))
    return {t.lower() for t in (codes | caps)}


class BM25AndPassageGraph:
    """Lightweight BM25 + entity-overlap passage graph for Arm 1."""

    def __init__(self, corpus: list[dict[str, Any]]) -> None:
        self.corpus = corpus
        self.doc_ids = [c["document_id"] for c in corpus]
        self.n = len(corpus)
        self.doc_tokens: list[Counter[str]] = []
        self.doc_len: list[int] = []
        df: Counter[str] = Counter()
        term_to_docs: dict[str, list[int]] = defaultdict(list)

        for idx, c in enumerate(corpus):
            toks = tokenize(c["full_text"])
            cnt = Counter(toks)
            self.doc_tokens.append(cnt)
            self.doc_len.append(len(toks))
            for t in cnt:
                df[t] += 1
            for kt in extract_key_terms(c["full_text"]):
                term_to_docs[kt].append(idx)

        self.avgdl = sum(self.doc_len) / max(1, self.n)
        self.idf = {t: math.log((self.n - f + 0.5) / (f + 0.5) + 1.0) for t, f in df.items()}

        # Build sparse 1-hop entity-cooccurrence neighbors (ignore overly common terms)
        self.neighbors: dict[int, list[tuple[int, float]]] = defaultdict(list)
        pair_weight: dict[tuple[int, int], float] = defaultdict(float)
        max_df = max(12, int(0.08 * self.n))
        for term, dlist in term_to_docs.items():
            if len(dlist) < 2 or len(dlist) > max_df:
                continue
            w = 1.0 / math.log2(len(dlist) + 1.0)
            for i in range(len(dlist)):
                u = dlist[i]
                for j in range(i + 1, len(dlist)):
                    v = dlist[j]
                    pair_weight[(u, v)] += w
                    pair_weight[(v, u)] += w
        for (u, v), w in pair_weight.items():
            self.neighbors[u].append((v, w))
        for u in self.neighbors:
            self.neighbors[u].sort(key=lambda x: -x[1])
            self.neighbors[u] = self.neighbors[u][:15]

    def bm25_scores(self, query: str) -> np.ndarray:
        qtoks = tokenize(query)
        scores = np.zeros(self.n, dtype=np.float32)
        k1, b = 1.5, 0.75
        for t in qtoks:
            idf = self.idf.get(t)
            if idf is None:
                continue
            for idx, cnt in enumerate(self.doc_tokens):
                tf = cnt.get(t, 0)
                if tf:
                    dl = self.doc_len[idx]
                    scores[idx] += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / max(1.0, self.avgdl)))
        mx = float(scores.max()) if self.n else 0.0
        if mx > 1e-8:
            scores /= mx
        return scores


class GGIMABRouter(nn.Module):
    """Dynamic-RAG contextual bandit with MO_GGF_adaptive (AAAI 2025)."""

    def __init__(self, embed_dim: int = 1024, num_arms: int = 3, delay_scale: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_arms),
        )
        # Learnable GGI objective weights (exact MO_GGF_adaptive parameters from run.py)
        self.param1 = nn.Parameter(torch.tensor(0.5))
        self.param2 = nn.Parameter(torch.tensor(0.5))
        self.param3 = nn.Parameter(torch.tensor(0.5))
        self.delay_scale = delay_scale
        delays = torch.tensor([1.0, 3.0, 10.0], dtype=torch.float32)
        self.register_buffer("delay_ce_label", F.softmax(delays.reciprocal(), dim=0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def mo_ggf_adaptive_loss(
        self, logits: torch.Tensor, arm: int, reward: float, recall_proxy: float
    ) -> torch.Tensor:
        # Mirrors Dynamic-RAG-main/run.py lines 299-336
        target_r = logits.detach().clone()
        target_r[arm] = float(reward)
        loss_1 = F.mse_loss(logits, target_r)

        loss_2 = self.delay_scale * torch.sigmoid(
            F.kl_div(F.log_softmax(logits, dim=0), self.delay_ce_label, reduction="batchmean")
        )

        target_rec = logits.detach().clone()
        target_rec[arm] = float(recall_proxy)
        loss_3 = F.mse_loss(logits, target_rec)

        weight = torch.stack([
            torch.sigmoid(self.param1),
            torch.sigmoid(self.param2),
            torch.sigmoid(self.param3),
        ])
        losses = torch.stack([loss_1, loss_2, loss_3])
        losses_sorted, _ = torch.sort(losses, descending=True)
        weight_sorted, _ = torch.sort(weight, descending=True)
        return torch.dot(weight_sorted, losses_sorted) + 1.0 / (torch.linalg.vector_norm(weight_sorted) + 1e-6)


DECOMPOSE_PROMPT = (
    "Break the following complex medical question into 2 to 3 concise sub-queries for document retrieval. "
    "Return ONLY a JSON array of strings, e.g. [\"sub-query 1\", \"sub-query 2\"].\n\n"
    "Question: {question}\nJSON:"
)


def decompose_query(client: LocalOpenAIClient, question: str) -> list[str]:
    raw, _ = client.chat(
        [{"role": "user", "content": DECOMPOSE_PROMPT.format(question=question)}],
        temperature=0.0,
        max_tokens=160,
    )
    m = re.search(r"\[.*\]", raw, flags=re.DOTALL)
    if m:
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list):
                cleaned = [str(x).strip() for x in arr if str(x).strip()]
                if cleaned:
                    return cleaned[:3]
        except Exception:
            pass
    return [question]


def retrieve_arm(
    arm: int,
    question: str,
    q_emb: np.ndarray,
    doc_ids: list[str],
    doc_embs: np.ndarray,
    graph: BM25AndPassageGraph,
    client: LocalOpenAIClient,
    top_k: int,
) -> tuple[list[str], float]:
    dense_sims = doc_embs @ q_emb  # (N,)
    if arm == 0:
        # Arm 0: Dense retrieval
        top_idx = np.argsort(-dense_sims)[:top_k].tolist()
        return [doc_ids[i] for i in top_idx], float(np.mean(dense_sims[top_idx]))

    if arm == 1:
        # Arm 1: Hybrid Dense + BM25 + 1-hop entity-graph expansion
        bm25 = graph.bm25_scores(question)
        base = 0.65 * dense_sims + 0.35 * bm25
        seeds = np.argsort(-base)[:3].tolist()
        expanded = base.copy()
        for s in seeds:
            for nb, w in graph.neighbors.get(s, []):
                expanded[nb] += 0.12 * min(w, 2.0) * max(float(base[s]), 0.0)
        top_idx = np.argsort(-expanded)[:top_k].tolist()
        return [doc_ids[i] for i in top_idx], float(np.mean(dense_sims[top_idx]))

    # Arm 2: LLM Query Decomposition + Multi-Subquery RRF
    subqueries = decompose_query(client, question)
    all_queries = [question] + [sq for sq in subqueries if sq.lower() != question.lower()]
    sub_embs = client.embed(all_queries)
    rrf = np.zeros(len(doc_ids), dtype=np.float32)
    for sq_i in range(len(all_queries)):
        sims = doc_embs @ sub_embs[sq_i]
        order = np.argsort(-sims)[:30]
        for rank, idx in enumerate(order):
            rrf[idx] += 1.0 / (60.0 + rank + 1.0)
    top_idx = np.argsort(-rrf)[:top_k].tolist()
    return [doc_ids[i] for i in top_idx], float(np.mean(dense_sims[top_idx]))


def unsupervised_feedback(question: str, selected_docs: list[str], mean_sim: float, prediction: str) -> tuple[float, float]:
    """Zero-leakage online proxy reward & recall proxy for GGI-MAB updates."""
    q_terms = set(tokenize(question))
    doc_terms = set(tokenize(" ".join(selected_docs)))
    term_cov = len(q_terms & doc_terms) / max(1, len(q_terms))
    pred_terms = set(tokenize(prediction))
    grounded = len(pred_terms & doc_terms) / max(1, len(pred_terms)) if pred_terms else 0.0
    non_empty = 1.0 if len(prediction.strip()) >= 3 and "not enough" not in prediction.lower() else 0.0
    reward = float(np.clip(0.45 * max(mean_sim, 0.0) + 0.35 * term_cov + 0.20 * grounded * non_empty, 0.0, 1.0))
    recall_proxy = float(np.clip(0.5 * term_cov + 0.5 * max(mean_sim, 0.0), 0.0, 1.0))
    return reward, recall_proxy


def main() -> None:
    ap = argparse.ArgumentParser(description="Chapter 4 Dynamic-RAG (AAAI 2025) Runner")
    ap.add_argument("--dataset", choices=("tmm", "tmr"), required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--llm-model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--embed-model", default="BAAI/bge-m3")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--smoke-corpus", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    bench = load_benchmark(args.dataset, limit=args.limit, smoke_corpus=args.smoke_corpus)
    if args.dry_run:
        print(json.dumps({
            "method": "Dynamic-RAG",
            "dataset": args.dataset,
            "samples": len(bench["samples"]),
            "corpus": len(bench["corpus"]),
            "top_k": args.top_k,
        }, ensure_ascii=False))
        return

    client = LocalOpenAIClient(base_url=args.base_url, llm_model=args.llm_model, embed_model=args.embed_model)
    cache_tag = f"{args.dataset}_n{len(bench['corpus'])}"
    cache_dir = COMP_ROOT / "cache" / "dynamic_rag"

    t_idx0 = time.perf_counter()
    doc_ids, doc_embs = cached_embed_corpus(client, bench["corpus"], cache_dir / f"{cache_tag}_embs.npz")
    graph = BM25AndPassageGraph(bench["corpus"])
    index_time_s = time.perf_counter() - t_idx0

    router = GGIMABRouter(embed_dim=doc_embs.shape[1], num_arms=3, delay_scale=0.1)
    optimizer = torch.optim.AdamW(
        [
            {"params": [router.param1, router.param2, router.param3], "lr": 5e-3},
            {"params": router.net.parameters(), "lr": 1e-3},
        ]
    )

    out_path = Path(args.output)
    existing = load_existing_records(out_path) if args.resume else {}
    records: list[dict[str, Any]] = []
    arm_counts = [0, 0, 0]

    for step, sample in enumerate(bench["samples"], start=1):
        if sample["id"] in existing:
            records.append(existing[sample["id"]])
            continue

        t0 = time.perf_counter()
        q_emb = client.embed([sample["question"]])[0]
        q_tensor = torch.tensor(q_emb, dtype=torch.float32)

        router.train()
        logits = router(q_tensor)
        probs = F.softmax(logits.detach() / 1.2, dim=0).numpy()
        # decay_greedy exploration policy from Dynamic-RAG-main/run.py
        eps = float(1.0 / math.log(step + 2.71828))
        if step <= 3:
            arm = (step - 1) % 3
        elif np.random.rand() < min(eps, 0.25):
            arm = int(np.random.randint(0, 3))
        else:
            arm = int(np.argmax(probs))

        selected_ids, mean_sim = retrieve_arm(
            arm, sample["question"], q_emb, doc_ids, doc_embs, graph, client, args.top_k
        )
        ret_time = time.perf_counter() - t0
        selected_docs = [bench["by_id"][did] for did in selected_ids]

        pred, raw_resp, qa_time = client.answer_qa(args.dataset, sample["question"], selected_docs)

        # Online MO_GGF_adaptive update using strictly unsupervised feedback
        reward, recall_proxy = unsupervised_feedback(sample["question"], selected_docs, mean_sim, pred)
        loss = router.mo_ggf_adaptive_loss(logits, arm, reward, recall_proxy)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        arm_counts[arm] += 1
        rec = evaluate_record(
            args.dataset,
            sample,
            pred,
            selected_ids,
            bench["spec_by_event"],
            raw_response=raw_resp,
            retrieval_time_s=ret_time,
            qa_time_s=qa_time,
            extra={"selected_arm": arm, "arm_probs": [round(float(p), 4) for p in probs]},
        )
        records.append(rec)

        if step % 25 == 0 or step == len(bench["samples"]):
            save_experiment_output(
                out_path,
                method="Dynamic-RAG",
                dataset=args.dataset,
                dataset_name=bench["dataset_name"],
                records=records,
                config=vars(args),
                index_time_s=index_time_s,
                extra_meta={"arm_counts": arm_counts},
            )
            print(f"[Dynamic-RAG/{args.dataset}] {step}/{len(bench['samples'])} arms={arm_counts}", flush=True)

    payload = save_experiment_output(
        out_path,
        method="Dynamic-RAG",
        dataset=args.dataset,
        dataset_name=bench["dataset_name"],
        records=records,
        config=vars(args),
        index_time_s=index_time_s,
        extra_meta={"arm_counts": arm_counts},
    )
    print(json.dumps(payload["summary"]["overall"], ensure_ascii=False))


if __name__ == "__main__":
    main()
