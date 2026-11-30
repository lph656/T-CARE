#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified Chapter 4 dataset loader, OpenAI-compatible client, and evaluation harness.

Ensures ALL 9 external RAG comparison baselines share the exact same:
  1. Datasets:
     - TMM: synthetic_chain_temporal_v5_200_final (1,000 QA / 2,200 docs / 5 chain types)
     - TMR: rmt_v1_1_final (321 QA / 461 docs / 4 raw types & 2 intents)
  2. Official metrics (identical to HippoRAG 2 / run_ch4_tmm_unified.py / run_rmt_generic.py):
     - ExactMatch, F1 (MRQA official token F1 with normalize_answer)
     - TMM: SlotAcc (from v5 manifest), LabelRecall (f"{event_id}:v3" in selected_document_ids), GoldCov
     - TMR: GoldCov, by_type (4 raw types), by_intent (current / historical via HISTORY_HINTS)
  3. Final QA prompt & Answer: extraction (identical to HippoRAG 2 TMM & TMR templates)
  4. Standardized JSON output schema with per-question records, timing stats, and resume support.
"""
from __future__ import annotations

import json
import os
import re
import string
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

def default_hipporag_root() -> Path:
    env = os.environ.get("HIPPORAG_ROOT")
    if env:
        return Path(env)
    repo_root = Path(__file__).resolve().parents[2]
    if (repo_root / "reproduce" / "dataset").exists():
        return repo_root
    for cand in (
        Path("/hy-tmp/main/T-CARE"),
        Path("/hy-tmp/HippoRAG-main"),
        Path("Z:/main/T-CARE"),
        Path("Z:/HippoRAG-main"),
    ):
        if cand.exists():
            return cand
    return repo_root


def default_comp_root() -> Path:
    env = os.environ.get("COMP_ROOT")
    if env:
        return Path(env)
    baselines_root = Path(__file__).resolve().parents[1]
    if (baselines_root / "adapters").exists():
        return baselines_root
    for cand in (Path("/hy-tmp/main/T-CARE/baselines"), Path("/hy-tmp/对比方法")):
        if cand.exists():
            return cand
    return baselines_root


DATASET_FILENAMES = {
    "tmm": {
        "name": "synthetic_chain_temporal_v5_200_final",
        "qa": "synthetic_chain_temporal_v5_200_final.json",
        "corpus": "synthetic_chain_temporal_v5_200_final_corpus.json",
        "manifest": "synthetic_chain_temporal_v5_200_final/synthetic_chain_temporal_v5_manifest.json",
    },
    "tmr": {
        "name": "rmt_v1_1_final",
        "qa": "rmt_v1_1_final.json",
        "corpus": "rmt_v1_1_corpus.json",
        "manifest": None,
    },
}

HISTORY_HINTS = (
    "earlier",
    "prior",
    "previous",
    "before the",
    "old label",
    "no longer",
    "previously",
    "superseded",
)


# ---------------------------------------------------------------------------
# Exact official QA prompts (verbatim from HippoRAG 2)
# ---------------------------------------------------------------------------

TMM_QA_SYSTEM = (
    "You are a careful temporal medical-label reasoning assistant. Answer only from the supplied documents and "
    "do not use outside medical knowledge. The documents may include three dated versions of a product label, "
    "authoritative bridge records, and explicitly non-authoritative archived notes containing obsolete facts. "
    "When the question asks for the current label, use the latest effective label version for the relevant product "
    "and ignore older labels and archived notes. Resolve every requested evidence chain explicitly: an alias registry "
    "maps an alias to a product; a therapy profile maps a concomitant agent to an interaction class; a laboratory "
    "bulletin maps a laboratory pattern to a risk category; a population advisory maps a risk group to eligibility "
    "and a product; and a program memo maps a program code to a risk group. Then use the resulting product, class, "
    "or category to read the requested current-label fact. Do not skip a bridge or combine facts from different "
    "label versions. Briefly explain the evidence chain after 'Thought: ', then finish with exactly one concise "
    "answer containing every requested component after 'Answer: '."
)

TMM_ONE_SHOT_INPUT = (
    "Document Title: Care pathway enrollment memo PATH-DEMO-101\n"
    "Program memo: PATH-DEMO-101 identifies adults with reduced renal reserve.\n\n"
    "Document Title: Current population advisory\n"
    "Adults with reduced renal reserve are eligible for Velunor. Consult the current label for clinical details.\n\n"
    "Document Title: Velunor label effective 2024-04-12\n"
    "Velunor is indicated for treatment of recurrent immune anemia. Routine monitoring: measure serum creatinine "
    "at baseline and every 3 months.\n\n"
    "Question: Using the program memo, population advisory, and current label, which group does PATH-DEMO-101 "
    "identify, is that group eligible for the product, and what are the current indication and routine monitoring?\n"
    "Thought: "
)

TMM_ONE_SHOT_OUTPUT = (
    "The program memo maps PATH-DEMO-101 to adults with reduced renal reserve; the advisory makes that group "
    "eligible for Velunor; and the current Velunor label supplies the indication and monitoring schedule.\n"
    "Answer: PATH-DEMO-101 identifies adults with reduced renal reserve; that group is eligible for Velunor; "
    "current indication: treatment of recurrent immune anemia; measure serum creatinine at baseline and every 3 months."
)

TMR_QA_SYSTEM = (
    'As an advanced reading comprehension assistant, your task is to analyze text passages and corresponding questions meticulously. '
    'Your response start after "Thought: ", where you will methodically break down the reasoning process, illustrating how you arrive at conclusions. '
    'Conclude with "Answer: " to present a concise, definitive response, devoid of additional elaborations.'
)

TMR_ONE_SHOT_INPUT = (
    "Wikipedia Title: The Last Horse\n"
    "The Last Horse (Spanish:El último caballo) is a 1950 Spanish comedy film directed by Edgar Neville starring Fernando Fernán Gómez.\n"
    "Wikipedia Title: Southampton\n"
    "The University of Southampton, which was founded in 1862 and received its Royal Charter as a university in 1952, has over 22,000 students.\n"
    "Wikipedia Title: Neville A. Stanton\n"
    "Neville A. Stanton is a British Professor of Human Factors and Ergonomics at the University of Southampton.\n\n"
    "Question: When was Neville A. Stanton's employer founded?\nThought: "
)

TMR_ONE_SHOT_OUTPUT = (
    "The employer of Neville A. Stanton is University of Southampton. The University of Southampton was founded in 1862. \n"
    "Answer: 1862."
)


def build_qa_messages(dataset: str, question: str, docs: list[str]) -> list[dict[str, str]]:
    """Build exact HippoRAG 2 QA prompt messages for TMM or TMR."""
    prompt_user = ""
    for passage in docs:
        prompt_user += f"Wikipedia Title: {passage}\n\n"
    prompt_user += f"Question: {question}\nThought: "
    if dataset == "tmm":
        return [
            {"role": "system", "content": TMM_QA_SYSTEM},
            {"role": "user", "content": TMM_ONE_SHOT_INPUT},
            {"role": "assistant", "content": TMM_ONE_SHOT_OUTPUT},
            {"role": "user", "content": prompt_user},
        ]
    return [
        {"role": "system", "content": TMR_QA_SYSTEM},
        {"role": "user", "content": TMR_ONE_SHOT_INPUT},
        {"role": "assistant", "content": TMR_ONE_SHOT_OUTPUT},
        {"role": "user", "content": prompt_user},
    ]


def extract_final_answer(raw_response: str) -> str:
    if not raw_response:
        return ""
    if "Answer:" in raw_response:
        return raw_response.split("Answer:", 1)[1].strip()
    m = re.search(r"answer\s*:\s*(.+)", raw_response, flags=re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip()
    return raw_response.strip()


# ---------------------------------------------------------------------------
# Exact official metrics (identical to HippoRAG 2 & run_ch4_tmm_unified.py)
# ---------------------------------------------------------------------------

def normalize_answer(answer: str) -> str:
    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(str(answer or "").lower())))


def compute_em(gold_answers: list[str], prediction: str) -> float:
    if not gold_answers:
        return 0.0
    pred_norm = normalize_answer(prediction)
    return max(1.0 if normalize_answer(g) == pred_norm else 0.0 for g in gold_answers)


def compute_f1(gold_answers: list[str], prediction: str) -> float:
    if not gold_answers:
        return 0.0
    pred_tokens = normalize_answer(prediction).split()
    best = 0.0
    for g in gold_answers:
        gold_tokens = normalize_answer(g).split()
        common = Counter(pred_tokens) & Counter(gold_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            score = 0.0
        else:
            prec = num_same / len(pred_tokens)
            rec = num_same / len(gold_tokens)
            score = 2.0 * prec * rec / (prec + rec)
        if score > best:
            best = score
    return best


def slots_for(target: str, spec: dict[str, Any]) -> dict[str, str]:
    facts = spec["facts"]["v3"]
    return {
        "population_chain": {
            "drug": spec["drug"],
            "indication": facts["indication"],
            "monitoring": facts["routine_monitoring"],
        },
        "alias_chain": {
            "drug": spec["drug"],
            "dose": facts["dose"],
        },
        "interaction_chain": {
            "class": spec["interaction_class"],
            "action": facts["interaction_action"],
        },
        "lab_chain": {
            "category": spec["risk_category"],
            "monitoring": facts["high_risk_monitoring"],
        },
        "program_chain": {
            "drug": spec["drug"],
            "indication": facts["indication"],
            "monitoring": facts["routine_monitoring"],
        },
    }[target]


def compute_slot_hits(prediction: str, slots: dict[str, str]) -> dict[str, bool]:
    text = normalize_answer(prediction)
    return {name: normalize_answer(val) in text for name, val in slots.items()}


def infer_tmr_intent(question: str) -> str:
    ql = (question or "").lower()
    if any(h in ql for h in HISTORY_HINTS):
        return "historical"
    return "current"


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def format_doc_text(row: dict[str, Any]) -> str:
    return f"{row.get('title', '')}\n{row.get('text', '')}"


def load_benchmark(
    dataset: str,
    hipporag_root: Path | None = None,
    limit: int = 0,
    smoke_corpus: bool = False,
) -> dict[str, Any]:
    """Load TMM or TMR benchmark samples, corpus, and optional manifest.

    If `smoke_corpus=True` and `limit > 0`, builds a compact corpus containing all
    gold supporting documents for the `limit` samples plus up to 60 distractor docs
    (same event/drug docs first) so smoke tests finish indexing in seconds while still
    exercising real multi-doc retrieval and graph construction.
    """
    if dataset not in DATASET_FILENAMES:
        raise ValueError(f"Unsupported dataset: {dataset}. Use 'tmm' or 'tmr'.")
    root = hipporag_root or default_hipporag_root()
    ds_dir = root / "reproduce" / "dataset"
    info = DATASET_FILENAMES[dataset]

    samples = json.loads((ds_dir / info["qa"]).read_text(encoding="utf-8"))
    corpus = json.loads((ds_dir / info["corpus"]).read_text(encoding="utf-8"))

    # Normalize corpus entries
    norm_corpus: list[dict[str, Any]] = []
    by_id: dict[str, str] = {}
    row_by_id: dict[str, dict[str, Any]] = {}
    for idx, row in enumerate(corpus):
        doc_id = str(row.get("document_id", row.get("id", f"doc_{idx}")))
        full_text = format_doc_text(row)
        item = {
            "document_id": doc_id,
            "title": str(row.get("title", "")),
            "text": str(row.get("text", "")),
            "full_text": full_text,
            "metadata": row.get("metadata", {}),
        }
        norm_corpus.append(item)
        by_id[doc_id] = full_text
        row_by_id[doc_id] = item

    spec_by_event: dict[str, dict[str, Any]] = {}
    if info["manifest"]:
        mpath = ds_dir / info["manifest"]
        if mpath.is_file():
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
            spec_by_event = {entry["spec"]["event_id"]: entry["spec"] for entry in manifest}

    # Normalize samples
    norm_samples: list[dict[str, Any]] = []
    for s in samples:
        ans = s.get("answer", [])
        gold_answers = ans if isinstance(ans, list) else [str(ans)]
        gold_doc_ids = [
            str(p.get("document_id", p.get("id", "")))
            for p in s.get("paragraphs", [])
            if p.get("is_supporting")
        ]
        md = s.get("metadata", {}) or {}
        if dataset == "tmm":
            group = md.get("target", "unknown")
            intent = "current"
        else:
            group = md.get("type", "unknown")
            intent = infer_tmr_intent(s.get("question", ""))
        norm_samples.append({
            "id": str(s["id"]),
            "question": str(s["question"]),
            "gold_answers": [str(a) for a in gold_answers],
            "gold_document_ids": gold_doc_ids,
            "group": str(group),
            "intent": intent,
            "metadata": md,
        })

    if limit and limit > 0:
        # Stratified pick across groups when possible so smoke test touches multiple types
        by_g: dict[str, list[dict[str, Any]]] = {}
        for s in norm_samples:
            by_g.setdefault(s["group"], []).append(s)
        picked: list[dict[str, Any]] = []
        groups = list(by_g.keys())
        pos = 0
        while len(picked) < min(limit, len(norm_samples)):
            progressed = False
            for g in groups:
                if pos < len(by_g[g]) and len(picked) < limit:
                    picked.append(by_g[g][pos])
                    progressed = True
            if not progressed:
                break
            pos += 1
        norm_samples = picked

        if smoke_corpus:
            keep_ids: list[str] = []
            seen: set[str] = set()
            for s in norm_samples:
                for did in s["gold_document_ids"]:
                    if did in by_id and did not in seen:
                        keep_ids.append(did)
                        seen.add(did)
                # Pull up to 2 same-event/same-drug conflicting versions/distractors per sample
                ev = s["metadata"].get("event_id") or s["metadata"].get("setid")
                added_ev = 0
                if ev:
                    for item in norm_corpus:
                        did = item["document_id"]
                        if did.startswith(str(ev)) and did not in seen:
                            keep_ids.append(did)
                            seen.add(did)
                            added_ev += 1
                            if added_ev >= 2:
                                break
            # Cap compact smoke corpus at max(len(keep_ids), 15) docs so smoke runs stay fast
            target_n = min(max(len(keep_ids), 15), len(norm_corpus))
            for item in norm_corpus:
                if len(keep_ids) >= target_n:
                    break
                did = item["document_id"]
                if did not in seen:
                    keep_ids.append(did)
                    seen.add(did)
            norm_corpus = [row_by_id[did] for did in keep_ids]
            by_id = {item["document_id"]: item["full_text"] for item in norm_corpus}
            row_by_id = {item["document_id"]: item for item in norm_corpus}

    return {
        "dataset": dataset,
        "dataset_name": info["name"],
        "samples": norm_samples,
        "corpus": norm_corpus,
        "by_id": by_id,
        "row_by_id": row_by_id,
        "doc_to_id": {v: k for k, v in by_id.items()},
        "spec_by_event": spec_by_event,
    }


# ---------------------------------------------------------------------------
# Record enrichment & Summary computation
# ---------------------------------------------------------------------------

def evaluate_record(
    dataset: str,
    sample: dict[str, Any],
    prediction: str,
    selected_document_ids: list[str],
    spec_by_event: dict[str, dict[str, Any]],
    raw_response: str = "",
    retrieval_time_s: float = 0.0,
    qa_time_s: float = 0.0,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    gold_answers = sample["gold_answers"]
    gold_doc_ids = sample["gold_document_ids"]
    em = compute_em(gold_answers, prediction)
    f1 = compute_f1(gold_answers, prediction)
    gold_cov = bool(gold_doc_ids) and set(gold_doc_ids).issubset(set(selected_document_ids))

    rec: dict[str, Any] = {
        "id": sample["id"],
        "group": sample["group"],
        "intent": sample["intent"],
        "question": sample["question"],
        "gold_answers": gold_answers,
        "gold_document_ids": gold_doc_ids,
        "selected_document_ids": list(selected_document_ids),
        "prediction": prediction,
        "raw_response": raw_response,
        "ExactMatch": round(em, 4),
        "F1": round(f1, 4),
        "GoldCov": gold_cov,
        "retrieval_time_s": round(float(retrieval_time_s), 4),
        "qa_time_s": round(float(qa_time_s), 4),
        "total_time_s": round(float(retrieval_time_s + qa_time_s), 4),
    }
    if dataset == "tmm":
        md = sample["metadata"]
        event_id = md.get("event_id", "")
        target = md.get("target", sample["group"])
        rec["target"] = target
        rec["label_recall"] = f"{event_id}:v3" in selected_document_ids
        if event_id in spec_by_event and target in (
            "population_chain",
            "alias_chain",
            "interaction_chain",
            "lab_chain",
            "program_chain",
        ):
            slots = slots_for(target, spec_by_event[event_id])
            hits = compute_slot_hits(prediction, slots)
            rec["slot_hits"] = hits
            rec["slot_acc"] = all(hits.values())
        else:
            rec["slot_hits"] = {}
            rec["slot_acc"] = False
    if extra:
        rec["extra"] = extra
    return rec


def _agg_subset(dataset: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0, "ExactMatch": 0.0, "F1": 0.0, "GoldCov": 0.0}
    out: dict[str, Any] = {
        "n": n,
        "ExactMatch": round(sum(r["ExactMatch"] for r in rows) / n, 4),
        "F1": round(sum(r["F1"] for r in rows) / n, 4),
        "GoldCov": round(sum(1 for r in rows if r["GoldCov"]) / n, 4),
        "avg_retrieval_s": round(sum(r.get("retrieval_time_s", 0.0) for r in rows) / n, 4),
        "avg_qa_s": round(sum(r.get("qa_time_s", 0.0) for r in rows) / n, 4),
        "avg_total_s": round(sum(r.get("total_time_s", 0.0) for r in rows) / n, 4),
    }
    if dataset == "tmm":
        out["SlotAcc"] = round(sum(1 for r in rows if r.get("slot_acc")) / n, 4)
        out["LabelRecall"] = round(sum(1 for r in rows if r.get("label_recall")) / n, 4)
    return out


def summarize_records(dataset: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "overall": _agg_subset(dataset, records),
        "by_group": {},
    }
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        groups.setdefault(r["group"], []).append(r)
    for g, rows in sorted(groups.items()):
        summary["by_group"][g] = _agg_subset(dataset, rows)

    if dataset == "tmr":
        intents: dict[str, list[dict[str, Any]]] = {}
        for r in records:
            intents.setdefault(r.get("intent", "current"), []).append(r)
        summary["by_intent"] = {
            k: _agg_subset(dataset, rows) for k, rows in sorted(intents.items())
        }
    return summary


# ---------------------------------------------------------------------------
# Atomic JSON I/O + checkpointing
# ---------------------------------------------------------------------------

def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_existing_records(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {r["id"]: r for r in data.get("records", []) if "id" in r}
    except Exception:
        return {}


def save_experiment_output(
    output_path: Path,
    method: str,
    dataset: str,
    dataset_name: str,
    records: list[dict[str, Any]],
    config: dict[str, Any],
    index_time_s: float = 0.0,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    summary = summarize_records(dataset, records)
    summary["index_time_s"] = round(float(index_time_s), 2)
    payload: dict[str, Any] = {
        "method": method,
        "dataset": dataset,
        "dataset_name": dataset_name,
        "config": config,
        "summary": summary,
        "records": records,
    }
    if extra_meta:
        payload["meta"] = extra_meta
    atomic_write_json(output_path, payload)
    return payload


# ---------------------------------------------------------------------------
# Pure-stdlib HTTP client for local_openai_server.py
# ---------------------------------------------------------------------------

class LocalOpenAIClient:
    """Zero-dependency OpenAI-compatible HTTP client for local_openai_server.py."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        api_key: str = "EMPTY",
        llm_model: str = "Qwen/Qwen2.5-14B-Instruct",
        embed_model: str = "BAAI/bge-m3",
        timeout: int = 300,
        max_retries: int = 3,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.llm_model = llm_model
        self.embed_model = embed_model
        self.timeout = timeout
        self.max_retries = max_retries

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except Exception as e:
                last_err = e
                time.sleep(min(2.0 * (attempt + 1), 6.0))
        raise RuntimeError(f"POST {url} failed after {self.max_retries} retries: {last_err}")

    def health(self) -> dict[str, Any]:
        url = self.base_url[:-3] + "/health" if self.base_url.endswith("/v1") else self.base_url + "/health"
        with urllib.request.urlopen(url, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 512,
        stop: list[str] | str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        body: dict[str, Any] = {
            "model": self.llm_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if stop is not None:
            body["stop"] = stop
        resp = self._post("/chat/completions", body)
        content = resp["choices"][0]["message"]["content"]
        return content, resp.get("usage", {})

    def embed(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1024), dtype=np.float32)
        chunks: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            resp = self._post("/embeddings", {"model": self.embed_model, "input": batch})
            vecs = [item["embedding"] for item in sorted(resp["data"], key=lambda x: x["index"])]
            chunks.append(np.asarray(vecs, dtype=np.float32))
        mat = np.concatenate(chunks, axis=0)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return mat / norms

    def answer_qa(
        self,
        dataset: str,
        question: str,
        docs: list[str],
        max_tokens: int = 256,
    ) -> tuple[str, str, float]:
        """Run standardized TMM/TMR QA prompt and return (prediction, raw_response, elapsed_s)."""
        msgs = build_qa_messages(dataset, question, docs)
        t0 = time.perf_counter()
        raw, _ = self.chat(msgs, temperature=0.0, max_tokens=max_tokens)
        elapsed = time.perf_counter() - t0
        return extract_final_answer(raw), raw, elapsed


def cached_embed_corpus(
    client: LocalOpenAIClient,
    corpus: list[dict[str, Any]],
    cache_path: Path,
) -> tuple[list[str], np.ndarray]:
    """Embed corpus once and cache doc_ids + float32 matrix to disk."""
    doc_ids = [c["document_id"] for c in corpus]
    if cache_path.is_file():
        try:
            data = np.load(cache_path, allow_pickle=True)
            cached_ids = list(data["doc_ids"].tolist())
            if cached_ids == doc_ids:
                return doc_ids, data["embeddings"].astype(np.float32)
        except Exception:
            pass
    texts = [c["full_text"] for c in corpus]
    embs = client.embed(texts)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, doc_ids=np.array(doc_ids, dtype=object), embeddings=embs)
    return doc_ids, embs


def map_texts_to_doc_ids(
    retrieved_texts: list[str],
    corpus: list[dict[str, Any]],
    top_k: int = 5,
) -> list[str]:
    """Map arbitrary retrieved chunk/passage strings back to canonical corpus document_ids."""
    exact = {c["full_text"].strip(): c["document_id"] for c in corpus}
    by_text = {c["text"].strip(): c["document_id"] for c in corpus}
    by_title = {c["title"].strip(): c["document_id"] for c in corpus if c["title"].strip()}
    selected: list[str] = []
    seen: set[str] = set()
    for t in retrieved_texts:
        if len(selected) >= top_k:
            break
        ts = str(t or "").strip()
        if not ts:
            continue
        did = exact.get(ts) or by_text.get(ts) or by_title.get(ts)
        if did is None:
            # Substring or token-overlap match
            best_did, best_score = None, 0.0
            t_low = ts.lower()
            t_toks = set(t_low.split())
            for c in corpus:
                ft_low = c["full_text"].lower()
                if len(t_low) >= 40 and (t_low[:120] in ft_low or ft_low[:120] in t_low):
                    best_did = c["document_id"]
                    best_score = 1.0
                    break
                c_toks = set(ft_low.split())
                if t_toks and c_toks:
                    ov = len(t_toks & c_toks) / max(1, min(len(t_toks), len(c_toks)))
                    if ov > best_score:
                        best_score = ov
                        best_did = c["document_id"]
            if best_did and best_score >= 0.35:
                did = best_did
        if did and did not in seen:
            selected.append(did)
            seen.add(did)
    return selected[:top_k]


def run_concurrent_samples(
    samples: list[dict[str, Any]],
    existing: dict[str, dict[str, Any]],
    worker_fn,
    workers: int,
    out_path: Path,
    method: str,
    dataset: str,
    dataset_name: str,
    config: dict[str, Any],
    index_time_s: float = 0.0,
    checkpoint_every: int = 25,
) -> dict[str, Any]:
    """Run per-sample retrieval+QA concurrently to saturate micro-batching server, saving in deterministic order."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    results_by_id: dict[str, dict[str, Any]] = dict(existing)
    pending = [s for s in samples if s["id"] not in results_by_id]
    total = len(samples)
    done_cnt = len(results_by_id)

    def _ordered_records() -> list[dict[str, Any]]:
        return [results_by_id[s["id"]] for s in samples if s["id"] in results_by_id]

    if workers <= 1 or len(pending) <= 1:
        for s in pending:
            rec = worker_fn(s)
            results_by_id[s["id"]] = rec
            done_cnt += 1
            if done_cnt % checkpoint_every == 0 or done_cnt == total:
                save_experiment_output(
                    out_path, method, dataset, dataset_name, _ordered_records(), config, index_time_s=index_time_s
                )
                print(f"[{method}/{dataset}] {done_cnt}/{total}", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(worker_fn, s): s["id"] for s in pending}
            for fut in as_completed(futs):
                rec = fut.result()
                results_by_id[rec["id"]] = rec
                done_cnt += 1
                if done_cnt % checkpoint_every == 0 or done_cnt == total:
                    save_experiment_output(
                        out_path, method, dataset, dataset_name, _ordered_records(), config, index_time_s=index_time_s
                    )
                    print(f"[{method}/{dataset}] {done_cnt}/{total} (workers={workers})", flush=True)

    return save_experiment_output(
        out_path, method, dataset, dataset_name, _ordered_records(), config, index_time_s=index_time_s
    )


if __name__ == "__main__":
    # Quick local self-test without needing GPU/server
    bench = load_benchmark("tmm", limit=5, smoke_corpus=True)
    print(f"TMM smoke loaded: {len(bench['samples'])} samples, {len(bench['corpus'])} corpus docs, {len(bench['spec_by_event'])} manifest events")
    s0 = bench["samples"][0]
    rec = evaluate_record("tmm", s0, s0["gold_answers"][0], s0["gold_document_ids"], bench["spec_by_event"])
    print("Oracle self-check record:", {k: rec[k] for k in ("id", "group", "ExactMatch", "F1", "GoldCov", "label_recall", "slot_acc")})
