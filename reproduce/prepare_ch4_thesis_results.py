# -*- coding: utf-8 -*-
"""Freeze and summarize the Chapter 4 results used in the thesis.

The external-validity table intentionally uses the 2026-11-18 two-intent
TMR outputs (ch4_rmt_v11_*.json). The 2026-11-19 all-types outputs remain
diagnostic files and are not used for the thesis tables produced here.
"""
from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "ch4_thesis_tables"
OUTPUT.mkdir(parents=True, exist_ok=True)


def read_json(name: str):
    return json.loads((ROOT / "outputs" / name).read_text(encoding="utf-8"))


def normalize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff]", (text or "").lower())


def token_f1(prediction: str, gold_answers: list[str]) -> float:
    pred = normalize(prediction)
    best = 0.0
    for answer in gold_answers:
        gold = normalize(answer)
        if not pred or not gold:
            score = 0.0
        else:
            pred_counts = defaultdict(int)
            gold_counts = defaultdict(int)
            for token in pred:
                pred_counts[token] += 1
            for token in gold:
                gold_counts[token] += 1
            overlap = sum(min(pred_counts[token], gold_counts[token]) for token in pred_counts)
            if overlap == 0:
                score = 0.0
            else:
                precision = overlap / len(pred)
                recall = overlap / len(gold)
                score = 2 * precision * recall / (precision + recall)
        best = max(best, score)
    return round(best, 6)


def exact_match(prediction: str, gold_answers: list[str]) -> float:
    pred = " ".join(normalize(prediction))
    return float(any(pred == " ".join(normalize(answer)) for answer in gold_answers))


def aggregate_records(records: list[dict], group_key: str | None = None) -> list[dict]:
    groups = defaultdict(list)
    for record in records:
        key = record.get(group_key, "all") if group_key else "all"
        groups[key].append(record)
    rows = []
    for key, group in groups.items():
        f1 = [token_f1(r.get("prediction", ""), r.get("gold_answers", [])) for r in group]
        em = [exact_match(r.get("prediction", ""), r.get("gold_answers", [])) for r in group]
        slot_values = []
        label_values = []
        gold_values = []
        for record in group:
            if isinstance(record.get("slot_hits"), dict) and record["slot_hits"]:
                slot_values.append(float(all(record["slot_hits"].values())))
            if "label_recall" in record:
                label_values.append(float(record["label_recall"]))
            if record.get("gold_document_ids") is not None and record.get("selected_document_ids") is not None:
                gold_values.append(float(set(record["gold_document_ids"]) <= set(record["selected_document_ids"])))
        rows.append({
            "group": key,
            "n": len(group),
            "F1": round(float(np.mean(f1)), 4),
            "EM": round(float(np.mean(em)), 4),
            "SlotAcc": round(float(np.mean(slot_values)), 4) if slot_values else "",
            "LabelRecall": round(float(np.mean(label_values)), 4) if label_values else "",
            "GoldCov": round(float(np.mean(gold_values)), 4) if gold_values else "",
        })
    return sorted(rows, key=lambda row: str(row["group"]))


def write_csv(name: str, rows: list[dict]) -> None:
    if not rows:
        return
    path = OUTPUT / name
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_scores(records_a: list[dict], records_b: list[dict], score_key: str = "prediction"):
    by_id_a = {record["id"]: record for record in records_a}
    by_id_b = {record["id"]: record for record in records_b}
    common = sorted(set(by_id_a) & set(by_id_b))
    a_values = []
    b_values = []
    for record_id in common:
        a = by_id_a[record_id]
        b = by_id_b[record_id]
        gold = a.get("gold_answers", b.get("gold_answers", []))
        if score_key == "expanded_score":
            a_values.append(float(a["expanded_score"]["F1"]))
            b_values.append(float(b["expanded_score"]["F1"]))
        else:
            a_values.append(token_f1(a.get("prediction", ""), gold))
            b_values.append(token_f1(b.get("prediction", ""), gold))
    return np.asarray(a_values, dtype=float), np.asarray(b_values, dtype=float)


def paired_test(a: np.ndarray, b: np.ndarray, iterations: int = 10000, seed: int = 20261119) -> dict:
    delta = b - a
    observed = float(np.mean(delta))
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(iterations, dtype=float)
    for start in range(0, iterations, 500):
        count = min(500, iterations - start)
        indices = rng.integers(0, len(delta), size=(count, len(delta)))
        bootstrap[start:start + count] = delta[indices].mean(axis=1)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(iterations, len(delta)))
    permutation = (signs * delta).mean(axis=1)
    p_value = float((np.abs(permutation) >= abs(observed)).mean())
    return {
        "n": int(len(delta)),
        "delta_b_minus_a": round(observed, 6),
        "bootstrap_95_ci": [round(float(np.quantile(bootstrap, 0.025)), 6), round(float(np.quantile(bootstrap, 0.975)), 6)],
        "paired_permutation_p": round(p_value, 6),
        "improved": int((delta > 0).sum()),
        "unchanged": int((delta == 0).sum()),
        "worsened": int((delta < 0).sum()),
    }


def main() -> None:
    # Main TMM methods use the fresh unified outputs.
    tmm_files = {
        "M1": "ch4_tmm_M1_fresh.json",
        "TCER": "ch4_tmm_TCER_fresh.json",
        "TEA": "ch4_tmm_TEA.json",
        "TCER+TEA": "ch4_tmm_TCER_TEA.json",
    }
    tmm_records = {method: read_json(name)["records"] for method, name in tmm_files.items()}
    main_rows = []
    type_rows = []
    for method, records in tmm_records.items():
        main_rows.extend({"method": method, **row} for row in aggregate_records(records))
        type_rows.extend({"method": method, **row} for row in aggregate_records(records, "target"))
    write_csv("tmm_main.csv", main_rows)
    write_csv("tmm_by_type.csv", type_rows)

    # TMM complete ablation matrix.
    ablations = [
        ("E1_A_only", "仅A"), ("E2_B_only", "仅B"), ("E3_A_plus_B", "A+B"),
        ("B1_no_temporal", "去除时效判断"), ("B2_no_scope", "去除作用域校验"),
        ("B3_no_anchor", "去除桥接实体解析"), ("A1_bridge_only", "仅桥接证据选择"),
        ("A2_label_only", "仅当前标签选择"), ("A3_no_pin", "不进行证据选择"),
    ]
    ablation_rows = []
    for file_tag, label in ablations:
        data = read_json(f"ch4_ab_{file_tag}.json")
        if data.get("overall"):
            overall = data["overall"]
            row = {
                "configuration": label,
                "F1": overall.get("expanded_F1", ""),
                "SlotAcc": overall.get("expanded_slots", ""),
                "LabelRecall": overall.get("expanded_label_recall", ""),
                "GoldCov": "",
                "n": overall.get("n", data.get("n", "")),
            }
        else:
            expanded = data.get("expanded", {})
            row = {
                "configuration": label,
                "F1": expanded.get("F1", ""),
                "SlotAcc": expanded.get("all_slots_accuracy", ""),
                "LabelRecall": expanded.get("label_recall", ""),
                "GoldCov": expanded.get("gold_context_coverage", ""),
                "n": data.get("n", ""),
            }
        ablation_rows.append(row)
    write_csv("tmm_ablation.csv", ablation_rows)

    # TMR external-validity comparison. Freeze the 2026-11-18 files.
    tmr_files = {
        "M1": "ch4_rmt_v11_M1.json",
        "A": "ch4_rmt_v11_A.json",
        "B": "ch4_rmt_v11_B.json",
        "A+B": "ch4_rmt_v11_ApB.json",
    }
    tmr_records = {method: read_json(name)["records"] for method, name in tmr_files.items()}
    tmr_rows = []
    tmr_type_rows = []
    for method, records in tmr_records.items():
        tmr_rows.extend({"method": method, **row} for row in aggregate_records(records))
        tmr_type_rows.extend({"method": method, **row} for row in aggregate_records(records, "intent"))
    write_csv("tmr_main_20261118.csv", tmr_rows)
    write_csv("tmr_by_intent_20261118.csv", tmr_type_rows)

    # Paired tests for main methods and the 2026-11-18 TMR comparison.
    stats = {"tmm": {}, "tmr_20261118": {}}
    for left, right in [("M1", "TCER"), ("M1", "TEA"), ("M1", "TCER+TEA"), ("TCER", "TCER+TEA")]:
        a, b = paired_scores(tmm_records[left], tmm_records[right])
        stats["tmm"][f"{left}_vs_{right}"] = paired_test(a, b)
    for left, right in [("M1", "A"), ("M1", "B"), ("M1", "A+B"), ("A", "A+B")]:
        a, b = paired_scores(tmr_records[left], tmr_records[right])
        stats["tmr_20261118"][f"{left}_vs_{right}"] = paired_test(a, b)

    efficiency = read_json("ch4_efficiency_selection.json")
    stats["efficiency"] = {
        "n": efficiency["n"],
        "candidate_budgets": efficiency["candidate_budgets"],
        "qa_measured": efficiency["qa_measured"],
        "measurements": efficiency["measurements"],
    }
    (OUTPUT / "ch4_thesis_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# Chapter 4 thesis result freeze",
        "",
        "TMM uses the fresh unified outputs. TMR uses the 2026-11-18 two-intent outputs ch4_rmt_v11_*.json.",
        "The 2026-11-19 all-types TMR outputs are retained for diagnosis and are excluded from the thesis tables.",
        "",
        "Generated files:",
        "- tmm_main.csv",
        "- tmm_by_type.csv",
        "- tmm_ablation.csv",
        "- tmr_main_20261118.csv",
        "- tmr_by_intent_20261118.csv",
        "- ch4_thesis_stats.json",
    ]
    (OUTPUT / "README.md").write_text("\n".join(md), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
