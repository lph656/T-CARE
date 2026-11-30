# -*- coding: utf-8 -*-
"""Bridge-anchored temporal expansion (module).

Given the first-round candidates of HippoRAG and the drug resolved by T-CER's
bridge parsing, check whether that drug's CURRENT label is present.  If it is
absent, or only an older version is present, retrieve the newest label with an
entity-anchored, effective-date-constrained lookup and prepend it.

Two guards keep the module honest:
  * event scope: when the bridge document declares an event/record, only labels
    of that same event are eligible (prevents cross-event template collisions);
  * label policy: ``newest`` (default) or ``oldest`` (ablation only).

Inference uses only the question, the first-round candidates and the corpus;
gold evidence and answers are never read here.
"""
from __future__ import annotations

import re


def label_meta(title_line: str):
    m = re.fullmatch(r"(.+?) label effective (\d{4}-\d{2}-\d{2})", title_line.strip(), re.I)
    return (m.group(1), m.group(2)) if m else (None, None)


def labels_for_drug(corpus: list[dict], drug: str, scope: str | None = None):
    """[(effective_date, doc_id)] for labels of ``drug`` (optionally one event)."""
    out = []
    for row in corpus:
        name, date = label_meta(row.get("title", ""))
        if not (name and date) or name.casefold() != drug.casefold():
            continue
        if scope and not row["id"].startswith(scope + ":"):
            continue
        out.append((date, row["id"]))
    return out


def scope_event(question: str, target: str, candidates: list[str],
                by_id: dict[str, str], doc_to_id: dict[str, str], drug: str | None) -> str | None:
    """Event prefix of the bridge document located among first-round candidates."""
    if target == "alias_chain":
        m = re.search(r"ALIAS-[A-Z]{4}-\d{3}", question, re.I)
        if m:
            code = m.group(0).upper()
            for text in candidates:
                if code in text.upper() and "refers to" in text.lower():
                    return doc_to_id[text].rsplit(":", 1)[0]
    if target == "program_chain":
        m = re.search(r"PATH-[A-Z]{4}-\d{3}", question, re.I)
        if m:
            code = m.group(0).upper()
            for text in candidates:
                if code in text.upper() and "identifies" in text.lower():
                    return doc_to_id[text].rsplit(":", 1)[0]
    if target == "population_chain" and drug:
        for text in candidates:
            low = text.lower()
            if "eligible for" in low and drug.casefold() in low and "record reference" in low:
                return doc_to_id[text].rsplit(":", 1)[0]
    return None


def scope_anchor(question: str, target: str, candidates_text: list[str],
                 by_id: dict[str, str], doc_to_id: dict[str, str],
                 known_drugs: set[str]) -> tuple[list[str], str | None]:
    """Return (candidates with the event-consistent bridge first, event scope).

    ``program_chain``: locate the memo by program code, then move the advisory of
    the *same* event to the front so downstream resolution cannot bind to an
    advisory of another event.  ``population_chain``: the drug is named in the
    question, so the advisory naming that drug goes first.
    """
    if target == "program_chain":
        m = re.search(r"PATH-[A-Z]{4}-\d{3}", question, re.I)
        if not m:
            return candidates_text, None
        code = m.group(0).upper()
        memo = next((t for t in candidates_text
                     if code in t.upper() and "identifies" in t.lower()), None)
        if memo is None:
            return candidates_text, None
        scope = doc_to_id[memo].rsplit(":", 1)[0]
        advisory = next((t for t in candidates_text
                         if doc_to_id[t].startswith(scope + ":") and "eligible for" in t.lower()), None)
        if advisory is not None:
            return [advisory] + [t for t in candidates_text if t is not advisory], scope
        return candidates_text, scope

    if target == "population_chain":
        matches = [d for d in known_drugs
                   if re.search(r"(?<![A-Za-z0-9])" + re.escape(d) + r"(?![A-Za-z0-9])", question, re.I)]
        drug = max(matches, key=len) if matches else None
        if not drug:
            return candidates_text, None
        advisory = next((t for t in candidates_text
                         if "eligible for" in t.lower() and drug.casefold() in t.lower()), None)
        if advisory is None:
            return candidates_text, None
        scope = doc_to_id[advisory].rsplit(":", 1)[0]
        return [advisory] + [t for t in candidates_text if t is not advisory], scope

    if target == "alias_chain":
        m = re.search(r"ALIAS-[A-Z]{4}-\d{3}", question, re.I)
        if not m:
            return candidates_text, None
        code = m.group(0).upper()
        registry = next((t for t in candidates_text
                         if code in t.upper() and "refers to" in t.lower()), None)
        return candidates_text, (doc_to_id[registry].rsplit(":", 1)[0] if registry else None)

    return candidates_text, None


def expand_candidates(candidates_text: list[str], drug: str | None, corpus: list[dict],
                      by_id: dict[str, str], doc_to_id: dict[str, str],
                      scope: str | None = None, policy: str = "newest") -> tuple[list[str], dict]:
    """Work on document TEXTS (as returned by HippoRAG); return (texts, info)."""
    if not drug:
        return candidates_text, {"expanded": False, "reason": "no_resolved_drug"}

    labels = labels_for_drug(corpus, drug, scope)
    if not labels:
        return candidates_text, {"expanded": False, "reason": "no_label_for_drug",
                                 "drug": drug, "scope": scope}
    newest_date, newest_id = max(labels, key=lambda x: x[0])
    oldest_date, oldest_id = min(labels, key=lambda x: x[0])
    target_date, target_id = (newest_date, newest_id) if policy == "newest" else (oldest_date, oldest_id)

    current = None  # (date, doc_id) among first-round candidates
    for text in candidates_text:
        did = doc_to_id[text]
        name, date = label_meta(by_id[did].split("\n", 1)[0])
        if name and date and name.casefold() == drug.casefold():
            if current is None or date > current[0]:
                current = (date, did)

    if current and current[0] >= target_date and policy == "newest":
        return candidates_text, {"expanded": False, "reason": "already_current",
                                 "drug": drug, "label_id": current[1], "label_date": current[0],
                                 "scope": scope}

    anchored_text = by_id[target_id]
    expanded = [anchored_text] + [t for t in candidates_text if t != anchored_text]
    return expanded, {
        "expanded": True,
        "reason": "label_missing" if current is None else "newer_version",
        "policy": policy,
        "drug": drug,
        "scope": scope,
        "anchored_label_id": target_id,
        "anchored_label_date": target_date,
        "previous_label_id": current[1] if current else None,
        "previous_label_date": current[0] if current else None,
    }
