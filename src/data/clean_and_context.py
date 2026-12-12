"""Phase 0 (Steps 0.3 & 0.4): Data Hygiene, Consistency Audit, 5-Dim Context GT & Dual-Mode Export.

Reads split parquet tables from download_and_audit.py and produces:
- clean_train.parquet, val.parquet, test.parquet (+ test_disjoint.parquet if needed) [NATURAL]
- atomic_train.parquet, atomic_val.parquet [CANONICAL]
- image_context_gt.parquet (5-dim ground-truth context per img_id)
- eval_subset_300.parquet (fixed stratified C1/C2/C3 val subset for chunk eval)
- flagged_contradictions.parquet, question_classes.json, audit_report.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


NEGATIVE_TOKENS = {"", "none", "no", "not relevant", "n/a", "na", "0"}

DEFAULT_QUESTION_TYPOS = {
    "instrumnets": "instruments",
    "instrumnet": "instrument",
}

DEFAULT_ANSWER_TYPOS = {
    "lower-rigth": "lower-right",
    "upper-rigth": "upper-right",
    "center-rigth": "center-right",
    "lower - right": "lower-right",
    "upper - right": "upper-right",
    "center - right": "center-right",
    "lower - left": "lower-left",
    "upper - left": "upper-left",
    "center - left": "center-left",
    "lower - center": "lower-center",
    "upper - center": "upper-center",
    "center - center": "center",
}

DEFAULT_PARIS_CANONICAL = {
    "paris is": "Paris Is",
    "paris ip": "Paris Ip",
    "paris iia": "Paris IIa",
    "paris iib": "Paris IIb",
    "paris iic": "Paris IIc",
    "paris iii": "Paris III",
}

# Pre-compiled patterns for Atomic-vs-Naturalized consistency checking
_RE_NO_BOX = re.compile(
    r"\b(?:no|without|absence of|absent|free of)\b[^.;,]{0,35}\b(?:green|black|box|art[ei]fact)",
    re.I,
)
_RE_BOX_TERM = re.compile(
    r"\b(?:green\s*/\s*black|green\s+or\s+black|box[- ]shaped|box)\s+art[ei]facts?\b",
    re.I,
)
_RE_NO_TEXT = re.compile(
    r"\b(?:no|without|absence of)\b[^.;,]{0,25}\b(?:visible\s+)?text(?:ual)?\b"
    r"|\btext(?:ual)?\s+(?:is|are)\s+not\s+(?:visible|present|observed|noted)\b",
    re.I,
)
_RE_TEXT_POS = re.compile(
    r"\btext(?:ual\s+\w+)?\s+(?:is|are)?\s*(?:visible|present|observed|noted)\b",
    re.I,
)
_RE_NEG_PREFIX = re.compile(r"\b(?:no|not|without|absent|none|neither|nor|free of)\b", re.I)
_RE_NO_ABNORM = re.compile(
    r"\bno\b\s+(?!other\b|additional\b|further\b)[^.;,]{0,25}\b(?:abnormalit(?:y|ies)|patholog\w*|lesions?)\b",
    re.I,
)
_RE_NO_FINDING = re.compile(
    r"\bno\b\s+(?!other\b|additional\b|further\b)[^.;,]{0,25}\b(?:findings?|abnormalit(?:y|ies))\b",
    re.I,
)
_RE_NO_POLYP = re.compile(
    r"\bno\b\s+(?!other\b|additional\b|further\b)[^.;,]{0,20}\b(?:polyp|polyps|polypoid|polypoidal)\b",
    re.I,
)
_RE_NO_INSTR = re.compile(
    r"\bno\b\s+(?!other\b|additional\b|further\b)[^.;,]{0,25}\b(?:instruments?|devices?|tools?|foreign\s+(?:bodies|objects))\b",
    re.I,
)
_RE_NO_LANDMARK = re.compile(
    r"\bno\b\s+(?!other\b|additional\b|further\b)[^.;,]{0,25}\blandmarks?\b",
    re.I,
)
_RE_REMOVED_NEG_CLAIM = re.compile(
    r"\bno\s+(?:residual|remaining)\s+polyp"
    r"|\bno\s+polyps?\s+remain"
    r"|\bpolyp\s+removal\s+(?:is\s+)?not\s+(?:applicable|relevant|required|needed)\b",
    re.I,
)
_RE_REMOVED_POS_CLAIM = re.compile(
    r"\b(?:all\s+)?polyps?\s+(?:have\s+been|were|are)\s+(?:completely\s+)?removed\b",
    re.I,
)
_RE_POLYPS_REMAIN = re.compile(
    r"\bpolyps?\s+remain\b|\bnot\s+all\s+polyps?\b|\bpolyps?\s+(?:have|were)\s+not\s+(?:been\s+)?removed\b"
    r"|\bremaining\s+polyp|\bresidual\s+polyp",
    re.I,
)
_RE_COLONOSCOPY = re.compile(r"\b(?:colonoscop\w*|lower\s+gi|lower\s+gastrointestinal)\b", re.I)
_RE_GASTROSCOPY = re.compile(r"\b(?:gastroscop\w*|upper\s+gi|upper\s+gastrointestinal|egd|esophagogastroduodenoscop\w*)\b", re.I)
_RE_PARIS_POS = re.compile(r"\bparis\s+(?:type\s+)?(?:is|ip|iia|iib|iic|iii|ii\s*[abc])\b", re.I)
_RE_COLOR_WORD = re.compile(
    r"\b(?:pink|red|white|yellow|green|purple|brown|black|blue|orange|flesh|pale|erythemat\w*|hue|hues|color\w*|colour\w*)\b",
    re.I,
)
_RE_SIZE_CUE = re.compile(r"\b(?:mm|millimet(?:er|re)s?|cm|size|small|large|5|10|11|20)\b", re.I)


def parse_original(raw_original: Any) -> list[dict[str, str]]:
    """Parse the `original` column into a list of {'q': str, 'a': str} dicts."""
    if raw_original is None or (isinstance(raw_original, float) and pd.isna(raw_original)):
        return []
    data = raw_original
    if isinstance(raw_original, str):
        text = raw_original.strip()
        if not text:
            return []
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return []
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, (list, tuple)):
        return []
    out: list[dict[str, str]] = []
    for item in data:
        if isinstance(item, dict):
            q = str(item.get("q", item.get("question", ""))).strip()
            a = str(item.get("a", item.get("answer", ""))).strip()
            if q or a:
                out.append({"q": q, "a": a})
    return out


def parse_question_classes(raw_qc: Any) -> list[str]:
    """Parse `question_class` column into a list of normalized class names."""
    if raw_qc is None:
        return []
    if isinstance(raw_qc, str):
        text = raw_qc.strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                parsed = json.loads(text)
                return [str(x).strip() for x in parsed if str(x).strip()]
            except json.JSONDecodeError:
                pass
        return [x.strip() for x in re.split(r"[;,]", text) if x.strip()]
    if hasattr(raw_qc, "tolist"):
        raw_qc = raw_qc.tolist()
    if isinstance(raw_qc, (list, tuple)):
        return [str(x).strip() for x in raw_qc if str(x).strip()]
    return [str(raw_qc).strip()] if str(raw_qc).strip() else []


def infer_class_from_question(q: str) -> str:
    """Fallback question_class inference only when original & question_class lengths mismatch."""
    ql = q.lower()
    if "box art" in ql:
        return "box_artifact_presence"
    if "is there text" in ql:
        return "text_presence"
    if "procedure" in ql:
        return "procedure_type"
    if "polyps been removed" in ql:
        return "polyp_removal_status"
    if "size of the polyp" in ql:
        return "polyp_size"
    if "type of polyp" in ql:
        return "polyp_type"
    if "how many polyps" in ql:
        return "polyp_count"
    if "how many instrum" in ql:
        return "instrument_count"
    if "where" in ql and "instrument" in ql:
        return "instrument_location"
    if "instrument" in ql:
        return "instrument_presence"
    if "where" in ql and "landmark" in ql:
        return "landmark_location"
    if "color" in ql and "landmark" in ql:
        return "landmark_color"
    if "landmark" in ql:
        return "landmark_presence"
    if "how many findings" in ql:
        return "finding_count"
    if "contain any finding" in ql:
        return "finding_presence"
    if "where" in ql and "abnormality" in ql:
        return "abnormality_location"
    if "color" in ql and "abnormality" in ql:
        return "abnormality_color"
    if "abnormalit" in ql:
        return "abnormality_presence"
    return "unknown"


def _normalize_size_token(token: str, lt5_canon: str, stats: Counter[str]) -> str:
    tl = re.sub(r"\s+", "", token.lower())
    mapping = {
        "<5": lt5_canon,
        "<5mm": lt5_canon,
        "5-10": "5-10mm",
        "5-10mm": "5-10mm",
        "11-20": "11-20mm",
        "11-20mm": "11-20mm",
        ">20": ">20mm",
        ">20mm": ">20mm",
    }
    if tl in mapping:
        out = mapping[tl]
        if out != token:
            stats[f"size:{token}->{out}"] += 1
        return out
    return token


def normalize_atomic_pair(
    q: str,
    a: str,
    q_class: str,
    question_typos: dict[str, str] | None = None,
    answer_typos: dict[str, str] | None = None,
    paris_map: dict[str, str] | None = None,
    lt5_canon: str = "<5mm",
    stats: Counter[str] | None = None,
) -> dict[str, str]:
    """Apply deterministic typo, unit, separator, and Paris-code normalization to an atomic (q, a) pair."""
    q_typos = question_typos if question_typos is not None else DEFAULT_QUESTION_TYPOS
    a_typos = answer_typos if answer_typos is not None else DEFAULT_ANSWER_TYPOS
    p_map = paris_map if paris_map is not None else DEFAULT_PARIS_CANONICAL
    if stats is None:
        stats = Counter()

    q_clean = re.sub(r"\s+", " ", q.strip())
    for bad, good in q_typos.items():
        if re.search(rf"\b{re.escape(bad)}\b", q_clean, re.I):
            q_clean = re.sub(rf"\b{re.escape(bad)}\b", good, q_clean, flags=re.I)
            stats[f"q_typo:{bad}->{good}"] += 1

    raw_a = re.sub(r"\s+", " ", a.strip())
    if not raw_a:
        return {"q": q_clean, "a": "", "question_class": q_class}

    parts = [p.strip() for p in raw_a.split(";") if p.strip()]
    norm_parts: list[str] = []
    seen_lower: set[str] = set()

    for part in parts:
        tok = part
        low = tok.lower()

        for bad, good in a_typos.items():
            if bad in low:
                tok = re.sub(re.escape(bad), good, tok, flags=re.I)
                low = tok.lower()
                stats[f"a_typo:{bad}->{good}"] += 1

        # Normalize Paris classification regardless of exact q_class spelling
        paris_key = re.sub(r"\s+", " ", low)
        if paris_key in p_map:
            if tok != p_map[paris_key]:
                stats[f"paris:{tok}->{p_map[paris_key]}"] += 1
            tok = p_map[paris_key]
        elif q_class == "polyp_size" or re.match(r"^(?:<\s*5|>\s*20|5\s*-\s*10|11\s*-\s*20)(?:\s*mm)?$", low):
            tok = _normalize_size_token(tok, lt5_canon, stats)

        tok = re.sub(r"\s+", " ", tok).strip()
        if tok.lower() not in seen_lower:
            seen_lower.add(tok.lower())
            norm_parts.append(tok)

    a_clean = "; ".join(norm_parts)
    if len(parts) > 1 and a_clean != raw_a and ";" in raw_a:
        stats["semicolon_spacing_normalized"] += 1

    return {"q": q_clean, "a": a_clean, "question_class": q_class}


def align_and_normalize_original(
    raw_original: Any,
    raw_q_classes: Any,
    cfg_clean: dict[str, Any] | None = None,
    stats: Counter[str] | None = None,
) -> list[dict[str, str]]:
    """Parse, align `original` pairs with `question_class`, and normalize each pair."""
    pairs = parse_original(raw_original)
    q_classes = parse_question_classes(raw_q_classes)
    cfg = cfg_clean or {}
    q_typos = cfg.get("question_typos", DEFAULT_QUESTION_TYPOS)
    a_typos = cfg.get("answer_typos", DEFAULT_ANSWER_TYPOS)
    paris_map = cfg.get("paris_canonical", DEFAULT_PARIS_CANONICAL)
    lt5 = cfg.get("size_lt5_canonical", "<5mm")

    aligned: list[dict[str, str]] = []
    use_zip = len(pairs) == len(q_classes)
    for idx, item in enumerate(pairs):
        qc = q_classes[idx] if use_zip else infer_class_from_question(item["q"])
        aligned.append(
            normalize_atomic_pair(
                item["q"],
                item["a"],
                qc,
                question_typos=q_typos,
                answer_typos=a_typos,
                paris_map=paris_map,
                lt5_canon=lt5,
                stats=stats,
            )
        )
    return aligned


def _parse_int(val: str) -> int | None:
    m = re.search(r"\b(\d+)\b", val.strip())
    return int(m.group(1)) if m else None


def _has_unnegated_match(text: str, pattern: re.Pattern[str], window: int = 35) -> bool:
    for m in pattern.finditer(text):
        prefix = text[max(0, m.start() - window) : m.start()]
        if not _RE_NEG_PREFIX.search(prefix):
            return True
    return False


def check_row_consistency(
    norm_pairs: list[dict[str, str]],
    answer: str,
    check_omissions: bool = True,
) -> list[str]:
    """Detect direct contradictions (and multi-aspect omissions) between `original` and naturalized `answer`."""
    ans = (answer or "").strip()
    if not ans:
        return ["empty_answer"]
    al = ans.lower()
    reasons: list[str] = []

    # Row-level polarity helpers so paired polyp/instrument questions don't cross-trigger
    has_pos_polyp_in_row = any(
        (
            p["question_class"] == "polyp_count" and (_parse_int(p["a"]) or 0) > 0
        )
        or (
            p["question_class"] in {"polyp_type", "polyp_size"}
            and p["a"].lower() not in NEGATIVE_TOKENS
        )
        or (p["question_class"] == "abnormality_presence" and "polyp" in p["a"].lower())
        for p in norm_pairs
    )
    has_pos_instr_in_row = any(
        (p["question_class"] == "instrument_count" and (_parse_int(p["a"]) or 0) > 0)
        or (
            p["question_class"] in {"instrument_presence", "instrument_location"}
            and p["a"].lower() not in NEGATIVE_TOKENS
        )
        for p in norm_pairs
    )
    has_pos_finding_in_row = any(
        (p["question_class"] == "finding_count" and (_parse_int(p["a"]) or 0) > 0)
        or (p["question_class"] == "finding_presence" and p["a"].lower() == "yes")
        or (
            p["question_class"] in {"abnormality_presence", "abnormality_type"}
            and p["a"].lower() not in NEGATIVE_TOKENS
        )
        for p in norm_pairs
    )
    is_multi = len(norm_pairs) >= 2

    for p in norm_pairs:
        qc = p["question_class"]
        a_low = p["a"].lower().strip()

        if qc == "box_artifact_presence":
            if a_low == "yes" and _RE_NO_BOX.search(al):
                reasons.append("contradict:box_artifact_yes_vs_negated")
            elif a_low == "no" and _has_unnegated_match(al, _RE_BOX_TERM) and not _RE_NO_BOX.search(al):
                reasons.append("contradict:box_artifact_no_vs_asserted")

        elif qc == "text_presence":
            if a_low == "yes" and _RE_NO_TEXT.search(al):
                reasons.append("contradict:text_yes_vs_negated")
            elif a_low == "no" and _has_unnegated_match(al, _RE_TEXT_POS) and not _RE_NO_TEXT.search(al):
                reasons.append("contradict:text_no_vs_asserted")

        elif qc == "polyp_removal_status":
            if a_low == "no" and (
                _RE_REMOVED_NEG_CLAIM.search(al)
                or _has_unnegated_match(al, _RE_REMOVED_POS_CLAIM, window=15)
            ):
                reasons.append("contradict:polyp_not_removed_vs_no_residual")
            elif a_low == "yes" and _has_unnegated_match(al, _RE_POLYPS_REMAIN, window=15):
                reasons.append("contradict:polyp_removed_yes_vs_remains")
            elif a_low == "not relevant" and _has_unnegated_match(al, _RE_POLYPS_REMAIN, window=15):
                reasons.append("contradict:polyp_removal_not_relevant_vs_remains")

        elif qc == "procedure_type":
            if a_low == "colonoscopy":
                if _RE_GASTROSCOPY.search(al) and not _RE_COLONOSCOPY.search(al):
                    reasons.append("contradict:colonoscopy_vs_gastroscopy")
                elif check_omissions and is_multi and not re.search(
                    r"\b(?:colonoscop\w*|lower\s+gi|lower\s+gastrointestinal|colon(?:ic)?|endoscop\w*)\b", al
                ):
                    reasons.append("omit:procedure_type_colonoscopy")
            elif a_low == "gastroscopy":
                if _RE_COLONOSCOPY.search(al) and not _RE_GASTROSCOPY.search(al):
                    reasons.append("contradict:gastroscopy_vs_colonoscopy")
                elif check_omissions and is_multi and not re.search(
                    r"\b(?:gastroscop\w*|upper\s+gi|upper\s+gastrointestinal|egd|gastric|oesophag\w*|esophag\w*|endoscop\w*)\b",
                    al,
                ):
                    reasons.append("omit:procedure_type_gastroscopy")

        elif qc in {"abnormality_presence", "abnormality_type"}:
            if a_low not in NEGATIVE_TOKENS:
                if _RE_NO_ABNORM.search(al):
                    reasons.append(f"contradict:abnormality_{a_low}_vs_none")
                elif "ulcerative colitis" in a_low and re.search(
                    r"\bno\b[^.;,]{0,25}\b(?:ulcerative\s+colitis|colitis|inflammatory\s+bowel|ibd)\b", al
                ):
                    reasons.append("contradict:ulcerative_colitis_negated")
                elif ("oesophagitis" in a_low or "esophagitis" in a_low) and re.search(
                    r"\bno\b[^.;,]{0,25}\b(?:oesophagitis|esophagitis|oesophageal\s+inflammation|esophageal\s+inflammation)\b",
                    al,
                ):
                    reasons.append("contradict:oesophagitis_negated")
                elif "polyp" in a_low and _RE_NO_POLYP.search(al):
                    reasons.append("contradict:polyp_abnormality_negated")
                elif check_omissions and is_multi and not re.search(
                    r"\b(?:polyp\w*|colitis|inflammatory\s+bowel|ibd|oesophag\w*|esophag\w*|barrett|h[ae]+morrhoid\w*|abnormalit\w*|lesion\w*|finding\w*|ulcer\w*|dyed|lifted|mucosa\w*)\b",
                    al,
                ):
                    reasons.append("omit:abnormality_presence")

        elif qc == "finding_count":
            cnt = _parse_int(a_low)
            if cnt is not None and cnt > 0 and _RE_NO_FINDING.search(al):
                reasons.append(f"contradict:finding_count_{cnt}_vs_none")
            elif cnt == 0 and not has_pos_finding_in_row and _has_unnegated_match(
                al, re.compile(r"\b(?:one|two|three|four|five|single|[1-9])\s+(?:distinct\s+|separate\s+|abnormal\s+|pathological\s+)?findings?\b", re.I)
            ):
                reasons.append("contradict:finding_count_0_vs_positive")

        elif qc == "finding_presence":
            if a_low == "yes" and _RE_NO_FINDING.search(al):
                reasons.append("contradict:finding_presence_yes_vs_none")

        elif qc in {"polyp_count", "polyp_type", "polyp_size"}:
            is_pos = (_parse_int(a_low) or 0) > 0 if qc == "polyp_count" else (a_low not in NEGATIVE_TOKENS)
            if is_pos:
                if _RE_NO_POLYP.search(al):
                    reasons.append(f"contradict:{qc}_positive_vs_no_polyp")
                elif check_omissions and is_multi and qc == "polyp_size" and not _RE_SIZE_CUE.search(al):
                    reasons.append("omit:polyp_size")
            elif not has_pos_polyp_in_row:
                if qc == "polyp_type" and _has_unnegated_match(al, _RE_PARIS_POS):
                    reasons.append("contradict:polyp_type_none_vs_paris_claimed")

        elif qc in {"instrument_presence", "instrument_count", "instrument_location"}:
            is_pos = (_parse_int(a_low) or 0) > 0 if qc == "instrument_count" else (a_low not in NEGATIVE_TOKENS)
            if is_pos and _RE_NO_INSTR.search(al):
                reasons.append(f"contradict:{qc}_positive_vs_no_instrument")
            elif not is_pos and not has_pos_instr_in_row and _has_unnegated_match(
                al,
                re.compile(
                    r"\b(?:one|two|three|single|[1-9])\s+(?:surgical\s+|medical\s+)?instruments?\s+(?:is|are)\s+(?:visible|present)\b",
                    re.I,
                ),
            ):
                reasons.append(f"contradict:{qc}_negative_vs_instrument_claimed")

        elif qc in {"landmark_presence", "landmark_location"}:
            if a_low not in NEGATIVE_TOKENS and _RE_NO_LANDMARK.search(al):
                reasons.append(f"contradict:{qc}_positive_vs_no_landmark")

        elif qc in {"abnormality_color", "landmark_color"}:
            if check_omissions and is_multi and a_low not in NEGATIVE_TOKENS and not _RE_COLOR_WORD.search(al):
                reasons.append(f"omit:{qc}")

    # Deduplicate reasons while preserving order
    return list(dict.fromkeys(reasons))


def resynthesize_clean_answer(norm_pairs: list[dict[str, str]]) -> str:
    """Deterministic fallback naturalizer used only when contradiction_policy == 'resynthesize'."""
    clauses: list[str] = []
    for p in norm_pairs:
        qc, a = p["question_class"], p["a"]
        al = a.lower()
        if qc == "procedure_type":
            clauses.append(f"the image is from a {a} procedure")
        elif qc == "box_artifact_presence":
            clauses.append("a green/black box artifact is present" if al == "yes" else "no green/black box artifact is present")
        elif qc == "text_presence":
            clauses.append("text is visible" if al == "yes" else "no text is visible")
        elif qc == "polyp_removal_status":
            if al == "yes":
                clauses.append("all polyps have been removed")
            elif al == "no":
                clauses.append("polyps remain present")
            else:
                clauses.append("polyp removal is not relevant")
        elif qc in {"abnormality_presence", "abnormality_type"}:
            clauses.append("no abnormalities are present" if al in NEGATIVE_TOKENS else f"abnormality detected: {a}")
        elif qc == "abnormality_location":
            clauses.append("no abnormality location applies" if al in NEGATIVE_TOKENS else f"abnormality is located at {a}")
        elif qc == "abnormality_color":
            clauses.append("abnormality color is not relevant" if al in NEGATIVE_TOKENS else f"abnormality colors include {a}")
        elif qc == "polyp_type":
            clauses.append("no polyp is present" if al in NEGATIVE_TOKENS else f"polyp type is {a}")
        elif qc == "polyp_size":
            clauses.append("no polyp is present" if al in NEGATIVE_TOKENS else f"polyp size is {a}")
        elif qc == "polyp_count":
            clauses.append("no polyps are visible" if al in {"0", "none", ""} else f"{a} polyp(s) are visible")
        elif qc == "instrument_presence":
            clauses.append("no instruments are visible" if al in NEGATIVE_TOKENS else f"instrument visible: {a}")
        elif qc == "instrument_count":
            clauses.append("no instruments are visible" if al in {"0", "none", ""} else f"{a} instrument(s) are visible")
        elif qc == "instrument_location":
            clauses.append("no instruments are visible" if al in NEGATIVE_TOKENS else f"instrument is located at {a}")
        elif qc == "landmark_presence":
            clauses.append("no anatomical landmarks are visible" if al in NEGATIVE_TOKENS else f"anatomical landmark visible: {a}")
        elif qc == "landmark_location":
            clauses.append("no anatomical landmarks are visible" if al in NEGATIVE_TOKENS else f"anatomical landmark is located at {a}")
        elif qc == "landmark_color":
            clauses.append("landmark color is not relevant" if al in NEGATIVE_TOKENS else f"landmark colors include {a}")
        elif qc == "finding_count":
            clauses.append("no findings are present" if al in {"0", "none", ""} else f"{a} finding(s) are present")
        elif qc == "finding_presence":
            clauses.append("findings are present" if al == "yes" else "no findings are present")
        else:
            clauses.append(f"{qc}: {a}")
    if not clauses:
        return ""
    sent = "; ".join(clauses)
    return sent[0].upper() + sent[1:] + "."


def infer_primary_class(pairs: list[dict[str, str]]) -> str:
    """Derive a single clinical primary_class per image for stratified Group splitting."""
    abn_vals = [
        p["a"].lower()
        for p in pairs
        if p["question_class"] in {"abnormality_presence", "abnormality_type"} and p["a"].lower() not in NEGATIVE_TOKENS
    ]
    joined_abn = " ".join(abn_vals)
    has_polyp = (
        "polyp" in joined_abn
        or any(p["question_class"] == "polyp_count" and (_parse_int(p["a"]) or 0) > 0 for p in pairs)
        or any(p["question_class"] in {"polyp_type", "polyp_size"} and p["a"].lower() not in NEGATIVE_TOKENS for p in pairs)
    )
    if has_polyp:
        return "polyp"
    if "ulcerative" in joined_abn or "colitis" in joined_abn:
        return "ulcerative_colitis"
    if "oesophag" in joined_abn or "esophag" in joined_abn:
        return "oesophagitis"
    if "barrett" in joined_abn:
        return "barrett"
    if "hemorrh" in joined_abn or "haemorrh" in joined_abn:
        return "hemorrhoids"
    if abn_vals or any(p["question_class"] == "finding_count" and (_parse_int(p["a"]) or 0) > 0 for p in pairs):
        return "other_abnormality"
    if any(
        (p["question_class"] == "instrument_count" and (_parse_int(p["a"]) or 0) > 0)
        or (p["question_class"] in {"instrument_presence", "instrument_location"} and p["a"].lower() not in NEGATIVE_TOKENS)
        for p in pairs
    ):
        return "instrument"
    if any(p["question_class"] in {"landmark_presence", "landmark_location"} and p["a"].lower() not in NEGATIVE_TOKENS for p in pairs):
        return "normal_landmark"
    return "normal_other"


def build_image_context_gt(
    df_by_split: dict[str, pd.DataFrame],
    split_manifest: pd.DataFrame | None = None,
    host_qa_df: pd.DataFrame | None = None,
    cfg_clean: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Aggregate normalized atomic (q, a) pairs into EXACTLY 1 unique row per img_id (5-dim GT + observed flags).

    Binary columns (`has_polyp`, `has_abnormality`, `has_landmark`, `has_instrument`) use:
      1 = observed present, 0 = observed absent, -1 = unobserved (never asked for this image).
    """
    img_primary_split: dict[str, str] = {}
    official_test_ids: set[str] = set()

    if split_manifest is not None and not split_manifest.empty:
        for row in split_manifest.to_dict(orient="records"):
            iid = str(row["img_id"])
            img_primary_split[iid] = str(row["split"])
            if bool(row.get("in_official_test", row["split"] in {"test", "test_disjoint"})):
                official_test_ids.add(iid)
    else:
        if "test" in df_by_split:
            official_test_ids = set(df_by_split["test"]["img_id"].astype(str))
        for sp_name in ("train_sub", "val_sub", "test_disjoint", "test"):
            if sp_name not in df_by_split:
                continue
            for iid in df_by_split[sp_name]["img_id"].astype(str).unique():
                img_primary_split.setdefault(iid, sp_name)

    img_pairs: dict[str, list[dict[str, str]]] = defaultdict(list)
    for sp_name, df in df_by_split.items():
        if sp_name == "test" and "test_disjoint" in df_by_split:
            continue
        for img_id, orig_json in zip(df["img_id"].astype(str), df["original_clean_json"]):
            if img_primary_split.get(img_id) == sp_name:
                img_pairs[img_id].extend(json.loads(orig_json))

    if "test" in df_by_split:
        for img_id, orig_json in zip(df_by_split["test"]["img_id"].astype(str), df_by_split["test"]["original_clean_json"]):
            if img_id not in img_pairs:
                img_pairs[img_id].extend(json.loads(orig_json))

    if host_qa_df is not None and not host_qa_df.empty:
        cfg_c = cfg_clean or {}
        q_typos = cfg_c.get("question_typos", DEFAULT_QUESTION_TYPOS)
        a_typos = cfg_c.get("answer_typos", DEFAULT_ANSWER_TYPOS)
        paris_map = cfg_c.get("paris_canonical", DEFAULT_PARIS_CANONICAL)
        lt5 = cfg_c.get("size_lt5_canonical", "<5mm")
        for img_id, q, a in zip(host_qa_df["img_id"].astype(str), host_qa_df["question"], host_qa_df["answer"]):
            if img_id not in img_primary_split:
                continue
            q_str, a_str = str(q or "").strip(), str(a or "").strip()
            if not q_str or not a_str:
                continue
            qc = infer_class_from_question(q_str)
            if qc == "unknown":
                continue
            img_pairs[img_id].append(
                normalize_atomic_pair(
                    q_str, a_str, qc,
                    question_typos=q_typos,
                    answer_typos=a_typos,
                    paris_map=paris_map,
                    lt5_canon=lt5,
                )
            )

    records: list[dict[str, Any]] = []
    for img_id in sorted(img_primary_split.keys()):
        pairs = img_pairs.get(img_id, [])
        has_polyp = has_abnorm = has_landmark = has_instr = 0
        polyp_obs = abnorm_obs = landmark_obs = instr_obs = False
        proc_votes: Counter[str] = Counter()
        obs_classes: set[str] = set()

        for p in pairs:
            qc = p["question_class"]
            al = p["a"].lower().strip()
            obs_classes.add(qc)

            if qc in {"polyp_type", "polyp_size"}:
                polyp_obs = True
                if al not in NEGATIVE_TOKENS:
                    has_polyp = 1
            elif qc == "polyp_count":
                polyp_obs = True
                if (_parse_int(al) or 0) > 0:
                    has_polyp = 1
            elif qc == "polyp_removal_status":
                polyp_obs = True
                if al == "no":
                    # "Have all polyps been removed? -> no" confirms polyp tissue remains
                    has_polyp = 1
            elif qc in {"abnormality_presence", "abnormality_type"}:
                abnorm_obs = True
                polyp_obs = True
                if al not in NEGATIVE_TOKENS:
                    has_abnorm = 1
                    if "polyp" in al:
                        has_polyp = 1
            elif qc in {"abnormality_location", "abnormality_color"}:
                abnorm_obs = True
                if al not in NEGATIVE_TOKENS:
                    has_abnorm = 1
            elif qc == "finding_presence":
                abnorm_obs = True
                polyp_obs = True
                if al == "yes":
                    has_abnorm = 1
            elif qc == "finding_count":
                abnorm_obs = True
                polyp_obs = True
                if (_parse_int(al) or 0) > 0:
                    has_abnorm = 1
            elif qc in {"landmark_presence", "landmark_location", "landmark_color"}:
                landmark_obs = True
                if al not in NEGATIVE_TOKENS:
                    has_landmark = 1
            elif qc in {"instrument_presence", "instrument_location"}:
                instr_obs = True
                if al not in NEGATIVE_TOKENS:
                    has_instr = 1
            elif qc == "instrument_count":
                instr_obs = True
                if (_parse_int(al) or 0) > 0:
                    has_instr = 1
            elif qc == "procedure_type":
                if "colon" in al:
                    proc_votes["colonoscopy"] += 1
                elif "gastro" in al:
                    proc_votes["gastroscopy"] += 1

        if has_polyp == 1:
            has_abnorm = 1
            abnorm_obs = True

        procedure_type = proc_votes.most_common(1)[0][0] if proc_votes else "unknown"
        records.append(
            {
                "img_id": img_id,
                "split": img_primary_split[img_id],
                "in_official_test": img_id in official_test_ids,
                "has_polyp": has_polyp if polyp_obs else -1,
                "has_abnormality": has_abnorm if abnorm_obs else -1,
                "has_landmark": has_landmark if landmark_obs else -1,
                "has_instrument": has_instr if instr_obs else -1,
                "procedure_type": procedure_type,
                "primary_class": infer_primary_class(pairs),
                "n_atomic_pairs": len(pairs),
                "observed_classes": sorted(obs_classes),
            }
        )

    out_df = pd.DataFrame(records)
    assert len(out_df) == out_df["img_id"].nunique(), "image_context_gt must have exactly 1 row per img_id!"
    return out_df


def extract_atomic_canonical_df(df: pd.DataFrame, canonical_tag: str) -> pd.DataFrame:
    """Extract deduplicated [MODE: CANONICAL] atomic (img_id, q, a) pairs, merging multi-value answers."""
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for img_id, orig_json in zip(df["img_id"], df["original_clean_json"]):
        for p in json.loads(orig_json):
            q, a = p["q"], p["a"]
            if not q or not a:
                continue
            key = (img_id, q.lower())
            if key not in grouped:
                grouped[key] = {
                    "img_id": img_id,
                    "question": q,
                    "question_class": p["question_class"],
                    "answers": [],
                    "seen_lower": set(),
                }
            for tok in [t.strip() for t in a.split(";") if t.strip()]:
                if tok.lower() not in grouped[key]["seen_lower"]:
                    grouped[key]["seen_lower"].add(tok.lower())
                    grouped[key]["answers"].append(tok)

    rows: list[dict[str, Any]] = []
    for entry in grouped.values():
        ans_list = entry["answers"]
        pos = [x for x in ans_list if x.lower() not in NEGATIVE_TOKENS]
        final_ans = "; ".join(pos if pos else ans_list)
        rows.append(
            {
                "img_id": entry["img_id"],
                "complexity": 1,
                "question": entry["question"],
                "answer": final_ans,
                "question_class": [entry["question_class"]],
                "mode": "CANONICAL",
                "prompt_tag": canonical_tag,
            }
        )
    return pd.DataFrame(rows)


def build_eval_subset(val_df: pd.DataFrame, per_complexity: int = 100, seed: int = 42) -> pd.DataFrame:
    """Build fixed stratified eval_subset_300 (100 C1 + 100 C2 + 100 C3) from val_sub."""
    parts: list[pd.DataFrame] = []
    for comp in (1, 2, 3):
        sub = val_df[val_df["complexity"] == comp].copy()
        if sub.empty:
            continue
        sub["_primary_qc"] = sub["question_class"].apply(lambda xs: xs[0] if len(xs) > 0 else "unknown")
        n_take = min(per_complexity, len(sub))
        grouped = sub.groupby("_primary_qc", group_keys=False)
        picked_idx: list[Any] = []
        for _, grp in grouped:
            picked_idx.append(grp.sample(n=1, random_state=seed).index[0])
        if len(picked_idx) > n_take:
            picked_idx = list(sub.loc[picked_idx].sample(n=n_take, random_state=seed).index)
        elif len(picked_idx) < n_take:
            rem = sub.drop(index=picked_idx)
            extra = rem.sample(n=n_take - len(picked_idx), random_state=seed).index.tolist()
            picked_idx.extend(extra)
        parts.append(sub.loc[picked_idx].drop(columns=["_primary_qc"]))
    if not parts:
        return val_df.head(0).copy()
    return pd.concat(parts, ignore_index=True)


def process_split(
    df: pd.DataFrame,
    split_name: str,
    cfg: dict[str, Any],
    typo_stats: Counter[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalize original pairs and run consistency audit (never mutates answers here)."""
    cfg_clean = cfg["cleaning"]
    natural_tag = cfg["modes"]["natural_tag"]
    check_omissions = bool(cfg_clean.get("check_omissions", True))

    out_rows: list[dict[str, Any]] = []
    flagged_rows: list[dict[str, Any]] = []

    for row in df.to_dict(orient="records"):
        norm_pairs = align_and_normalize_original(row.get("original"), row.get("question_class"), cfg_clean, typo_stats)
        q_classes = [p["question_class"] for p in norm_pairs] if norm_pairs else parse_question_classes(row.get("question_class"))
        reasons = check_row_consistency(norm_pairs, str(row.get("answer", "")), check_omissions=check_omissions)
        is_consistent = len(reasons) == 0

        rec = {
            "img_id": str(row["img_id"]),
            "complexity": int(row["complexity"]),
            "question": str(row["question"]).strip(),
            "answer": str(row["answer"]).strip(),
            "original_clean_json": json.dumps(norm_pairs, ensure_ascii=False),
            "question_class": q_classes,
            "mode": "NATURAL",
            "prompt_tag": natural_tag,
            "is_consistent": is_consistent,
            "contradiction_reasons": reasons,
            "was_resynthesized": False,
        }

        if not is_consistent:
            flagged_rows.append({"split": split_name, **rec})
        out_rows.append(rec)

    return pd.DataFrame(out_rows), pd.DataFrame(flagged_rows)


def run_clean_and_context(cfg: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    """Execute Steps 0.3 & 0.4 end-to-end on the audited raw split tables."""
    proc_dir = work_dir / cfg["paths"]["processed_dir"]
    raw_train = pd.read_parquet(proc_dir / "raw_train_sub.parquet")
    raw_val = pd.read_parquet(proc_dir / "raw_val_sub.parquet")
    raw_test = pd.read_parquet(proc_dir / "raw_test.parquet")

    typo_stats: Counter[str] = Counter()

    train_all_norm, flag_train = process_split(raw_train, "train_sub", cfg, typo_stats)
    policy = cfg["cleaning"].get("contradiction_policy", "drop")
    if policy == "drop":
        clean_train = train_all_norm[train_all_norm["is_consistent"]].reset_index(drop=True)
    elif policy == "resynthesize":
        clean_train = train_all_norm.copy()
        bad_mask = ~clean_train["is_consistent"]
        clean_train.loc[bad_mask, "answer"] = clean_train.loc[bad_mask, "original_clean_json"].apply(
            lambda s: resynthesize_clean_answer(json.loads(s))
        )
        clean_train.loc[bad_mask, "was_resynthesized"] = True
    else:
        raise ValueError(f"Unsupported contradiction_policy: {policy!r} (expected 'drop' or 'resynthesize')")

    val_df, flag_val = process_split(raw_val, "val_sub", cfg, typo_stats)
    test_df, flag_test = process_split(raw_test, "test", cfg, typo_stats)

    clean_train.to_parquet(proc_dir / "clean_train.parquet", index=False)
    val_df.to_parquet(proc_dir / "val.parquet", index=False)
    test_df.to_parquet(proc_dir / "test.parquet", index=False)

    split_frames: dict[str, pd.DataFrame] = {"train_sub": train_all_norm, "val_sub": val_df, "test": test_df}
    disjoint_raw_path = proc_dir / "raw_test_disjoint.parquet"
    if disjoint_raw_path.exists():
        raw_disjoint = pd.read_parquet(disjoint_raw_path)
        disjoint_df, _ = process_split(raw_disjoint, "test_disjoint", cfg, Counter())
        disjoint_df.to_parquet(proc_dir / "test_disjoint.parquet", index=False)
        split_frames["test_disjoint"] = disjoint_df

    flagged_all = pd.concat([flag_train, flag_val, flag_test], ignore_index=True)
    flagged_all.to_parquet(proc_dir / "flagged_contradictions.parquet", index=False)

    canonical_tag = cfg["modes"]["canonical_tag"]
    atomic_train = extract_atomic_canonical_df(train_all_norm, canonical_tag)
    atomic_val = extract_atomic_canonical_df(val_df, canonical_tag)
    atomic_train.to_parquet(proc_dir / "atomic_train.parquet", index=False)
    atomic_val.to_parquet(proc_dir / "atomic_val.parquet", index=False)

    manifest_path = proc_dir / "split_manifest.parquet"
    split_manifest = pd.read_parquet(manifest_path) if manifest_path.exists() else None
    host_qa_path = proc_dir / "host_qa.parquet"
    host_qa_df = pd.read_parquet(host_qa_path) if host_qa_path.exists() else None

    ctx_gt = build_image_context_gt(
        split_frames,
        split_manifest=split_manifest,
        host_qa_df=host_qa_df,
        cfg_clean=cfg.get("cleaning"),
    )
    ctx_gt.to_parquet(proc_dir / "image_context_gt.parquet", index=False)

    eval_300 = build_eval_subset(
        val_df,
        per_complexity=int(cfg["split"].get("eval_subset_per_complexity", 100)),
        seed=int(cfg["split"]["seed"]),
    )
    eval_300.to_parquet(proc_dir / "eval_subset_300.parquet", index=False)

    qc_counts: dict[str, Counter[str]] = {"train_sub": Counter(), "val_sub": Counter(), "test": Counter()}
    for name, frame in [("train_sub", clean_train), ("val_sub", val_df), ("test", test_df)]:
        for qcs in frame["question_class"]:
            qc_counts[name].update(qcs)
    all_classes = sorted(set(qc_counts["train_sub"]) | set(qc_counts["val_sub"]) | set(qc_counts["test"]))
    qc_inventory = {
        "num_classes": len(all_classes),
        "classes": all_classes,
        "id2label": {str(i): c for i, c in enumerate(all_classes)},
        "label2id": {c: i for i, c in enumerate(all_classes)},
        "counts": {k: dict(sorted(v.items())) for k, v in qc_counts.items()},
    }
    (proc_dir / "question_classes.json").write_text(json.dumps(qc_inventory, indent=2), encoding="utf-8")

    tr_ctx = ctx_gt[ctx_gt["split"] == "train_sub"]
    bin_cols = ["has_polyp", "has_abnormality", "has_landmark", "has_instrument"]
    pos_rates_train, unobs_counts_train = {}, {}
    if len(tr_ctx):
        for col in bin_cols:
            obs = tr_ctx[tr_ctx[col] >= 0][col]
            pos_rates_train[col] = round(float(obs.mean()), 4) if len(obs) else 0.0
            unobs_counts_train[col] = int((tr_ctx[col] == -1).sum())

    reason_counts = Counter(r for rs in flagged_all.get("contradiction_reasons", []) for r in rs)
    report = {
        "policy": cfg["cleaning"]["contradiction_policy"],
        "rows": {
            "raw_train_sub": len(raw_train),
            "clean_train": len(clean_train),
            "train_flagged": len(flag_train),
            "train_flag_rate_pct": round(100.0 * len(flag_train) / max(1, len(raw_train)), 2),
            "val": len(val_df),
            "val_flagged": len(flag_val),
            "val_flag_rate_pct": round(100.0 * len(flag_val) / max(1, len(raw_val)), 2),
            "test_untouched": len(test_df),
            "test_flagged_audit_only": len(flag_test),
            "test_flag_rate_pct": round(100.0 * len(flag_test) / max(1, len(raw_test)), 2),
            "atomic_train": len(atomic_train),
            "atomic_val": len(atomic_val),
            "eval_subset_300": len(eval_300),
        },
        "context_gt": {
            "total_unique_images": len(ctx_gt),
            "enriched_with_host_qa": host_qa_df is not None and not host_qa_df.empty,
            "by_split": ctx_gt.groupby("split").size().to_dict(),
            "in_official_test_count": int(ctx_gt["in_official_test"].sum()),
            "positive_rates_train_observed": pos_rates_train,
            "unobserved_counts_train": unobs_counts_train,
            "procedure_dist_train": tr_ctx["procedure_type"].value_counts().to_dict() if len(tr_ctx) else {},
        },
        "num_question_classes": len(all_classes),
        "question_classes": all_classes,
        "typo_fixes": dict(typo_stats.most_common(30)),
        "top_contradiction_reasons": dict(reason_counts.most_common(25)),
    }
    (proc_dir / "audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0 Steps 0.3-0.4: Clean, Audit, Context GT & Dual-Mode Export")
    parser.add_argument("--config", type=Path, default=Path("configs/data_config.yaml"))
    parser.add_argument("--work-dir", type=Path, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    work_dir = args.work_dir or Path(cfg["paths"]["work_dir"])
    report = run_clean_and_context(cfg, work_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
