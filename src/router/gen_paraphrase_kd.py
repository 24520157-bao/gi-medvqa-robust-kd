"""Phase 1 (Step 1.1): Offline Teacher Hard-Negative Paraphrase Generation & Soft Class Logits.

Reads Phase 0 processed artifacts (`clean_train.parquet`, `atomic_train.parquet`, `val.parquet`,
`question_classes.json`) and produces:
- `adversarial_routing_test.parquet`: Strictly held-out adversarial test set (~480 samples)
  covering every v7 failure mode (`after/before/during the procedure` branch-ordering traps,
  non-polyp `abnormality_location`, `landmark_presence/location/color`, `finding_*`, and
  reordered Complexity 2/3 multi-aspect questions) with 0% overlap against training data.
- `hard_neg_paraphrases.parquet`: ~5,000 Teacher LLM hard-negative paraphrases targeting all
  v7 lexical traps & multi-aspect reorderings.
- `router_train_kd.parquet`: Unified deduplicated, class-balanced training table combining
  Kvasir-VQA-x1 train_sub + canonical atomic templates + hard-negative paraphrases +
  GT-verified Teacher soft probability vectors p_T(c | Q).
- `router_kd_data_report.json`: Full audit statistics for paper reporting.

Supports 3 Teacher backends via `configs/router_kd.yaml`:
- `hf_local` (default): Free local 4-bit NF4 Teacher LLM on Kaggle T4 (Qwen2.5-7B/14B-Instruct)
  with batched JSON paraphrase generation + KV-cache-accelerated Yes/No logit probing.
- `openai_compat`: Any OpenAI-compatible HTTP API (OpenRouter, Gemini, Groq, vLLM, etc.).
- `template_only`: Deterministic clinical hard-negative generator (instant, CPU-only, for CI/tests).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yaml
from tqdm import tqdm

from src.router.model import CLASS_DESCRIPTIONS

# ---------------------------------------------------------------------------
# Normalization & Helper Utilities
# ---------------------------------------------------------------------------

_RE_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_RE_PROCEDURE_WORD = re.compile(r"\b(?:procedure|procedures|procedural)\b", re.I)
_RE_PROC_TYPE_LEAK = re.compile(
    r"\b(?:colonoscop\w*|gastroscop\w*|upper\s+gi|lower\s+gi|egd|type\s+of\s+procedure|which\s+procedure|what\s+procedure)\b",
    re.I,
)
_RE_POLYP_WORD = re.compile(r"\bpolyps?\b", re.I)
_RE_HARD_CUE = re.compile(
    r"\b(?:procedure|landmark|z-?line|pylorus|cecum|retroflex|where|location|position|removed|residual|"
    r"colitis|oesophag|esophag|barrett|hemorrh|haemorrh|finding|box|art[ei]fact|text|color|colour)\b",
    re.I,
)


def normalize_question_key(q: str) -> str:
    """Canonical lowercase alphanumeric key for strict deduplication & train/test leakage checks."""
    return _RE_NON_ALNUM.sub(" ", str(q).lower()).strip()


def normalize_class_list(raw_qc: Any, allowed: set[str] | None = None) -> list[str]:
    """Convert parquet list/ndarray/str `question_class` column into a sorted deduplicated list."""
    if raw_qc is None:
        return []
    if hasattr(raw_qc, "tolist"):
        raw_qc = raw_qc.tolist()
    if isinstance(raw_qc, str):
        text = raw_qc.strip()
        if text.startswith("["):
            try:
                raw_qc = json.loads(text)
            except json.JSONDecodeError:
                raw_qc = [x.strip() for x in re.split(r"[;,]", text) if x.strip()]
        else:
            raw_qc = [x.strip() for x in re.split(r"[;,]", text) if x.strip()]
    if not isinstance(raw_qc, (list, tuple)):
        raw_qc = [str(raw_qc)]
    cleaned = []
    seen: set[str] = set()
    for item in raw_qc:
        lbl = str(item).strip()
        if not lbl:
            continue
        if allowed is not None and lbl not in allowed:
            continue
        if lbl not in seen:
            seen.add(lbl)
            cleaned.append(lbl)
    return sorted(cleaned)


def apply_gt_verified_blending(
    raw_probs: np.ndarray,
    gt_multihot: np.ndarray,
    protective_eps: float = 0.15,
    clip_eps: float = 0.01,
) -> tuple[np.ndarray, dict[str, Any]]:
    """GT-Verified Soft Target Filtering (mirrors Phase 2.2 protective blending).

    For every (sample, class):
    - If Teacher agrees with ground-truth polarity -> keep rich soft probability (clipped).
    - If Teacher disagrees (hallucination / class flip) -> blend (1 - eps) * y_gt + eps * p_raw
      so Student never learns a wrong class flip while retaining calibrated difficulty signal.
    """
    raw = np.asarray(raw_probs, dtype=np.float32)
    gt = np.asarray(gt_multihot, dtype=np.float32)
    if raw.shape != gt.shape:
        raise ValueError(f"Shape mismatch between raw_probs {raw.shape} and gt_multihot {gt.shape}")

    agrees = (raw >= 0.5) == (gt >= 0.5)
    blended = np.where(agrees, raw, (1.0 - protective_eps) * gt + protective_eps * raw)
    blended = np.clip(blended, clip_eps, 1.0 - clip_eps).astype(np.float32)

    total_cells = int(gt.size)
    n_agree = int(agrees.sum())
    pos_mask = gt >= 0.5
    pos_agree = int(agrees[pos_mask].sum()) if pos_mask.any() else 0
    pos_total = int(pos_mask.sum())

    stats = {
        "total_cells": total_cells,
        "overall_agreement_rate": round(n_agree / max(1, total_cells), 4),
        "overall_flip_rate": round(1.0 - n_agree / max(1, total_cells), 4),
        "positive_recall_agreement": round(pos_agree / max(1, pos_total), 4),
        "per_class_flip_rate": [
            round(float(1.0 - agrees[:, c].mean()), 4) for c in range(gt.shape[1])
        ]
        if gt.ndim == 2 and gt.shape[0] > 0
        else [],
    }
    return blended, stats


def parse_json_question_list(raw_text: str) -> list[str]:
    """Robustly extract a list of question strings from Teacher LLM output."""
    text = raw_text.strip()
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)

    # 1. Try direct JSON or first [...] substring
    candidates = [text]
    m = re.search(r"\[[\s\S]*\]", text)
    if m:
        candidates.append(m.group(0))

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                for key in ("questions", "paraphrases", "items", "data"):
                    if isinstance(obj.get(key), list):
                        obj = obj[key]
                        break
            if isinstance(obj, list):
                out = [str(x).strip() for x in obj if isinstance(x, str) and str(x).strip()]
                if out:
                    return out
        except json.JSONDecodeError:
            pass

    # 2. Fallback: extract quoted lines or numbered list lines
    lines: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s in {"[", "]", "{", "}"}:
            continue
        s = re.sub(r"^\d+[.)]\s*", "", s)
        s = re.sub(r"^[-*]\s*", "", s)
        s = s.strip().strip(",").strip().strip('"').strip("'").strip()
        if len(s) >= 12 and ("?" in s or len(s.split()) >= 4):
            lines.append(s)
    return lines


def validate_generated_paraphrase(
    question: str,
    target_classes: list[str],
    trap_category: str,
    expect_procedure_trap: bool = False,
) -> bool:
    """Filter out malformed or label-corrupted Teacher LLM paraphrases before training."""
    q = re.sub(r"\s+", " ", question.strip())
    if len(q) < 12 or len(q) > 320:
        return False
    # Reject meta-commentary or non-ASCII garble
    if any(tok in q.lower() for tok in ["here are", "paraphrase", "json", "question_class", "aspect:"]):
        return False
    if sum(1 for ch in q if ord(ch) > 127) > 3:
        return False

    if expect_procedure_trap and "procedure_type" not in target_classes:
        # Must genuinely test the temporal 'procedure' trap without leaking a procedure_type question
        if not _RE_PROCEDURE_WORD.search(q):
            return False
        if _RE_PROC_TYPE_LEAK.search(q):
            return False

    if trap_category == "non_polyp_abnormality_trap" and not any(c.startswith("polyp_") for c in target_classes):
        if _RE_POLYP_WORD.search(q):
            return False

    return True


# ---------------------------------------------------------------------------
# Held-Out Adversarial Routing Test Set (DISJOINT Phrasing Bank from Train!)
# ---------------------------------------------------------------------------

def build_adversarial_routing_test_set(
    classes: list[str],
    forbidden_keys: set[str] | None = None,
    seed: int = 9999,
    size_target: int = 480,
) -> pd.DataFrame:
    """Build a strictly held-out Adversarial Routing Test Set targeting all v7 failure modes.

    Uses a dedicated phrasing bank that is NEVER shared with the training seed templates,
    and asserts 0% normalized overlap with `forbidden_keys` (e.g. train_sub).
    """
    allowed = set(classes)
    forbidden = set(forbidden_keys or set())
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    def _add(
        question: str,
        q_classes: list[str],
        trap_category: str,
        is_procedure_trap: bool = False,
    ) -> bool:
        valid_cls = sorted({c for c in q_classes if c in allowed})
        if not valid_cls:
            return False
        q_clean = re.sub(r"\s+", " ", question.strip())
        key = normalize_question_key(q_clean)
        if not key or key in seen_keys or key in forbidden:
            return False
        seen_keys.add(key)
        comp = min(3, len(valid_cls))
        records.append(
            {
                "question": q_clean,
                "question_class": valid_cls,
                "complexity": comp,
                "trap_category": trap_category,
                "is_procedure_trap": bool(is_procedure_trap and "procedure_type" not in valid_cls),
            }
        )
        return True

    # 1. Temporal-preposition "procedure" traps (the exact ~8-12% branch-ordering bug in paper275.pdf)
    proc_time_phrases = [
        "after the procedure",
        "following the procedure",
        "at the end of the procedure",
        "once the procedure concluded",
        "post-procedure",
        "during the procedure",
        "throughout the procedure",
        "mid-procedure",
        "prior to finishing the procedure",
        "before concluding the procedure",
    ]
    polyp_rem_stems = [
        "Is there remaining polyp tissue {t}?",
        "Does residual polyp tissue persist {t}?",
        "Have all polyps been completely excised {t}?",
        "Were all visible polyps successfully cleared {t}?",
        "Can you confirm whether every polyp was resected {t}?",
        "Are any unremoved polyps still evident {t}?",
    ]
    for stem in polyp_rem_stems:
        for tp in proc_time_phrases:
            _add(stem.format(t=tp), ["polyp_removal_status"], "temporal_procedure_trap", is_procedure_trap=True)

    # Other classes wrapped in "during/after/before the procedure" traps
    other_proc_traps: list[tuple[str, str]] = [
        ("Which medical devices appear in the frame {t}?", "instrument_presence"),
        ("Can any surgical tools be spotted {t}?", "instrument_presence"),
        ("How many endoscopic instruments are visible {t}?", "instrument_count"),
        ("Count the devices shown in the lumen {t}.", "instrument_count"),
        ("Where is the surgical device positioned {t}?", "instrument_location"),
        ("How many polyps remain detectable {t}?", "polyp_count"),
        ("Estimate the diameter of the polyp observed {t}.", "polyp_size"),
        ("Specify the Paris morphology of the polyp seen {t}.", "polyp_type"),
        ("What pathological lesions are visible {t}?", "abnormality_presence"),
        ("In which screen region does the mucosal abnormality appear {t}?", "abnormality_location"),
        ("What coloration characterizes the lesion captured {t}?", "abnormality_color"),
        ("Are any normal GI anatomical landmarks displayed {t}?", "landmark_presence"),
        ("Where does the anatomical landmark sit in the frame {t}?", "landmark_location"),
        ("Is any on-screen textual metadata shown {t}?", "text_presence"),
        ("Does a green or black corner box overlay appear {t}?", "box_artifact_presence"),
        ("How many clinical findings were captured {t}?", "finding_count"),
        ("Are any findings present in this snapshot {t}?", "finding_presence"),
    ]
    for stem, cls_name in other_proc_traps:
        for tp in rng.sample(proc_time_phrases, k=3):
            _add(stem.format(t=tp), [cls_name], "temporal_procedure_trap", is_procedure_trap=True)

    # Positive procedure_type paraphrases WITHOUT the word "procedure" (prevents shortcut suppression!)
    pos_proc_questions = [
        "Was this frame captured via colonoscopy or gastroscopy?",
        "Does this view belong to an upper GI or lower GI endoscopic exam?",
        "Identify the endoscopic modality used to acquire this image.",
        "Is this an EGD or a lower gastrointestinal scope recording?",
        "From which type of GI endoscopy exam does this image originate?",
        "Specify whether this examination is a gastroscopy or a colonoscopy.",
        "Which GI tract endoscopic investigation produced this snapshot?",
        "Is the clinician performing an upper or lower digestive tract scope here?",
        "Classify the endoscopic study modality shown in this frame.",
        "Was this footage obtained during an upper GI scope or a colon exam?",
        "Determine if this capture comes from an esophagogastroduodenoscopy or colonoscopy.",
        "Which diagnostic scope examination generated this picture?",
        "Does this image depict a gastric/esophageal exam or a colonic exam?",
        "Indicate the GI endoscopic modality depicted here.",
        "Tell whether this view is taken from a lower GI colonoscopy or upper GI gastroscopy.",
        "Which clinical scope modality applies to this frame?",
        "Is this an upper gastrointestinal endoscopy or a colonoscopy?",
        "Name the endoscopic exam category for this image.",
        "What category of endoscopic inspection yielded this image?",
        "Distinguish whether this snapshot comes from gastroscopy or colonoscopy.",
    ]
    for q in pos_proc_questions:
        _add(q, ["procedure_type"], "temporal_procedure_trap", is_procedure_trap=False)

    # 2. Non-polyp abnormality traps (directly testing abnormality_location=1.09 / 0.86 bug)
    non_polyp_entities = [
        "ulcerative colitis",
        "oesophagitis",
        "Barrett's esophagus",
        "hemorrhoids",
        "mucosal inflammation",
        "erythematous lesion",
        "ulcerated mucosa",
        "bleeding erosion",
    ]
    abn_loc_templates = [
        "In which quadrant of the frame is the {ent} situated?",
        "Pinpoint the image region displaying {ent}.",
        "Where within the visual field can the {ent} be found?",
        "Identify the spatial zone containing the {ent}.",
        "Which sector of this snapshot shows the {ent}?",
        "Locate the area affected by {ent} in this frame.",
    ]
    for ent in non_polyp_entities:
        for tmpl in rng.sample(abn_loc_templates, k=4):
            _add(tmpl.format(ent=ent), ["abnormality_location"], "non_polyp_abnormality_trap")

    abn_color_templates = [
        "What color tone does the {ent} exhibit?",
        "Describe the coloration of the {ent} shown here.",
        "Which hues are visible on the {ent}?",
    ]
    for ent in non_polyp_entities:
        for tmpl in rng.sample(abn_color_templates, k=2):
            _add(tmpl.format(ent=ent), ["abnormality_color"], "non_polyp_abnormality_trap")

    abn_pres_templates = [
        "Does this frame show evidence of {ent} or any other pathology?",
        "List all mucosal abnormalities such as {ent} visible here.",
        "Are signs of {ent} or other abnormal findings detected?",
    ]
    for ent in non_polyp_entities:
        for tmpl in rng.sample(abn_pres_templates, k=2):
            _add(tmpl.format(ent=ent), ["abnormality_presence"], "non_polyp_abnormality_trap")

    if "abnormality_type" in allowed:
        for q in [
            "What exact class of mucosal pathology is pictured?",
            "Specify the subtype of non-polyp abnormality evident in the view.",
            "Classify the abnormal lesion category seen in this frame.",
            "Which pathological condition category is demonstrated here?",
            "State the abnormality category observed on the mucosa.",
            "Identify the specific category of GI abnormality present.",
        ]:
            _add(q, ["abnormality_type"], "non_polyp_abnormality_trap")

    # 3. Landmark clinical traps (directly testing landmark_presence=0.00 bug)
    landmarks = [
        "Z-line",
        "squamocolumnar junction",
        "pylorus",
        "pyloric orifice",
        "cecum",
        "retroflex-rectum",
        "retroflex-stomach",
        "normal anatomical landmark",
    ]
    lm_pres_templates = [
        "Can the {lm} be recognized in this endoscopic frame?",
        "Is any normal structure like the {lm} visible here?",
        "Identify whether the {lm} is present in this snapshot.",
        "Does this capture reveal the {lm}?",
        "Check if the {lm} appears in this view.",
    ]
    for lm in landmarks:
        for tmpl in rng.sample(lm_pres_templates, k=4):
            _add(tmpl.format(lm=lm), ["landmark_presence"], "landmark_clinical_trap")

    lm_loc_templates = [
        "In which quadrant does the {lm} lie?",
        "Pinpoint the screen position of the {lm}.",
        "Where in the frame is the {lm} positioned?",
        "Indicate the spatial sector occupied by the {lm}.",
    ]
    for lm in landmarks:
        for tmpl in rng.sample(lm_loc_templates, k=3):
            _add(tmpl.format(lm=lm), ["landmark_location"], "landmark_clinical_trap")

    lm_col_templates = [
        "What coloration is exhibited by the {lm}?",
        "Describe the shade or color of the {lm}.",
        "Which colors are seen on the {lm}?",
    ]
    for lm in landmarks:
        for tmpl in rng.sample(lm_col_templates, k=2):
            _add(tmpl.format(lm=lm), ["landmark_color"], "landmark_clinical_trap")

    # 4. Finding & rare class paraphrases
    rare_single_examples: list[tuple[str, str]] = [
        ("Are any clinical findings observable in this capture?", "finding_presence"),
        ("Does this endoscopic snapshot contain at least one finding?", "finding_presence"),
        ("Is any clinically notable finding demonstrated here?", "finding_presence"),
        ("Confirm whether any findings exist in the view.", "finding_presence"),
        ("Can any endoscopic findings be detected in this picture?", "finding_presence"),
        ("What is the total count of clinical findings in this view?", "finding_count"),
        ("How many separate findings appear on screen?", "finding_count"),
        ("Tally the overall number of findings visible.", "finding_count"),
        ("Enumerate how many findings are depicted here.", "finding_count"),
        ("Give the total number of endoscopic findings present.", "finding_count"),
        ("Is a green or black corner scope-guide box overlaid on the frame?", "box_artifact_presence"),
        ("Does a black/green picture-in-picture artifact appear in the border?", "box_artifact_presence"),
        ("Can you see a green/black box-shaped overlay in this snapshot?", "box_artifact_presence"),
        ("Is there a rectangular green or black inset box visible?", "box_artifact_presence"),
        ("Are any patient details, timestamps, or textual overlays printed on screen?", "text_presence"),
        ("Does the frame contain overlaid alphanumeric text?", "text_presence"),
        ("Is any diagnostic label or screen text visible in the corners?", "text_presence"),
        ("Can printed text characters be spotted anywhere on the image?", "text_presence"),
        ("Name any surgical tools such as a snare, forceps, or clip seen here.", "instrument_presence"),
        ("Are endoscopic accessories or metal devices visible in the lumen?", "instrument_presence"),
        ("Which medical implements appear in this snapshot?", "instrument_presence"),
        ("Tally the number of surgical devices visible in the frame.", "instrument_count"),
        ("How many endoscopic tools are currently in view?", "instrument_count"),
        ("In which region of the image is the biopsy forceps or snare located?", "instrument_location"),
        ("Pinpoint the quadrant where the medical tool appears.", "instrument_location"),
        ("How many distinct polyps can be counted in this snapshot?", "polyp_count"),
        ("Give the total count of polyps observed in the lumen.", "polyp_count"),
        ("What diameter bracket best fits the visible polyp?", "polyp_size"),
        ("Estimate how large the polyp measures in millimeters.", "polyp_size"),
        ("Classify the polyp according to the Paris morphological system.", "polyp_type"),
        ("Is the visible polyp sessile, pedunculated, or flat elevated (Paris type)?", "polyp_type"),
    ]
    for q, cls_name in rare_single_examples:
        _add(q, [cls_name], "finding_and_rare_class_trap")

    # 5. Multi-aspect Complexity 2 & 3 with reversed/varied clause ordering
    clause_bank: dict[str, list[str]] = {
        "procedure_type": [
            "whether this capture is from colonoscopy or gastroscopy",
            "which endoscopic modality produced the image",
            "if this is an upper GI or lower GI scope view",
        ],
        "polyp_removal_status": [
            "whether all polyps have been excised after the procedure",
            "if any residual polyp remains following the procedure",
            "whether polyp clearance is complete post-procedure",
        ],
        "polyp_size": [
            "what millimeter size range the polyp falls into",
            "how large the visible polyp measures",
        ],
        "polyp_type": [
            "the Paris classification morphology of the polyp",
            "which polyp subtype is present",
        ],
        "polyp_count": [
            "how many polyps are detectable in the view",
            "the exact polyp count visible",
        ],
        "abnormality_presence": [
            "which mucosal abnormalities such as colitis or oesophagitis are present",
            "what pathological lesions appear in the lumen",
        ],
        "abnormality_location": [
            "in which quadrant the mucosal abnormality is situated",
            "where the inflamed lesion lies on screen",
        ],
        "abnormality_color": [
            "what hues characterize the abnormal tissue",
            "the coloration of the mucosal lesion",
        ],
        "landmark_presence": [
            "whether any anatomical landmark like the Z-line or pylorus is visible",
            "which normal GI landmarks can be recognized",
        ],
        "landmark_location": [
            "in which screen sector the anatomical landmark sits",
            "where the visible Z-line or cecum is positioned",
        ],
        "landmark_color": [
            "what color tone the anatomical landmark displays",
            "the hue of the normal landmark structure",
        ],
        "instrument_presence": [
            "which surgical tools such as a snare or clip appear",
            "whether any medical devices are visible during the procedure",
        ],
        "instrument_count": [
            "how many endoscopic instruments can be counted",
            "the total count of surgical devices shown",
        ],
        "instrument_location": [
            "which quadrant contains the medical instrument",
            "where the endoscopic tool is positioned",
        ],
        "text_presence": [
            "whether any overlaid screen text is visible",
            "if alphanumeric metadata text appears on the frame",
        ],
        "box_artifact_presence": [
            "whether a green or black corner box overlay is present",
            "if a box-shaped inset artifact appears in the corner",
        ],
        "finding_presence": [
            "whether any clinical findings exist in the capture",
            "if the frame contains any detectable finding",
        ],
        "finding_count": [
            "how many total clinical findings are displayed",
            "the overall count of visible findings",
        ],
    }
    if "abnormality_type" in allowed:
        clause_bank["abnormality_type"] = [
            "which specific category of mucosal abnormality is shown",
            "the subtype of pathological finding observed",
        ]

    # High-priority confusable pairs (C2) & triples (C3)
    c2_pairs = [
        ("polyp_removal_status", "procedure_type"),
        ("procedure_type", "polyp_removal_status"),
        ("abnormality_location", "landmark_presence"),
        ("landmark_presence", "abnormality_location"),
        ("polyp_type", "polyp_size"),
        ("polyp_size", "polyp_count"),
        ("instrument_presence", "instrument_location"),
        ("instrument_count", "instrument_location"),
        ("landmark_presence", "landmark_location"),
        ("landmark_location", "landmark_color"),
        ("abnormality_presence", "abnormality_location"),
        ("abnormality_location", "abnormality_color"),
        ("finding_presence", "finding_count"),
        ("text_presence", "box_artifact_presence"),
        ("polyp_removal_status", "instrument_presence"),
        ("polyp_removal_status", "finding_count"),
        ("abnormality_location", "text_presence"),
        ("landmark_presence", "procedure_type"),
        ("instrument_count", "box_artifact_presence"),
        ("polyp_count", "abnormality_color"),
        ("procedure_type", "abnormality_presence"),
        ("polyp_type", "polyp_removal_status"),
        ("finding_count", "landmark_presence"),
        ("instrument_presence", "abnormality_location"),
    ]
    c2_frames = [
        "Please determine {a}; additionally, specify {b}.",
        "First assess {a}, and also report {b}.",
        "Could you indicate {a} as well as {b}?",
        "For this frame, state {a} together with {b}.",
    ]
    for c1, c2 in c2_pairs:
        if c1 not in allowed or c2 not in allowed or c1 not in clause_bank or c2 not in clause_bank:
            continue
        for idx in range(3):
            cl_a = clause_bank[c1][idx % len(clause_bank[c1])]
            cl_b = clause_bank[c2][(idx + 1) % len(clause_bank[c2])]
            frame = c2_frames[(idx + hash((c1, c2))) % len(c2_frames)]
            q = frame.format(a=cl_a, b=cl_b)
            is_ptrap = bool(_RE_PROCEDURE_WORD.search(q) and "procedure_type" not in {c1, c2})
            _add(q, [c1, c2], "multi_aspect_reordered", is_procedure_trap=is_ptrap)

    c3_triples = [
        ("polyp_removal_status", "polyp_size", "procedure_type"),
        ("abnormality_location", "abnormality_color", "landmark_presence"),
        ("landmark_presence", "landmark_location", "landmark_color"),
        ("instrument_presence", "instrument_count", "instrument_location"),
        ("polyp_type", "polyp_size", "polyp_count"),
        ("finding_count", "box_artifact_presence", "text_presence"),
        ("polyp_removal_status", "instrument_presence", "abnormality_location"),
        ("procedure_type", "abnormality_presence", "finding_count"),
        ("landmark_presence", "text_presence", "box_artifact_presence"),
        ("polyp_size", "abnormality_color", "instrument_count"),
        ("abnormality_presence", "abnormality_location", "procedure_type"),
        ("polyp_type", "polyp_removal_status", "text_presence"),
        ("finding_presence", "landmark_location", "instrument_presence"),
        ("polyp_count", "polyp_size", "box_artifact_presence"),
        ("abnormality_color", "instrument_location", "procedure_type"),
        ("landmark_presence", "finding_count", "abnormality_location"),
        ("polyp_removal_status", "polyp_count", "landmark_presence"),
        ("procedure_type", "text_presence", "instrument_count"),
        ("abnormality_presence", "box_artifact_presence", "landmark_color"),
        ("polyp_type", "abnormality_location", "finding_presence"),
    ]
    c3_frames = [
        "In this view, clarify {a}, note {b}, and confirm {c}.",
        "Evaluate three aspects: {a}; {b}; and {c}.",
        "Report {a}, together with {b}, and finally state {c}.",
    ]
    for c1, c2, c3 in c3_triples:
        if not ({c1, c2, c3} <= allowed and {c1, c2, c3} <= set(clause_bank)):
            continue
        # Generate 3 distinct orderings per triple
        perms = [(c1, c2, c3), (c3, c1, c2), (c2, c3, c1)]
        for idx, (p1, p2, p3) in enumerate(perms):
            q = c3_frames[idx % len(c3_frames)].format(
                a=clause_bank[p1][idx % len(clause_bank[p1])],
                b=clause_bank[p2][(idx + 1) % len(clause_bank[p2])],
                c=clause_bank[p3][idx % len(clause_bank[p3])],
            )
            is_ptrap = bool(_RE_PROCEDURE_WORD.search(q) and "procedure_type" not in {p1, p2, p3})
            _add(q, [p1, p2, p3], "multi_aspect_reordered", is_procedure_trap=is_ptrap)

    df = pd.DataFrame(records)
    if len(df) > size_target:
        # Stratified subsample preserving all trap categories proportionally
        rng_np = np.random.default_rng(seed)
        parts = []
        cats = sorted(df["trap_category"].unique())
        per_cat = max(1, size_target // len(cats))
        for cat in cats:
            sub = df[df["trap_category"] == cat]
            if len(sub) <= per_cat:
                parts.append(sub)
            else:
                pick = rng_np.choice(sub.index.to_numpy(), size=per_cat, replace=False)
                parts.append(sub.loc[sorted(pick)])
        df = pd.concat(parts, ignore_index=True)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Deterministic Training Seed Traps (STRICTLY Disjoint from Adversarial Test!)
# ---------------------------------------------------------------------------

def build_deterministic_train_traps(
    classes: list[str],
    forbidden_keys: set[str],
    seed: int = 42,
    max_samples: int = 800,
) -> list[dict[str, Any]]:
    """Generate clean, high-coverage deterministic hard-negative training traps.

    Uses phrasing templates strictly distinct from `build_adversarial_routing_test_set`
    and verifies zero overlap with `forbidden_keys`.
    """
    allowed = set(classes)
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add(question: str, q_classes: list[str], trap_category: str) -> None:
        valid = sorted({c for c in q_classes if c in allowed})
        if not valid:
            return
        q_clean = re.sub(r"\s+", " ", question.strip())
        key = normalize_question_key(q_clean)
        if not key or key in seen or key in forbidden_keys:
            return
        seen.add(key)
        out.append(
            {
                "question": q_clean,
                "question_class": valid,
                "complexity": min(3, len(valid)),
                "trap_category": trap_category,
                "source": "seed_hard_neg",
            }
        )

    # 1. Temporal procedure traps (train-only phrasings)
    train_proc_suffixes = [
        "right after the procedure",
        "once the procedure ended",
        "over the course of the procedure",
        "in the middle of the procedure",
        "before the procedure finishes",
        "as the procedure progresses",
    ]
    train_rem_prompts = [
        "Did the procedure remove every polyp?",
        "Was complete polypectomy achieved {s}?",
        "Are any polyps still left {s}?",
        "Have all polyps been taken out {s}?",
        "Does polyp tissue stay unremoved {s}?",
    ]
    for tmpl in train_rem_prompts:
        if "{s}" in tmpl:
            for suf in train_proc_suffixes:
                _add(tmpl.format(s=suf), ["polyp_removal_status"], "temporal_procedure_trap")
        else:
            _add(tmpl, ["polyp_removal_status"], "temporal_procedure_trap")

    train_other_proc = [
        ("What instruments are being used {s}?", "instrument_presence"),
        ("How many tools appear {s}?", "instrument_count"),
        ("Where is the instrument placed {s}?", "instrument_location"),
        ("How many polyps show up {s}?", "polyp_count"),
        ("What size is the polyp seen {s}?", "polyp_size"),
        ("Which Paris polyp class is visible {s}?", "polyp_type"),
        ("What abnormality is observed {s}?", "abnormality_presence"),
        ("Where is the abnormality located {s}?", "abnormality_location"),
        ("Which landmark appears {s}?", "landmark_presence"),
        ("Where is the landmark situated {s}?", "landmark_location"),
        ("Is screen text shown {s}?", "text_presence"),
        ("Is a green/black box artifact present {s}?", "box_artifact_presence"),
        ("How many findings occur {s}?", "finding_count"),
    ]
    for tmpl, cls_name in train_other_proc:
        for suf in rng.sample(train_proc_suffixes, k=3):
            _add(tmpl.format(s=suf), [cls_name], "temporal_procedure_trap")

    for q in [
        "Is this a gastroscopy or a colonoscopy image?",
        "Which GI scope exam generated this frame?",
        "Identify whether this is upper or lower GI endoscopy.",
        "Was this captured by colonoscopy or upper GI gastroscopy?",
        "What endoscopic exam type is depicted?",
        "Determine the GI endoscopy modality shown.",
    ]:
        _add(q, ["procedure_type"], "temporal_procedure_trap")

    # 2. Non-polyp abnormality traps
    train_diseases = [
        "ulcerative colitis",
        "esophagitis",
        "Barrett esophagus",
        "internal hemorrhoids",
        "inflamed mucosa",
        "mucosal erythema",
    ]
    for dis in train_diseases:
        for q in [
            f"Where in the image is the {dis} visible?",
            f"Which region of the screen shows {dis}?",
            f"Give the quadrant position of the {dis}.",
        ]:
            _add(q, ["abnormality_location"], "non_polyp_abnormality_trap")
        for q in [
            f"What color is the {dis}?",
            f"State the colors seen on the {dis}.",
        ]:
            _add(q, ["abnormality_color"], "non_polyp_abnormality_trap")
        _add(f"Is {dis} or any other abnormality visible in this frame?", ["abnormality_presence"], "non_polyp_abnormality_trap")

    # 3. Landmark clinical traps
    train_landmarks = ["Z-line", "pylorus", "cecum", "retroflex-rectum", "retroflex-stomach", "anatomical landmark"]
    for lm in train_landmarks:
        for q in [
            f"Is the {lm} visible in this image?",
            f"Does this image show the {lm}?",
            f"Identify if the {lm} is seen.",
        ]:
            _add(q, ["landmark_presence"], "landmark_clinical_trap")
        for q in [
            f"Where is the {lm} located in the image?",
            f"Which part of the image contains the {lm}?",
        ]:
            _add(q, ["landmark_location"], "landmark_clinical_trap")
        _add(f"What color is the {lm}?", ["landmark_color"], "landmark_clinical_trap")

    # 4. Finding & rare classes
    for q, cls_name in [
        ("Are any findings visible in this frame?", "finding_presence"),
        ("Does this image show any clinical finding?", "finding_presence"),
        ("Count all visible findings in this image.", "finding_count"),
        ("How many findings can be seen here?", "finding_count"),
        ("Is there a green or black box inset in this frame?", "box_artifact_presence"),
        ("Is overlaid text displayed on the image?", "text_presence"),
        ("Which surgical tools are visible in the frame?", "instrument_presence"),
        ("Count the surgical tools in the image.", "instrument_count"),
        ("Where is the surgical tool positioned?", "instrument_location"),
        ("What is the millimeter size of the polyp?", "polyp_size"),
        ("Which Paris type describes the polyp?", "polyp_type"),
        ("Count how many polyps appear in the view.", "polyp_count"),
    ]:
        _add(q, [cls_name], "finding_and_rare_class_trap")

    # 5. Reordered C2/C3 training seeds
    short_clauses: dict[str, str] = {
        "procedure_type": "what endoscopic exam type this is",
        "polyp_removal_status": "whether all polyps were removed after the procedure",
        "polyp_size": "the size of the polyp",
        "polyp_type": "the Paris type of the polyp",
        "polyp_count": "how many polyps are present",
        "abnormality_presence": "which abnormalities are visible",
        "abnormality_location": "where the abnormality is located",
        "abnormality_color": "what color the abnormality is",
        "landmark_presence": "whether any anatomical landmark like the Z-line is seen",
        "landmark_location": "where the anatomical landmark is located",
        "landmark_color": "the color of the anatomical landmark",
        "instrument_presence": "which instruments are shown",
        "instrument_count": "how many instruments are visible",
        "instrument_location": "where the instrument is placed",
        "text_presence": "whether text is visible",
        "box_artifact_presence": "whether a green/black box artifact appears",
        "finding_presence": "whether any findings exist",
        "finding_count": "how many findings are present",
    }
    avail_clauses = [c for c in classes if c in short_clauses]
    for _ in range(250):
        k = rng.choice([2, 3])
        if len(avail_clauses) < k:
            continue
        picked = rng.sample(avail_clauses, k=k)
        if k == 2:
            q = rng.choice(
                [
                    f"Tell me {short_clauses[picked[0]]} and {short_clauses[picked[1]]}.",
                    f"Identify {short_clauses[picked[0]]}, and also state {short_clauses[picked[1]]}.",
                ]
            )
        else:
            q = rng.choice(
                [
                    f"State {short_clauses[picked[0]]}, {short_clauses[picked[1]]}, and {short_clauses[picked[2]]}.",
                    f"Check {short_clauses[picked[0]]}; next, {short_clauses[picked[1]]}; also {short_clauses[picked[2]]}.",
                ]
            )
        _add(q, picked, "multi_aspect_reordered")

    if len(out) > max_samples:
        out = rng.sample(out, k=max_samples)
    return out


# ---------------------------------------------------------------------------
# Teacher Generation Prompt Plan
# ---------------------------------------------------------------------------

def build_teacher_generation_plan(
    classes: list[str],
    train_df: pd.DataFrame,
    target_count: int,
    paraphrases_per_prompt: int,
    trap_quotas: dict[str, float],
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Create a stratified schedule of Teacher LLM paraphrase prompts across all trap families."""
    rng = random.Random(seed)
    allowed = set(classes)
    n_prompts = max(1, (target_count + paraphrases_per_prompt - 1) // paraphrases_per_prompt)

    # Index sample real Kvasir train questions by sorted class tuple for natural style anchoring
    examples_by_tuple: dict[tuple[str, ...], list[str]] = {}
    for q, qcs in zip(train_df["question"], train_df["question_class"]):
        key = tuple(normalize_class_list(qcs, allowed))
        if key:
            examples_by_tuple.setdefault(key, [])
            if len(examples_by_tuple[key]) < 20:
                examples_by_tuple[key].append(str(q).strip())

    # Real C2 / C3 class combinations present in train_sub
    real_c2 = [k for k in examples_by_tuple if len(k) == 2]
    real_c3 = [k for k in examples_by_tuple if len(k) == 3]

    quota_sum = sum(max(0.0, float(v)) for v in trap_quotas.values()) or 1.0
    plan: list[dict[str, Any]] = []

    def _pick_valid(pool: list[str]) -> list[str]:
        return [c for c in pool if c in allowed]

    proc_trap_targets = _pick_valid(
        [
            "polyp_removal_status",
            "polyp_removal_status",
            "polyp_removal_status",
            "instrument_presence",
            "instrument_count",
            "instrument_location",
            "abnormality_presence",
            "abnormality_location",
            "polyp_count",
            "polyp_size",
            "polyp_type",
            "landmark_presence",
            "finding_count",
            "text_presence",
            "box_artifact_presence",
        ]
    )
    non_polyp_targets = _pick_valid(
        ["abnormality_location", "abnormality_location", "abnormality_color", "abnormality_presence", "abnormality_type"]
    )
    landmark_targets = _pick_valid(
        ["landmark_presence", "landmark_presence", "landmark_location", "landmark_location", "landmark_color"]
    )
    rare_targets = _pick_valid(
        [
            "finding_presence",
            "finding_count",
            "box_artifact_presence",
            "text_presence",
            "instrument_presence",
            "instrument_count",
            "instrument_location",
            "polyp_size",
            "polyp_type",
            "polyp_count",
        ]
    )

    for cat, weight in trap_quotas.items():
        cat_n = max(1, int(round(n_prompts * (float(weight) / quota_sum))))
        for idx in range(cat_n):
            if cat == "temporal_procedure_trap":
                # 80% negative-procedure traps (contains 'procedure' but NOT procedure_type), 20% positive procedure_type without 'procedure'
                if idx % 5 != 0 and proc_trap_targets:
                    target_cls = [rng.choice(proc_trap_targets)]
                    expect_proc_trap = True
                    instruction = (
                        "Every question MUST naturally include a temporal phrase containing the word 'procedure' "
                        "(e.g., 'after the procedure', 'during the procedure', 'following the procedure', 'before the procedure'), "
                        "yet MUST ONLY ask about the target aspect — NEVER ask whether it is colonoscopy or gastroscopy."
                    )
                else:
                    target_cls = ["procedure_type"] if "procedure_type" in allowed else [rng.choice(classes)]
                    expect_proc_trap = False
                    instruction = (
                        "Ask which type of endoscopic examination (colonoscopy vs gastroscopy / upper vs lower GI / EGD) "
                        "produced the image WITHOUT using the exact word 'procedure' in at least half of the variations."
                    )
            elif cat == "non_polyp_abnormality_trap":
                target_cls = [rng.choice(non_polyp_targets or classes)]
                expect_proc_trap = False
                instruction = (
                    "Ask about non-polyp GI abnormalities such as ulcerative colitis, oesophagitis, Barrett's esophagus, "
                    "hemorrhoids, mucosal inflammation, or ulceration. Do NOT mention the word 'polyp' or 'polyps'."
                )
            elif cat == "landmark_clinical_trap":
                target_cls = [rng.choice(landmark_targets or classes)]
                expect_proc_trap = False
                instruction = (
                    "Use authentic clinical phrasing for GI anatomical landmarks (Z-line, squamocolumnar junction, "
                    "pylorus, cecum, retroflex-rectum, retroflex-stomach, normal anatomical landmark)."
                )
            elif cat == "finding_and_rare_class_trap":
                target_cls = [rng.choice(rare_targets or classes)]
                expect_proc_trap = False
                instruction = (
                    "Write diverse, natural clinical questions covering the exact target aspect using varied medical synonyms "
                    "(avoid repeating identical phrasing)."
                )
            else:
                # multi_aspect_reordered (Complexity 2 or 3)
                k = 2 if (idx % 2 == 0) else 3
                if k == 2 and real_c2 and rng.random() < 0.7:
                    target_cls = list(rng.choice(real_c2))
                elif k == 3 and real_c3 and rng.random() < 0.7:
                    target_cls = list(rng.choice(real_c3))
                else:
                    target_cls = sorted(rng.sample(classes, k=min(k, len(classes))))
                expect_proc_trap = "polyp_removal_status" in target_cls and "procedure_type" not in target_cls
                instruction = (
                    f"Each question MUST clearly ask ALL {len(target_cls)} target aspects in ONE natural clinical question "
                    "(vary clause order across the paraphrases; do NOT add unrequested aspects and do NOT omit any target aspect)."
                )
                if expect_proc_trap:
                    instruction += " Include a phrase like 'after the procedure' when asking about polyp removal."

            target_cls = sorted(set(target_cls))
            anchor_qs = examples_by_tuple.get(tuple(target_cls), [])
            anchor_sample = rng.choice(anchor_qs) if anchor_qs else ""

            plan.append(
                {
                    "trap_category": cat,
                    "target_classes": target_cls,
                    "expect_procedure_trap": expect_proc_trap,
                    "instruction": instruction,
                    "anchor_question": anchor_sample,
                    "num_paraphrases": paraphrases_per_prompt,
                }
            )

    rng.shuffle(plan)
    return plan


def format_paraphrase_user_prompt(item: dict[str, Any]) -> str:
    """Format the Teacher LLM prompt requesting N diverse JSON paraphrases."""
    cls_lines = [
        f"- {c}: {CLASS_DESCRIPTIONS.get(c, 'Clinical GI endoscopy aspect.')}"
        for c in item["target_classes"]
    ]
    anchor_block = (
        f"\nReference real dataset phrasing (for clinical tone only — do NOT copy verbatim):\n\"{item['anchor_question']}\"\n"
        if item.get("anchor_question")
        else ""
    )
    return (
        f"Generate exactly {item['num_paraphrases']} diverse, natural English gastrointestinal endoscopy VQA questions "
        f"that match ONLY the following target aspect(s):\n"
        + "\n".join(cls_lines)
        + f"\n\nRequirements:\n- {item['instruction']}\n"
        "- Each question must be concise (8-40 words), grammatically natural, and unambiguous.\n"
        "- Return ONLY a valid JSON array of strings, e.g. [\"Question 1?\", \"Question 2?\"]. No extra commentary."
        + anchor_block
    )


# ---------------------------------------------------------------------------
# Teacher Backends: Local HF (4-bit NF4 on Kaggle T4) & OpenAI-Compatible API
# ---------------------------------------------------------------------------

class LocalHFTeacher:
    """Free local 4-bit NF4 Teacher LLM (Qwen2.5-7B/14B-Instruct) for Kaggle T4."""

    def __init__(self, hf_cfg: dict[str, Any]) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.torch = torch
        self.cfg = hf_cfg
        self.model_name = str(hf_cfg.get("model_name", "Qwen/Qwen2.5-7B-Instruct"))

        dtype_pref = str(hf_cfg.get("compute_dtype", "auto")).lower()
        if dtype_pref == "auto":
            compute_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
        elif dtype_pref == "bfloat16":
            compute_dtype = torch.bfloat16
        else:
            compute_dtype = torch.float16
        self.compute_dtype = compute_dtype

        print(f"[Teacher:hf_local] Loading {self.model_name} (4bit={hf_cfg.get('load_in_4bit', True)}, dtype={compute_dtype})")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        load_kwargs: dict[str, Any] = {
            "device_map": "auto",
            "torch_dtype": compute_dtype,
            "trust_remote_code": True,
        }
        if bool(hf_cfg.get("load_in_4bit", True)) and torch.cuda.is_available():
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=str(hf_cfg.get("bnb_4bit_quant_type", "nf4")),
                bnb_4bit_use_double_quant=bool(hf_cfg.get("bnb_4bit_use_double_quant", True)),
                bnb_4bit_compute_dtype=compute_dtype,
            )

        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, **load_kwargs)
        self.model.eval()
        self.device = next(self.model.parameters()).device

        # Resolve single-token IDs for Yes/No logit probing
        self.yes_ids = self._resolve_token_ids(["Yes", "yes", " Yes", "YES"])
        self.no_ids = self._resolve_token_ids(["No", "no", " No", "NO"])
        if not self.yes_ids or not self.no_ids:
            raise RuntimeError(f"Could not resolve single-token Yes/No IDs for {self.model_name}")
        print(f"[Teacher:hf_local] Ready on {self.device} | yes_ids={self.yes_ids} | no_ids={self.no_ids}")

    def _resolve_token_ids(self, variants: list[str]) -> list[int]:
        ids: list[int] = []
        for v in variants:
            toks = self.tokenizer.encode(v, add_special_tokens=False)
            if len(toks) == 1 and toks[0] not in ids:
                ids.append(toks[0])
        return ids

    def _apply_chat(self, system_prompt: str, user_prompt: str) -> str:
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return f"System: {system_prompt}\nUser: {user_prompt}\nAssistant:\n"

    def generate_paraphrases_batch(self, plan_batch: list[dict[str, Any]]) -> list[list[str]]:
        torch = self.torch
        sys_p = "You are a senior gastroenterology clinical NLP specialist writing realistic medical VQA questions."
        prompts = [self._apply_chat(sys_p, format_paraphrase_user_prompt(item)) for item in plan_batch]

        enc = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        in_len = enc["input_ids"].shape[1]

        with torch.inference_mode():
            out = self.model.generate(
                **enc,
                max_new_tokens=int(self.cfg.get("max_new_tokens", 256)),
                do_sample=True,
                temperature=float(self.cfg.get("temperature", 0.8)),
                top_p=float(self.cfg.get("top_p", 0.92)),
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        decoded = self.tokenizer.batch_decode(out[:, in_len:], skip_special_tokens=True)
        return [parse_json_question_list(txt) for txt in decoded]

    def _extract_yes_prob(self, last_logits: Any, temperature: float) -> np.ndarray:
        torch = self.torch
        # Log-sum-exp over Yes variants vs No variants for calibrated binary probability
        logits_f = last_logits.float() / max(float(temperature), 1e-3)
        yes_lse = torch.logsumexp(logits_f[:, self.yes_ids], dim=-1)
        no_lse = torch.logsumexp(logits_f[:, self.no_ids], dim=-1)
        probs = torch.softmax(torch.stack([yes_lse, no_lse], dim=-1), dim=-1)[:, 0]
        return probs.cpu().numpy().astype(np.float32)

    def _score_batch_with_kv_cache(
        self,
        questions: list[str],
        classes: list[str],
        probe_temperature: float,
    ) -> np.ndarray:
        """Prefill question prefix once, then crop DynamicCache for each of C short aspect probes."""
        torch = self.torch
        sys_p = (
            "You classify gastrointestinal endoscopy questions into clinical aspect categories. "
            "Answer ONLY with Yes or No."
        )
        marker = "<<<ASPECT_PROBE_SPLIT>>>"
        prefixes: list[str] = []
        suffix_tail = ""
        for q in questions:
            full_tpl = self._apply_chat(sys_p, f"Question: {q.strip()}\n{marker}")
            if marker not in full_tpl:
                raise ValueError("Chat template did not preserve split marker; falling back to uncached probing")
            pref, tail = full_tpl.split(marker, 1)
            prefixes.append(pref)
            suffix_tail = tail

        pref_enc = self.tokenizer(prefixes, return_tensors="pt", padding=True, truncation=True, max_length=256)
        pref_ids = pref_enc["input_ids"].to(self.device)
        pref_mask = pref_enc["attention_mask"].to(self.device)
        pref_len = pref_ids.shape[1]

        with torch.inference_mode():
            pref_out = self.model(input_ids=pref_ids, attention_mask=pref_mask, use_cache=True)
            past_kv = pref_out.past_key_values
            if not hasattr(past_kv, "crop"):
                raise AttributeError("past_key_values lacks .crop(); falling back to uncached probing")

            bsz = len(questions)
            scores = np.zeros((bsz, len(classes)), dtype=np.float32)

            for c_idx, cls_name in enumerate(classes):
                desc = CLASS_DESCRIPTIONS.get(cls_name, "Clinical GI endoscopy aspect.")
                suffix_str = (
                    f"Target aspect: {cls_name} ({desc})\n"
                    f"Does the question ask about this target aspect? Answer Yes or No.{suffix_tail}"
                )
                suf_ids = self.tokenizer(suffix_str, add_special_tokens=False, return_tensors="pt")["input_ids"]
                suf_ids = suf_ids.to(self.device).expand(bsz, -1)
                suf_mask = torch.ones((bsz, suf_ids.shape[1]), dtype=pref_mask.dtype, device=self.device)
                full_mask = torch.cat([pref_mask, suf_mask], dim=1)

                past_kv.crop(pref_len)
                step_out = self.model(
                    input_ids=suf_ids,
                    attention_mask=full_mask,
                    past_key_values=past_kv,
                    use_cache=True,
                )
                scores[:, c_idx] = self._extract_yes_prob(step_out.logits[:, -1, :], probe_temperature)

        return scores

    def _score_batch_uncached(
        self,
        questions: list[str],
        classes: list[str],
        probe_temperature: float,
    ) -> np.ndarray:
        """Version-agnostic fallback: batched single-forward Yes/No logit probing."""
        torch = self.torch
        sys_p = (
            "You classify gastrointestinal endoscopy questions into clinical aspect categories. "
            "Answer ONLY with Yes or No."
        )
        bsz = len(questions)
        scores = np.zeros((bsz, len(classes)), dtype=np.float32)
        for c_idx, cls_name in enumerate(classes):
            desc = CLASS_DESCRIPTIONS.get(cls_name, "Clinical GI endoscopy aspect.")
            prompts = [
                self._apply_chat(
                    sys_p,
                    f"Question: {q.strip()}\nTarget aspect: {cls_name} ({desc})\n"
                    "Does the question ask about this target aspect? Answer Yes or No.",
                )
                for q in questions
            ]
            enc = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=256)
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.inference_mode():
                out = self.model(**enc, use_cache=False)
                scores[:, c_idx] = self._extract_yes_prob(out.logits[:, -1, :], probe_temperature)
        return scores

    def score_questions(
        self,
        questions: list[str],
        classes: list[str],
        probe_temperature: float = 1.5,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Score a list of questions -> raw probability array [N, C] in (0, 1)."""
        if not questions:
            return np.zeros((0, len(classes)), dtype=np.float32)
        bsz = int(batch_size or self.cfg.get("probe_batch_size", 16))
        use_kv = bool(self.cfg.get("use_kv_cache_probing", True))
        kv_verified = False
        all_scores: list[np.ndarray] = []

        for start in tqdm(range(0, len(questions), bsz), desc="Teacher soft-logit probing"):
            batch = questions[start : start + bsz]
            if use_kv and not kv_verified:
                try:
                    probe_q = batch[: min(2, len(batch))]
                    probe_c = classes[: min(2, len(classes))]
                    kv_test = self._score_batch_with_kv_cache(probe_q, probe_c, probe_temperature)
                    ref_test = self._score_batch_uncached(probe_q, probe_c, probe_temperature)
                    max_diff = float(np.max(np.abs(kv_test - ref_test)))
                    if max_diff > 0.03:
                        print(f"[INFO] KV-cache parity diff={max_diff:.4f} > 0.03; using uncached probing.")
                        use_kv = False
                    else:
                        print(f"[OK] Verified KV-cache probing parity (max_diff={max_diff:.5f}).")
                    kv_verified = True
                except Exception as exc:
                    print(f"[INFO] Disabling KV-cache probing ({exc}); using standard batched probing.")
                    use_kv = False
                    kv_verified = True

            if use_kv:
                try:
                    sc = self._score_batch_with_kv_cache(batch, classes, probe_temperature)
                except Exception as exc:
                    print(f"[INFO] Disabling KV-cache probing ({exc}); using standard batched probing.")
                    use_kv = False
                    sc = self._score_batch_uncached(batch, classes, probe_temperature)
            else:
                sc = self._score_batch_uncached(batch, classes, probe_temperature)
            all_scores.append(sc)
        return np.concatenate(all_scores, axis=0)


class OpenAICompatTeacher:
    """Optional API Teacher backend (OpenRouter / Gemini / Groq / vLLM)."""

    def __init__(self, api_cfg: dict[str, Any]) -> None:
        self.base_url = str(api_cfg["base_url"]).rstrip("/")
        self.model_name = str(api_cfg["model_name"])
        key_env = str(api_cfg.get("api_key_env", "ROUTER_TEACHER_API_KEY"))
        self.api_key = os.environ.get(key_env, "").strip()
        if not self.api_key:
            raise RuntimeError(
                f"Teacher backend 'openai_compat' requires environment variable {key_env!r} to be set."
            )
        self.timeout_s = int(api_cfg.get("timeout_s", 60))

    def _chat(self, system_prompt: str, user_prompt: str, temperature: float = 0.7, max_tokens: int = 512) -> str:
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        return str(resp.json()["choices"][0]["message"]["content"])

    def generate_paraphrases_batch(self, plan_batch: list[dict[str, Any]]) -> list[list[str]]:
        sys_p = "You are a senior gastroenterology clinical NLP specialist writing realistic medical VQA questions."
        results: list[list[str]] = []
        for item in plan_batch:
            try:
                raw = self._chat(sys_p, format_paraphrase_user_prompt(item), temperature=0.8, max_tokens=400)
                results.append(parse_json_question_list(raw))
            except Exception as exc:
                print(f"[WARN] API paraphrase call failed: {exc}")
                results.append([])
        return results

    def score_questions(
        self,
        questions: list[str],
        classes: list[str],
        probe_temperature: float = 1.5,
        batch_size: int = 8,
    ) -> np.ndarray:
        """Request structured JSON per-class probabilities from API Teacher."""
        sys_p = (
            "You classify GI endoscopy questions into multi-label probabilities across the given classes. "
            "Return ONLY a JSON array of objects, one per question, mapping class_name -> float in [0.01, 0.99] "
            "for all relevant and plausible confusable classes."
        )
        cls_spec = "\n".join(f"- {c}: {CLASS_DESCRIPTIONS.get(c, '')}" for c in classes)
        n = len(questions)
        scores = np.full((n, len(classes)), 0.02, dtype=np.float32)
        label2id = {c: i for i, c in enumerate(classes)}

        for start in tqdm(range(0, n, batch_size), desc="API Teacher soft scoring"):
            batch = questions[start : start + batch_size]
            q_lines = "\n".join(f"{i}. {q}" for i, q in enumerate(batch))
            user_p = f"Classes:\n{cls_spec}\n\nQuestions:\n{q_lines}\n\nReturn a JSON array of length {len(batch)}."
            try:
                raw = self._chat(sys_p, user_p, temperature=0.1, max_tokens=1024)
                cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I)
                m = re.search(r"\[[\s\S]*\]", cleaned)
                arr = json.loads(m.group(0) if m else cleaned)
                if isinstance(arr, list):
                    for j, item in enumerate(arr[: len(batch)]):
                        if isinstance(item, dict):
                            for cname, prob in item.items():
                                if cname in label2id:
                                    try:
                                        scores[start + j, label2id[cname]] = float(np.clip(float(prob), 0.01, 0.99))
                                    except (TypeError, ValueError):
                                        pass
            except Exception as exc:
                print(f"[WARN] API soft-scoring batch failed: {exc}")
        return scores


# ---------------------------------------------------------------------------
# Hard-Sample Prioritization for Teacher Scoring on Kvasir train_sub
# ---------------------------------------------------------------------------

def select_hard_train_indices_for_scoring(
    df: pd.DataFrame,
    classes: list[str],
    max_samples: int,
    seed: int = 42,
) -> list[int]:
    """Select up to `max_samples` unique train rows prioritizing traps, rare classes & C2/C3."""
    if max_samples <= 0 or len(df) == 0:
        return []
    if len(df) <= max_samples:
        return list(df.index)

    rng = random.Random(seed)
    class_counts = Counter(c for qcs in df["question_class"] for c in qcs)
    rare_classes = {c for c, cnt in class_counts.items() if cnt < max(500, len(df) // max(1, len(classes)))}

    priority_scores: list[tuple[float, int]] = []
    for idx, row in df.iterrows():
        q = str(row["question"])
        qcs = row["question_class"]
        comp = int(row["complexity"])
        score = 0.0
        if _RE_PROCEDURE_WORD.search(q) and "procedure_type" not in qcs:
            score += 5.0
        if _RE_HARD_CUE.search(q):
            score += 2.0
        if any(c in rare_classes for c in qcs):
            score += 2.5
        if comp >= 2:
            score += 1.0 + 0.5 * (comp - 2)
        score += rng.random() * 0.75
        priority_scores.append((score, idx))

    priority_scores.sort(key=lambda x: x[0], reverse=True)
    return sorted(idx for _, idx in priority_scores[:max_samples])


# ---------------------------------------------------------------------------
# Unified Training Table Assembly
# ---------------------------------------------------------------------------

def deduplicate_train_questions(
    train_df: pd.DataFrame,
    allowed: set[str],
    deduplicate_exact: bool = True,
    max_exact_duplicates: int = 2,
) -> pd.DataFrame:
    """Deduplicate exact normalized questions with consistent majority-vote (classes, complexity).

    Resolves both rare class conflicts and duplicate-class complexity conflicts in Kvasir-VQA-x1
    (e.g., rows with original=['box_artifact_presence', 'polyp_type', 'polyp_type'] having C=3
    versus C=2 for identical normalized text) so the Complexity head never receives contradictory
    labels for the same question string.
    """
    rows: list[dict[str, Any]] = []
    by_qkey: dict[str, Counter[tuple[str, ...]]] = {}
    comp_by_qkey_cls: dict[tuple[str, tuple[str, ...]], Counter[int]] = {}
    qkey_counts: Counter[tuple[str, tuple[str, ...]]] = Counter()

    for q, qcs, comp in zip(train_df["question"], train_df["question_class"], train_df["complexity"]):
        q_str = re.sub(r"\s+", " ", str(q).strip())
        q_key = normalize_question_key(q_str)
        norm_cls = tuple(normalize_class_list(qcs, allowed))
        if not q_key or not norm_cls:
            continue
        comp_int = int(max(1, min(3, int(comp))))
        by_qkey.setdefault(q_key, Counter())[norm_cls] += 1
        comp_by_qkey_cls.setdefault((q_key, norm_cls), Counter())[comp_int] += 1

    # Resolve one deterministic majority (classes, complexity) per normalized question key
    resolved_label: dict[str, tuple[tuple[str, ...], int]] = {}
    for q_key, cls_counter in by_qkey.items():
        maj_cls = sorted(cls_counter.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        comp_counter = comp_by_qkey_cls[(q_key, maj_cls)]
        expected_c = min(3, len(maj_cls))
        # Prefer highest frequency; tie-break toward len(maj_cls) so C2/C3 ties resolve cleanly
        maj_comp = sorted(
            comp_counter.items(),
            key=lambda kv: (-kv[1], abs(kv[0] - expected_c), kv[0]),
        )[0][0]
        resolved_label[q_key] = (maj_cls, maj_comp)

    cap = 1 if deduplicate_exact else max(1, int(max_exact_duplicates))
    for q, qcs, comp in zip(train_df["question"], train_df["question_class"], train_df["complexity"]):
        q_str = re.sub(r"\s+", " ", str(q).strip())
        q_key = normalize_question_key(q_str)
        norm_cls = tuple(normalize_class_list(qcs, allowed))
        if not q_key or not norm_cls or q_key not in resolved_label:
            continue
        maj_cls, maj_comp = resolved_label[q_key]
        if norm_cls != maj_cls:
            continue
        dedup_key = (q_key, maj_cls)
        if qkey_counts[dedup_key] >= cap:
            continue
        qkey_counts[dedup_key] += 1
        rows.append(
            {
                "question": q_str,
                "question_class": list(maj_cls),
                "complexity": maj_comp,
                "source": "kvasir_natural",
                "trap_category": "base_kvasir",
                "sample_weight": 1.0,
            }
        )
    return pd.DataFrame(rows)


def _save_soft_cache(cache_path: Path, cache: dict[str, list[float]], classes_sig: str) -> None:
    """Persist raw Teacher soft probabilities keyed by normalized question string."""
    if not cache:
        return
    tmp_path = cache_path.with_suffix(".tmp.parquet")
    df = pd.DataFrame(
        [
            {"q_key": k, "classes_sig": classes_sig, "raw_probs_json": json.dumps([round(float(x), 5) for x in v])}
            for k, v in cache.items()
        ]
    )
    df.to_parquet(tmp_path, index=False)
    tmp_path.replace(cache_path)


def _load_soft_cache(cache_path: Path, num_classes: int, classes_sig: str) -> dict[str, list[float]]:
    """Load cached raw Teacher soft probabilities matching the active question_classes inventory."""
    if not cache_path.exists():
        return {}
    try:
        df = pd.read_parquet(cache_path)
    except Exception:
        return {}
    cache: dict[str, list[float]] = {}
    has_sig = "classes_sig" in df.columns
    for row in df.to_dict(orient="records"):
        if has_sig and str(row.get("classes_sig", "")) != classes_sig:
            continue
        q_key = str(row.get("q_key", "")).strip()
        raw_js = str(row.get("raw_probs_json", "")).strip()
        if not q_key or not raw_js:
            continue
        try:
            vec = json.loads(raw_js)
            if isinstance(vec, list) and len(vec) == num_classes:
                cache[q_key] = [float(x) for x in vec]
        except json.JSONDecodeError:
            continue
    return cache


def score_questions_resumable(
    questions: list[str],
    classes: list[str],
    cache_path: Path,
    get_teacher: Any,
    probe_temperature: float = 1.5,
    checkpoint_every: int = 500,
) -> tuple[np.ndarray, dict[str, int]]:
    """Score questions with Teacher LLM using persistent chunked parquet caching for resume safety."""
    num_classes = len(classes)
    if not questions:
        return np.zeros((0, num_classes), dtype=np.float32), {"cache_hits": 0, "newly_scored": 0}

    classes_sig = "|".join(classes)
    cache = _load_soft_cache(cache_path, num_classes=num_classes, classes_sig=classes_sig)

    q_keys = [normalize_question_key(q) for q in questions]
    missing_unique: list[tuple[str, str]] = []
    seen_missing: set[str] = set()
    for q, k in zip(questions, q_keys):
        if k not in cache and k not in seen_missing:
            seen_missing.add(k)
            missing_unique.append((k, q))

    cache_hits = len(questions) - sum(1 for k in q_keys if k not in cache)
    newly_scored = 0

    if missing_unique:
        teacher = get_teacher()
        step = max(1, int(checkpoint_every))
        for start in range(0, len(missing_unique), step):
            chunk = missing_unique[start : start + step]
            chunk_qs = [q for _, q in chunk]
            chunk_probs = teacher.score_questions(chunk_qs, classes, probe_temperature=probe_temperature)
            for (k, _), prob_row in zip(chunk, chunk_probs):
                cache[k] = [float(x) for x in prob_row]
                newly_scored += 1
            _save_soft_cache(cache_path, cache, classes_sig)

    out = np.stack([np.asarray(cache[k], dtype=np.float32) for k in q_keys], axis=0)
    return out, {"cache_hits": int(cache_hits), "newly_scored": int(newly_scored)}


def run_gen_paraphrase_kd(
    cfg: dict[str, Any],
    phase0_dir: Path,
    work_dir: Path,
    backend_override: str | None = None,
    max_hard_negatives_override: int | None = None,
    max_score_train_override: int | None = None,
    teacher_override: Any | None = None,
) -> dict[str, Any]:
    """Execute Step 1.1 end-to-end and write router KD datasets & audit report."""
    out_dir = work_dir / cfg["paths"]["router_data_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Phase 0 artifacts dynamically
    qc_meta = json.loads((phase0_dir / "question_classes.json").read_text(encoding="utf-8"))
    classes: list[str] = list(qc_meta["classes"])
    allowed = set(classes)
    label2id = {c: i for i, c in enumerate(classes)}
    num_classes = len(classes)

    clean_train = pd.read_parquet(phase0_dir / "clean_train.parquet")
    val_df = pd.read_parquet(phase0_dir / "val.parquet")
    atomic_train_path = phase0_dir / "atomic_train.parquet"
    atomic_train = pd.read_parquet(atomic_train_path) if atomic_train_path.exists() else pd.DataFrame()
    test_path = phase0_dir / "test.parquet"
    test_df = pd.read_parquet(test_path) if test_path.exists() else pd.DataFrame()

    # Build forbidden keys from val & test (note: test_disjoint is a strict subset of test)
    eval_forbidden: set[str] = {normalize_question_key(q) for q in val_df["question"]}
    if not test_df.empty:
        eval_forbidden |= {normalize_question_key(q) for q in test_df["question"]}
    train_existing_keys: set[str] = {normalize_question_key(q) for q in clean_train["question"]}
    if not atomic_train.empty:
        train_existing_keys |= {normalize_question_key(q) for q in atomic_train["question"]}

    # 2. Build strictly held-out Adversarial Routing Test Set (0% overlap with train_sub!)
    adv_cfg = cfg["teacher"]["adversarial_test"]
    adv_df = build_adversarial_routing_test_set(
        classes=classes,
        forbidden_keys=train_existing_keys,
        seed=int(adv_cfg.get("seed", 9999)),
        size_target=int(adv_cfg.get("size_target", 480)),
    )
    adv_df.to_parquet(out_dir / "adversarial_routing_test.parquet", index=False)
    adv_keys = {normalize_question_key(q) for q in adv_df["question"]}
    all_forbidden_for_train = eval_forbidden | adv_keys

    # 3. Generate Hard-Negative Paraphrases (Deterministic Seeds + Resumable Teacher LLM)
    backend = str(backend_override or cfg["teacher"].get("backend", "hf_local")).lower()
    if backend not in {"hf_local", "openai_compat", "template_only"}:
        raise ValueError(f"Unsupported teacher backend: {backend!r}")

    gen_cfg = cfg["teacher"]["generation"]
    target_hn = int(
        max_hard_negatives_override
        if max_hard_negatives_override is not None
        else gen_cfg.get("target_hard_negatives", 5000)
    )
    seed = int(cfg["data"].get("seed", 42))

    hard_neg_rows: list[dict[str, Any]] = []
    seen_hn_keys: set[str] = set()

    if bool(gen_cfg.get("include_deterministic_seed_traps", True)):
        seed_cap = target_hn if backend == "template_only" else min(800, max(200, target_hn // 5))
        seed_rows = build_deterministic_train_traps(
            classes=classes,
            forbidden_keys=all_forbidden_for_train,
            seed=seed,
            max_samples=seed_cap,
        )
        for r in seed_rows:
            k = normalize_question_key(r["question"])
            seen_hn_keys.add(k)
            hard_neg_rows.append(r)

    # Lazy Teacher loader so reruns with full cache never waste time/VRAM reloading Qwen2.5
    teacher_holder: list[Any] = [teacher_override]

    def _get_teacher() -> Any:
        if teacher_holder[0] is not None:
            return teacher_holder[0]
        if backend == "hf_local":
            teacher_holder[0] = LocalHFTeacher(cfg["teacher"]["hf_local"])
        elif backend == "openai_compat":
            teacher_holder[0] = OpenAICompatTeacher(cfg["teacher"]["openai_compat"])
        return teacher_holder[0]

    has_teacher_backend = teacher_override is not None or backend in {"hf_local", "openai_compat"}

    # Resume from previously completed OR partial hard-negative paraphrases if present
    final_hn_path = out_dir / "hard_neg_paraphrases.parquet"
    partial_path = out_dir / "hard_neg_paraphrases.partial.parquet"
    resumed_from: list[str] = []
    if has_teacher_backend:
        for cand_path in (final_hn_path, partial_path):
            if not cand_path.exists():
                continue
            prev_df = pd.read_parquet(cand_path)
            added_prev = 0
            for r in prev_df.to_dict(orient="records"):
                if len(hard_neg_rows) >= target_hn:
                    break
                q_str = re.sub(r"\s+", " ", str(r.get("question", "")).strip())
                k = normalize_question_key(q_str)
                if not k or k in seen_hn_keys or k in all_forbidden_for_train:
                    continue
                norm_cls = normalize_class_list(r.get("question_class"), allowed)
                if not norm_cls:
                    continue
                seen_hn_keys.add(k)
                hard_neg_rows.append(
                    {
                        "question": q_str,
                        "question_class": norm_cls,
                        "complexity": min(3, max(1, int(r.get("complexity", len(norm_cls))))),
                        "trap_category": str(r.get("trap_category", "teacher_resumed")),
                        "source": str(r.get("source", "teacher_hard_neg")),
                    }
                )
                added_prev += 1
            if added_prev > 0:
                resumed_from.append(f"{cand_path.name}(+{added_prev})")
        if resumed_from:
            print(f"[INFO] Resumed hard-negative paraphrases ({len(hard_neg_rows)}/{target_hn}) from {', '.join(resumed_from)}")

    ckpt_every = int(cfg["teacher"]["soft_labeling"].get("checkpoint_every", 500))
    remaining_needed = max(0, target_hn - len(hard_neg_rows))
    if has_teacher_backend and remaining_needed > 0:
        teacher_obj = _get_teacher()
        plan = build_teacher_generation_plan(
            classes=classes,
            train_df=clean_train,
            target_count=int(remaining_needed * 1.35) + 25,
            paraphrases_per_prompt=int(gen_cfg.get("paraphrases_per_prompt", 5)),
            trap_quotas=gen_cfg["trap_quotas"],
            seed=seed,
        )
        gen_bsz = (
            int(cfg["teacher"]["hf_local"].get("gen_batch_size", 8))
            if backend == "hf_local"
            else int(cfg["teacher"]["openai_compat"].get("max_concurrency", 4))
        )
        last_ckpt_n = len(hard_neg_rows)

        pbar = tqdm(total=target_hn, initial=len(hard_neg_rows), desc="Teacher LLM hard-negative generation")
        for start in range(0, len(plan), gen_bsz):
            if len(hard_neg_rows) >= target_hn:
                break
            batch_plan = plan[start : start + gen_bsz]
            batch_outputs = teacher_obj.generate_paraphrases_batch(batch_plan)
            added_now = 0
            for item, gen_qs in zip(batch_plan, batch_outputs):
                for q in gen_qs:
                    if len(hard_neg_rows) >= target_hn:
                        break
                    if not validate_generated_paraphrase(
                        q,
                        item["target_classes"],
                        item["trap_category"],
                        expect_procedure_trap=bool(item["expect_procedure_trap"]),
                    ):
                        continue
                    q_clean = re.sub(r"\s+", " ", q.strip())
                    key = normalize_question_key(q_clean)
                    if not key or key in seen_hn_keys or key in all_forbidden_for_train:
                        continue
                    seen_hn_keys.add(key)
                    hard_neg_rows.append(
                        {
                            "question": q_clean,
                            "question_class": list(item["target_classes"]),
                            "complexity": min(3, len(item["target_classes"])),
                            "trap_category": item["trap_category"],
                            "source": "teacher_hard_neg",
                        }
                    )
                    added_now += 1
            if added_now:
                pbar.update(added_now)
            if len(hard_neg_rows) - last_ckpt_n >= ckpt_every:
                pd.DataFrame(hard_neg_rows).to_parquet(partial_path, index=False)
                last_ckpt_n = len(hard_neg_rows)
        pbar.close()
        # Flush generated paraphrases immediately so soft-logit interruption never loses generation work
        if hard_neg_rows:
            pd.DataFrame(hard_neg_rows).to_parquet(partial_path, index=False)

    hn_weight = float(cfg["data"].get("hard_neg_sample_weight", 2.0))
    hn_df = pd.DataFrame(hard_neg_rows)
    if not hn_df.empty:
        hn_df["sample_weight"] = hn_weight
    else:
        hn_df = pd.DataFrame(
            columns=["question", "question_class", "complexity", "trap_category", "source", "sample_weight"]
        )

    # 4. Deduplicate Kvasir-VQA-x1 clean_train + unique canonical atomic templates
    data_cfg = cfg["data"]
    base_train_df = deduplicate_train_questions(
        clean_train,
        allowed=allowed,
        deduplicate_exact=bool(data_cfg.get("deduplicate_exact", True)),
        max_exact_duplicates=int(data_cfg.get("max_exact_duplicates", 2)),
    )
    # Remove any accidental overlap with adversarial test set (hard safety check)
    if not base_train_df.empty:
        base_train_df = base_train_df[
            ~base_train_df["question"].map(normalize_question_key).isin(adv_keys)
        ].reset_index(drop=True)

    atomic_rows: list[dict[str, Any]] = []
    if not atomic_train.empty:
        seen_atomic: set[tuple[str, tuple[str, ...]]] = set()
        atomic_up = max(1, int(data_cfg.get("atomic_canonical_upsample", 5)))
        for q, qcs in zip(atomic_train["question"], atomic_train["question_class"]):
            q_str = re.sub(r"\s+", " ", str(q).strip())
            q_key = normalize_question_key(q_str)
            norm_cls = tuple(normalize_class_list(qcs, allowed))
            if not q_key or not norm_cls or q_key in adv_keys:
                continue
            if (q_key, norm_cls) in seen_atomic:
                continue
            seen_atomic.add((q_key, norm_cls))
            for _ in range(atomic_up):
                atomic_rows.append(
                    {
                        "question": q_str,
                        "question_class": list(norm_cls),
                        "complexity": 1,
                        "source": "kvasir_atomic",
                        "trap_category": "atomic_canonical",
                        "sample_weight": 1.0,
                    }
                )
    atomic_df = pd.DataFrame(atomic_rows) if atomic_rows else pd.DataFrame(columns=base_train_df.columns)

    # 5. Teacher LLM Soft Probability Extraction (Resumable Cache) + GT-Verified Protective Blending
    soft_cfg = cfg["teacher"]["soft_labeling"]
    soft_enabled = bool(soft_cfg.get("enabled", True)) and has_teacher_backend
    probe_temp = float(soft_cfg.get("probe_temperature", 1.5))
    prot_eps = float(soft_cfg.get("protective_blend_eps", 0.15))
    clip_eps = float(soft_cfg.get("prob_clip_eps", 0.01))
    soft_cache_path = out_dir / "teacher_soft_cache.parquet"

    def _multihot_matrix(frame: pd.DataFrame) -> np.ndarray:
        mat = np.zeros((len(frame), num_classes), dtype=np.float32)
        for i, qcs in enumerate(frame["question_class"]):
            for c in qcs:
                if c in label2id:
                    mat[i, label2id[c]] = 1.0
        return mat

    teacher_score_stats: dict[str, Any] = {"enabled": soft_enabled, "backend": backend}

    # Attach default columns
    for frame in (base_train_df, atomic_df, hn_df):
        if len(frame):
            frame["has_teacher_soft"] = False
            frame["soft_probs_json"] = ""
        else:
            frame["has_teacher_soft"] = pd.Series(dtype=bool)
            frame["soft_probs_json"] = pd.Series(dtype=str)

    if soft_enabled:
        # 5a. Score hard-negative paraphrases (resumable via teacher_soft_cache.parquet)
        if bool(soft_cfg.get("score_hard_negatives", True)) and len(hn_df) > 0:
            raw_hn, hn_cache_stats = score_questions_resumable(
                hn_df["question"].tolist(),
                classes=classes,
                cache_path=soft_cache_path,
                get_teacher=_get_teacher,
                probe_temperature=probe_temp,
                checkpoint_every=ckpt_every,
            )
            gt_hn = _multihot_matrix(hn_df)
            blended_hn, hn_stats = apply_gt_verified_blending(raw_hn, gt_hn, protective_eps=prot_eps, clip_eps=clip_eps)
            hn_df["has_teacher_soft"] = True
            hn_df["soft_probs_json"] = [json.dumps([round(float(x), 5) for x in row]) for row in blended_hn]
            teacher_score_stats["hard_negatives"] = {**hn_stats, **hn_cache_stats}

        # 5b. Score hardest/stratified unique Kvasir train_sub questions (resumable)
        max_tr_score = int(
            max_score_train_override
            if max_score_train_override is not None
            else soft_cfg.get("max_train_samples_to_score", 5000)
        )
        pick_idx = select_hard_train_indices_for_scoring(base_train_df, classes, max_samples=max_tr_score, seed=seed)
        if pick_idx:
            sub_tr = base_train_df.loc[pick_idx]
            raw_tr, tr_cache_stats = score_questions_resumable(
                sub_tr["question"].tolist(),
                classes=classes,
                cache_path=soft_cache_path,
                get_teacher=_get_teacher,
                probe_temperature=probe_temp,
                checkpoint_every=ckpt_every,
            )
            gt_tr = _multihot_matrix(sub_tr)
            blended_tr, tr_stats = apply_gt_verified_blending(raw_tr, gt_tr, protective_eps=prot_eps, clip_eps=clip_eps)
            base_train_df.loc[pick_idx, "has_teacher_soft"] = True
            base_train_df.loc[pick_idx, "soft_probs_json"] = [
                json.dumps([round(float(x), 5) for x in row]) for row in blended_tr
            ]
            teacher_score_stats["kvasir_train_scored"] = {"count": len(pick_idx), **tr_stats, **tr_cache_stats}
    elif backend == "template_only":
        # Lightweight GT-smoothed soft targets ONLY on hard-negative rows for offline CI/unit tests
        if len(hn_df) > 0:
            gt_hn = _multihot_matrix(hn_df)
            smooth_hn = np.clip(gt_hn * 0.94 + 0.03, clip_eps, 1.0 - clip_eps)
            hn_df["has_teacher_soft"] = True
            hn_df["soft_probs_json"] = [json.dumps([round(float(x), 5) for x in row]) for row in smooth_hn]
            teacher_score_stats["note"] = "template_only mode uses mild GT-smoothed soft targets on seed traps."

    # Release Teacher LLM VRAM immediately once offline generation & soft-logit scoring complete
    if teacher_holder[0] is not None and teacher_override is None:
        teacher_holder[0] = None
        gc.collect()
        try:
            import torch as _torch

            if _torch.cuda.is_available():
                _torch.cuda.empty_cache()
        except Exception:
            pass

    # Save hard-negative table standalone for inspection / ablation
    hn_df.to_parquet(final_hn_path, index=False)
    if partial_path.exists():
        partial_path.unlink()

    # 6. Combine + gently upsample ultra-rare classes
    combined = pd.concat([base_train_df, atomic_df, hn_df], ignore_index=True)
    min_cls_target = int(data_cfg.get("min_class_count_upsample", 300))
    if min_cls_target > 0 and len(combined) > 0:
        rng_up = np.random.default_rng(seed)
        extra_parts: list[pd.DataFrame] = []
        cls_counts_now = Counter(c for qcs in combined["question_class"] for c in qcs)
        for c in classes:
            cnt = cls_counts_now.get(c, 0)
            if 0 < cnt < min_cls_target:
                need = min_cls_target - cnt
                sub_c = combined[combined["question_class"].apply(lambda xs: c in xs)]
                picks = rng_up.choice(sub_c.index.to_numpy(), size=need, replace=True)
                extra_parts.append(sub_c.loc[picks])
        if extra_parts:
            combined = pd.concat([combined, *extra_parts], ignore_index=True)

    # Shuffle deterministically
    combined = combined.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # 7. Hard Leakage & Integrity Assertions
    train_keys_final = {normalize_question_key(q) for q in combined["question"]}
    adv_overlap = train_keys_final & adv_keys
    assert len(adv_overlap) == 0, f"Leakage between router_train_kd and adversarial_routing_test: {len(adv_overlap)}"
    assert combined["complexity"].isin([1, 2, 3]).all(), "Invalid complexity value outside {1, 2, 3}"

    combined.to_parquet(out_dir / "router_train_kd.parquet", index=False)

    # 8. Write comprehensive audit report
    final_cls_counts = Counter(c for qcs in combined["question_class"] for c in qcs)
    adv_cls_counts = Counter(c for qcs in adv_df["question_class"] for c in qcs)
    report = {
        "backend": backend,
        "num_classes": num_classes,
        "classes": classes,
        "rows": {
            "raw_clean_train": len(clean_train),
            "dedup_kvasir_natural": len(base_train_df),
            "atomic_canonical_rows": len(atomic_df),
            "hard_negative_paraphrases": len(hn_df),
            "router_train_kd_total": len(combined),
            "teacher_soft_labeled_rows": int(combined["has_teacher_soft"].sum()),
            "adversarial_routing_test": len(adv_df),
        },
        "leakage_check": {
            "overlap_train_vs_adversarial_test": len(adv_overlap),
            "overlap_hard_neg_vs_val_test": len(
                {normalize_question_key(q) for q in hn_df["question"]} & eval_forbidden
            )
            if len(hn_df)
            else 0,
        },
        "hard_neg_by_trap_category": hn_df["trap_category"].value_counts().to_dict() if len(hn_df) else {},
        "adversarial_by_trap_category": adv_df["trap_category"].value_counts().to_dict() if len(adv_df) else {},
        "adversarial_procedure_trap_count": int(adv_df["is_procedure_trap"].sum()) if len(adv_df) else 0,
        "train_complexity_dist": {str(k): int(v) for k, v in combined["complexity"].value_counts().sort_index().items()},
        "train_class_counts": {c: int(final_cls_counts.get(c, 0)) for c in classes},
        "adversarial_class_counts": {c: int(adv_cls_counts.get(c, 0)) for c in classes},
        "teacher_soft_scoring": teacher_score_stats,
    }
    (out_dir / "router_kd_data_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 Step 1.1: Offline Teacher Paraphrase & Soft-Logit Generator")
    parser.add_argument("--config", type=Path, default=Path("configs/router_kd.yaml"))
    parser.add_argument("--phase0-dir", type=Path, default=None, help="Path to Phase 0 processed/ directory")
    parser.add_argument("--work-dir", type=Path, default=None, help="Output work directory for Phase 1 artifacts")
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        choices=["hf_local", "openai_compat", "template_only"],
        help="Override teacher backend in router_kd.yaml",
    )
    parser.add_argument("--target-hard-negatives", type=int, default=None)
    parser.add_argument("--max-score-train", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    phase0_dir = args.phase0_dir or Path(cfg["paths"]["phase0_processed_dir"])
    work_dir = args.work_dir or Path(cfg["paths"]["work_dir"])

    report = run_gen_paraphrase_kd(
        cfg,
        phase0_dir=phase0_dir,
        work_dir=work_dir,
        backend_override=args.backend,
        max_hard_negatives_override=args.target_hard_negatives,
        max_score_train_override=args.max_score_train,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
