"""Self-check unit and integration tests for Phase 0 (Data Hygiene & Orientation-Safe Augmentation)."""

from __future__ import annotations

import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from src.data.clean_and_context import (
    align_and_normalize_original,
    build_eval_subset,
    build_image_context_gt,
    check_row_consistency,
    extract_atomic_canonical_df,
    normalize_atomic_pair,
    resynthesize_clean_answer,
    run_clean_and_context,
)
from src.data.download_and_audit import audit_train_test_leakage, stratified_image_split
from src.data.safe_augment import augment_image_safe, deterministic_seed, run_safe_augment


def test_typo_unit_and_paris_normalization() -> None:
    stats: Counter[str] = Counter()
    p1 = normalize_atomic_pair("How many instrumnets are in the image?", "1", "instrument_count", stats=stats)
    assert p1["q"] == "How many instruments are in the image?"

    p2 = normalize_atomic_pair(
        "Where in the image is the anatomical landmark?",
        "center-left; lower-rigth; upper-right",
        "landmark_location",
        stats=stats,
    )
    assert p2["a"] == "center-left; lower-right; upper-right"

    p3 = normalize_atomic_pair("What is the size of the polyp?", "11-20mm;5-10mm;>20", "polyp_size", stats=stats)
    assert p3["a"] == "11-20mm; 5-10mm; >20mm"

    p4 = normalize_atomic_pair("What is the size of the polyp?", "<5", "polyp_size", stats=stats)
    assert p4["a"] == "<5mm"

    p5 = normalize_atomic_pair("What type of polyp is present?", "paris iia", "polyp_type", stats=stats)
    assert p5["a"] == "Paris IIa"
    assert stats["q_typo:instrumnets->instruments"] == 1
    assert stats["a_typo:lower-rigth->lower-right"] == 1


def test_consistency_checker_on_real_kvasir_vqa_x1_examples() -> None:
    # 1. Real contradictions observed directly in SimulaMet/Kvasir-VQA-x1
    bad_cases = [
        (
            [
                {"q": "What type of procedure is the image taken from?", "a": "gastroscopy"},
                {"q": "Is there a green/black box artefact?", "a": "yes"},
            ],
            ["procedure_type", "box_artifact_presence"],
            "Gastroscopy findings show no green/black box artifact present.",
            "contradict:box_artifact_yes_vs_negated",
        ),
        (
            [
                {"q": "Have all polyps been removed?", "a": "no"},
                {"q": "How many findings are present?", "a": "1"},
            ],
            ["polyp_removal_status", "finding_count"],
            "No residual polyps identified, one lesion observed",
            "contradict:polyp_not_removed_vs_no_residual",
        ),
        (
            [
                {"q": "Is there text?", "a": "yes"},
                {"q": "How many instrumnets are in the image?", "a": "0"},
            ],
            ["text_presence", "instrument_count"],
            "No text is visible and no surgical instruments are present",
            "contradict:text_yes_vs_negated",
        ),
        (
            [
                {"q": "What type of polyp is present?", "a": "none"},
                {"q": "What is the size of the polyp?", "a": "none"},
                {"q": "Are there any abnormalities in the image? Check all that are present.", "a": "ulcerative colitis"},
            ],
            ["polyp_type", "polyp_size", "abnormality_presence"],
            "No polyps identified with no abnormalities noted.",
            "contradict:abnormality_ulcerative colitis_vs_none",
        ),
        (
            [
                {"q": "How many polyps are in the image?", "a": "0"},
                {"q": "Are there any abnormalities in the image? Check all that are present.", "a": "ulcerative colitis"},
            ],
            ["polyp_count", "abnormality_presence"],
            "No polyps identified with no evidence of inflammatory bowel disease",
            "contradict:ulcerative_colitis_negated",
        ),
        (
            [
                {"q": "How many findings are present?", "a": "1"},
                {"q": "Where in the image is the anatomical landmark?", "a": "none"},
                {"q": "Are there any instruments in the image? Check all that are present.", "a": "none"},
            ],
            ["finding_count", "landmark_location", "instrument_presence"],
            "No findings, no anatomical landmarks, and no instruments are visible in the image.",
            "contradict:finding_count_1_vs_none",
        ),
        (
            [
                {"q": "What color is the abnormality? If more than one separate with ;", "a": "pink; red"},
                {"q": "What is the size of the polyp?", "a": "none"},
                {"q": "Are there any instruments in the image? Check all that are present.", "a": "none"},
            ],
            ["abnormality_color", "polyp_size", "instrument_presence"],
            "No polyp is present and no instruments are visible in the image.",
            "omit:abnormality_color",
        ),
    ]
    for orig, qcs, ans, expected_reason in bad_cases:
        norm = align_and_normalize_original(orig, qcs)
        reasons = check_row_consistency(norm, ans, check_omissions=True)
        assert expected_reason in reasons, f"Expected {expected_reason!r} in {reasons!r} for: {ans!r}"

    # 2. Clean real Kvasir-VQA-x1 rows must have ZERO false positives
    good_cases = [
        (
            [
                {"q": "Are there any abnormalities in the image? Check all that are present.", "a": "oesophagitis"},
                {"q": "What type of polyp is present?", "a": "none"},
                {"q": "Are there any anatomical landmarks in the image? Check all that are present.", "a": "z-line"},
            ],
            ["abnormality_presence", "polyp_type", "landmark_presence"],
            "Evidence of oesophagitis is present with no polyps identified and the z-line is visible.",
        ),
        (
            [
                {"q": "Have all polyps been removed?", "a": "no"},
                {"q": "Is there text?", "a": "yes"},
                {"q": "Where in the image is the abnormality?", "a": "center; upper-center"},
            ],
            ["polyp_removal_status", "text_presence", "abnormality_location"],
            "Polyps remain present, text is visible, and the abnormality is located in the central and upper-center regions.",
        ),
        (
            [
                {"q": "Have all polyps been removed?", "a": "not relevant"},
                {"q": "What is the size of the polyp?", "a": "none"},
            ],
            ["polyp_removal_status", "polyp_size"],
            "No residual polyp tissue identified, no polyps seen",
        ),
        (
            [
                {"q": "Is there a green/black box artefact?", "a": "yes"},
                {"q": "What type of polyp is present?", "a": "paris ip"},
                {"q": "What type of polyp is present?", "a": "paris is"},
            ],
            ["box_artifact_presence", "polyp_type", "polyp_type"],
            "Evidence of a green/black box artefact is noted, with presence of Paris IP and Paris IS polyps.",
        ),
        (
            [
                {"q": "Are there any abnormalities in the image? Check all that are present.", "a": "polyp"},
                {"q": "Are there any instruments in the image? Check all that are present.", "a": "none"},
            ],
            ["abnormality_presence", "instrument_presence"],
            "A polyp is visible and no other abnormalities or instruments are present.",
        ),
    ]
    for orig, qcs, ans in good_cases:
        norm = align_and_normalize_original(orig, qcs)
        reasons = check_row_consistency(norm, ans, check_omissions=True)
        assert reasons == [], f"False positive {reasons!r} on clean row: {ans!r}"


def test_decoupled_5dim_context_and_multi_value_canonical() -> None:
    rows = [
        # Non-polyp abnormality (ulcerative colitis): MUST set has_polyp=0, has_abnormality=1
        {
            "img_id": "img_uc",
            "original_clean_json": json.dumps(
                [
                    {"q": "Are there any abnormalities in the image?", "a": "ulcerative colitis", "question_class": "abnormality_presence"},
                    {"q": "Where in the image is the abnormality?", "a": "center; lower-right", "question_class": "abnormality_location"},
                    {"q": "What type of polyp is present?", "a": "none", "question_class": "polyp_type"},
                    {"q": "What type of procedure is the image taken from?", "a": "colonoscopy", "question_class": "procedure_type"},
                ]
            ),
        },
        # Normal gastroscopy with z-line landmark
        {
            "img_id": "img_zline",
            "original_clean_json": json.dumps(
                [
                    {"q": "Are there any anatomical landmarks in the image?", "a": "z-line", "question_class": "landmark_presence"},
                    {"q": "What type of procedure is the image taken from?", "a": "gastroscopy", "question_class": "procedure_type"},
                ]
            ),
        },
        # Multi-polyp + instrument image (two Paris types for same question)
        {
            "img_id": "img_polyp_multi",
            "original_clean_json": json.dumps(
                [
                    {"q": "What type of polyp is present?", "a": "Paris Ip", "question_class": "polyp_type"},
                    {"q": "What type of polyp is present?", "a": "Paris Is", "question_class": "polyp_type"},
                    {"q": "Are there any instruments in the image?", "a": "tube", "question_class": "instrument_presence"},
                    {"q": "What type of procedure is the image taken from?", "a": "colonoscopy", "question_class": "procedure_type"},
                ]
            ),
        },
    ]
    df = pd.DataFrame(rows)
    ctx = build_image_context_gt({"train_sub": df}).set_index("img_id")

    assert ctx.loc["img_uc", "has_polyp"] == 0
    assert ctx.loc["img_uc", "has_abnormality"] == 1
    assert ctx.loc["img_uc", "has_landmark"] == -1
    assert ctx.loc["img_uc", "has_instrument"] == -1
    assert ctx.loc["img_uc", "procedure_type"] == "colonoscopy"

    assert ctx.loc["img_zline", "has_polyp"] == -1
    assert ctx.loc["img_zline", "has_abnormality"] == -1
    assert ctx.loc["img_zline", "has_landmark"] == 1
    assert ctx.loc["img_zline", "procedure_type"] == "gastroscopy"

    assert ctx.loc["img_polyp_multi", "has_polyp"] == 1
    assert ctx.loc["img_polyp_multi", "has_abnormality"] == 1
    assert ctx.loc["img_polyp_multi", "has_instrument"] == 1

    # Verify multi-value merge for CANONICAL mode
    atomic = extract_atomic_canonical_df(df, "[MODE: CANONICAL]")
    polyp_row = atomic[(atomic["img_id"] == "img_polyp_multi") & (atomic["question"] == "What type of polyp is present?")]
    assert len(polyp_row) == 1
    assert polyp_row.iloc[0]["answer"] == "Paris Ip; Paris Is"
    assert polyp_row.iloc[0]["mode"] == "CANONICAL"


def test_stratified_group_split_and_leakage_audit() -> None:
    records = []
    # 20 unique images (10 polyp, 10 ulcerative colitis), 3 rows per image
    for i in range(20):
        img_id = f"img_{i:02d}"
        is_polyp = i < 10
        orig = json.dumps(
            [{"q": "Are there any abnormalities in the image?", "a": "polyp" if is_polyp else "ulcerative colitis"}]
        )
        for comp in (1, 2, 3):
            records.append(
                {
                    "img_id": img_id,
                    "complexity": comp,
                    "question": f"Q{comp}",
                    "answer": "Polyp present." if is_polyp else "Ulcerative colitis present.",
                    "original": orig,
                    "question_class": ["abnormality_presence"],
                }
            )
    train_df = pd.DataFrame(records)
    tr_sub, va_sub, manifest = stratified_image_split(train_df, val_ratio=0.20, seed=42)
    assert set(tr_sub["img_id"]).isdisjoint(set(va_sub["img_id"]))
    assert va_sub["img_id"].nunique() == 4
    # Stratified: 2 polyp + 2 ulcerative_colitis in val_sub
    val_classes = manifest[manifest["split"] == "val_sub"]["primary_class"].value_counts().to_dict()
    assert val_classes == {"polyp": 2, "ulcerative_colitis": 2}

    # Test leakage detector catches overlapping img_id
    fake_test = pd.DataFrame([{"img_id": "img_00"}, {"img_id": "img_99"}])
    leak = audit_train_test_leakage(train_df, fake_test)
    assert leak["overlap_image_count"] == 1
    assert leak["overlap_img_ids_sample"] == ["img_00"]


def test_orientation_preserving_augmentation() -> None:
    # Asymmetric quadrant image: bright red patch ONLY in upper-left, bright blue ONLY in lower-right
    arr = np.full((120, 120, 3), 20, dtype=np.uint8)
    arr[5:45, 5:45] = [230, 20, 20]      # upper-left = RED
    arr[75:115, 75:115] = [20, 20, 230]  # lower-right = BLUE
    orig = Image.fromarray(arr, mode="RGB")

    # Determinism check
    s1 = deterministic_seed(2026, "img_demo", 1)
    im_a, p_a = augment_image_safe(orig, seed=s1)
    im_b, p_b = augment_image_safe(orig, seed=s1)
    assert np.array_equal(np.asarray(im_a), np.asarray(im_b))
    assert p_a == p_b

    # Spatial orientation check across 10 seeds (proves NO flip / NO rotation / NO crop)
    for v in range(1, 11):
        seed = deterministic_seed(2026, "img_demo", v)
        aug, _ = augment_image_safe(orig, seed=seed)
        assert aug.size == orig.size
        a_np = np.asarray(aug, dtype=np.float32)
        ul = a_np[10:40, 10:40].mean(axis=(0, 1))
        lr = a_np[80:110, 80:110].mean(axis=(0, 1))
        assert ul[0] > ul[2] + 100, f"Upper-left lost red dominance on seed {v}: {ul}"
        assert lr[2] > lr[0] + 100, f"Lower-right lost blue dominance on seed {v}: {lr}"


def test_end_to_end_phase0_clean_and_augment() -> None:
    cfg = yaml.safe_load(Path("configs/data_config.yaml").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        work_dir = Path(tmp)
        proc_dir = work_dir / "processed"
        img_dir = work_dir / "images/original"
        proc_dir.mkdir(parents=True)
        img_dir.mkdir(parents=True)

        # Create 3 tiny images
        for iid in ("tr1", "va1", "te1"):
            Image.new("RGB", (64, 64), color=(120, 80, 70)).save(img_dir / f"{iid}.jpg", "JPEG")

        pd.DataFrame(
            [
                {"img_id": "tr1", "split": "train_sub", "primary_class": "polyp", "image_exists": True},
                {"img_id": "va1", "split": "val_sub", "primary_class": "oesophagitis", "image_exists": True},
                {"img_id": "te1", "split": "test", "primary_class": "ulcerative_colitis", "image_exists": True},
            ]
        ).to_parquet(proc_dir / "split_manifest.parquet", index=False)

        # Train has 1 clean row + 1 contradictory row; test has 1 contradictory row (MUST stay untouched!)
        pd.DataFrame(
            [
                {
                    "img_id": "tr1",
                    "complexity": 1,
                    "question": "What type of polyp is present?",
                    "answer": "A Paris IIa polyp is observed.",
                    "original": json.dumps([{"q": "What type of polyp is present?", "a": "paris iia"}]),
                    "question_class": ["polyp_type"],
                },
                {
                    "img_id": "tr1",
                    "complexity": 2,
                    "question": "Is there text and a box artefact?",
                    "answer": "No text and no box artifact present.",
                    "original": json.dumps([{"q": "Is there text?", "a": "yes"}, {"q": "Is there a green/black box artefact?", "a": "yes"}]),
                    "question_class": ["text_presence", "box_artifact_presence"],
                },
            ]
        ).to_parquet(proc_dir / "raw_train_sub.parquet", index=False)

        pd.DataFrame(
            [
                {
                    "img_id": "va1",
                    "complexity": 1,
                    "question": "Which landmark is visible?",
                    "answer": "Z-line is visible.",
                    "original": json.dumps([{"q": "Are there any anatomical landmarks in the image?", "a": "z-line"}]),
                    "question_class": ["landmark_presence"],
                }
            ]
        ).to_parquet(proc_dir / "raw_val_sub.parquet", index=False)

        pd.DataFrame(
            [
                {
                    "img_id": "te1",
                    "complexity": 2,
                    "question": "Is there ulcerative colitis?",
                    "answer": "No abnormalities noted.",
                    "original": json.dumps([{"q": "Are there any abnormalities in the image?", "a": "ulcerative colitis"}]),
                    "question_class": ["abnormality_presence"],
                }
            ]
        ).to_parquet(proc_dir / "raw_test.parquet", index=False)

        report = run_clean_and_context(cfg, work_dir)
        assert report["rows"]["clean_train"] == 1
        assert report["rows"]["train_flagged"] == 1
        # Official test MUST NOT be modified or dropped even if flagged
        test_out = pd.read_parquet(proc_dir / "test.parquet")
        assert len(test_out) == 1
        assert test_out.iloc[0]["answer"] == "No abnormalities noted."
        assert not bool(test_out.iloc[0]["is_consistent"])

        # Atomic CANONICAL retains all 3 distinct atomic facts from tr1
        atomic_tr = pd.read_parquet(proc_dir / "atomic_train.parquet")
        assert len(atomic_tr) == 3

        # Check resynthesizer outputs valid text
        synth = resynthesize_clean_answer([{"q": "Is there text?", "a": "yes", "question_class": "text_presence"}])
        assert "text is visible" in synth.lower()

        # Run safe augmentation end-to-end
        aug_summary = run_safe_augment(cfg, work_dir, overwrite=True)
        assert aug_summary["total_augmented_images"] == 6
        assert aug_summary["missing_originals"] == 0


def test_v2_fixes_1_to_6() -> None:
    # Fix #1: "Not all polyps were completely removed" MUST NOT be flagged as contradiction
    norm = align_and_normalize_original(
        [
            {"q": "Have all polyps been removed?", "a": "no"},
            {"q": "Is there text?", "a": "yes"},
            {"q": "What type of procedure is the image taken from?", "a": "colonoscopy"},
        ],
        ["polyp_removal_status", "text_presence", "procedure_type"],
    )
    ans_ok = "Not all polyps were completely removed, text is present in the image, and the image is from a colonoscopy procedure."
    assert check_row_consistency(norm, ans_ok, check_omissions=True) == []
    ans_bad = "All polyps have been completely removed, text is present in the image, and the image is from a colonoscopy procedure."
    assert "contradict:polyp_not_removed_vs_no_residual" in check_row_consistency(norm, ans_bad, check_omissions=True)

    # Fix #2 & #3: 1 unique row per img_id even with overlap + host_qa enrichment + -1 unobserved dims
    tr_df = pd.DataFrame([
        {
            "img_id": "img_ov",
            "original_clean_json": json.dumps([
                {"q": "Is there text?", "a": "yes", "question_class": "text_presence"},
            ]),
        }
    ])
    te_df = pd.DataFrame([
        {
            "img_id": "img_ov",
            "original_clean_json": json.dumps([
                {"q": "What type of polyp is present?", "a": "Paris IIa", "question_class": "polyp_type"},
            ]),
        },
        {
            "img_id": "img_te_only",
            "original_clean_json": json.dumps([
                {"q": "Are there any anatomical landmarks in the image?", "a": "z-line", "question_class": "landmark_presence"},
            ]),
        },
    ])
    disjoint_df = te_df[te_df["img_id"] == "img_te_only"].copy()
    manifest = pd.DataFrame([
        {"img_id": "img_ov", "split": "train_sub", "in_official_test": True},
        {"img_id": "img_te_only", "split": "test_disjoint", "in_official_test": True},
    ])
    host_qa = pd.DataFrame([
        {"img_id": "img_ov", "question": "What type of procedure is the image taken from?", "answer": "colonoscopy", "source": "HyperKvasir"},
    ])
    ctx = build_image_context_gt(
        {"train_sub": tr_df, "test": te_df, "test_disjoint": disjoint_df},
        split_manifest=manifest,
        host_qa_df=host_qa,
    ).set_index("img_id")
    assert len(ctx) == 2
    assert ctx.loc["img_ov", "split"] == "train_sub"
    assert bool(ctx.loc["img_ov", "in_official_test"]) is True
    assert ctx.loc["img_ov", "procedure_type"] == "colonoscopy"
    assert ctx.loc["img_ov", "has_polyp"] == -1
    assert ctx.loc["img_te_only", "has_landmark"] == 1
    assert ctx.loc["img_te_only", "has_instrument"] == -1

    # Fix #4 & #6: aug_manifest strictly deduplicated + single-pass JPEG save
    cfg = yaml.safe_load(Path("configs/data_config.yaml").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        wd = Path(tmp)
        (wd / "processed").mkdir(parents=True)
        (wd / "images/original").mkdir(parents=True)
        for iid in ("img_ov", "img_te_only"):
            Image.new("RGB", (64, 64), color=(150, 90, 80)).save(wd / "images/original" / f"{iid}.jpg", "JPEG")
        pd.DataFrame([
            {"img_id": "img_ov", "split": "train_sub"},
            {"img_id": "img_ov", "split": "test"},
            {"img_id": "img_te_only", "split": "test_disjoint"},
        ]).to_parquet(wd / "processed/split_manifest.parquet", index=False)
        summary = run_safe_augment(cfg, wd, overwrite=True)
        assert summary["total_augmented_images"] == 4
        assert summary["generated_now"] == 4
        assert summary["unique_source_images"] == 2
        aug_m = pd.read_parquet(wd / "processed/aug_manifest.parquet")
        assert len(aug_m) == 4
        assert len(aug_m[aug_m["img_id"] == "img_ov"]) == 2
        assert bool(aug_m[aug_m["img_id"] == "img_ov"]["in_official_test"].iloc[0]) is True


if __name__ == "__main__":
    test_typo_unit_and_paris_normalization()
    test_consistency_checker_on_real_kvasir_vqa_x1_examples()
    test_decoupled_5dim_context_and_multi_value_canonical()
    test_stratified_group_split_and_leakage_audit()
    test_orientation_preserving_augmentation()
    test_end_to_end_phase0_clean_and_augment()
    test_v2_fixes_1_to_6()
    print("ALL PHASE 0 TESTS PASSED!")
