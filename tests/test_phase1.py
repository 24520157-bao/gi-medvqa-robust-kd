"""Self-check unit and integration tests for Phase 1 (Distilled Neural Router & Aspect Decomposer).

Runs 100% offline on CPU in seconds using a tiny random-init DeBERTa-v2 config and a tiny local
WordLevel tokenizer so zero HuggingFace downloads are needed during CI/verification.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import DebertaV2Config, PreTrainedTokenizerFast

from src.router.gen_paraphrase_kd import (
    apply_gt_verified_blending,
    build_adversarial_routing_test_set,
    deduplicate_train_questions,
    normalize_question_key,
    parse_json_question_list,
    run_gen_paraphrase_kd,
    score_questions_resumable,
    validate_generated_paraphrase,
)
from src.router.infer_router import NeuralRouter, V7RegexRouter
from src.router.model import (
    MultiTaskDebertaRouter,
    RouterKDLoss,
    get_control_group,
    load_router_checkpoint,
    save_router_checkpoint,
)
from src.router.train_router_kd import (
    evaluate_binary_predictions,
    run_train_router_kd,
    tune_per_class_thresholds,
)


TEST_CLASSES = sorted(
    [
        "abnormality_color",
        "abnormality_location",
        "abnormality_presence",
        "box_artifact_presence",
        "finding_count",
        "finding_presence",
        "instrument_count",
        "instrument_location",
        "instrument_presence",
        "landmark_color",
        "landmark_location",
        "landmark_presence",
        "polyp_count",
        "polyp_removal_status",
        "polyp_size",
        "polyp_type",
        "procedure_type",
        "text_presence",
    ]
)


def _make_offline_tiny_encoder_and_tokenizer(texts: list[str]) -> tuple[DebertaV2Config, PreTrainedTokenizerFast]:
    """Build a tiny 2-layer DeBERTa-v2 config + local WordLevel tokenizer for offline CPU tests."""
    vocab: dict[str, int] = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3}
    for t in texts:
        for tok in t.lower().replace("?", " ?").replace(",", " ,").replace(".", " .").split():
            if tok not in vocab:
                vocab[tok] = len(vocab)
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok_backend.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )
    enc_cfg = DebertaV2Config(
        vocab_size=len(vocab) + 8,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=128,
        type_vocab_size=0,
    )
    return enc_cfg, fast_tok


def test_router_kd_loss_math_and_gradients() -> None:
    torch.manual_seed(0)
    B, C = 6, 8
    class_logits = torch.randn(B, C, requires_grad=True)
    comp_logits = torch.randn(B, 3, requires_grad=True)
    class_targets = torch.zeros(B, C)
    class_targets[torch.arange(B), torch.arange(B) % C] = 1.0
    comp_targets = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long)

    # First 3 samples have real Teacher soft probabilities; last 3 do not
    teacher_probs = torch.clamp(class_targets * 0.85 + 0.05, 0.01, 0.99)
    has_soft = torch.tensor([True, True, True, False, False, False])
    sample_w = torch.tensor([2.0, 2.0, 2.0, 1.0, 1.0, 1.0])

    loss_fn = RouterKDLoss(lambda_kd=0.5, temperature=2.0, gamma_complexity=0.3, unlabeled_soft_mode="bce_only")
    loss, metrics = loss_fn(
        class_logits,
        comp_logits,
        class_targets,
        comp_targets,
        teacher_soft_probs=teacher_probs,
        has_teacher_soft=has_soft,
        sample_weight=sample_w,
    )
    assert torch.isfinite(loss) and loss.item() > 0.0
    assert abs(metrics["kd_fraction"] - 0.5) < 1e-6
    assert metrics["loss_kl"] > 0.0
    loss.backward()
    assert class_logits.grad is not None and torch.isfinite(class_logits.grad).all()
    assert comp_logits.grad is not None and torch.isfinite(comp_logits.grad).all()

    # Exact zero KL when student logits exactly match teacher logits at T=2.0
    p_exact = torch.tensor([[0.9, 0.1, 0.2, 0.8]])
    z_exact = torch.logit(p_exact)
    kl_zero = loss_fn._bernoulli_kl_per_sample(z_exact, p_exact)
    assert float(kl_zero.item()) < 1e-5, f"Expected near-zero KL for identical distributions, got {kl_zero.item()}"

    # Extreme logits (e.g., +/-30) must NEVER produce NaN/Inf
    extreme_logits = torch.tensor([[30.0, -30.0, 25.0, -25.0]], requires_grad=True)
    kl_ext = loss_fn._bernoulli_kl_per_sample(extreme_logits, p_exact)
    assert torch.isfinite(kl_ext).all()
    kl_ext.sum().backward()
    assert torch.isfinite(extreme_logits.grad).all()


def test_gt_verified_protective_blending() -> None:
    gt = np.array([[1.0, 0.0, 1.0, 0.0]], dtype=np.float32)
    # Col 0: Teacher agrees (0.91); Col 1: Teacher agrees (0.08);
    # Col 2: Teacher hallucinates flip (0.10 vs GT=1); Col 3: Teacher hallucinates flip (0.90 vs GT=0)
    raw = np.array([[0.91, 0.08, 0.10, 0.90]], dtype=np.float32)
    blended, stats = apply_gt_verified_blending(raw, gt, protective_eps=0.15, clip_eps=0.01)

    assert np.isclose(blended[0, 0], 0.91, atol=1e-4)  # preserved
    assert np.isclose(blended[0, 1], 0.08, atol=1e-4)  # preserved
    assert np.isclose(blended[0, 2], 0.85 + 0.15 * 0.10, atol=1e-4)  # protected > 0.5
    assert np.isclose(blended[0, 3], 0.15 * 0.90, atol=1e-4)  # protected < 0.5
    assert stats["overall_agreement_rate"] == 0.5
    assert stats["overall_flip_rate"] == 0.5


def test_json_parser_and_paraphrase_validator() -> None:
    raw = """```json
    [
      "Is there any remaining polyp tissue after the procedure?",
      "Did the procedure completely remove all polyps?"
    ]
    ```"""
    parsed = parse_json_question_list(raw)
    assert len(parsed) == 2
    assert validate_generated_paraphrase(
        parsed[0], ["polyp_removal_status"], "temporal_procedure_trap", expect_procedure_trap=True
    )
    # Reject leaked colonoscopy/gastroscopy question when procedure_type is NOT in target classes
    assert not validate_generated_paraphrase(
        "Is this a colonoscopy or gastroscopy procedure?",
        ["polyp_removal_status"],
        "temporal_procedure_trap",
        expect_procedure_trap=True,
    )
    # Reject polyp mention in non-polyp abnormality trap
    assert not validate_generated_paraphrase(
        "Where is the polyp located in the frame?",
        ["abnormality_location"],
        "non_polyp_abnormality_trap",
    )


def test_v7_regex_router_reproduces_documented_paper275_bugs() -> None:
    v7 = V7RegexRouter(known_classes=TEST_CLASSES)

    # Bug 1: Branch-ordering bug — "after the procedure" falsely routed to procedure_type!
    cls_pred, _ = v7.route_one("Have all polyps been removed after the procedure?")
    assert cls_pred == ["procedure_type"], f"Expected v7 branch-ordering bug -> procedure_type, got {cls_pred}"

    # Bug 2: Missing landmark_presence branch -> never predicts landmark_presence!
    lm_pred, _ = v7.route_one("Is the Z-line or any anatomical landmark visible?")
    assert "landmark_presence" not in lm_pred

    # Bug 3: Single-branch collapse on Complexity 3 questions
    c3_pred, c3_comp = v7.route_one(
        "What type of procedure is this, what is the size of the polyp, and is there text?"
    )
    assert len(c3_pred) == 1 and c3_comp == 1

    # Verify decoupled Phase 3 control-group mapping fixes abnormality_location coupling
    assert get_control_group("abnormality_location") == "abnormality"
    assert get_control_group("polyp_size") == "polyp"
    assert get_control_group("landmark_presence") == "landmark"
    assert get_control_group("text_presence") == "direct"


def test_adversarial_test_set_and_threshold_tuner() -> None:
    adv = build_adversarial_routing_test_set(TEST_CLASSES, forbidden_keys=set(), seed=9999, size_target=480)
    assert len(adv) >= 250
    assert adv["is_procedure_trap"].sum() >= 50
    assert set(adv["complexity"].unique()) == {1, 2, 3}
    # Verify V7RegexRouter suffers substantial branch-ordering errors on adversarial procedure traps
    v7 = V7RegexRouter(known_classes=TEST_CLASSES)
    y_true = np.zeros((len(adv), len(TEST_CLASSES)), dtype=np.int64)
    l2i = {c: i for i, c in enumerate(TEST_CLASSES)}
    for i, qcs in enumerate(adv["question_class"]):
        for c in qcs:
            y_true[i, l2i[c]] = 1
    y_v7, c_v7 = v7.predict_batch(adv["question"].tolist(), TEST_CLASSES)
    v7_eval = evaluate_binary_predictions(y_true, y_v7, adv["complexity"].to_numpy(), c_v7, TEST_CLASSES, meta_df=adv)
    assert v7_eval["branch_ordering_error_rate_pct"] > 50.0
    assert v7_eval["per_class"]["landmark_presence"]["f1"] == 0.0

    # Verify threshold tuner improves F1 when probabilities are shifted
    rng = np.random.default_rng(7)
    yt = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=np.float32)
    yp = np.array([[0.35, 0.1], [0.40, 0.2], [0.15, 0.85], [0.10, 0.90]], dtype=np.float32)
    tuned = tune_per_class_thresholds(yt, yp, ["cls_a", "cls_b"], t_min=0.15, t_max=0.85, t_step=0.05)
    assert tuned["cls_a"] <= 0.35
    assert 0.25 <= tuned["cls_b"] <= 0.85


def test_deduplicate_resolves_complexity_conflicts() -> None:
    """Identical question text with C2 vs C3 (duplicate class in original) resolves to 1 consistent complexity."""
    df = pd.DataFrame(
        [
            {
                "question": "Is there a green/black box artefact and what type of polyp is present?",
                "question_class": ["box_artifact_presence", "polyp_type", "polyp_type"],
                "complexity": 3,
            },
            {
                "question": "Is there a green/black box artefact and what type of polyp is present?",
                "question_class": ["box_artifact_presence", "polyp_type"],
                "complexity": 2,
            },
            {
                "question": "Is there a green/black box artefact and what type of polyp is present?",
                "question_class": ["box_artifact_presence", "polyp_type"],
                "complexity": 2,
            },
            {
                "question": "Tie question for complexity check?",
                "question_class": ["text_presence", "polyp_size", "polyp_size"],
                "complexity": 3,
            },
            {
                "question": "Tie question for complexity check?",
                "question_class": ["text_presence", "polyp_size"],
                "complexity": 2,
            },
        ]
    )
    out = deduplicate_train_questions(df, allowed=set(TEST_CLASSES), deduplicate_exact=True)
    assert len(out) == 2
    by_q = {r["question"]: r["complexity"] for r in out.to_dict(orient="records")}
    assert by_q["Is there a green/black box artefact and what type of polyp is present?"] == 2
    # Equal tie between C2 and C3 for a 2-class question resolves cleanly to len(maj_cls)=2
    assert by_q["Tie question for complexity check?"] == 2


def test_resumable_soft_logit_cache() -> None:
    """score_questions_resumable persists chunked raw probabilities and skips cached questions without loading Teacher."""
    classes = ["procedure_type", "polyp_removal_status", "landmark_presence"]

    class _CountingTeacher:
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def score_questions(self, questions: list[str], cls_list: list[str], probe_temperature: float = 1.5) -> np.ndarray:
            self.calls.append(list(questions))
            return np.full((len(questions), len(cls_list)), 0.77, dtype=np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        cache_path = Path(tmp) / "teacher_soft_cache.parquet"
        mock_teacher = _CountingTeacher()

        # Run 1: 4 questions with checkpoint_every=2 -> 2 chunks written to cache
        qs1 = ["Question A?", "Question B?", "Question C?", "Question D?"]
        p1, st1 = score_questions_resumable(
            qs1, classes, cache_path, get_teacher=lambda: mock_teacher, checkpoint_every=2
        )
        assert p1.shape == (4, 3)
        assert st1 == {"cache_hits": 0, "newly_scored": 4}
        assert len(mock_teacher.calls) == 2
        assert cache_path.exists()

        # Run 2: 2 cached + 1 new -> only the 1 new question is scored
        qs2 = ["Question A?", "Question C?", "Question E?"]
        p2, st2 = score_questions_resumable(
            qs2, classes, cache_path, get_teacher=lambda: mock_teacher, checkpoint_every=2
        )
        assert p2.shape == (3, 3)
        assert st2 == {"cache_hits": 2, "newly_scored": 1}
        assert mock_teacher.calls[-1] == ["Question E?"]

        # Run 3: 100% cached -> get_teacher() is NEVER even invoked!
        def _fail_if_called() -> None:
            raise AssertionError("get_teacher should not be called when all questions are cached!")

        p3, st3 = score_questions_resumable(
            ["Question A?", "Question E?"], classes, cache_path, get_teacher=_fail_if_called, checkpoint_every=2
        )
        assert p3.shape == (2, 3)
        assert st3 == {"cache_hits": 2, "newly_scored": 0}


def test_end_to_end_phase1_offline_pipeline() -> None:
    """Full end-to-end Phase 1 test: Step 1.1 (template_only) -> Step 1.2 (mini train + test_disjoint) -> NeuralRouter."""
    cfg = yaml.safe_load(Path("configs/router_kd.yaml").read_text(encoding="utf-8"))
    cfg["data"]["min_class_count_upsample"] = 4
    cfg["data"]["atomic_canonical_upsample"] = 2
    cfg["teacher"]["adversarial_test"]["size_target"] = 120
    cfg["training"]["batch_size"] = 16
    cfg["training"]["eval_batch_size"] = 32
    cfg["training"]["epochs"] = 2
    cfg["training"]["num_workers"] = 0

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        phase0_dir = root / "phase0_processed"
        work_dir = root / "phase1_work"
        phase0_dir.mkdir(parents=True)

        # Write synthetic Phase 0 v2 processed artifacts (including test_disjoint.parquet)
        qc_meta = {
            "num_classes": len(TEST_CLASSES),
            "classes": TEST_CLASSES,
            "id2label": {str(i): c for i, c in enumerate(TEST_CLASSES)},
            "label2id": {c: i for i, c in enumerate(TEST_CLASSES)},
        }
        (phase0_dir / "question_classes.json").write_text(json.dumps(qc_meta), encoding="utf-8")

        train_rows = [
            {"img_id": "i1", "complexity": 1, "question": "What type of procedure is the image taken from?", "answer": "Colonoscopy.", "question_class": ["procedure_type"]},
            {"img_id": "i2", "complexity": 1, "question": "Have all polyps been removed?", "answer": "Yes.", "question_class": ["polyp_removal_status"]},
            {"img_id": "i3", "complexity": 1, "question": "Where in the image is the abnormality?", "answer": "Center.", "question_class": ["abnormality_location"]},
            {"img_id": "i4", "complexity": 1, "question": "Are there any anatomical landmarks in the image?", "answer": "Z-line.", "question_class": ["landmark_presence"]},
            {"img_id": "i5", "complexity": 2, "question": "Is there text and a green/black box artefact?", "answer": "No.", "question_class": ["text_presence", "box_artifact_presence"]},
            {"img_id": "i6", "complexity": 3, "question": "What type of polyp, what size is it, and how many polyps are visible?", "answer": "Paris Is, 5-10mm, 1.", "question_class": ["polyp_type", "polyp_size", "polyp_count"]},
        ]
        val_rows = [
            {"img_id": "v1", "complexity": 1, "question": "Is there any visible text in this snapshot?", "answer": "No.", "question_class": ["text_presence"]},
            {"img_id": "v2", "complexity": 1, "question": "Are any anatomical landmarks present in the frame?", "answer": "Pylorus.", "question_class": ["landmark_presence"]},
            {"img_id": "v3", "complexity": 2, "question": "What procedure was performed and how many instruments are seen?", "answer": "Colonoscopy, 1.", "question_class": ["procedure_type", "instrument_count"]},
            {"img_id": "v4", "complexity": 3, "question": "State polyp size, polyp count, and abnormality location.", "answer": "5-10mm, 1, center.", "question_class": ["polyp_size", "polyp_count", "abnormality_location"]},
        ]
        test_disjoint_rows = [
            {"img_id": "td1", "complexity": 1, "question": "Is any anatomical landmark visible in this unseen image?", "answer": "Cecum.", "question_class": ["landmark_presence"]},
            {"img_id": "td2", "complexity": 2, "question": "Which procedure was performed and is text visible?", "answer": "Colonoscopy, no.", "question_class": ["procedure_type", "text_presence"]},
            {"img_id": "td3", "complexity": 3, "question": "Report polyp type, polyp size, and instrument count.", "answer": "Paris Is, 5-10mm, 0.", "question_class": ["polyp_type", "polyp_size", "instrument_count"]},
        ]
        atomic_rows = [
            {"img_id": "i1", "complexity": 1, "question": "What type of procedure is the image taken from?", "answer": "colonoscopy", "question_class": ["procedure_type"]},
            {"img_id": "i4", "complexity": 1, "question": "Are there any anatomical landmarks in the image?", "answer": "z-line", "question_class": ["landmark_presence"]},
        ]
        pd.DataFrame(train_rows).to_parquet(phase0_dir / "clean_train.parquet", index=False)
        pd.DataFrame(val_rows).to_parquet(phase0_dir / "val.parquet", index=False)
        pd.DataFrame(test_disjoint_rows).to_parquet(phase0_dir / "test.parquet", index=False)
        pd.DataFrame(test_disjoint_rows).to_parquet(phase0_dir / "test_disjoint.parquet", index=False)
        pd.DataFrame(atomic_rows).to_parquet(phase0_dir / "atomic_train.parquet", index=False)
        pd.DataFrame(atomic_rows).to_parquet(phase0_dir / "atomic_val.parquet", index=False)

        # Step 1.1: Generate KD dataset & strictly disjoint adversarial test set
        data_report = run_gen_paraphrase_kd(
            cfg,
            phase0_dir=phase0_dir,
            work_dir=work_dir,
            backend_override="template_only",
            max_hard_negatives_override=120,
        )
        assert data_report["leakage_check"]["overlap_train_vs_adversarial_test"] == 0
        assert data_report["leakage_check"]["overlap_hard_neg_vs_val_test"] == 0
        assert data_report["rows"]["router_train_kd_total"] > 100
        assert data_report["rows"]["teacher_soft_labeled_rows"] > 0

        # Build offline tiny DeBERTa-v2 config + tokenizer covering generated text
        tr_df = pd.read_parquet(work_dir / "router_data/router_train_kd.parquet")
        adv_df = pd.read_parquet(work_dir / "router_data/adversarial_routing_test.parquet")
        enc_cfg, tiny_tok = _make_offline_tiny_encoder_and_tokenizer(
            tr_df["question"].tolist()
            + [r["question"] for r in val_rows]
            + [r["question"] for r in test_disjoint_rows]
            + adv_df["question"].tolist()
        )

        # Step 1.2: Full training + threshold tuning + read-only test_disjoint + V7 comparison + latency
        eval_report = run_train_router_kd(
            cfg,
            phase0_dir=phase0_dir,
            work_dir=work_dir,
            device_override="cpu",
            epochs_override=2,
            encoder_config_override=enc_cfg,
            tokenizer_override=tiny_tok,
        )
        best_dir = work_dir / "router_deberta_v3/best_router"
        last_dir = work_dir / "router_deberta_v3/last_router"
        assert (best_dir / "router_weights.pt").exists()
        assert (best_dir / "thresholds.json").exists()
        assert (best_dir / "router_meta.json").exists()
        assert (last_dir / "router_weights.pt").exists()
        assert eval_report["nan_skipped_steps"] == 0
        assert "single_query_b1" in eval_report["latency_benchmark"]
        # Verify Phase 0 v2 read-only test_disjoint evaluation was populated
        assert eval_report["eval_test_disjoint_student"]["num_samples"] == 3
        assert eval_report["eval_test_disjoint_v7_regex"]["num_samples"] == 3
        assert "test_disjoint_deberta_student" in eval_report["comparison_summary"]
        assert "test_disjoint_v7_regex" in eval_report["comparison_summary"]

        # Verify offline reload & NeuralRouter inference API
        router = NeuralRouter(best_dir, device="cpu")
        res = router.predict("Is there remaining polyp tissue after the procedure?")
        assert len(res.question_classes) >= 1
        assert res.complexity in {1, 2, 3}
        assert res.recommended_mode in {"CANONICAL", "NATURAL"}
        assert len(res.control_groups) >= 1
        assert set(res.class_probs.keys()) == set(TEST_CLASSES)

        batch_res = router.predict_batch(["Where is the ulcerative colitis?", "Is the Z-line visible?"])
        assert len(batch_res) == 2

        # Direct checkpoint roundtrip sanity check
        m_loaded, _, meta_loaded, thr_loaded = load_router_checkpoint(best_dir, device="cpu")
        assert meta_loaded["num_classes"] == len(TEST_CLASSES)
        assert len(thr_loaded) == len(TEST_CLASSES)
        assert isinstance(m_loaded, MultiTaskDebertaRouter)


if __name__ == "__main__":
    test_router_kd_loss_math_and_gradients()
    test_gt_verified_protective_blending()
    test_json_parser_and_paraphrase_validator()
    test_v7_regex_router_reproduces_documented_paper275_bugs()
    test_adversarial_test_set_and_threshold_tuner()
    test_deduplicate_resolves_complexity_conflicts()
    test_resumable_soft_logit_cache()
    test_end_to_end_phase1_offline_pipeline()
    print("ALL PHASE 1 TESTS PASSED!")
