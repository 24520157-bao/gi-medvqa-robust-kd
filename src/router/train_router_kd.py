"""Phase 1 (Step 1.2): Train & Evaluate Multi-Task DeBERTa-v3 Student Router with KD Loss.

Reads:
- `router_train_kd.parquet` & `adversarial_routing_test.parquet` (from Step 1.1)
- `val.parquet`, `atomic_val.parquet`, `question_classes.json` (from Phase 0)

Produces under `<work_dir>/router_deberta_v3/`:
- `best_router/`: Best checkpoint selected strictly by val Macro-F1 (+ tuned `thresholds.json`)
- `last_router/`: Final epoch checkpoint
- `router_eval_report.json`: Complete paper-ready metrics on Val (full + unseen-question slice),
  Atomic Val, Adversarial Routing Test Set (Macro-F1, Branch-Ordering Error Rate %, per-trap
  & per-class F1), head-to-head comparison vs V7RegexRouter, and latency benchmark.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import PretrainedConfig, get_cosine_schedule_with_warmup
import yaml

from src.router.gen_paraphrase_kd import normalize_class_list, normalize_question_key
from src.router.infer_router import NeuralRouter, V7RegexRouter
from src.router.model import (
    MultiTaskDebertaRouter,
    RouterKDLoss,
    load_router_checkpoint,
    load_tokenizer_safe,
    save_router_checkpoint,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Dataset & Dynamic Padding Collator
# ---------------------------------------------------------------------------

class RouterKDDataset(Dataset):
    """In-memory multi-task Router KD dataset."""

    def __init__(
        self,
        df: pd.DataFrame,
        classes: list[str],
    ) -> None:
        self.classes = list(classes)
        self.num_classes = len(classes)
        self.label2id = {c: i for i, c in enumerate(classes)}
        allowed = set(classes)

        self.questions: list[str] = [str(q).strip() for q in df["question"]]
        self.class_targets = np.zeros((len(df), self.num_classes), dtype=np.float32)
        for i, qcs in enumerate(df["question_class"]):
            for c in normalize_class_list(qcs, allowed):
                self.class_targets[i, self.label2id[c]] = 1.0

        self.complexity_targets = np.array(
            [max(0, min(2, int(c) - 1)) for c in df["complexity"]],
            dtype=np.int64,
        )

        has_soft_col = "has_teacher_soft" in df.columns and "soft_probs_json" in df.columns
        self.has_teacher_soft = np.zeros(len(df), dtype=bool)
        self.teacher_soft_probs = np.full((len(df), self.num_classes), 0.5, dtype=np.float32)
        if has_soft_col:
            for i, (flag, raw_json) in enumerate(zip(df["has_teacher_soft"], df["soft_probs_json"])):
                if bool(flag) and isinstance(raw_json, str) and raw_json.strip():
                    try:
                        vec = json.loads(raw_json)
                        if isinstance(vec, list) and len(vec) == self.num_classes:
                            self.teacher_soft_probs[i] = np.asarray(vec, dtype=np.float32)
                            self.has_teacher_soft[i] = True
                    except json.JSONDecodeError:
                        pass

        if "sample_weight" in df.columns:
            self.sample_weights = df["sample_weight"].astype(np.float32).to_numpy()
        else:
            self.sample_weights = np.ones(len(df), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.questions)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "question": self.questions[idx],
            "class_targets": self.class_targets[idx],
            "complexity_targets": int(self.complexity_targets[idx]),
            "teacher_soft_probs": self.teacher_soft_probs[idx],
            "has_teacher_soft": bool(self.has_teacher_soft[idx]),
            "sample_weight": float(self.sample_weights[idx]),
        }


class DynamicRouterCollator:
    """Dynamic-length batch tokenizer collator for fast DeBERTa-v3 training."""

    def __init__(self, tokenizer: Any, max_length: int = 128) -> None:
        self.tokenizer = tokenizer
        self.max_length = int(max_length)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        questions = [f["question"] for f in features]
        enc = self.tokenizer(
            questions,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        batch: dict[str, torch.Tensor] = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "class_targets": torch.tensor(np.stack([f["class_targets"] for f in features]), dtype=torch.float32),
            "complexity_targets": torch.tensor([f["complexity_targets"] for f in features], dtype=torch.long),
            "teacher_soft_probs": torch.tensor(
                np.stack([f["teacher_soft_probs"] for f in features]), dtype=torch.float32
            ),
            "has_teacher_soft": torch.tensor([f["has_teacher_soft"] for f in features], dtype=torch.bool),
            "sample_weight": torch.tensor([f["sample_weight"] for f in features], dtype=torch.float32),
        }
        if "token_type_ids" in enc:
            batch["token_type_ids"] = enc["token_type_ids"]
        return batch


# ---------------------------------------------------------------------------
# Metrics, Threshold Tuning & Evaluation
# ---------------------------------------------------------------------------

def probs_to_binary_preds(probs: np.ndarray, threshold_vec: np.ndarray) -> np.ndarray:
    """Apply per-class thresholds with non-empty argmax safeguard (matches NeuralRouter)."""
    preds = (probs >= threshold_vec[None, :]).astype(np.int64)
    empty_rows = np.where(preds.sum(axis=1) == 0)[0]
    if len(empty_rows) > 0:
        best_c = np.argmax(probs[empty_rows], axis=1)
        preds[empty_rows, best_c] = 1
    return preds


def evaluate_binary_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    comp_true: np.ndarray,
    comp_pred: np.ndarray,
    classes: list[str],
    meta_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute comprehensive multi-label, complexity, per-class, and adversarial trap metrics."""
    n = len(y_true)
    if n == 0:
        return {"num_samples": 0, "macro_f1": 0.0, "micro_f1": 0.0, "subset_exact_match": 0.0}

    y_t = (y_true >= 0.5).astype(np.int64)
    y_p = (y_pred >= 0.5).astype(np.int64)

    prec, rec, f1_per_cls, supp = precision_recall_fscore_support(
        y_t, y_p, average=None, zero_division=0
    )
    present_idx = [i for i, s in enumerate(supp) if s > 0]
    macro_f1_present = float(np.mean([f1_per_cls[i] for i in present_idx])) if present_idx else 0.0
    macro_f1_all = float(np.mean(f1_per_cls)) if len(f1_per_cls) else 0.0
    micro_f1 = float(f1_score(y_t, y_p, average="micro", zero_division=0))
    subset_acc = float(np.all(y_t == y_p, axis=1).mean())
    hamming_acc = float((y_t == y_p).mean())

    comp_acc = float(accuracy_score(comp_true, comp_pred))
    comp_f1 = float(f1_score(comp_true, comp_pred, average="macro", zero_division=0))

    per_class = {
        c: {
            "f1": round(float(f1_per_cls[i]), 4),
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "support": int(supp[i]),
        }
        for i, c in enumerate(classes)
    }

    by_complexity: dict[str, Any] = {}
    for c_val in (1, 2, 3):
        mask = comp_true == c_val
        if mask.any():
            by_complexity[f"C{c_val}"] = {
                "count": int(mask.sum()),
                "subset_exact_match": round(float(np.all(y_t[mask] == y_p[mask], axis=1).mean()), 4),
                "micro_f1": round(float(f1_score(y_t[mask], y_p[mask], average="micro", zero_division=0)), 4),
                "complexity_accuracy": round(float((comp_pred[mask] == c_val).mean()), 4),
            }

    result: dict[str, Any] = {
        "num_samples": int(n),
        "macro_f1": round(macro_f1_present, 4),
        "macro_f1_all_classes": round(macro_f1_all, 4),
        "micro_f1": round(micro_f1, 4),
        "subset_exact_match": round(subset_acc, 4),
        "hamming_accuracy": round(hamming_acc, 4),
        "complexity_accuracy": round(comp_acc, 4),
        "complexity_macro_f1": round(comp_f1, 4),
        "by_complexity": by_complexity,
        "per_class": per_class,
    }

    # Adversarial trap metrics when metadata columns are provided
    if meta_df is not None:
        if "is_procedure_trap" in meta_df.columns and "procedure_type" in classes:
            proc_idx = classes.index("procedure_type")
            trap_mask = meta_df["is_procedure_trap"].astype(bool).to_numpy()
            if trap_mask.any():
                false_proc = int((y_p[trap_mask, proc_idx] == 1).sum())
                total_traps = int(trap_mask.sum())
                result["branch_ordering_error_count"] = false_proc
                result["branch_ordering_trap_total"] = total_traps
                result["branch_ordering_error_rate_pct"] = round(100.0 * false_proc / total_traps, 4)

        if "trap_category" in meta_df.columns:
            by_trap: dict[str, Any] = {}
            for cat in sorted(meta_df["trap_category"].astype(str).unique()):
                mask = (meta_df["trap_category"].astype(str) == cat).to_numpy()
                if mask.any():
                    by_trap[cat] = {
                        "count": int(mask.sum()),
                        "subset_exact_match": round(float(np.all(y_t[mask] == y_p[mask], axis=1).mean()), 4),
                        "micro_f1": round(float(f1_score(y_t[mask], y_p[mask], average="micro", zero_division=0)), 4),
                    }
            result["by_trap_category"] = by_trap

        # Highlight key paper275.pdf failure classes
        result["key_bug_classes"] = {
            c: per_class[c]
            for c in ("landmark_presence", "landmark_location", "abnormality_location", "polyp_removal_status", "procedure_type")
            if c in per_class
        }

    return result


def tune_per_class_thresholds(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    classes: list[str],
    t_min: float = 0.15,
    t_max: float = 0.85,
    t_step: float = 0.025,
    default_t: float = 0.5,
) -> dict[str, float]:
    """Grid-search per-class decision thresholds on val_sub maximizing per-class F1."""
    grid = np.round(np.arange(t_min, t_max + 1e-9, t_step), 4)
    y_t = (y_true >= 0.5).astype(np.int64)
    best_thresholds: dict[str, float] = {}

    for c_idx, cls_name in enumerate(classes):
        col_true = y_t[:, c_idx]
        if col_true.sum() == 0:
            best_thresholds[cls_name] = float(default_t)
            continue
        col_prob = y_probs[:, c_idx]
        best_f1 = -1.0
        best_t = float(default_t)
        for thr in grid:
            pred = (col_prob >= thr).astype(np.int64)
            f1_val = float(f1_score(col_true, pred, zero_division=0))
            # Tie-break toward default_t (0.5) so flat plateaus stay well-calibrated
            if f1_val > best_f1 + 1e-6 or (abs(f1_val - best_f1) <= 1e-6 and abs(thr - default_t) < abs(best_t - default_t)):
                best_f1 = f1_val
                best_t = float(thr)
        best_thresholds[cls_name] = round(best_t, 4)

    return best_thresholds


@torch.inference_mode()
def predict_model_on_loader(
    model: MultiTaskDebertaRouter,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run model over a DataLoader and return (y_true, cls_probs, comp_true_1based, comp_probs)."""
    model.eval()
    ys, cls_ps, comps, comp_ps = [], [], [], []
    use_amp = amp_dtype is not None and device.type == "cuda"

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        token_type_ids = batch["token_type_ids"].to(device, non_blocking=True) if "token_type_ids" in batch else None

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)

        cls_ps.append(torch.sigmoid(out["class_logits"].float()).cpu().numpy())
        comp_ps.append(torch.softmax(out["complexity_logits"].float(), dim=-1).cpu().numpy())
        ys.append(batch["class_targets"].numpy())
        comps.append(batch["complexity_targets"].numpy() + 1)

    if not ys:
        c = model.num_classes
        return (
            np.zeros((0, c), dtype=np.float32),
            np.zeros((0, c), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, 3), dtype=np.float32),
        )
    return (
        np.concatenate(ys, axis=0),
        np.concatenate(cls_ps, axis=0),
        np.concatenate(comps, axis=0),
        np.concatenate(comp_ps, axis=0),
    )


def compute_pos_weights(
    class_targets: np.ndarray,
    max_pos_weight: float = 4.0,
) -> torch.Tensor:
    """Compute mild capped positive class weights for BCE loss."""
    n = max(1, len(class_targets))
    pos = class_targets.sum(axis=0)
    neg = n - pos
    raw = np.where(pos > 0, neg / np.maximum(pos, 1.0), 1.0)
    # Sqrt damping keeps precision high while lifting rare classes (landmark_presence/location)
    damped = np.sqrt(np.maximum(raw, 1.0))
    clipped = np.clip(damped, 1.0, float(max_pos_weight)).astype(np.float32)
    return torch.tensor(clipped, dtype=torch.float32)


def _resolve_precision(pref: str, device: torch.device) -> tuple[torch.dtype | None, bool, str]:
    """Select safe training precision: bf16 on Ampere+, fp32 on Tesla T4 (avoids DeBERTa fp16 NaNs)."""
    p = str(pref or "auto").lower()
    if device.type != "cuda":
        return None, False, "fp32_cpu"
    if p == "auto":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16, False, "bf16"
        return None, False, "fp32_t4_safe"
    if p == "bf16":
        return torch.bfloat16, False, "bf16"
    if p == "fp16":
        return torch.float16, True, "fp16_gradscaler"
    return None, False, "fp32"


# ---------------------------------------------------------------------------
# Main Training & Evaluation Orchestrator
# ---------------------------------------------------------------------------

def run_train_router_kd(
    cfg: dict[str, Any],
    phase0_dir: Path,
    work_dir: Path,
    device_override: str | None = None,
    epochs_override: int | None = None,
    encoder_config_override: PretrainedConfig | None = None,
    tokenizer_override: Any | None = None,
) -> dict[str, Any]:
    """Execute Step 1.2 end-to-end: train DeBERTa-v3 Student Router, tune thresholds, benchmark vs v7."""
    train_cfg = cfg["training"]
    stu_cfg = cfg["student"]
    eval_cfg = cfg["evaluation"]

    seed = int(train_cfg.get("seed", 42))
    set_seed(seed)

    device_str = device_override or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)
    amp_dtype, use_scaler, prec_label = _resolve_precision(train_cfg.get("precision", "auto"), device)

    data_dir = work_dir / cfg["paths"]["router_data_dir"]
    out_dir = work_dir / cfg["paths"]["output_dir"]
    best_dir = out_dir / "best_router"
    last_dir = out_dir / "last_router"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load metadata & datasets
    qc_meta = json.loads((phase0_dir / "question_classes.json").read_text(encoding="utf-8"))
    classes: list[str] = list(qc_meta["classes"])
    num_classes = len(classes)

    train_df = pd.read_parquet(data_dir / "router_train_kd.parquet")
    val_df = pd.read_parquet(phase0_dir / "val.parquet")
    atomic_val_path = phase0_dir / "atomic_val.parquet"
    atomic_val_df = pd.read_parquet(atomic_val_path) if atomic_val_path.exists() else pd.DataFrame()
    # Read-only Phase 0 v2 strict unseen-image holdout (NEVER used for training, model selection, or threshold tuning)
    test_disjoint_path = phase0_dir / "test_disjoint.parquet"
    test_disjoint_df = pd.read_parquet(test_disjoint_path) if test_disjoint_path.exists() else pd.DataFrame()
    adv_path = data_dir / "adversarial_routing_test.parquet"
    adv_df = pd.read_parquet(adv_path) if adv_path.exists() else pd.DataFrame()

    # Identify unseen-question subset of val.parquet for honest generalization reporting
    train_q_keys = {normalize_question_key(q) for q in train_df["question"]}
    val_unseen_mask = ~val_df["question"].map(normalize_question_key).isin(train_q_keys)
    val_unseen_df = val_df[val_unseen_mask].reset_index(drop=True)

    # 2. Initialize tokenizer & model
    model_name = str(stu_cfg.get("model_name", "microsoft/deberta-v3-base"))
    max_length = int(stu_cfg.get("max_length", 128))
    tokenizer = tokenizer_override if tokenizer_override is not None else load_tokenizer_safe(model_name)

    model = MultiTaskDebertaRouter(
        num_classes=num_classes,
        model_name=None if encoder_config_override is not None else model_name,
        encoder_config=encoder_config_override,
        pooling=str(stu_cfg.get("pooling", "mean")),
        dropout=float(stu_cfg.get("dropout", 0.15)),
        num_complexity_classes=3,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[Phase 1.2] Student={model_name} | params={n_params:,} | classes={num_classes} | "
        f"device={device} | precision={prec_label}"
    )
    print(
        f"[Phase 1.2] Train={len(train_df):,} (soft={int(train_df.get('has_teacher_soft', pd.Series([False])).sum()):,}) | "
        f"Val={len(val_df):,} (unseen_q={len(val_unseen_df):,}) | "
        f"TestDisjoint={len(test_disjoint_df):,} | Adv={len(adv_df):,}"
    )

    # 3. DataLoaders
    collator = DynamicRouterCollator(tokenizer, max_length=max_length)
    bsz = int(train_cfg.get("batch_size", 32))
    eval_bsz = int(train_cfg.get("eval_batch_size", 64))
    num_workers = int(train_cfg.get("num_workers", 2)) if device.type == "cuda" else 0
    pin_mem = device.type == "cuda"

    train_ds = RouterKDDataset(train_df, classes)
    val_ds = RouterKDDataset(val_df, classes)
    val_unseen_ds = RouterKDDataset(val_unseen_df, classes) if len(val_unseen_df) else None
    atomic_val_ds = RouterKDDataset(atomic_val_df, classes) if len(atomic_val_df) else None
    test_disjoint_ds = RouterKDDataset(test_disjoint_df, classes) if len(test_disjoint_df) else None
    adv_ds = RouterKDDataset(adv_df, classes) if len(adv_df) else None

    train_loader = DataLoader(
        train_ds,
        batch_size=bsz,
        shuffle=True,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    val_loader = DataLoader(val_ds, batch_size=eval_bsz, shuffle=False, collate_fn=collator, num_workers=num_workers)
    val_unseen_loader = (
        DataLoader(val_unseen_ds, batch_size=eval_bsz, shuffle=False, collate_fn=collator, num_workers=num_workers)
        if val_unseen_ds is not None
        else None
    )
    atomic_val_loader = (
        DataLoader(atomic_val_ds, batch_size=eval_bsz, shuffle=False, collate_fn=collator, num_workers=num_workers)
        if atomic_val_ds is not None
        else None
    )
    test_disjoint_loader = (
        DataLoader(test_disjoint_ds, batch_size=eval_bsz, shuffle=False, collate_fn=collator, num_workers=num_workers)
        if test_disjoint_ds is not None
        else None
    )
    adv_loader = (
        DataLoader(adv_ds, batch_size=eval_bsz, shuffle=False, collate_fn=collator, num_workers=num_workers)
        if adv_ds is not None
        else None
    )

    # 4. Loss, Optimizer & Scheduler
    pos_weight = (
        compute_pos_weights(train_ds.class_targets, max_pos_weight=float(train_cfg.get("max_pos_weight", 4.0)))
        if bool(train_cfg.get("use_pos_weight", True))
        else None
    )
    criterion = RouterKDLoss(
        lambda_kd=float(train_cfg.get("lambda_kd", 0.5)),
        temperature=float(train_cfg.get("temperature", 2.0)),
        gamma_complexity=float(train_cfg.get("gamma_complexity", 0.3)),
        unlabeled_soft_mode=str(train_cfg.get("unlabeled_soft_mode", "bce_only")),
        gt_label_smoothing=float(train_cfg.get("gt_label_smoothing", 0.03)),
        pos_weight=pos_weight,
    ).to(device)

    enc_lr = float(train_cfg.get("learning_rate", 2e-5))
    head_lr = float(train_cfg.get("head_learning_rate", 1e-4))
    wd = float(train_cfg.get("weight_decay", 0.01))
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "layer_norm.weight")

    param_groups = [
        {
            "params": [p for n, p in model.encoder.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay)],
            "lr": enc_lr,
            "weight_decay": wd,
        },
        {
            "params": [p for n, p in model.encoder.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay)],
            "lr": enc_lr,
            "weight_decay": 0.0,
        },
        {
            "params": [
                p
                for mod in (model.class_head, model.complexity_head)
                for n, p in mod.named_parameters()
                if p.requires_grad
            ],
            "lr": head_lr,
            "weight_decay": wd,
        },
    ]
    optimizer = torch.optim.AdamW(param_groups)

    epochs = int(epochs_override if epochs_override is not None else train_cfg.get("epochs", 4))
    total_steps = max(1, len(train_loader) * epochs)
    warmup_steps = int(total_steps * float(train_cfg.get("warmup_ratio", 0.10)))
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))

    default_t = float(eval_cfg.get("default_threshold", 0.5))
    default_t_vec = np.full(num_classes, default_t, dtype=np.float32)

    # 5. Training Loop with Strict Separate best_router/ vs last_router/ Tracking
    history: list[dict[str, Any]] = []
    best_val_f1 = -1.0
    best_epoch = 0
    nan_steps = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running = {"loss_total": 0.0, "loss_bce": 0.0, "loss_kl": 0.0, "loss_comp": 0.0, "kd_fraction": 0.0}
        steps_in_epoch = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=True)
        for batch in pbar:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            token_type_ids = batch["token_type_ids"].to(device, non_blocking=True) if "token_type_ids" in batch else None
            class_targets = batch["class_targets"].to(device, non_blocking=True)
            comp_targets = batch["complexity_targets"].to(device, non_blocking=True)
            soft_probs = batch["teacher_soft_probs"].to(device, non_blocking=True)
            has_soft = batch["has_teacher_soft"].to(device, non_blocking=True)
            sample_w = batch["sample_weight"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            use_amp = amp_dtype is not None and device.type == "cuda"
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
                loss, m = criterion(
                    out["class_logits"],
                    out["complexity_logits"],
                    class_targets,
                    comp_targets,
                    teacher_soft_probs=soft_probs,
                    has_teacher_soft=has_soft,
                    sample_weight=sample_w,
                )

            if not torch.isfinite(loss):
                nan_steps += 1
                optimizer.zero_grad(set_to_none=True)
                continue

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
            scheduler.step()

            for k in running:
                running[k] += m[k]
            steps_in_epoch += 1
            if steps_in_epoch % 50 == 0 or steps_in_epoch == len(train_loader):
                pbar.set_postfix(loss=f"{running['loss_total'] / steps_in_epoch:.4f}")

        avg_train = {k: round(v / max(1, steps_in_epoch), 5) for k, v in running.items()}

        # Validate on full val.parquet & adversarial_routing_test.parquet
        vy_true, vy_probs, vc_true, vc_probs = predict_model_on_loader(model, val_loader, device, amp_dtype)
        val_metrics = evaluate_binary_predictions(
            vy_true,
            probs_to_binary_preds(vy_probs, default_t_vec),
            vc_true,
            np.argmax(vc_probs, axis=1) + 1 if len(vc_probs) else np.array([], dtype=np.int64),
            classes,
        )

        adv_summary: dict[str, Any] = {}
        if adv_loader is not None:
            ay_true, ay_probs, ac_true, ac_probs = predict_model_on_loader(model, adv_loader, device, amp_dtype)
            adv_m = evaluate_binary_predictions(
                ay_true,
                probs_to_binary_preds(ay_probs, default_t_vec),
                ac_true,
                np.argmax(ac_probs, axis=1) + 1 if len(ac_probs) else np.array([], dtype=np.int64),
                classes,
                meta_df=adv_df,
            )
            adv_summary = {
                "macro_f1": adv_m["macro_f1"],
                "subset_exact_match": adv_m["subset_exact_match"],
                "branch_ordering_error_rate_pct": adv_m.get("branch_ordering_error_rate_pct", 0.0),
            }

        ep_rec = {
            "epoch": epoch,
            "train": avg_train,
            "val_macro_f1": val_metrics["macro_f1"],
            "val_subset_exact_match": val_metrics["subset_exact_match"],
            "val_complexity_accuracy": val_metrics["complexity_accuracy"],
            "adversarial": adv_summary,
        }
        history.append(ep_rec)
        print(
            f"[Epoch {epoch}/{epochs}] train_loss={avg_train['loss_total']:.4f} "
            f"(bce={avg_train['loss_bce']:.4f}, kl={avg_train['loss_kl']:.4f}, comp={avg_train['loss_comp']:.4f}) | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} | val_em={val_metrics['subset_exact_match']:.4f} | "
            f"adv_f1={adv_summary.get('macro_f1', 0.0):.4f} | adv_proc_err={adv_summary.get('branch_ordering_error_rate_pct', 0.0):.2f}%"
        )

        # Save best_router ONLY when val Macro-F1 improves
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = float(val_metrics["macro_f1"])
            best_epoch = epoch
            save_router_checkpoint(
                best_dir,
                model,
                tokenizer,
                classes,
                thresholds={c: default_t for c in classes},
                model_name=model_name,
                max_length=max_length,
                extra_meta={"best_epoch": best_epoch, "best_val_macro_f1_raw": best_val_f1},
            )

    # Always save last_router separately
    save_router_checkpoint(
        last_dir,
        model,
        tokenizer,
        classes,
        thresholds={c: default_t for c in classes},
        model_name=model_name,
        max_length=max_length,
        extra_meta={"final_epoch": epochs},
    )

    # 6. Reload best_router & Tune Per-Class Thresholds on val_sub
    best_model, _, _, _ = load_router_checkpoint(best_dir, device=device)
    vy_true, vy_probs, vc_true, vc_probs = predict_model_on_loader(best_model, val_loader, device, amp_dtype)
    vc_pred = np.argmax(vc_probs, axis=1) + 1 if len(vc_probs) else np.array([], dtype=np.int64)
    val_default_eval = evaluate_binary_predictions(
        vy_true, probs_to_binary_preds(vy_probs, default_t_vec), vc_true, vc_pred, classes
    )

    tuned_thresholds = {c: default_t for c in classes}
    if bool(eval_cfg.get("tune_per_class_thresholds", True)) and len(vy_true) > 0:
        cand_thr = tune_per_class_thresholds(
            vy_true,
            vy_probs,
            classes,
            t_min=float(eval_cfg.get("threshold_grid_min", 0.15)),
            t_max=float(eval_cfg.get("threshold_grid_max", 0.85)),
            t_step=float(eval_cfg.get("threshold_grid_step", 0.025)),
            default_t=default_t,
        )
        cand_vec = np.array([cand_thr[c] for c in classes], dtype=np.float32)
        val_tuned_eval = evaluate_binary_predictions(
            vy_true, probs_to_binary_preds(vy_probs, cand_vec), vc_true, vc_pred, classes
        )
        if val_tuned_eval["macro_f1"] >= val_default_eval["macro_f1"]:
            tuned_thresholds = cand_thr
            (best_dir / "thresholds.json").write_text(
                json.dumps({"default_threshold": default_t, "per_class": tuned_thresholds}, indent=2),
                encoding="utf-8",
            )
            print(
                f"[Threshold Tuning] Val Macro-F1: {val_default_eval['macro_f1']:.4f} -> "
                f"{val_tuned_eval['macro_f1']:.4f} (saved to best_router/thresholds.json)"
            )
        else:
            val_tuned_eval = val_default_eval
    else:
        val_tuned_eval = val_default_eval

    thr_vec = np.array([tuned_thresholds[c] for c in classes], dtype=np.float32)

    # 7. Complete Evaluation across Val, Unseen-Val, Atomic-Val, Adversarial Test + V7 Regex Baseline
    val_unseen_eval: dict[str, Any] = {}
    if val_unseen_loader is not None:
        uy_t, uy_p, uc_t, uc_p = predict_model_on_loader(best_model, val_unseen_loader, device, amp_dtype)
        val_unseen_eval = evaluate_binary_predictions(
            uy_t, probs_to_binary_preds(uy_p, thr_vec), uc_t, np.argmax(uc_p, axis=1) + 1, classes
        )

    atomic_val_eval: dict[str, Any] = {}
    if atomic_val_loader is not None:
        aty_t, aty_p, atc_t, atc_p = predict_model_on_loader(best_model, atomic_val_loader, device, amp_dtype)
        atomic_val_eval = evaluate_binary_predictions(
            aty_t, probs_to_binary_preds(aty_p, thr_vec), atc_t, np.argmax(atc_p, axis=1) + 1, classes
        )

    adv_student_eval: dict[str, Any] = {}
    adv_v7_eval: dict[str, Any] = {}
    test_disjoint_student_eval: dict[str, Any] = {}
    test_disjoint_v7_eval: dict[str, Any] = {}
    v7_router = V7RegexRouter(known_classes=classes)

    val_v7_y, val_v7_c = v7_router.predict_batch(val_df["question"].tolist(), classes)
    val_v7_eval = evaluate_binary_predictions(vy_true, val_v7_y, vc_true, val_v7_c, classes)

    if test_disjoint_loader is not None:
        tdy_t, tdy_p, tdc_t, tdc_p = predict_model_on_loader(best_model, test_disjoint_loader, device, amp_dtype)
        test_disjoint_student_eval = evaluate_binary_predictions(
            tdy_t, probs_to_binary_preds(tdy_p, thr_vec), tdc_t, np.argmax(tdc_p, axis=1) + 1, classes
        )
        td_v7_y, td_v7_c = v7_router.predict_batch(test_disjoint_df["question"].tolist(), classes)
        test_disjoint_v7_eval = evaluate_binary_predictions(tdy_t, td_v7_y, tdc_t, td_v7_c, classes)

    if adv_loader is not None:
        ay_t, ay_p, ac_t, ac_p = predict_model_on_loader(best_model, adv_loader, device, amp_dtype)
        adv_student_eval = evaluate_binary_predictions(
            ay_t, probs_to_binary_preds(ay_p, thr_vec), ac_t, np.argmax(ac_p, axis=1) + 1, classes, meta_df=adv_df
        )
        adv_v7_y, adv_v7_c = v7_router.predict_batch(adv_df["question"].tolist(), classes)
        adv_v7_eval = evaluate_binary_predictions(ay_t, adv_v7_y, ac_t, adv_v7_c, classes, meta_df=adv_df)

    # 8. Fast Inference Latency Benchmark on best_router/ (fp32 default avoids DeBERTa-v3 fp16 overflow on T4)
    router_api = NeuralRouter(best_dir, device=str(device), use_fp16=False)
    bench_qs = (adv_df["question"].tolist() if len(adv_df) else val_df["question"].tolist())[:64]
    latency_b1 = router_api.benchmark_latency(bench_qs, warmup=5, runs=50, batch_size=1)
    latency_b32 = router_api.benchmark_latency(bench_qs, warmup=3, runs=20, batch_size=min(32, max(1, len(bench_qs))))

    # Check Phase 1 acceptance targets from pipeline_kvasir_vqa_x1_kd.pdf
    target_f1 = float(eval_cfg.get("target_adversarial_macro_f1", 0.98))
    target_proc_err = float(eval_cfg.get("target_branch_ordering_error_pct", 0.0))
    targets_status = {
        "adversarial_macro_f1_target": target_f1,
        "adversarial_macro_f1_achieved": adv_student_eval.get("macro_f1"),
        "adversarial_macro_f1_passed": (
            adv_student_eval.get("macro_f1", 0.0) >= target_f1 if adv_student_eval else None
        ),
        "branch_ordering_error_target_pct": target_proc_err,
        "branch_ordering_error_achieved_pct": adv_student_eval.get("branch_ordering_error_rate_pct"),
        "branch_ordering_error_passed": (
            adv_student_eval.get("branch_ordering_error_rate_pct", 100.0) <= target_proc_err
            if "branch_ordering_error_rate_pct" in adv_student_eval
            else None
        ),
    }

    comparison_summary: dict[str, Any] = {
        "val_v7_regex": {
            "macro_f1": val_v7_eval["macro_f1"],
            "subset_exact_match": val_v7_eval["subset_exact_match"],
            "complexity_accuracy": val_v7_eval["complexity_accuracy"],
        },
        "val_deberta_student": {
            "macro_f1": val_tuned_eval["macro_f1"],
            "subset_exact_match": val_tuned_eval["subset_exact_match"],
            "complexity_accuracy": val_tuned_eval["complexity_accuracy"],
        },
        "adv_v7_regex": {
            "macro_f1": adv_v7_eval.get("macro_f1"),
            "subset_exact_match": adv_v7_eval.get("subset_exact_match"),
            "branch_ordering_error_rate_pct": adv_v7_eval.get("branch_ordering_error_rate_pct"),
        },
        "adv_deberta_student": {
            "macro_f1": adv_student_eval.get("macro_f1"),
            "subset_exact_match": adv_student_eval.get("subset_exact_match"),
            "branch_ordering_error_rate_pct": adv_student_eval.get("branch_ordering_error_rate_pct"),
        },
    }
    if test_disjoint_student_eval:
        comparison_summary["test_disjoint_v7_regex"] = {
            "macro_f1": test_disjoint_v7_eval["macro_f1"],
            "subset_exact_match": test_disjoint_v7_eval["subset_exact_match"],
            "complexity_accuracy": test_disjoint_v7_eval["complexity_accuracy"],
        }
        comparison_summary["test_disjoint_deberta_student"] = {
            "macro_f1": test_disjoint_student_eval["macro_f1"],
            "subset_exact_match": test_disjoint_student_eval["subset_exact_match"],
            "complexity_accuracy": test_disjoint_student_eval["complexity_accuracy"],
        }

    report = {
        "model_name": model_name,
        "num_parameters": int(n_params),
        "num_classes": num_classes,
        "classes": classes,
        "device": str(device),
        "precision": prec_label,
        "best_epoch": int(best_epoch),
        "nan_skipped_steps": int(nan_steps),
        "tuned_thresholds": tuned_thresholds,
        "training_history": history,
        "targets_status": targets_status,
        "comparison_summary": comparison_summary,
        "eval_val_tuned": val_tuned_eval,
        "eval_val_unseen_questions": val_unseen_eval,
        "eval_atomic_val": atomic_val_eval,
        "eval_test_disjoint_student": test_disjoint_student_eval,
        "eval_test_disjoint_v7_regex": test_disjoint_v7_eval,
        "eval_adversarial_student": adv_student_eval,
        "eval_adversarial_v7_regex": adv_v7_eval,
        "eval_val_v7_regex": val_v7_eval,
        "latency_benchmark": {
            "single_query_b1": latency_b1,
            "batched_b32": latency_b32,
        },
    }
    (out_dir / "router_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 Step 1.2: Train DeBERTa-v3 Multi-Task Student Router")
    parser.add_argument("--config", type=Path, default=Path("configs/router_kd.yaml"))
    parser.add_argument("--phase0-dir", type=Path, default=None, help="Path to Phase 0 processed/ directory")
    parser.add_argument("--work-dir", type=Path, default=None, help="Work directory containing router_data/")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    phase0_dir = args.phase0_dir or Path(cfg["paths"]["phase0_processed_dir"])
    work_dir = args.work_dir or Path(cfg["paths"]["work_dir"])

    report = run_train_router_kd(
        cfg,
        phase0_dir=phase0_dir,
        work_dir=work_dir,
        device_override=args.device,
        epochs_override=args.epochs,
    )
    print("\n=== PHASE 1 COMPARISON SUMMARY (v7 Regex vs DeBERTa-v3 Student) ===")
    print(json.dumps(report["comparison_summary"], indent=2))
    print("\n=== TARGETS STATUS ===")
    print(json.dumps(report["targets_status"], indent=2))
    print("\n=== LATENCY BENCHMARK ===")
    print(json.dumps(report["latency_benchmark"], indent=2))


if __name__ == "__main__":
    main()
