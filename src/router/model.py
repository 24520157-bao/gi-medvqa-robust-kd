"""Phase 1 (Direction 1): Multi-Task DeBERTa-v3 Student Router architecture, KD Loss & Checkpoint I/O.

Architecture:
- Text-only encoder (default: microsoft/deberta-v3-base) with masked mean/CLS pooling
- Head 1 (Multi-Label Question Class): Linear -> Sigmoid over all C question_class labels
- Head 2 (Complexity Classifier): Linear -> Softmax over Complexity {1, 2, 3}

Router KD Loss (exact formulation from pipeline_kvasir_vqa_x1_kd.pdf):
    L_router = (1 - lambda_r) * L_BCE(y_cls, p_hat_cls)
             + lambda_r * T_r^2 * L_KL(p_T_soft || p_hat_cls)
             + gamma * L_CE(y_comp, p_hat_comp)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer, PretrainedConfig

# Phase 3 (Decoupled Three-Zone Soft Gate) mapping from question_class -> context control variable.
# Critically decouples abnormality_* from polyp (fixing the v7 abnormality_location=1.09 bug).
CONTROL_GROUP_BY_CLASS: dict[str, str] = {
    "polyp_size": "polyp",
    "polyp_type": "polyp",
    "polyp_count": "polyp",
    "polyp_removal_status": "polyp",
    "abnormality_location": "abnormality",
    "abnormality_color": "abnormality",
    "abnormality_type": "abnormality",
    "abnormality_presence": "abnormality",
    "landmark_presence": "landmark",
    "landmark_location": "landmark",
    "landmark_color": "landmark",
    "instrument_presence": "instrument",
    "instrument_count": "instrument",
    "instrument_location": "instrument",
    "procedure_type": "procedure",
    "text_presence": "direct",
    "box_artifact_presence": "direct",
    "finding_presence": "direct",
    "finding_count": "direct",
}

# Concise clinical definitions of all Kvasir-VQA-x1 question_class labels for Teacher LLM prompting.
CLASS_DESCRIPTIONS: dict[str, str] = {
    "abnormality_color": "Asks about the color(s) or hue of an abnormality or lesion.",
    "abnormality_location": "Asks where in the image (quadrant/region) an abnormality, lesion, colitis, oesophagitis, Barrett's, or polyp is located.",
    "abnormality_presence": "Asks whether any abnormalities/pathologies are present and/or asks to identify/list which abnormalities are visible.",
    "abnormality_type": "Asks for the specific type/category of abnormality present in the frame.",
    "box_artifact_presence": "Asks whether a green/black box artifact or picture-in-picture overlay box is visible in the frame.",
    "finding_count": "Asks how many total clinical findings are present in the image.",
    "finding_presence": "Asks whether the image contains any clinical findings (yes/no).",
    "instrument_count": "Asks how many medical/surgical instruments or devices are visible in the image.",
    "instrument_location": "Asks where in the image (quadrant/region) a medical/surgical instrument is located.",
    "instrument_presence": "Asks whether any instruments/tools/devices are visible and/or asks to identify which instruments appear.",
    "landmark_color": "Asks about the color(s) of an anatomical landmark (such as z-line, pylorus, or cecum).",
    "landmark_location": "Asks where in the image (quadrant/region) an anatomical landmark is located.",
    "landmark_presence": "Asks whether any anatomical landmarks (z-line, pylorus, cecum, retroflex-rectum, retroflex-stomach) are visible and/or to identify them.",
    "polyp_count": "Asks how many polyps are visible in the image.",
    "polyp_removal_status": "Asks whether all polyps have been removed or if residual/remaining polyp tissue is still present (even if phrased with 'after/during the procedure').",
    "polyp_size": "Asks about the size/dimensions (<5mm, 5-10mm, 11-20mm, >20mm) of any polyp(s).",
    "polyp_type": "Asks about the morphological classification/type of polyp (e.g., Paris Is, Ip, IIa, IIb, IIc, III, sessile, pedunculated).",
    "procedure_type": "Asks which type of endoscopic procedure the image was taken from (colonoscopy vs gastroscopy / upper vs lower GI).",
    "text_presence": "Asks whether any overlaid text, metadata, or labels are visible in the image.",
}


def get_control_group(question_class: str) -> str:
    """Map a question_class label to its decoupled Phase 3 soft-gate variable."""
    if question_class in CONTROL_GROUP_BY_CLASS:
        return CONTROL_GROUP_BY_CLASS[question_class]
    ql = question_class.lower()
    if "polyp" in ql:
        return "polyp"
    if "abnorm" in ql:
        return "abnormality"
    if "landmark" in ql:
        return "landmark"
    if "instrum" in ql:
        return "instrument"
    if "proc" in ql:
        return "procedure"
    return "direct"


def load_tokenizer_safe(model_name_or_path: str | Path) -> Any:
    """Load HF tokenizer with graceful slow fallback for SentencePiece DeBERTa-v3 edge cases."""
    target = str(model_name_or_path)
    try:
        return AutoTokenizer.from_pretrained(target, use_fast=True)
    except Exception:
        return AutoTokenizer.from_pretrained(target, use_fast=False)


class MultiTaskDebertaRouter(nn.Module):
    """Lightweight Multi-Task Encoder Router predicting Multi-Label Question Classes + Complexity."""

    def __init__(
        self,
        num_classes: int,
        model_name: str | None = "microsoft/deberta-v3-base",
        encoder_config: PretrainedConfig | None = None,
        pooling: str = "mean",
        dropout: float = 0.15,
        num_complexity_classes: int = 3,
    ) -> None:
        super().__init__()
        if encoder_config is not None:
            self.encoder = AutoModel.from_config(encoder_config)
        elif model_name is not None:
            self.encoder = AutoModel.from_pretrained(model_name)
        else:
            raise ValueError("Provide either `model_name` or `encoder_config`.")

        if pooling not in {"mean", "cls"}:
            raise ValueError(f"Unsupported pooling mode: {pooling!r} (expected 'mean' or 'cls')")

        self.num_classes = int(num_classes)
        self.num_complexity_classes = int(num_complexity_classes)
        self.pooling = pooling
        self.dropout_p = float(dropout)
        hidden_size = int(self.encoder.config.hidden_size)

        self.dropout = nn.Dropout(self.dropout_p)
        self.class_head = nn.Linear(hidden_size, self.num_classes)
        self.complexity_head = nn.Linear(hidden_size, self.num_complexity_classes)

    def _pool(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.pooling == "cls":
            return last_hidden_state[:, 0, :]
        mask = attention_mask.unsqueeze(-1).to(dtype=last_hidden_state.dtype)
        summed = (last_hidden_state * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-6)
        return summed / denom

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        enc_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None and getattr(self.encoder.config, "type_vocab_size", 0) > 0:
            enc_kwargs["token_type_ids"] = token_type_ids

        outputs = self.encoder(**enc_kwargs)
        pooled = self._pool(outputs.last_hidden_state, attention_mask)
        feat = self.dropout(pooled)
        return {
            "class_logits": self.class_head(feat),
            "complexity_logits": self.complexity_head(feat),
        }


class RouterKDLoss(nn.Module):
    """Multi-Task Router Knowledge Distillation Loss.

    Computes per-sample:
        L_cls = (1 - lambda_r) * L_BCE(y_cls, p_S) + lambda_r * T_r^2 * L_KL_bern(p_T^(T_r) || p_S^(T_r))
                (when Teacher soft labels are available; otherwise pure L_BCE or GT-smoothed KL)
        L_router = L_cls + gamma * L_CE(y_comp, p_comp)

    Uses numerically stable log-sigmoid Bernoulli KL divergence with Hinton T_r^2 temperature scaling.
    """

    def __init__(
        self,
        lambda_kd: float = 0.5,
        temperature: float = 2.0,
        gamma_complexity: float = 0.3,
        unlabeled_soft_mode: str = "bce_only",
        gt_label_smoothing: float = 0.03,
        pos_weight: torch.Tensor | None = None,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if unlabeled_soft_mode not in {"bce_only", "gt_smooth"}:
            raise ValueError(f"Invalid unlabeled_soft_mode: {unlabeled_soft_mode!r}")
        self.lambda_kd = float(lambda_kd)
        self.temperature = float(temperature)
        self.gamma_complexity = float(gamma_complexity)
        self.unlabeled_soft_mode = unlabeled_soft_mode
        self.gt_label_smoothing = float(gt_label_smoothing)
        self.eps = float(eps)
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight.float())
        else:
            self.pos_weight = None

    def _bernoulli_kl_per_sample(
        self,
        student_logits: torch.Tensor,
        teacher_probs: torch.Tensor,
    ) -> torch.Tensor:
        """Exact class-averaged Bernoulli KL(q_T || q_S) at temperature T_r, scaled by T_r^2."""
        T = self.temperature
        # Work in float32 for numerical stability near probability boundaries
        s_logits_t = student_logits.float() / T
        p_t = teacher_probs.float().clamp(min=self.eps, max=1.0 - self.eps)
        t_logits_t = torch.logit(p_t) / T
        q_t = torch.sigmoid(t_logits_t).clamp(min=self.eps, max=1.0 - self.eps)

        log_q_s = F.logsigmoid(s_logits_t)
        log_1m_q_s = F.logsigmoid(-s_logits_t)
        log_q_t = torch.log(q_t)
        log_1m_q_t = torch.log1p(-q_t)

        kl_elem = q_t * (log_q_t - log_q_s) + (1.0 - q_t) * (log_1m_q_t - log_1m_q_s)
        kl_per_sample = kl_elem.clamp(min=0.0).mean(dim=-1)
        return (T * T) * kl_per_sample

    def forward(
        self,
        class_logits: torch.Tensor,
        complexity_logits: torch.Tensor,
        class_targets: torch.Tensor,
        complexity_targets: torch.Tensor,
        teacher_soft_probs: torch.Tensor | None = None,
        has_teacher_soft: torch.Tensor | None = None,
        sample_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        batch_size = class_logits.shape[0]
        device = class_logits.device

        # 1. Hard-label Multi-Label BCE loss per sample
        pos_w = self.pos_weight.to(device=device, dtype=torch.float32) if self.pos_weight is not None else None
        bce_elem = F.binary_cross_entropy_with_logits(
            class_logits.float(),
            class_targets.float(),
            pos_weight=pos_w,
            reduction="none",
        )
        bce_per_sample = bce_elem.mean(dim=-1)

        # 2. Teacher Soft-Target Multi-Label Bernoulli KL loss per sample
        if has_teacher_soft is None:
            has_soft_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
        else:
            has_soft_mask = has_teacher_soft.to(device=device, dtype=torch.bool)

        kl_scaled = torch.zeros(batch_size, dtype=torch.float32, device=device)
        effective_lambda = torch.zeros(batch_size, dtype=torch.float32, device=device)

        if self.lambda_kd > 0.0:
            if teacher_soft_probs is not None and has_soft_mask.any():
                kl_teacher = self._bernoulli_kl_per_sample(class_logits, teacher_soft_probs)
                kl_scaled = torch.where(has_soft_mask, kl_teacher, kl_scaled)
                effective_lambda = torch.where(
                    has_soft_mask,
                    torch.full_like(effective_lambda, self.lambda_kd),
                    effective_lambda,
                )

            if self.unlabeled_soft_mode == "gt_smooth" and (~has_soft_mask).any():
                delta = self.gt_label_smoothing
                smooth_t = class_targets.float() * (1.0 - 2.0 * delta) + delta
                kl_smooth = self._bernoulli_kl_per_sample(class_logits, smooth_t)
                kl_scaled = torch.where(~has_soft_mask, kl_smooth, kl_scaled)
                effective_lambda = torch.where(
                    ~has_soft_mask,
                    torch.full_like(effective_lambda, self.lambda_kd),
                    effective_lambda,
                )

        cls_per_sample = (1.0 - effective_lambda) * bce_per_sample + effective_lambda * kl_scaled

        # 3. Complexity 3-class Cross-Entropy loss per sample
        comp_per_sample = F.cross_entropy(
            complexity_logits.float(),
            complexity_targets.long(),
            reduction="none",
        )

        # 4. Weighted batch average
        if sample_weight is None:
            weights = torch.ones(batch_size, dtype=torch.float32, device=device)
        else:
            weights = sample_weight.to(device=device, dtype=torch.float32).clamp(min=0.0)
        w_sum = weights.sum().clamp(min=1e-6)

        loss_bce = (bce_per_sample * weights).sum() / w_sum
        loss_kl = (kl_scaled * weights).sum() / w_sum
        loss_cls = (cls_per_sample * weights).sum() / w_sum
        loss_comp = (comp_per_sample * weights).sum() / w_sum
        total_loss = loss_cls + self.gamma_complexity * loss_comp

        metrics = {
            "loss_total": float(total_loss.detach().item()),
            "loss_bce": float(loss_bce.detach().item()),
            "loss_kl": float(loss_kl.detach().item()),
            "loss_comp": float(loss_comp.detach().item()),
            "kd_fraction": float(has_soft_mask.float().mean().item()),
        }
        return total_loss, metrics


def save_router_checkpoint(
    save_dir: Path,
    model: MultiTaskDebertaRouter,
    tokenizer: Any,
    classes: list[str],
    thresholds: dict[str, float] | None = None,
    model_name: str = "microsoft/deberta-v3-base",
    max_length: int = 128,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Persist full offline-loadable Router checkpoint (config, weights, tokenizer, thresholds)."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Save encoder architecture config so loading works 100% offline without HF hub calls
    model.encoder.config.save_pretrained(save_dir)
    torch.save(model.state_dict(), save_dir / "router_weights.pt")
    tokenizer.save_pretrained(save_dir)

    meta = {
        "model_name": model_name,
        "num_classes": len(classes),
        "classes": list(classes),
        "id2label": {str(i): c for i, c in enumerate(classes)},
        "label2id": {c: i for i, c in enumerate(classes)},
        "pooling": model.pooling,
        "dropout": model.dropout_p,
        "max_length": int(max_length),
        "num_complexity_classes": model.num_complexity_classes,
    }
    if extra_meta:
        meta.update(extra_meta)
    (save_dir / "router_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    thr_payload = {
        "default_threshold": 0.5,
        "per_class": {c: float((thresholds or {}).get(c, 0.5)) for c in classes},
    }
    (save_dir / "thresholds.json").write_text(json.dumps(thr_payload, indent=2), encoding="utf-8")
    return save_dir


def load_router_checkpoint(
    checkpoint_dir: Path | str,
    device: str | torch.device = "cpu",
) -> tuple[MultiTaskDebertaRouter, Any, dict[str, Any], dict[str, float]]:
    """Load a saved Router checkpoint completely offline from disk."""
    ckpt = Path(checkpoint_dir)
    meta = json.loads((ckpt / "router_meta.json").read_text(encoding="utf-8"))
    enc_config = AutoConfig.from_pretrained(str(ckpt))

    model = MultiTaskDebertaRouter(
        num_classes=int(meta["num_classes"]),
        model_name=None,
        encoder_config=enc_config,
        pooling=str(meta.get("pooling", "mean")),
        dropout=float(meta.get("dropout", 0.15)),
        num_complexity_classes=int(meta.get("num_complexity_classes", 3)),
    )
    state_dict = torch.load(ckpt / "router_weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    tokenizer = load_tokenizer_safe(ckpt)

    thr_path = ckpt / "thresholds.json"
    if thr_path.exists():
        thr_data = json.loads(thr_path.read_text(encoding="utf-8"))
        default_t = float(thr_data.get("default_threshold", 0.5))
        per_class = {c: float(thr_data.get("per_class", {}).get(c, default_t)) for c in meta["classes"]}
    else:
        per_class = {c: 0.5 for c in meta["classes"]}

    return model, tokenizer, meta, per_class
