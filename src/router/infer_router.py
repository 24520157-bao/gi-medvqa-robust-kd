"""Phase 1 (Direction 1): Fast Inference API (<5 ms/query) + Faithful v7 Regex Baseline Router.

Provides:
- `NeuralRouter`: Production inference wrapper for Phase 3 (`soft_gate_v9.py` & Dual-Mode Realizer)
- `V7RegexRouter`: Exact reproduction of paper275.pdf / submission_task1.py if/elif routing for
  ablation comparison (demonstrating the ~8-12% branch-ordering bug, 0.00 landmark_presence, and
  Complexity 2/3 single-branch collapse).
- `benchmark_latency`: CUDA-synchronized single-query & batched latency profiler.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.router.model import get_control_group, load_router_checkpoint


@dataclass
class RouteResult:
    """Structured output returned by NeuralRouter for a single question."""

    question: str
    question_classes: list[str]
    class_probs: dict[str, float]
    complexity: int
    complexity_probs: dict[int, float]
    recommended_mode: str
    control_groups: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "question_classes": self.question_classes,
            "class_probs": self.class_probs,
            "complexity": self.complexity,
            "complexity_probs": {str(k): v for k, v in self.complexity_probs.items()},
            "recommended_mode": self.recommended_mode,
            "control_groups": self.control_groups,
        }


class V7RegexRouter:
    """Faithful reproduction of submission_task1.py (_post lines 105-196) if/elif regex router.

    Used strictly as the M1 baseline comparator to quantify how Phase 1 eliminates:
    1. Branch-ordering bug ('procedure' checked before 'polyps been removed')
    2. Missing landmark_presence / landmark_location branches (0.00 F1)
    3. Single-label collapse on Complexity 2 & 3 multi-aspect questions.
    """

    def __init__(self, known_classes: list[str] | None = None) -> None:
        self.known_classes = set(known_classes) if known_classes else None

    def route_one(self, question: str) -> tuple[list[str], int]:
        ql = question.strip().lower()
        pred: str | None = None

        # Exact branch order from submission_task1.py _post():
        if any(w in ql for w in ["size", "how big", "how large"]):
            pred = "polyp_size"
        elif "instrument" in ql and "check all" in ql:
            pred = "instrument_presence"
        elif "type of polyp" in ql or ("type" in ql and "polyp" in ql):
            pred = "polyp_type"
        elif "color" in ql or "colour" in ql:
            pred = "landmark_color" if "landmark" in ql else "abnormality_color"
        elif "where" in ql or "location" in ql or "position" in ql:
            if "instrument" in ql:
                pred = "instrument_location"
            else:
                # v7 conflates landmark/abnormality locations into abnormality_location
                pred = "abnormality_location"
        elif "procedure" in ql or ("type" in ql and "taken from" in ql):
            # BUG from paper275.pdf: intercepts "after/during the procedure" BEFORE polyp_removal_status!
            pred = "procedure_type"
        elif ("abnormalit" in ql or "finding" in ql) and "check all" in ql:
            pred = "abnormality_presence"
        elif "polyps been removed" in ql:
            pred = "polyp_removal_status"
        elif any(ql.startswith(t) for t in ["is there", "is it", "is this", "are there", "does ", "do "]) and "check all" not in ql:
            if "box art" in ql:
                pred = "box_artifact_presence"
            elif "text" in ql:
                pred = "text_presence"
            elif "finding" in ql:
                pred = "finding_presence"
            else:
                # v7 had no landmark_presence branch — fell through to generic yes/no
                pred = "finding_presence" if (self.known_classes and "finding_presence" in self.known_classes) else "abnormality_presence"
        elif any(w in ql for w in ["how many", "count", "number of"]):
            if "polyp" in ql:
                pred = "polyp_count"
            elif "instrum" in ql:
                pred = "instrument_count"
            else:
                pred = "finding_count"

        if pred is None:
            return [], 1
        if self.known_classes is not None and pred not in self.known_classes:
            return [], 1
        return [pred], 1

    def predict_batch(self, questions: list[str], classes: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Return (binary_class_preds [N, C], complexity_preds [N]) aligned to `classes`."""
        label2id = {c: i for i, c in enumerate(classes)}
        n = len(questions)
        y_pred = np.zeros((n, len(classes)), dtype=np.int64)
        comp_pred = np.ones(n, dtype=np.int64)
        for i, q in enumerate(questions):
            preds, comp = self.route_one(q)
            for c in preds:
                if c in label2id:
                    y_pred[i, label2id[c]] = 1
            comp_pred[i] = comp
        return y_pred, comp_pred


class NeuralRouter:
    """Fast production wrapper around the trained MultiTaskDebertaRouter."""

    def __init__(
        self,
        checkpoint_dir: Path | str,
        device: str | None = None,
        use_fp16: bool = False,
        max_length: int | None = None,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")

        self.model, self.tokenizer, self.meta, self.thresholds = load_router_checkpoint(
            checkpoint_dir, device=self.device
        )
        if self.use_fp16:
            self.model = self.model.half()

        self.classes: list[str] = list(self.meta["classes"])
        self.threshold_vec = np.array([self.thresholds[c] for c in self.classes], dtype=np.float32)
        self.max_length = int(max_length or self.meta.get("max_length", 128))

    def update_thresholds(self, thresholds: dict[str, float]) -> None:
        self.thresholds = {c: float(thresholds.get(c, 0.5)) for c in self.classes}
        self.threshold_vec = np.array([self.thresholds[c] for c in self.classes], dtype=np.float32)

    @torch.inference_mode()
    def predict_raw_arrays(
        self,
        questions: list[str],
        batch_size: int = 64,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run fast batched inference and return (class_probs [N, C], complexity_probs [N, 3])."""
        if not questions:
            return np.zeros((0, len(self.classes)), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

        all_cls: list[np.ndarray] = []
        all_comp: list[np.ndarray] = []
        for start in range(0, len(questions), batch_size):
            batch_q = [str(q).strip() for q in questions[start : start + batch_size]]
            enc = self.tokenizer(
                batch_q,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device, non_blocking=True) for k, v in enc.items()}
            out = self.model(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                token_type_ids=enc.get("token_type_ids"),
            )
            cls_p = torch.sigmoid(out["class_logits"].float()).cpu().numpy()
            comp_p = torch.softmax(out["complexity_logits"].float(), dim=-1).cpu().numpy()
            all_cls.append(cls_p)
            all_comp.append(comp_p)

        return np.concatenate(all_cls, axis=0), np.concatenate(all_comp, axis=0)

    def _decode_one(
        self,
        question: str,
        cls_probs: np.ndarray,
        comp_probs: np.ndarray,
    ) -> RouteResult:
        active_idx = [i for i, p in enumerate(cls_probs) if p >= self.threshold_vec[i]]
        if not active_idx:
            # Always predict at least the highest-scoring aspect so downstream postproc never stalls
            active_idx = [int(np.argmax(cls_probs))]
        # Sort active classes by descending probability
        active_idx.sort(key=lambda i: float(cls_probs[i]), reverse=True)
        active_classes = [self.classes[i] for i in active_idx]

        complexity = int(np.argmax(comp_probs)) + 1
        recommended_mode = "CANONICAL" if (complexity == 1 and len(active_classes) <= 1) else "NATURAL"
        control_groups = list(dict.fromkeys(get_control_group(c) for c in active_classes))

        return RouteResult(
            question=question,
            question_classes=active_classes,
            class_probs={c: round(float(cls_probs[i]), 6) for i, c in enumerate(self.classes)},
            complexity=complexity,
            complexity_probs={k + 1: round(float(comp_probs[k]), 6) for k in range(3)},
            recommended_mode=recommended_mode,
            control_groups=control_groups,
        )

    def predict(self, question: str) -> RouteResult:
        cls_probs, comp_probs = self.predict_raw_arrays([question], batch_size=1)
        return self._decode_one(question, cls_probs[0], comp_probs[0])

    def predict_batch(self, questions: list[str], batch_size: int = 32) -> list[RouteResult]:
        cls_probs, comp_probs = self.predict_raw_arrays(questions, batch_size=batch_size)
        return [
            self._decode_one(q, cls_probs[i], comp_probs[i])
            for i, q in enumerate(questions)
        ]

    @torch.inference_mode()
    def benchmark_latency(
        self,
        questions: list[str],
        warmup: int = 10,
        runs: int = 100,
        batch_size: int = 1,
    ) -> dict[str, float]:
        """Measure per-question inference latency (mean, p50, p95 ms) with CUDA sync."""
        if not questions:
            raise ValueError("Provide at least one question for latency benchmarking.")

        def _sync() -> None:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)

        sample_batch = [questions[i % len(questions)] for i in range(batch_size)]
        for _ in range(max(1, warmup)):
            self.predict_raw_arrays(sample_batch, batch_size=batch_size)
        _sync()

        latencies_ms: list[float] = []
        for r in range(max(1, runs)):
            batch = [questions[(r * batch_size + j) % len(questions)] for j in range(batch_size)]
            _sync()
            t0 = time.perf_counter()
            self.predict_raw_arrays(batch, batch_size=batch_size)
            _sync()
            dt_ms = (time.perf_counter() - t0) * 1000.0 / batch_size
            latencies_ms.append(dt_ms)

        arr = np.asarray(latencies_ms, dtype=np.float64)
        mean_ms = float(arr.mean())
        return {
            "device": str(self.device),
            "use_fp16": self.use_fp16,
            "batch_size": int(batch_size),
            "runs": int(runs),
            "mean_ms_per_query": round(mean_ms, 4),
            "p50_ms_per_query": round(float(np.percentile(arr, 50)), 4),
            "p95_ms_per_query": round(float(np.percentile(arr, 95)), 4),
            "throughput_qps": round(1000.0 / max(mean_ms, 1e-6), 2),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1: Fast Neural Router Inference & Latency Benchmark")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to best_router/ directory")
    parser.add_argument("--question", type=str, action="append", default=[], help="Question(s) to route")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--fp16", action="store_true", help="Run GPU inference in fp16")
    parser.add_argument("--benchmark", action="store_true", help="Run latency benchmark (B=1 and B=32)")
    args = parser.parse_args()

    router = NeuralRouter(args.checkpoint, device=args.device, use_fp16=args.fp16)
    questions = args.question or [
        "Is there remaining polyp tissue after the procedure?",
        "Where in the image is the ulcerative colitis located?",
        "Is the Z-line or any anatomical landmark visible?",
        "What procedure was used, how large is the polyp, and what Paris type is it?",
    ]
    results = [r.to_dict() for r in router.predict_batch(questions)]
    payload: dict[str, Any] = {"predictions": results}

    if args.benchmark:
        payload["latency_b1"] = router.benchmark_latency(questions, warmup=10, runs=100, batch_size=1)
        payload["latency_b32"] = router.benchmark_latency(questions, warmup=5, runs=50, batch_size=32)

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
