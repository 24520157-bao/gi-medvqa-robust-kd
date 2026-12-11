"""Phase 0 (Step 0.5): Orientation-Preserving Weak Image Augmentation for GI Endoscopy.

Simulates endoscopic acquisition shifts (brightness/contrast, white-balance/color jitter,
mild Gaussian sensor noise, mild motion/defocus blur, JPEG compression).
STRICT INVARIANT: NO HorizontalFlip, NO VerticalFlip, NO rotation, NO spatial crop so 3x3
quadrant location labels (upper-left, center, lower-right, ...) remain 100% valid.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageEnhance, ImageFilter

try:
    import numpy as np
except ImportError:
    np = None  # Pure-Pillow fallback if numpy is absent


# Normalized 5x5 directional motion-blur kernels (zero spatial translation, preserves orientation)
_MOTION_KERNELS: dict[str, tuple[int, ...]] = {
    "horiz": (
        0, 0, 0, 0, 0,
        0, 0, 0, 0, 0,
        1, 1, 1, 1, 1,
        0, 0, 0, 0, 0,
        0, 0, 0, 0, 0,
    ),
    "vert": (
        0, 0, 1, 0, 0,
        0, 0, 1, 0, 0,
        0, 0, 1, 0, 0,
        0, 0, 1, 0, 0,
        0, 0, 1, 0, 0,
    ),
    "diag_main": (
        1, 0, 0, 0, 0,
        0, 1, 0, 0, 0,
        0, 0, 1, 0, 0,
        0, 0, 0, 1, 0,
        0, 0, 0, 0, 1,
    ),
    "diag_anti": (
        0, 0, 0, 0, 1,
        0, 0, 0, 1, 0,
        0, 0, 1, 0, 0,
        0, 1, 0, 0, 0,
        1, 0, 0, 0, 0,
    ),
}

DEFAULT_AUG_CFG: dict[str, Any] = {
    "seed": 2026,
    "brightness_range": [0.85, 1.15],
    "contrast_range": [0.85, 1.15],
    "color_range": [0.90, 1.12],
    "wb_channel_range": [0.94, 1.06],
    "gaussian_noise_sigma": [3.0, 10.0],
    "blur_prob": 0.65,
    "jpeg_artifact_quality": [55, 85],
    "jpeg_save_quality": 95,
}


def deterministic_seed(base_seed: int, img_id: str, variant_idx: int) -> int:
    """Stable per-(img_id, variant_idx) seed independent of filesystem ordering."""
    digest = hashlib.sha256(f"{base_seed}:{img_id}:{variant_idx}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def _apply_white_balance(img: Image.Image, gains: tuple[float, float, float]) -> Image.Image:
    r, g, b = img.split()
    channels = []
    for ch, gain in zip((r, g, b), gains):
        lut = [max(0, min(255, int(round(i * gain)))) for i in range(256)]
        channels.append(ch.point(lut))
    return Image.merge("RGB", tuple(channels))


def _apply_gaussian_noise(img: Image.Image, sigma: float, seed: int) -> Image.Image:
    if sigma <= 0:
        return img
    if np is not None:
        arr = np.asarray(img, dtype=np.float32)
        rng = np.random.default_rng(seed)
        noisy = np.clip(arr + rng.normal(0.0, sigma, size=arr.shape), 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(noisy, mode="RGB")
    # Pure-Pillow fallback using built-in C noise generator blended gently around neutral gray
    w, h = img.size
    alpha = min(0.18, sigma / 80.0)
    noise_r = Image.effect_noise((w, h), sigma * 4.0)
    noise_g = Image.effect_noise((w, h), sigma * 4.0)
    noise_b = Image.effect_noise((w, h), sigma * 4.0)
    noise_rgb = Image.merge("RGB", (noise_r, noise_g, noise_b))
    return ImageChops.blend(img, noise_rgb, alpha)


def _apply_jpeg_artifact(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def augment_image_safe(
    img: Image.Image,
    seed: int,
    aug_cfg: dict[str, Any] | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Apply orientation-preserving endoscopy perturbations and return (augmented_image, params)."""
    cfg = {**DEFAULT_AUG_CFG, **(aug_cfg or {})}
    rng = random.Random(seed)
    out = img.convert("RGB")
    orig_size = out.size

    b_factor = round(rng.uniform(*cfg["brightness_range"]), 4)
    c_factor = round(rng.uniform(*cfg["contrast_range"]), 4)
    s_factor = round(rng.uniform(*cfg["color_range"]), 4)
    wb_gains = tuple(round(rng.uniform(*cfg["wb_channel_range"]), 4) for _ in range(3))

    out = ImageEnhance.Brightness(out).enhance(b_factor)
    out = ImageEnhance.Contrast(out).enhance(c_factor)
    out = ImageEnhance.Color(out).enhance(s_factor)
    out = _apply_white_balance(out, wb_gains)

    blur_kind = "none"
    blur_param = 0.0
    if rng.random() < float(cfg["blur_prob"]):
        if rng.random() < 0.5:
            blur_kind = "motion_" + rng.choice(list(_MOTION_KERNELS.keys()))
            kname = blur_kind.replace("motion_", "")
            out = out.filter(ImageFilter.Kernel((5, 5), _MOTION_KERNELS[kname], scale=5))
            blur_param = 5.0
        else:
            blur_kind = "gaussian"
            blur_param = round(rng.uniform(0.5, 1.1), 3)
            out = out.filter(ImageFilter.GaussianBlur(radius=blur_param))

    noise_sigma = round(rng.uniform(*cfg["gaussian_noise_sigma"]), 3)
    out = _apply_gaussian_noise(out, noise_sigma, seed=seed ^ 0x9E3779B9)

    jpeg_q = rng.randint(int(cfg["jpeg_artifact_quality"][0]), int(cfg["jpeg_artifact_quality"][1]))
    out = _apply_jpeg_artifact(out, quality=jpeg_q)

    assert out.size == orig_size, f"Spatial size mutated ({orig_size} -> {out.size})"
    params = {
        "brightness": b_factor,
        "contrast": c_factor,
        "color": s_factor,
        "wb_gains": list(wb_gains),
        "blur_kind": blur_kind,
        "blur_param": blur_param,
        "noise_sigma": noise_sigma,
        "jpeg_quality": jpeg_q,
    }
    return out, params


def _augment_one_task(
    img_id: str,
    split: str,
    variant_idx: int,
    orig_path: Path,
    aug_path: Path,
    aug_cfg: dict[str, Any],
    overwrite: bool,
) -> dict[str, Any]:
    seed = deterministic_seed(int(aug_cfg.get("seed", 2026)), img_id, variant_idx)
    if aug_path.exists() and aug_path.stat().st_size > 0 and not overwrite:
        return {
            "img_id": img_id,
            "split": split,
            "variant_idx": variant_idx,
            "orig_path": str(orig_path),
            "aug_path": str(aug_path),
            "seed": seed,
            "params_json": "{}",
            "status": "cached",
        }
    with Image.open(orig_path) as im:
        aug_im, params = augment_image_safe(im, seed=seed, aug_cfg=aug_cfg)
    aug_im.save(aug_path, format="JPEG", quality=int(aug_cfg.get("jpeg_save_quality", 95)))
    return {
        "img_id": img_id,
        "split": split,
        "variant_idx": variant_idx,
        "orig_path": str(orig_path),
        "aug_path": str(aug_path),
        "seed": seed,
        "params_json": json.dumps(params),
        "status": "generated",
    }


def run_safe_augment(
    cfg: dict[str, Any],
    work_dir: Path,
    images_dir_override: Path | None = None,
    overwrite: bool = False,
    max_images: int | None = None,
) -> dict[str, Any]:
    """Generate weak orientation-preserving augmented images for all splits in split_manifest.parquet."""
    import pandas as pd
    from tqdm import tqdm

    proc_dir = work_dir / cfg["paths"]["processed_dir"]
    images_dir = images_dir_override or (work_dir / cfg["paths"]["images_dir"])
    aug_dir = work_dir / cfg["paths"]["aug_images_dir"]
    aug_dir.mkdir(parents=True, exist_ok=True)

    aug_cfg = cfg["augmentation"]
    variants_by_split = {
        "train_sub": int(aug_cfg.get("num_variants_train", 2)),
        "val_sub": int(aug_cfg.get("num_variants_val", 2)),
        "test": int(aug_cfg.get("num_variants_test", 2)),
    }

    manifest_path = proc_dir / "split_manifest.parquet"
    if manifest_path.exists():
        manifest = pd.read_parquet(manifest_path)[["img_id", "split"]].drop_duplicates()
    else:
        manifest = pd.DataFrame(
            [{"img_id": p.stem, "split": "train_sub"} for p in sorted(images_dir.glob("*.jpg"))]
        )

    if max_images is not None:
        manifest = manifest.head(max_images)

    # Deduplicate (img_id, variant_idx) generation tasks so overlapping splits never race on the same output file
    img_max_vars: dict[str, int] = {}
    img_splits: dict[str, list[str]] = {}
    for img_id, split in zip(manifest["img_id"].astype(str), manifest["split"].astype(str)):
        n_vars = variants_by_split.get(split, 2)
        img_max_vars[img_id] = max(img_max_vars.get(img_id, 0), n_vars)
        img_splits.setdefault(img_id, [])
        if split not in img_splits[img_id]:
            img_splits[img_id].append(split)

    tasks: list[tuple[str, str, int, Path, Path]] = []
    missing_orig = 0
    for img_id, n_vars in sorted(img_max_vars.items()):
        orig_path = images_dir / f"{img_id}.jpg"
        if not orig_path.exists():
            missing_orig += 1
            continue
        primary_split = img_splits[img_id][0]
        for v in range(1, n_vars + 1):
            aug_path = aug_dir / f"{img_id}_aug{v}.jpg"
            tasks.append((img_id, primary_split, v, orig_path, aug_path))

    raw_results: dict[tuple[str, int], dict[str, Any]] = {}
    num_workers = max(1, int(aug_cfg.get("num_workers", 4)))
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        futs = [
            pool.submit(_augment_one_task, iid, sp, v, op, ap, aug_cfg, overwrite)
            for (iid, sp, v, op, ap) in tasks
        ]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Generating orientation-safe augmented images"):
            res = fut.result()
            raw_results[(res["img_id"], int(res["variant_idx"]))] = res

    rows: list[dict[str, Any]] = []
    for img_id, splits in sorted(img_splits.items()):
        for split in splits:
            for v in range(1, variants_by_split.get(split, 2) + 1):
                rec = raw_results.get((img_id, v))
                if rec is not None:
                    rows.append({**rec, "split": split})

    aug_df = pd.DataFrame(rows).sort_values(["split", "img_id", "variant_idx"]).reset_index(drop=True)
    aug_df.to_parquet(proc_dir / "aug_manifest.parquet", index=False)

    summary = {
        "aug_images_dir": str(aug_dir),
        "total_augmented_images": len(aug_df),
        "generated_now": int((aug_df["status"] == "generated").sum()) if len(aug_df) else 0,
        "reused_cached": int((aug_df["status"] == "cached").sum()) if len(aug_df) else 0,
        "missing_originals": missing_orig,
        "by_split": aug_df.groupby("split").size().to_dict() if len(aug_df) else {},
    }
    (proc_dir / "aug_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    import yaml

    parser = argparse.ArgumentParser(description="Phase 0 Step 0.5: Orientation-Preserving Weak Augmentation")
    parser.add_argument("--config", type=Path, default=Path("configs/data_config.yaml"))
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--images-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-images", type=int, default=None, help="Optional cap for smoke testing")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    work_dir = args.work_dir or Path(cfg["paths"]["work_dir"])
    summary = run_safe_augment(
        cfg,
        work_dir,
        images_dir_override=args.images_dir,
        overwrite=args.overwrite,
        max_images=args.max_images,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
