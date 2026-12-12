"""Phase 0 (Steps 0.1 & 0.2): Download SimulaMet/Kvasir-VQA-x1 + 6,449 unique images,
stream text-only host QA metadata, audit img_id leakage, apply strict unseen-image holdout,
and create stratified image-disjoint train_sub / val_sub / test_disjoint splits.
"""

from __future__ import annotations

import argparse
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import yaml
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm

from src.data.clean_and_context import align_and_normalize_original, infer_primary_class


def _safe_strat_labels(classes: list[str]) -> list[str]:
    """Fold ultra-rare classes (< 2 images) into 'other' (or majority class) so StratifiedShuffleSplit never fails."""
    counts = Counter(classes)
    majority = counts.most_common(1)[0][0]
    rare_total = sum(cnt for cnt in counts.values() if cnt < 2)
    fallback = "other" if rare_total >= 2 else majority
    return [c if counts[c] >= 2 else fallback for c in classes]


def build_image_primary_classes(df: pd.DataFrame, cfg_clean: dict[str, Any] | None = None) -> dict[str, str]:
    """Derive one primary clinical class per img_id for stratified Group splitting."""
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for img_id, raw_orig, raw_qc in zip(df["img_id"], df["original"], df["question_class"]):
        grouped[str(img_id)].extend(align_and_normalize_original(raw_orig, raw_qc, cfg_clean))
    return {img_id: infer_primary_class(pairs) for img_id, pairs in grouped.items()}


def stratified_image_split(
    train_df: pd.DataFrame,
    val_ratio: float = 0.10,
    seed: int = 42,
    cfg_clean: dict[str, Any] | None = None,
    img_to_cls: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split train_df into strictly image-disjoint train_sub and val_sub stratified by primary clinical class."""
    cls_map = img_to_cls if img_to_cls is not None else build_image_primary_classes(train_df, cfg_clean)
    unique_ids = sorted(set(train_df["img_id"].astype(str)))
    img_table = pd.DataFrame([{"img_id": iid, "primary_class": cls_map[iid]} for iid in unique_ids])

    strat_labels = _safe_strat_labels(img_table["primary_class"].tolist())
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    tr_idx, va_idx = next(splitter.split(img_table["img_id"], strat_labels))

    train_ids = set(img_table.iloc[tr_idx]["img_id"])
    val_ids = set(img_table.iloc[va_idx]["img_id"])

    assert train_ids.isdisjoint(val_ids), "Leakage detected between train_sub and val_sub!"
    assert train_ids | val_ids == set(unique_ids), "Missing img_ids after split!"

    img_table["split"] = img_table["img_id"].apply(lambda x: "train_sub" if x in train_ids else "val_sub")
    train_sub = train_df[train_df["img_id"].astype(str).isin(train_ids)].reset_index(drop=True)
    val_sub = train_df[train_df["img_id"].astype(str).isin(val_ids)].reset_index(drop=True)
    return train_sub, val_sub, img_table


def audit_train_test_leakage(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, Any]:
    """Check whether any img_id appears in both official train and test splits."""
    train_ids = set(train_df["img_id"].astype(str))
    test_ids = set(test_df["img_id"].astype(str))
    overlap = sorted(train_ids & test_ids)
    return {
        "train_unique_images": len(train_ids),
        "test_unique_images": len(test_ids),
        "overlap_image_count": len(overlap),
        "overlap_pct_of_test_images": round(100.0 * len(overlap) / max(1, len(test_ids)), 4),
        "overlap_img_ids_sample": overlap[:20],
        "overlap_img_ids_all": overlap,
    }


def fetch_host_qa_metadata(
    image_repo: str,
    image_split: str,
    required_ids: set[str],
    out_path: Path,
) -> dict[str, Any]:
    """Stream text-only columns from SimulaMet-HOST/Kvasir-VQA (skips image bytes via Parquet projection)."""
    if out_path.exists() and out_path.stat().st_size > 0:
        df = pd.read_parquet(out_path)
        return {"cached": True, "rows": len(df), "unique_images": int(df["img_id"].nunique())}

    from datasets import load_dataset

    cols = ["img_id", "question", "answer", "source"]
    try:
        ds = load_dataset(image_repo, split=image_split, streaming=True, columns=cols)
    except Exception as exc:
        print(f"[WARN] Parquet column projection failed ({exc}); skipping host_qa enrichment.")
        return {"skipped": True, "reason": str(exc)}

    rows: list[dict[str, str]] = []
    for row in tqdm(ds, desc="Streaming text-only host QA metadata"):
        iid = str(row["img_id"])
        if iid in required_ids:
            rows.append(
                {
                    "img_id": iid,
                    "question": str(row.get("question", "")).strip(),
                    "answer": str(row.get("answer", "")).strip(),
                    "source": str(row.get("source", "")).strip(),
                }
            )
    df = pd.DataFrame(rows)
    df.to_parquet(out_path, index=False)
    return {"cached": False, "rows": len(df), "unique_images": int(df["img_id"].nunique()) if len(df) else 0}


def download_unique_images(
    image_repo: str,
    image_split: str,
    images_dir: Path,
    required_ids: set[str],
    url_fallback_map: dict[str, str] | None = None,
    streaming: bool = True,
) -> dict[str, Any]:
    """Download each unique img_id once as RGB JPEG (resumable, skips existing non-empty files)."""
    from datasets import load_dataset

    images_dir.mkdir(parents=True, exist_ok=True)
    saved = {p.stem for p in images_dir.glob("*.jpg") if p.stat().st_size > 0}
    missing = required_ids - saved
    downloaded_from_host = 0
    downloaded_from_url = 0

    if missing:
        ds_host = load_dataset(image_repo, split=image_split, streaming=streaming)
        pbar = tqdm(total=len(missing), desc="Saving unique Kvasir-VQA images")
        for row in ds_host:
            img_id = str(row["img_id"])
            if img_id not in missing:
                continue
            out_path = images_dir / f"{img_id}.jpg"
            img = row["image"]
            if not isinstance(img, Image.Image):
                img = Image.open(io.BytesIO(img["bytes"])) if isinstance(img, dict) and "bytes" in img else Image.open(img)
            img.convert("RGB").save(out_path, format="JPEG", quality=95)
            saved.add(img_id)
            missing.remove(img_id)
            downloaded_from_host += 1
            pbar.update(1)
            if not missing:
                break
        pbar.close()

    if missing and url_fallback_map:
        for img_id in tqdm(sorted(missing), desc="Fallback URL image download"):
            url = url_fallback_map.get(img_id)
            if not url or not str(url).startswith("http"):
                continue
            try:
                resp = requests.get(url, timeout=30)
                resp.raise_for_status()
                img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                img.save(images_dir / f"{img_id}.jpg", format="JPEG", quality=95)
                saved.add(img_id)
                downloaded_from_url += 1
            except Exception as exc:
                print(f"[WARN] Failed fallback download for {img_id}: {exc}")

    still_missing = sorted(required_ids - saved)
    return {
        "required_unique_images": len(required_ids),
        "available_images": len(required_ids & saved),
        "downloaded_from_host": downloaded_from_host,
        "downloaded_from_url_fallback": downloaded_from_url,
        "missing_count": len(still_missing),
        "missing_sample": still_missing[:20],
    }


def run_download_and_audit(
    cfg: dict[str, Any],
    work_dir: Path,
    images_dir_override: Path | None = None,
    skip_images: bool = False,
) -> dict[str, Any]:
    """Execute Steps 0.1 & 0.2 once (including strict unseen-image holdout & host_qa text streaming)."""
    from datasets import load_dataset

    proc_dir = work_dir / cfg["paths"]["processed_dir"]
    proc_dir.mkdir(parents=True, exist_ok=True)
    images_dir = images_dir_override or (work_dir / cfg["paths"]["images_dir"])

    print(f"[INFO] Loading QA dataset: {cfg['datasets']['qa_repo']}")
    ds = load_dataset(cfg["datasets"]["qa_repo"])
    train_df = ds["train"].to_pandas()
    test_df = ds["test"].to_pandas()
    train_df["img_id"] = train_df["img_id"].astype(str)
    test_df["img_id"] = test_df["img_id"].astype(str)

    leakage = audit_train_test_leakage(train_df, test_df)
    overlap_ids = leakage.pop("overlap_img_ids_all")

    seed = int(cfg["split"]["seed"])
    val_ratio = float(cfg["split"]["val_ratio"])
    n_holdout = int(cfg["split"].get("holdout_overlap_images", 0))

    train_cls_map = build_image_primary_classes(train_df, cfg.get("cleaning"))

    holdout_test_ids: set[str] = set()
    if overlap_ids and n_holdout > 0:
        n_take = min(n_holdout, len(overlap_ids) - 2)
        ov_tbl = pd.DataFrame([{"img_id": iid, "primary_class": train_cls_map[iid]} for iid in overlap_ids])
        sss = StratifiedShuffleSplit(n_splits=1, test_size=n_take, random_state=seed)
        _, holdout_idx = next(sss.split(ov_tbl["img_id"], _safe_strat_labels(ov_tbl["primary_class"].tolist())))
        holdout_test_ids = set(ov_tbl.iloc[holdout_idx]["img_id"])
        print(
            f"[WARNING] Found {len(overlap_ids)} overlapping img_ids ({leakage['overlap_pct_of_test_images']}% of test). "
            f"Holding out {len(holdout_test_ids)} stratified overlap images for strict unseen-image test_disjoint."
        )

    train_pool = train_df[~train_df["img_id"].isin(holdout_test_ids)].reset_index(drop=True)
    target_val_imgs = max(1, int(round(train_df["img_id"].nunique() * val_ratio)))
    val_ratio_adj = min(0.5, target_val_imgs / max(1, train_pool["img_id"].nunique()))

    train_sub, val_sub, tv_manifest = stratified_image_split(
        train_pool,
        val_ratio=val_ratio_adj,
        seed=seed,
        img_to_cls=train_cls_map,
    )
    train_ids = set(train_sub["img_id"])
    val_ids = set(val_sub["img_id"])
    test_disjoint_df = test_df[~test_df["img_id"].isin(train_ids | val_ids)].reset_index(drop=True)
    unseen_ids = set(test_disjoint_df["img_id"])

    assert train_ids.isdisjoint(val_ids), "LEAKAGE: train_sub vs val_sub!"
    assert train_ids.isdisjoint(unseen_ids), "LEAKAGE: train_sub vs test_disjoint!"
    assert val_ids.isdisjoint(unseen_ids), "LEAKAGE: val_sub vs test_disjoint!"

    train_sub.to_parquet(proc_dir / "raw_train_sub.parquet", index=False)
    val_sub.to_parquet(proc_dir / "raw_val_sub.parquet", index=False)
    test_df.to_parquet(proc_dir / "raw_test.parquet", index=False)
    test_disjoint_df.to_parquet(proc_dir / "raw_test_disjoint.parquet", index=False)

    official_test_ids = set(test_df["img_id"])
    unseen_cls_map = build_image_primary_classes(test_disjoint_df, cfg.get("cleaning"))
    unseen_manifest = pd.DataFrame(
        [{"img_id": iid, "primary_class": unseen_cls_map[iid], "split": "test_disjoint"} for iid in sorted(unseen_ids)]
    )
    manifest = pd.concat([tv_manifest, unseen_manifest], ignore_index=True)
    manifest["in_official_test"] = manifest["img_id"].isin(official_test_ids)
    assert len(manifest) == manifest["img_id"].nunique(), "split_manifest must have 1 row per unique img_id!"

    required_ids = set(manifest["img_id"])
    url_map: dict[str, str] = {}
    for frame in (train_df, test_df):
        if "image" in frame.columns:
            for iid, url in zip(frame["img_id"], frame["image"]):
                if iid not in url_map and isinstance(url, str) and url.startswith("http"):
                    url_map[iid] = url

    if skip_images:
        existing = {p.stem for p in images_dir.glob("*.jpg") if p.stat().st_size > 0} if images_dir.exists() else set()
        img_stats = {
            "skipped_download": True,
            "images_dir": str(images_dir),
            "required_unique_images": len(required_ids),
            "available_images": len(required_ids & existing),
            "missing_count": len(required_ids - existing),
        }
    else:
        img_stats = download_unique_images(
            image_repo=cfg["datasets"]["image_repo"],
            image_split=cfg["datasets"].get("image_split", "raw"),
            images_dir=images_dir,
            required_ids=required_ids,
            url_fallback_map=url_map,
            streaming=bool(cfg["datasets"].get("streaming_images", True)),
        )
        img_stats["images_dir"] = str(images_dir)

    manifest["image_exists"] = manifest["img_id"].apply(lambda x: (images_dir / f"{x}.jpg").exists())
    manifest.to_parquet(proc_dir / "split_manifest.parquet", index=False)

    host_qa_stats: dict[str, Any] = {"skipped": True}
    if cfg["datasets"].get("fetch_host_qa", True):
        host_qa_stats = fetch_host_qa_metadata(
            image_repo=cfg["datasets"]["image_repo"],
            image_split=cfg["datasets"].get("image_split", "raw"),
            required_ids=required_ids,
            out_path=proc_dir / "host_qa.parquet",
        )

    audit = {
        "qa_repo": cfg["datasets"]["qa_repo"],
        "strict_unseen_holdout": {
            "enabled": len(holdout_test_ids) > 0,
            "holdout_overlap_images": len(holdout_test_ids),
        },
        "split_rows": {
            "official_train": len(train_df),
            "train_sub": len(train_sub),
            "val_sub": len(val_sub),
            "official_test": len(test_df),
            "test_disjoint": len(test_disjoint_df),
        },
        "split_unique_images": {
            "total_unique": len(manifest),
            "train_sub": len(train_ids),
            "val_sub": len(val_ids),
            "test_disjoint": len(unseen_ids),
            "official_test": len(official_test_ids),
        },
        "test_disjoint_complexity_dist": test_disjoint_df["complexity"].value_counts().sort_index().to_dict(),
        "train_sub_primary_class_dist": tv_manifest[tv_manifest["split"] == "train_sub"]["primary_class"]
        .value_counts()
        .to_dict(),
        "val_sub_primary_class_dist": tv_manifest[tv_manifest["split"] == "val_sub"]["primary_class"]
        .value_counts()
        .to_dict(),
        "train_test_leakage": leakage,
        "host_qa_metadata": host_qa_stats,
        "images": img_stats,
    }
    (proc_dir / "download_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0 Steps 0.1-0.2: Download, Audit & Split Kvasir-VQA-x1")
    parser.add_argument("--config", type=Path, default=Path("configs/data_config.yaml"))
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--images-dir", type=Path, default=None, help="Existing images directory (e.g. untarred images_original.tar)")
    parser.add_argument("--skip-images", action="store_true", help="Skip downloading images if already staged")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    work_dir = args.work_dir or Path(cfg["paths"]["work_dir"])
    audit = run_download_and_audit(cfg, work_dir, images_dir_override=args.images_dir, skip_images=args.skip_images)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
