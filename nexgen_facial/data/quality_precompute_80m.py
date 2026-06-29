"""Precompute per-image quality metrics for 80M-scale datasets.

Computes: blur score, brightness, contrast, resolution, face-size ratio,
and a composite quality score. Saves a quality manifest CSV.

Usage:
    python -m data.quality_precompute_80m \\
        --manifest manifests/train_80m.csv \\
        --dataset-root /data/faces \\
        --output manifests/quality_train_80m.csv \\
        --num-workers 16
"""
from __future__ import annotations

import argparse
import csv
import logging
import multiprocessing
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

try:
    import cv2
    _CV2_AVAILABLE = True
except ImportError:
    _CV2_AVAILABLE = False
    logger.warning("OpenCV not available — quality scoring will use PIL-only fallback")

try:
    from PIL import Image, UnidentifiedImageError
    _PIL_AVAILABLE = True
except ImportError:
    _PIL_AVAILABLE = False


@dataclass
class ImageQuality:
    """Per-image quality measurements."""

    image_path: str
    width: int
    height: int
    resolution_pixels: int          # width * height
    blur_score: float               # Laplacian variance (higher = sharper)
    brightness_mean: float          # Mean pixel value [0, 255]
    contrast_std: float             # Pixel standard deviation
    face_size_ratio: float          # Approximate face area / total area (placeholder)
    composite_quality: float        # Weighted quality score [0, 1]
    error: str                      # Empty if successful


def _laplacian_variance(gray_array) -> float:
    """Compute the variance of the Laplacian (blur measure)."""
    if _CV2_AVAILABLE:
        return float(cv2.Laplacian(gray_array, cv2.CV_64F).var())
    # PIL-only fallback: simple gradient approximation
    import numpy as np
    gy, gx = np.gradient(gray_array.astype(float))
    return float(np.var(np.sqrt(gx ** 2 + gy ** 2)))


def _compute_quality(image_path: str, dataset_root: str) -> ImageQuality:
    """Worker function: compute quality metrics for one image."""
    full_path = Path(dataset_root) / image_path
    empty = ImageQuality(
        image_path=image_path,
        width=0,
        height=0,
        resolution_pixels=0,
        blur_score=0.0,
        brightness_mean=0.0,
        contrast_std=0.0,
        face_size_ratio=0.0,
        composite_quality=0.0,
        error="",
    )
    if not full_path.exists():
        return ImageQuality(**{**asdict(empty), "error": "file_not_found"})

    try:
        if _CV2_AVAILABLE:
            import numpy as np
            bgr = cv2.imread(str(full_path))
            if bgr is None:
                return ImageQuality(**{**asdict(empty), "error": "cv2_load_failed"})
            h, w = bgr.shape[:2]
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            blur = _laplacian_variance(gray)
            brightness = float(np.mean(gray))
            contrast = float(np.std(gray))
        elif _PIL_AVAILABLE:
            import numpy as np
            with Image.open(full_path) as img:
                rgb = img.convert("RGB")
                gray_img = img.convert("L")
                w, h = rgb.size
                gray_arr = np.array(gray_img, dtype=float)
            blur = _laplacian_variance(gray_arr)
            brightness = float(gray_arr.mean())
            contrast = float(gray_arr.std())
        else:
            return ImageQuality(**{**asdict(empty), "error": "no_image_library"})

        resolution = w * h
        # Normalize quality components to [0, 1]
        blur_norm = min(1.0, blur / 500.0)          # 500 = sharp face threshold
        brightness_norm = 1.0 - abs(brightness - 128.0) / 128.0  # 128 = ideal
        contrast_norm = min(1.0, contrast / 64.0)   # 64 = good contrast
        resolution_norm = min(1.0, resolution / (112 * 112))

        composite = (
            0.40 * blur_norm
            + 0.25 * brightness_norm
            + 0.20 * contrast_norm
            + 0.15 * resolution_norm
        )
        composite = max(0.0, min(1.0, composite))

        # Face-size ratio: placeholder — real face detection needed for actual ratio
        face_size_ratio = 0.5

        return ImageQuality(
            image_path=image_path,
            width=w,
            height=h,
            resolution_pixels=resolution,
            blur_score=round(blur, 4),
            brightness_mean=round(brightness, 2),
            contrast_std=round(contrast, 2),
            face_size_ratio=face_size_ratio,
            composite_quality=round(composite, 4),
            error="",
        )
    except Exception as exc:
        return ImageQuality(**{**asdict(empty), "error": str(exc)[:200]})


def _worker_init(root: str) -> None:
    global _WORKER_DATASET_ROOT
    _WORKER_DATASET_ROOT = root


def _worker_call(image_path: str) -> ImageQuality:
    return _compute_quality(image_path, _WORKER_DATASET_ROOT)


def precompute_quality(
    manifest_csv: str | Path,
    dataset_root: str | Path,
    output_csv: str | Path,
    num_workers: int = 4,
    progress_interval: int = 10000,
) -> dict[str, int]:
    """Precompute quality metrics for all images listed in a manifest CSV.

    Args:
        manifest_csv:      Path to train/val/test manifest.
        dataset_root:      Root directory containing image files.
        output_csv:        Path for the output quality manifest.
        num_workers:       Number of parallel processes.
        progress_interval: Log progress every N images.

    Returns:
        Dict with counts of processed, failed, and total images.
    """
    manifest_path = Path(manifest_csv)
    root_str = str(dataset_root)
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load image paths from manifest
    image_paths: list[str] = []
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "image_path" not in reader.fieldnames:
            raise ValueError(f"Manifest {manifest_path} must have 'image_path' column")
        for row in reader:
            image_paths.append(row["image_path"])

    if not image_paths:
        raise ValueError(f"Manifest {manifest_path} contains no image rows")

    logger.info(
        "Precomputing quality for %d images using %d workers",
        len(image_paths),
        num_workers,
    )
    start = time.time()
    results: list[ImageQuality] = []

    if num_workers > 1:
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(
            processes=num_workers,
            initializer=_worker_init,
            initargs=(root_str,),
        ) as pool:
            for i, result in enumerate(
                pool.imap(_worker_call, image_paths, chunksize=256), start=1
            ):
                results.append(result)
                if i % progress_interval == 0:
                    elapsed = time.time() - start
                    rate = i / elapsed
                    logger.info(
                        "Progress: %d / %d images (%.0f img/s, ETA %.0f s)",
                        i,
                        len(image_paths),
                        rate,
                        (len(image_paths) - i) / max(rate, 1),
                    )
    else:
        for i, img_path in enumerate(image_paths, start=1):
            results.append(_compute_quality(img_path, root_str))
            if i % progress_interval == 0:
                logger.info("Progress: %d / %d images", i, len(image_paths))

    # Write quality manifest
    fieldnames = list(asdict(results[0]).keys())
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))

    total = len(results)
    failed = sum(1 for r in results if r.error)
    processed = total - failed
    elapsed = time.time() - start
    logger.info(
        "Quality precompute done: %d processed, %d failed, %.1f s (%.0f img/s)",
        processed,
        failed,
        elapsed,
        total / max(elapsed, 1),
    )
    return {"total": total, "processed": processed, "failed": failed}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precompute image quality metrics for 80M-scale face dataset"
    )
    parser.add_argument("--manifest", required=True, type=Path, help="Input manifest CSV")
    parser.add_argument("--dataset-root", required=True, type=Path, help="Root directory of images")
    parser.add_argument("--output", required=True, type=Path, help="Output quality manifest CSV")
    parser.add_argument("--num-workers", default=4, type=int, help="Number of worker processes")
    parser.add_argument("--progress-interval", default=10000, type=int)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    stats = precompute_quality(
        manifest_csv=args.manifest,
        dataset_root=args.dataset_root,
        output_csv=args.output,
        num_workers=args.num_workers,
        progress_interval=args.progress_interval,
    )
    import json
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
