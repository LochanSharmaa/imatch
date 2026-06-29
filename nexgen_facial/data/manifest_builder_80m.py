"""Build large-scale biometric dataset manifests with governance checks.

This module scans an owned/authorized dataset directory and creates train/val/test CSV
manifests. It does not download or scrape images. It rejects rows that lack consent and
lawful-basis metadata.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image, UnidentifiedImageError

from data.privacy_gate import DatasetPrivacyGate, PrivacyGateConfig

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class ManifestBuildConfig:
    dataset_root: Path
    metadata_csv: Path
    output_dir: Path
    train_split: float = 0.96
    val_split: float = 0.02
    test_split: float = 0.02
    min_images_per_identity: int = 2
    max_images_per_identity: int = 5000
    seed: int = 20260629


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def average_hash(path: Path, hash_size: int = 8) -> str:
    """Return a compact average-hash hex string for duplicate detection."""
    with Image.open(path) as img:
        gray = img.convert("L").resize((hash_size, hash_size))
        pixels = list(gray.getdata())
    avg = sum(pixels) / len(pixels)
    bits = "".join("1" if pixel >= avg else "0" for pixel in pixels)
    return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def validate_image(path: Path) -> tuple[int, int]:
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported extension: {path.suffix}")
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            width, height = img.size
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Corrupt or unreadable image: {path}") from exc
    if width < 48 or height < 48:
        raise ValueError(f"Image too small: {width}x{height}")
    return width, height


def load_metadata(metadata_csv: Path) -> dict[str, dict[str, str]]:
    with metadata_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("metadata CSV has no header")
        if "image_path" not in reader.fieldnames:
            raise ValueError("metadata CSV must contain image_path")
        return {row["image_path"]: row for row in reader}


def discover_images(root: Path) -> Iterable[Path]:
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in ALLOWED_EXTENSIONS:
            yield path


def split_identities(identity_ids: list[str], train_split: float, val_split: float, seed: int) -> dict[str, str]:
    rng = random.Random(seed)
    ids = identity_ids[:]
    rng.shuffle(ids)
    n = len(ids)
    train_cut = int(n * train_split)
    val_cut = train_cut + int(n * val_split)
    split_map: dict[str, str] = {}
    for idx, identity_id in enumerate(ids):
        if idx < train_cut:
            split_map[identity_id] = "train"
        elif idx < val_cut:
            split_map[identity_id] = "val"
        else:
            split_map[identity_id] = "test"
    return split_map


def build_manifest(config: ManifestBuildConfig) -> dict[str, int]:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = load_metadata(config.metadata_csv)
    gate = DatasetPrivacyGate(PrivacyGateConfig())
    rows: list[dict[str, str]] = []
    rejected: list[dict[str, object]] = []

    for img_path in discover_images(config.dataset_root):
        rel = img_path.relative_to(config.dataset_root).as_posix()
        meta = metadata.get(rel)
        if meta is None:
            rejected.append({"image_path": rel, "reason": "missing_metadata"})
            continue
        decision = gate.validate_row(meta)
        if not decision.accepted:
            rejected.append({"image_path": rel, "reason": decision.reasons})
            continue
        try:
            width, height = validate_image(img_path)
            file_hash = sha256_file(img_path)
            perceptual_hash = average_hash(img_path)
        except ValueError as exc:
            rejected.append({"image_path": rel, "reason": str(exc)})
            continue
        row = dict(meta)
        row.update(
            {
                "image_path": rel,
                "width": str(width),
                "height": str(height),
                "sha256": file_hash,
                "average_hash": perceptual_hash,
            }
        )
        rows.append(row)

    by_identity: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_identity[row["identity_id"]].append(row)

    filtered: list[dict[str, str]] = []
    for identity_id, id_rows in by_identity.items():
        if len(id_rows) < config.min_images_per_identity:
            rejected.extend({"image_path": r["image_path"], "reason": "identity_below_min_images"} for r in id_rows)
            continue
        id_rows = id_rows[: config.max_images_per_identity]
        filtered.extend(id_rows)

    split_map = split_identities(sorted({r["identity_id"] for r in filtered}), config.train_split, config.val_split, config.seed)
    for row in filtered:
        row["split"] = split_map[row["identity_id"]]

    fields = sorted({key for row in filtered for key in row.keys()})
    counts = Counter(row["split"] for row in filtered)
    for split in ("train", "val", "test"):
        out = config.output_dir / f"{split}_80m.csv"
        with out.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in filtered:
                if row["split"] == split:
                    writer.writerow(row)

    rejected_path = config.output_dir / "rejected_rows.jsonl"
    with rejected_path.open("w", encoding="utf-8") as handle:
        for item in rejected:
            handle.write(json.dumps(item, sort_keys=True) + "\n")

    stats = {
        "accepted_images": len(filtered),
        "rejected_images": len(rejected),
        "identities": len({r["identity_id"] for r in filtered}),
        "train_images": counts["train"],
        "val_images": counts["val"],
        "test_images": counts["test"],
    }
    (config.output_dir / "manifest_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build authorized 80M-scale face training manifests")
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--metadata-csv", required=True, type=Path)
    parser.add_argument("--output-dir", default=Path("manifests"), type=Path)
    parser.add_argument("--min-images-per-identity", default=2, type=int)
    parser.add_argument("--max-images-per-identity", default=5000, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ManifestBuildConfig(
        dataset_root=args.dataset_root,
        metadata_csv=args.metadata_csv,
        output_dir=args.output_dir,
        min_images_per_identity=args.min_images_per_identity,
        max_images_per_identity=args.max_images_per_identity,
    )
    stats = build_manifest(config)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
