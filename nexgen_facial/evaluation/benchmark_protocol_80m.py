"""Benchmark protocol for consented verification and enrolled-gallery evaluation."""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class ScorePair:
    score: float
    same_identity: bool
    quality: float = 1.0
    group: str = "all"


def load_scores(path: str | Path) -> list[ScorePair]:
    pairs: list[ScorePair] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"score", "same_identity"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Score CSV missing columns: {sorted(missing)}")
        for row in reader:
            same = str(row["same_identity"]).strip().lower() in {"1", "true", "yes", "genuine"}
            score = float(row["score"])
            quality = float(row.get("quality", "1.0") or 1.0)
            group = str(row.get("group", "all") or "all")
            pairs.append(ScorePair(score, same, quality, group))
    if not pairs:
        raise ValueError("No score pairs loaded")
    return pairs


def metrics_at_threshold(pairs: Iterable[ScorePair], threshold: float) -> dict[str, float]:
    tp = fp = tn = fn = 0
    for pair in pairs:
        predicted = pair.score >= threshold
        if predicted and pair.same_identity:
            tp += 1
        elif predicted and not pair.same_identity:
            fp += 1
        elif not predicted and not pair.same_identity:
            tn += 1
        else:
            fn += 1
    far = fp / max(1, fp + tn)
    frr = fn / max(1, fn + tp)
    tar = tp / max(1, tp + fn)
    accuracy = (tp + tn) / max(1, tp + tn + fp + fn)
    return {"threshold": threshold, "far": far, "frr": frr, "tar": tar, "accuracy": accuracy, "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def threshold_for_far(pairs: list[ScorePair], target_far: float) -> float:
    impostor_scores = sorted([p.score for p in pairs if not p.same_identity], reverse=True)
    if not impostor_scores:
        raise ValueError("Cannot tune FAR without impostor scores")
    allowed_fp = int(np.floor(target_far * len(impostor_scores)))
    index = min(max(allowed_fp, 0), len(impostor_scores) - 1)
    return float(impostor_scores[index])


def calculate_eer(pairs: list[ScorePair]) -> dict[str, float]:
    scores = sorted({p.score for p in pairs})
    best = {"eer": 1.0, "threshold": scores[0]}
    for threshold in scores:
        m = metrics_at_threshold(pairs, threshold)
        diff = abs(m["far"] - m["frr"])
        if diff < abs(best["eer"] - best.get("frr", best["eer"])):
            eer = (m["far"] + m["frr"]) / 2.0
            best = {"eer": eer, "threshold": threshold, "far": m["far"], "frr": m["frr"]}
    return best


def run_verification_report(score_csv: str | Path, out_json: str | Path, far_targets: list[float]) -> dict[str, object]:
    pairs = load_scores(score_csv)
    report: dict[str, object] = {
        "protocol": "authorized consent-based 1:1 verification",
        "claims_policy": "report only benchmark-specific metrics; no universal accuracy claim",
        "total_pairs": len(pairs),
        "genuine_pairs": sum(1 for p in pairs if p.same_identity),
        "impostor_pairs": sum(1 for p in pairs if not p.same_identity),
        "eer": calculate_eer(pairs),
        "tar_at_far": {},
    }
    for target in far_targets:
        threshold = threshold_for_far(pairs, target)
        m = metrics_at_threshold(pairs, threshold)
        report["tar_at_far"][str(target)] = m
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate benchmark report from similarity score CSV")
    parser.add_argument("--scores", required=True)
    parser.add_argument("--out", default="artifacts/reports/verification_report.json")
    parser.add_argument("--far", nargs="*", type=float, default=[0.001, 0.0001, 0.00001, 0.000001])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_verification_report(args.scores, args.out, args.far)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
