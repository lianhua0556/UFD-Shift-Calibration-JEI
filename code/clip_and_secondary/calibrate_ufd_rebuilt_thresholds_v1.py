"""Calibrate rebuilt heads from bound source-clean predictions; never target scores.

Consumes source predictions created by a future identity-checked evaluator. This
script does not perform image inference and does not validate that inference code.
"""
import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

KEYS = tuple(f"{seed}_{model}" for seed in ("1234", "2025") for model in ("bce", "lambda2", "lambda8", "blend"))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def threshold(values, allowance=20):
    if len(values) <= allowance or any(not math.isfinite(x) or not 0 <= x <= 1 for x in values):
        raise ValueError("Insufficient or invalid real-image probabilities")
    cutoff = sorted(values, reverse=True)[allowance]
    count = sum(x > cutoff for x in values)
    return {"threshold": cutoff, "source_false_positives": count, "source_real_count": len(values),
            "strict_rule": "probability > threshold", "ties_at_cutoff": sum(x == cutoff for x in values)}


def calibrate(manifest, expected_sha, predictions, evaluation_meta, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError("Output already exists")
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha) or sha(manifest) != expected_sha:
        raise ValueError("Source manifest SHA-256 mismatch")
    meta = json.loads(evaluation_meta.read_text(encoding="utf-8"))
    if meta.get("source_manifest_sha256") != expected_sha or meta.get("condition") != "clean":
        raise ValueError("Evaluation metadata is not bound to the source-clean manifest")
    if meta.get("prediction_sha256") != sha(predictions):
        raise ValueError("Source prediction SHA-256 mismatch")
    models = meta.get("head_sha256")
    if not isinstance(models, dict) or set(models) != set(KEYS) or any(
        not re.fullmatch(r"[0-9a-f]{64}", str(value)) for value in models.values()
    ):
        raise ValueError("Evaluation metadata lacks the eight bound head hashes")
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        source = list(csv.DictReader(stream))
    with predictions.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["image_sha256", "label", *KEYS]:
            raise ValueError("Unexpected source prediction columns")
        rows = list(reader)
    if len(source) != 8000 or len(rows) != len(source):
        raise ValueError("Expected 8000 source records and matching predictions")
    if sum(row.get("label") == "0" for row in source) != 4000 or sum(row.get("label") == "1" for row in source) != 4000:
        raise ValueError("Expected 4000 source images per class")
    if len({row["relative_path"] for row in source}) != len(source):
        raise ValueError("Duplicate source path")
    for actual, expected in zip(rows, source):
        if (actual["image_sha256"], actual["label"]) != (expected["sha256"], expected["label"]):
            raise ValueError("Source image identity/order differs from manifest")
        if any(not math.isfinite(float(actual[key])) or not 0 <= float(actual[key]) <= 1 for key in KEYS):
            raise ValueError("Source prediction contains invalid probability")
    values = {key: threshold([float(row[key]) for row in rows if row["label"] == "0"]) for key in KEYS}
    result = {"source_manifest_sha256": expected_sha, "source_prediction_sha256": sha(predictions),
              "evaluation_metadata_sha256": sha(evaluation_meta), "head_sha256": models,
              "thresholds": values, "script_sha256": sha(Path(__file__).resolve()),
              "limits": ["Thresholds are empirical source-development criteria, not target-FPR guarantees.",
                         "Input metadata and hashes do not independently prove inference or historical image identity."]}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--source-manifest-sha256", required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--evaluation-meta", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = calibrate(args.source_manifest, args.source_manifest_sha256, args.predictions, args.evaluation_meta, args.output)
    print(json.dumps({key: value["source_false_positives"] for key, value in result["thresholds"].items()}, indent=2))


if __name__ == "__main__":
    main()
