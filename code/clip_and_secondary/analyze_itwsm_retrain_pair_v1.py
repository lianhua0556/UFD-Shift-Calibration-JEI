"""Paired descriptive analysis of historical and rebuilt ITW-SM predictions.

The same frozen images are used in both runs. This does not rerun either model,
measure training-population uncertainty, or prove independence of target images.
"""
import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

SEEDS = ("1234", "2025")
MODELS = ("bce", "lambda2", "lambda8", "blend")
CONDITIONS = ("clean", "jpeg50")
PLATFORMS = ("Facebook", "Instagram", "LinkedIn", "X")
KEYS = tuple(f"{s}_{m}" for s in SEEDS for m in MODELS)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_rows(saved, selection):
    if len(saved) != len(selection):
        raise ValueError("Prediction row count differs from selection")
    for row, expected in zip(saved, selection):
        if (row.get("image_sha256"), row.get("label"), row.get("platform")) != (
                expected["sha256"], expected["target"], expected["platform"]):
            raise ValueError("Prediction identities or ordering differ")
        for key in KEYS:
            value = float(row[key])
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Invalid prediction probability")


def analyze(selection_dir, expected, old_dir, new_dir, output, replicates, bootstrap_seed):
    if output.exists() or output.is_symlink():
        raise FileExistsError("Output exists")
    if not re.fullmatch(r"[0-9a-f]{64}", expected) or replicates <= 0:
        raise ValueError("Invalid selection hash or bootstrap replicate count")
    manifest = selection_dir / "selection.csv"
    selection_meta = json.loads((selection_dir / "selection_metadata.json").read_text(encoding="utf-8"))
    metadata = {name: json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
                for name, directory in (("old", old_dir), ("new", new_dir))}
    if sha(manifest) != expected or selection_meta.get("selection_sha256") != expected or any(
            value.get("selection_sha256") != expected for value in metadata.values()):
        raise ValueError("Selection identity mismatch")
    selection = read(manifest)
    quota = selection_meta.get("quota_per_platform_and_class")
    if quota not in (200, 250) or len(selection) != 8 * quota or len({r["sha256"] for r in selection}) != len(selection):
        raise ValueError("Unexpected selection size, quota or duplicate")
    thresholds = {}
    for label, meta in metadata.items():
        for key in KEYS:
            value = float(meta["source_thresholds"][key])
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Invalid source threshold")
            thresholds[label, key] = value
    import numpy as np
    from analyze_itwsm_predictions_v1 import auc

    indices = {(platform, label): np.array([i for i, row in enumerate(selection)
               if row["platform"] == platform and row["target"] == label], dtype=int)
               for platform in PLATFORMS for label in ("0", "1")}
    if any(len(index) != quota for index in indices.values()):
        raise ValueError("Unbalanced platform/class selection")
    scores, input_hashes = {}, {}
    for generation, directory in (("old", old_dir), ("new", new_dir)):
        for condition in CONDITIONS:
            path = directory / f"{condition}_predictions.csv"
            rows = read(path)
            check_rows(rows, selection)
            input_hashes[f"{generation}_{condition}"] = sha(path)
            for key in KEYS:
                scores[generation, condition, key] = np.asarray([float(row[key]) for row in rows])
    detail = []
    for condition in CONDITIONS:
        for key in KEYS:
            for platform in PLATFORMS:
                real, fake = indices[platform, "0"], indices[platform, "1"]
                old, new = scores["old", condition, key], scores["new", condition, key]
                oa, na = auc(old[real], old[fake]), auc(new[real], new[fake])
                detail.append({"condition": condition, "head": key, "platform": platform,
                               "old_auroc": oa, "new_auroc": na, "new_minus_old_auroc_pp": na - oa,
                               "old_fpr": 100 * float(np.mean(old[real] > thresholds["old", key])),
                               "new_fpr": 100 * float(np.mean(new[real] > thresholds["new", key])),
                               "old_fake_tpr": 100 * float(np.mean(old[fake] > thresholds["old", key])),
                               "new_fake_tpr": 100 * float(np.mean(new[fake] > thresholds["new", key]))})
    rng = np.random.default_rng(bootstrap_seed)
    draws = {(condition, model): [] for condition in CONDITIONS for model in MODELS}
    for _ in range(replicates):
        resampled = {key: value[rng.integers(0, len(value), size=len(value))] for key, value in indices.items()}
        for condition in CONDITIONS:
            for model in MODELS:
                diffs = []
                for seed in SEEDS:
                    key = f"{seed}_{model}"
                    old, new = scores["old", condition, key], scores["new", condition, key]
                    for platform in PLATFORMS:
                        real, fake = resampled[platform, "0"], resampled[platform, "1"]
                        diffs.append(auc(new[real], new[fake]) - auc(old[real], old[fake]))
                draws[condition, model].append(sum(diffs) / len(diffs))
    intervals = []
    for condition in CONDITIONS:
        for model in MODELS:
            selected = [row["new_minus_old_auroc_pp"] for row in detail
                        if row["condition"] == condition and row["head"].endswith("_" + model)]
            low, high = np.percentile(draws[condition, model], [2.5, 97.5])
            intervals.append({"condition": condition, "model": model,
                              "new_minus_old_auroc_pp": sum(selected) / len(selected),
                              "percentile_95_low_pp": float(low), "percentile_95_high_pp": float(high)})
    output.mkdir(parents=True, exist_ok=False)
    for name, data in (("per_platform.csv", detail), ("paired_bootstrap.csv", intervals)):
        with (output / name).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    record = {"selection_sha256": expected, "prediction_sha256": input_hashes,
              "old_metadata_sha256": sha(old_dir / "metadata.json"), "new_metadata_sha256": sha(new_dir / "metadata.json"),
              "script_sha256": sha(Path(__file__).resolve()), "numpy": np.__version__,
              "bootstrap_replicates": replicates, "bootstrap_seed": bootstrap_seed,
              "estimand": "New minus old AUROC, averaged over four platform groups and two fixed training repeats.",
              "limits": ["Selected images and fixed heads; no independent-training or platform-population uncertainty.",
                         "Potential common content and near duplicates are not clustered.",
                         "Multiple comparison correction is not applied.",
                         "Each generation uses its own source threshold; target FPR is not matched."]}
    (output / "metadata.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--selection-sha256", required=True)
    p.add_argument("--old", type=Path, required=True)
    p.add_argument("--new", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--bootstrap-replicates", type=int, default=2000)
    p.add_argument("--bootstrap-seed", type=int, default=20261031)
    args = p.parse_args()
    analyze(args.selection, args.selection_sha256, args.old, args.new, args.output,
            args.bootstrap_replicates, args.bootstrap_seed)
    print("Paired historical and rebuilt ITW-SM analysis saved.")


if __name__ == "__main__":
    main()
