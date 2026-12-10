"""Run one three-objective training repeat using the pinned historical script.

The two rebuilt caches must already have passing cache-audit reports. Creates a
new output directory, never overwrites prior outputs, and requires CUDA. It does
not download images, generate caches, calibrate thresholds, or score test data.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import traceback
from pathlib import Path

PINNED_TRAIN_BLOB = "a700948b7032f62b15447a02016c57a36e20838d"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob(path):
    data = path.read_bytes()
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def verify_cache(cache, report_path, manifest_hash, seed):
    if cache.is_symlink() or not cache.is_dir() or report_path.is_symlink() or not report_path.is_file():
        raise ValueError("Cache directory or audit report is missing or symlinked")
    info = json.loads(report_path.read_text(encoding="utf-8"))
    if info.get("training_manifest_sha256") != manifest_hash or info.get("cache_seed") != seed:
        raise ValueError("Cache audit is bound to a different manifest or seed")
    entries = info.get("shards")
    if not isinstance(entries, list) or not entries or info.get("n_shards") != len(entries):
        raise ValueError("Invalid cache audit shard list")
    if info.get("dimension") != 768 or info.get("feature_dtype") != "float16":
        raise ValueError("Unexpected cache metadata")
    expected = [f"shard_{i:03d}.pt" for i in range(len(entries))]
    if [entry.get("name") for entry in entries] != expected:
        raise ValueError("Invalid shard sequence")
    actual = sorted(p.name for p in cache.glob("shard_*.pt"))
    if actual != expected:
        raise ValueError("Cache files differ from audit report")
    for entry in entries:
        path = cache / entry["name"]
        if path.is_symlink() or not path.is_file() or sha(path) != entry.get("sha256"):
            raise ValueError(f"Cache shard identity changed: {path.name}")
    if sum(entry.get("records", 0) for entry in entries) != info.get("n_records"):
        raise ValueError("Cache counts are inconsistent")
    return info


def run(args):
    script = args.train_script.resolve(strict=True)
    if not script.is_file() or git_blob(script) != PINNED_TRAIN_BLOB:
        raise ValueError("Historical training script does not match the pinned Git blob")
    if args.seed_a == args.seed_b or args.cache_a.resolve() == args.cache_b.resolve():
        raise ValueError("Two distinct cache seeds and paths are required")
    first = verify_cache(args.cache_a, args.audit_a, args.manifest_sha256, args.seed_a)
    second = verify_cache(args.cache_b, args.audit_b, args.manifest_sha256, args.seed_b)
    if first["n_records"] != second["n_records"]:
        raise ValueError("Cache sizes differ")
    output = args.output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError("Output already exists")
    resolved_output = output.resolve()
    if any(resolved_output == root or root in resolved_output.parents
           for root in (args.cache_a.resolve(), args.cache_b.resolve())):
        raise ValueError("Output must be outside both cache directories")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    output.mkdir(parents=True, exist_ok=False)
    try:
        cache_link_root = output / "work" / "cached_features"
        cache_link_root.mkdir(parents=True)
        (cache_link_root / "train_aug_seed123").symlink_to(args.cache_a.resolve(strict=True), target_is_directory=True)
        (cache_link_root / "train_aug_seed456").symlink_to(args.cache_b.resolve(strict=True), target_is_directory=True)
        model_dir = output / "models"
        model_dir.mkdir()
        summary = {"script_git_blob": PINNED_TRAIN_BLOB, "train_script_sha256": sha(script),
                   "runner_sha256": sha(Path(__file__).resolve()), "training_manifest_sha256": args.manifest_sha256,
                   "cache_audit_sha256": [sha(args.audit_a), sha(args.audit_b)],
                   "cache_seeds": [args.seed_a, args.seed_b], "head_seed": args.head_seed,
                   "python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
                   "gpu": torch.cuda.get_device_name(0), "heads": {}}
        for name, margin in (("bce", "0"), ("lambda2", "2"), ("lambda8", "8")):
            model = model_dir / f"{name}.pth"
            log = output / f"{name}.log"
            command = [sys.executable, str(script), "--lambda_margin", margin, "--margin", "1",
                       "--epochs", "10", "--batch_size", "4096", "--lr", "0.0001",
                       "--seed", str(args.head_seed), "--out", str(model)]
            print(f"Training {name}; output log: {log}", flush=True)
            with log.open("x", encoding="utf-8") as stream:
                completed = subprocess.run(command, cwd=output / "work", stdout=stream,
                                           stderr=subprocess.STDOUT, check=False)
            if completed.returncode != 0 or not model.is_file() or model.is_symlink():
                raise RuntimeError(f"Training {name} failed; preserve {log}")
            state = torch.load(model, map_location="cpu", weights_only=True)
            if (set(state) != {"weight", "bias"} or tuple(state["weight"].shape) != (1, 768)
                    or tuple(state["bias"].shape) != (1,) or not bool(torch.isfinite(state["weight"]).all())
                    or not bool(torch.isfinite(state["bias"]).all())):
                raise ValueError(f"Invalid trained model: {name}")
            summary["heads"][name] = {"lambda_margin": int(margin), "model_sha256": sha(model),
                                      "log_sha256": sha(log), "command": command}
        if git_blob(script) != PINNED_TRAIN_BLOB:
            raise ValueError("Training script changed during run")
        verify_cache(args.cache_a, args.audit_a, args.manifest_sha256, args.seed_a)
        verify_cache(args.cache_b, args.audit_b, args.manifest_sha256, args.seed_b)
        with (output / "COMPLETE.json").open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        return summary
    except Exception:
        (output / "FAILED.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-script", type=Path, required=True)
    parser.add_argument("--cache-a", type=Path, required=True)
    parser.add_argument("--cache-b", type=Path, required=True)
    parser.add_argument("--audit-a", type=Path, required=True)
    parser.add_argument("--audit-b", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--seed-a", type=int, required=True)
    parser.add_argument("--seed-b", type=int, required=True)
    parser.add_argument("--head-seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args)
    print("Training repeat finished; source thresholds and target evaluation remain pending.")


if __name__ == "__main__":
    main()
