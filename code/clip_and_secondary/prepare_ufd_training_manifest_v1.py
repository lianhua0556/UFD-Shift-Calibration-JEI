"""Inventory the exact encoded training images without downloading or changing them.

Run locally or on a server with Python 3.9+. This deliberately does not decode
images, import torch, create features, or establish historical image identity.
The resulting inventory can contain sensitive paths and dataset-derived hashes.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

EXTENSIONS = {"png", "jpg", "JPEG", "jpeg"}


def file_hash(path):
    digest = hashlib.sha256()
    before = path.stat()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"File changed while hashing: {path}")
    return digest.hexdigest(), before.st_size


def inventory(root, out, expected_count=None):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Training root must be an existing non-symlink directory")
    root = root.resolve(strict=True)
    out = out.absolute()
    if out.exists() or out.is_symlink():
        raise FileExistsError("Output path already exists")
    resolved_output = out.resolve()
    if resolved_output == root or root in resolved_output.parents:
        raise ValueError("Output must be outside the training image directory")
    out.mkdir(parents=True, exist_ok=False)
    try:
        files = []
        errors = []
        def walk_error(error):
            errors.append(str(error))

        for parent, dirs, names in os.walk(root, followlinks=False, onerror=walk_error):
            parent = Path(parent)
            for name in dirs:
                if (parent / name).is_symlink():
                    raise ValueError(f"Symlinked directory is not supported: {parent / name}")
            for name in names:
                path = parent / name
                if path.is_symlink():
                    raise ValueError(f"Symlinked file is not supported: {path}")
                parts = name.split(".")
                # Match the repository's get_list/recursively_read extension test.
                if len(parts) < 2:
                    raise ValueError(f"Original loader cannot parse filename without a dot: {path}")
                if parts[1] not in EXTENSIONS:
                    continue
                rel = path.relative_to(root)
                labels = {part for part in rel.parts[:-1] if part in ("0_real", "1_fake")}
                # The original loader uses substring matching on the full path.
                full = str(path)
                old_labels = {token for token in ("0_real", "1_fake") if token in full}
                if len(labels) != 1 or labels != old_labels:
                    raise ValueError(f"Ambiguous or loader-incompatible label: {rel}")
                if not path.is_file():
                    raise ValueError(f"Not a regular file: {rel}")
                files.append((rel.as_posix(), 0 if "0_real" in labels else 1, path))
        if errors:
            raise OSError("Directory traversal failed: " + errors[0])
        if not files:
            raise ValueError("No loader-compatible training images found")
        if expected_count is not None and len(files) != expected_count:
            raise ValueError(f"Found {len(files)} images; expected {expected_count}")
        files.sort(key=lambda item: item[0])
        manifest = out / "training_images.csv"
        counts = {0: 0, 1: 0}
        digests = {}
        duplicates = 0
        conflicting_hashes = set()
        with manifest.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["relative_path", "label", "size_bytes", "sha256"])
            for rel, label, path in files:
                digest, size = file_hash(path)
                if digest in digests:
                    duplicates += 1
                    if digests[digest] != label:
                        conflicting_hashes.add(digest)
                else:
                    digests[digest] = label
                counts[label] += 1
                writer.writerow([rel, label, size, digest])
        result = {
            "format_version": 1,
            "scope": "encoded training image bytes; no decoding or inference",
            "training_root": str(root),
            "total": len(files),
            "real": counts[0],
            "fake": counts[1],
            "duplicate_records_beyond_first": duplicates,
            "distinct_cross_label_sha256": len(conflicting_hashes),
            "manifest_sha256": file_hash(manifest)[0],
            "script_sha256": file_hash(Path(__file__).resolve())[0],
            "python": sys.version,
            "limitations": [
                "Does not prove historical training images had the same bytes.",
                "Does not verify decoding, near duplicates or CLIP pretraining overlap.",
                "Does not prove the directory was unchanged before or after the scan.",
            ],
        }
        if conflicting_hashes:
            raise ValueError("Identical image bytes occur under both labels; inspect before training")
        with (out / "COMPLETE.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        return result
    except Exception as error:
        (out / "FAILED.txt").write_text(f"{type(error).__name__}: {error}\n", encoding="utf-8")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-count", type=int)
    args = parser.parse_args()
    if args.expected_count is not None and args.expected_count <= 0:
        parser.error("--expected-count must be positive")
    print(json.dumps(inventory(args.train_root, args.output, args.expected_count), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
