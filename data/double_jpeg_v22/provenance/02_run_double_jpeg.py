#!/usr/bin/env python3
"""Stage C: Controlled Same-Origin Single- vs. Double-JPEG Compression Experiment (v22).

Evaluates 7 paired conditions on the exact same native-PNG images from R3GAN (1,500 real / 4,500 gen),
SDXL (253 real / 1,000 gen), and FLUX.1-dev (343 real / 1,000 gen) = 8,596 images:
  C0: clean_png      (Control: decoded native PNG, no JPEG pass)
  C1: jpg50          (Single: PNG -> JPEG Q=50)
  C2: jpg30          (Single: PNG -> JPEG Q=30)
  C3: jpg85_jpg50    (Double: PNG -> JPEG Q=85 -> JPEG Q=50)
  C4: jpg75_jpg50    (Double: PNG -> JPEG Q=75 -> JPEG Q=50)
  C5: jpg85_jpg30    (Double: PNG -> JPEG Q=85 -> JPEG Q=30)
  C6: jpg75_jpg30    (Double: PNG -> JPEG Q=75 -> JPEG Q=30)

Fixed controls across all 7 conditions:
  - Identical source images (SHA-256 verified native .png files)
  - Identical resolution (no resizing prior to compression; DEAR-c 4MP cap applied identically post-compression)
  - Identical JPEG encoder (Pillow 10.4.0 libjpeg), chroma subsampling (default 4:2:0), and standard quantization tables
  - Identical detector checkpoints (DEAR-c, SPAI) and pinned commits as v16 unified matrix

Total full output: 2 models x 3 datasets x 7 conditions = 42 CSVs / 120,344 finite pre-sigmoid logits.
Note: Native .png files in public benchmarks do not guarantee zero prior JPEG history upstream of dataset curation;
this protocol strictly isolates the controlled effect of an additional prior JPEG encoding pass (Q85 or Q75)
before a fixed final JPEG pass (Q50 or Q30).
"""
from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import math
import os
import platform
import subprocess
import sys
import tarfile
import time
from pathlib import Path

KIT = Path(__file__).resolve().parent
WORK = Path("/workspace/jei_v22_double_jpeg")
DATA = WORK / "data"
REPOS = WORK / "repos"
WEIGHTS = WORK / "weights"
OUT = WORK / "results"
SMOKE = False

DATASETS = ("sdxl", "flux", "r3gan")
EXPECTED_PNG_COUNTS = {
    "r3gan": (6000, 1500, 4500),
    "sdxl":  (1253,  253, 1000),
    "flux":  (1343,  343, 1000),
}
PLATFORM_LABELS = {"r3gan": "R3GAN", "sdxl": "SDXL", "flux": "FLUX"}
MODELS = ("dear", "spai")
CONDITIONS = (
    "c0_clean_png",
    "c1_jpg50",
    "c2_jpg30",
    "c3_jpg85_jpg50",
    "c4_jpg75_jpg50",
    "c5_jpg85_jpg30",
    "c6_jpg75_jpg30",
)
COND_PASSES = {
    "c0_clean_png":   (),
    "c1_jpg50":       (50,),
    "c2_jpg30":       (30,),
    "c3_jpg85_jpg50": (85, 50),
    "c4_jpg75_jpg50": (75, 50),
    "c5_jpg85_jpg30": (85, 30),
    "c6_jpg75_jpg30": (75, 30),
}
FIELDS = ["image_sha256", "label", "platform", "logit"]
MAX_PIXELS = 4_000_000
PROTOCOL = "jei-v22-controlled-single-vs-double-jpeg"
WEIGHT_NAMES = {"dear": "dear_c_model_best.pth", "spai": "spai.pth"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def auc_score(y, scores) -> float:
    neg = sorted(s for label, s in zip(y, scores) if label == 0)
    pos = [s for label, s in zip(y, scores) if label == 1]
    if not neg or not pos:
        raise ValueError("AUROC requires both classes")
    return sum((bisect.bisect_left(neg, s) + bisect.bisect_right(neg, s)) / 2 for s in pos) / (len(pos) * len(neg))


def load_png_selection(dataset: str) -> list[dict]:
    if dataset not in EXPECTED_PNG_COUNTS:
        raise ValueError(f"Unknown dataset: {dataset}")
    all_rows = read_csv(KIT / f"{dataset}_selection.csv")
    png_rows = [r for r in all_rows if Path(r["file_name"]).suffix.lower() == ".png"]
    exp_tot, exp_real, exp_fake = EXPECTED_PNG_COUNTS[dataset]
    n_real = sum(1 for r in png_rows if int(r["label"]) == 0)
    n_fake = sum(1 for r in png_rows if int(r["label"]) == 1)
    if len(png_rows) != exp_tot or n_real != exp_real or n_fake != exp_fake:
        raise ValueError(
            f"Unexpected native-PNG counts for {dataset}: got {len(png_rows)} ({n_real}R/{n_fake}F), "
            f"expected {exp_tot} ({exp_real}R/{exp_fake}F)"
        )
    if len({r["sha256"] for r in png_rows}) != exp_tot:
        raise ValueError(f"Duplicate SHA-256 in {dataset} native-PNG subset")
    rows = [
        {
            "path": str(DATA / dataset / r["file_name"]),
            "sha256": r["sha256"],
            "label": int(r["label"]),
            "platform": PLATFORM_LABELS[dataset],
        }
        for r in png_rows
    ]
    if SMOKE:
        chosen = {r["sha256"] for label in (0, 1) for r in [x for x in rows if x["label"] == label][:2]}
        rows = [r for r in rows if r["sha256"] in chosen]
        if len(rows) != 4:
            raise ValueError(f"Smoke requires 2 samples/class for {dataset}")
    return rows


def jpeg_roundtrip_rgb(im, quality: int):
    """Single Pillow JPEG encode + RGB decode with fixed default 4:2:0 subsampling (matching v16)."""
    from PIL import Image
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert("RGB")


def apply_condition(im, cond: str):
    """Return decoded RGB PIL image after the exact sequence of JPEG passes in COND_PASSES[cond]."""
    cur = im.convert("RGB")
    for q in COND_PASSES[cond]:
        cur = jpeg_roundtrip_rgb(cur, q)
    return cur


def materialize_condition(source: Path, destination: Path, cond: str) -> None:
    """Write exact final bytes for SPAI disk loader without adding any extra JPEG pass.

    - C0 (clean_png): save lossless PNG of RGB-decoded source (identical to v16 clean).
    - Single JPEG (C1/C2): save single JPEG pass at Q2 directly to destination .jpg (identical to v16).
    - Double JPEG (C3-C6): Pass 1 RGB->JPEG(Q1)->RGB decode in memory; Pass 2 save JPEG(Q2) directly to destination .jpg.
    """
    from PIL import Image
    passes = COND_PASSES[cond]
    with Image.open(source) as im:
        cur = im.convert("RGB")
        if not passes:
            cur.save(destination, format="PNG")
            return
        for q_prior in passes[:-1]:
            cur = jpeg_roundtrip_rgb(cur, q_prior)
        cur.save(destination, format="JPEG", quality=passes[-1])


def validate_csv(path: Path, rows: list[dict]) -> list[float]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"Wrong CSV columns: {path}")
        actual = list(reader)
    if len(actual) != len(rows):
        raise ValueError(f"Wrong row count: {path}: {len(actual)} != {len(rows)}")
    logits = []
    for index, (got, expected) in enumerate(zip(actual, rows)):
        if (
            got["image_sha256"] != expected["sha256"]
            or int(got["label"]) != expected["label"]
            or got["platform"] != expected["platform"]
        ):
            raise ValueError(f"Image/label/platform mismatch: {path}, row {index + 1}")
        z = float(got["logit"])
        if not math.isfinite(z):
            raise ValueError(f"Nonfinite logit: {path}, row {index + 1}")
        logits.append(z)
    return logits


def is_done(path: Path, rows: list[dict]) -> bool:
    if not path.is_file():
        return False
    try:
        validate_csv(path, rows)
        return True
    except (ValueError, KeyError, TypeError, csv.Error) as error:
        print(f"  [RECOMPUTE] {error}", flush=True)
        return False


def save_csv(path: Path, rows: list[dict], logits) -> None:
    if len(logits) != len(rows) or not all(math.isfinite(float(z)) for z in logits):
        raise ValueError(f"Incomplete or nonfinite predictions for {path}")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for row, z in zip(rows, logits):
            writer.writerow([row["sha256"], row["label"], row["platform"], f"{z:.10f}"])
    validate_csv(tmp, rows)
    tmp.replace(path)
    print(f"  [SAVED] {path.name} | n={len(logits)} | AUROC={auc_score([r['label'] for r in rows], logits):.4f}", flush=True)


def pending(model: str, selected_datasets: list[str], selected_conds: list[str]):
    for dataset in selected_datasets:
        rows = load_png_selection(dataset)
        for cond in selected_conds:
            path = OUT / f"{model}_{dataset}_{cond}.csv"
            if is_done(path, rows):
                print(f"  [SKIP VERIFIED] {path.name}", flush=True)
            else:
                yield dataset, rows, cond, path


def git_commit(repo: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def record_provenance(model: str) -> None:
    weight = WEIGHTS / WEIGHT_NAMES[model]
    if not weight.is_file():
        raise FileNotFoundError(f"Required {model} checkpoint missing: {weight}; run 01_setup_and_fetch_v22.sh first")
    identity = dict(
        protocol=PROTOCOL,
        mode="smoke" if SMOKE else "full",
        model=model,
        datasets=list(DATASETS),
        conditions=list(CONDITIONS),
        condition_passes={k: list(v) for k, v in COND_PASSES.items()},
        repo_commit=git_commit(REPOS / model),
        weight_file=weight.name,
        weight_sha256=sha256(weight),
        runner_sha256=sha256(Path(__file__)),
        exporter_sha256=sha256(KIT / "infer_logits.py") if model == "spai" else None,
        selections={ds: sha256(KIT / f"{ds}_selection.csv") for ds in DATASETS},
        image_protocol=(
            "Native-PNG subset only; RGB decoded; fixed resolution; fixed Pillow libjpeg encoder "
            "and default 4:2:0 chroma subsampling across all 7 conditions (C0-C6)"
        ),
        model_protocol={
            "dear": "after corruption bicubic cap 4MP, floor dimensions; ImageNet normalization; predict(), float32",
            "spai": "official spai.yaml; pre-sigmoid logit exporter; image batch 1; patch batch 8",
        }[model],
        pillow=importlib.metadata.version("Pillow"),
        torch=importlib.metadata.version("torch"),
        torchvision=importlib.metadata.version("torchvision"),
    )
    path = OUT / f"{model}_metadata.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != identity:
            raise ValueError(
                f"Cannot resume {model}: protocol, code, weights or environment changed. "
                f"Use a fresh --work-dir. Metadata: {path}"
            )
    elif any(OUT.glob(f"{model}_*.csv")):
        raise ValueError(f"Cannot trust old {model} CSVs without provenance: {OUT}")
    else:
        write_json(path, identity)


def cap_4mp(im):
    from PIL import Image
    w, h = im.size
    if w * h <= MAX_PIXELS:
        return im
    scale = math.sqrt(MAX_PIXELS / (w * h))
    return im.resize((max(1, math.floor(w * scale)), max(1, math.floor(h * scale))), Image.Resampling.BICUBIC)


def run_dear(selected_datasets: list[str], selected_conds: list[str]) -> None:
    jobs = list(pending("dear", selected_datasets, selected_conds))
    if not jobs:
        return
    import torch
    import torchvision.transforms as T
    from PIL import Image
    from tqdm import tqdm

    repo = REPOS / "dear"
    sys.path.insert(0, str(repo))
    spec = importlib.util.spec_from_file_location("dear_official_inference", repo / "scripts/inference.py")
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    checkpoint = str((WEIGHTS / WEIGHT_NAMES["dear"]).resolve())
    detector = official.build_detector("dear_c", checkpoint, "cuda")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
    if not any(k.startswith("backbone.") for k in state):
        state = {f"backbone.{k}": v for k, v in state.items()}
    detector.model.load_state_dict(state, strict=True)
    detector.eval()
    transform = T.Compose([T.ToTensor(), T.Normalize(official.IMAGENET_MEAN, official.IMAGENET_STD)])

    for dataset, rows, cond, path in jobs:
        logits = []
        with torch.no_grad():
            for row in tqdm(rows, desc=f"DEAR-c {dataset}/{cond}"):
                with Image.open(row["path"]) as im:
                    x = transform(cap_4mp(apply_condition(im, cond))).unsqueeze(0).cuda()
                z = detector.predict(x)
                if z.numel() != 1 or not torch.isfinite(z).all():
                    raise ValueError(f"Invalid DEAR prediction: {row['sha256']}")
                logits.append(float(z.item()))
        save_csv(path, rows, logits)
    del detector
    torch.cuda.empty_cache()


def spai_scores(exported: Path, inputs: list[dict]) -> list[float]:
    actual = read_csv(exported)
    if len(actual) != len(inputs):
        raise ValueError(f"Wrong SPAI prediction count: {exported}")
    indexed = {r["image"]: r for r in actual}
    if len(indexed) != len(actual) or set(indexed) != {r["image"] for r in inputs}:
        raise ValueError(f"Duplicate or mismatched SPAI image paths: {exported}")
    scores = []
    for row in inputs:
        got = indexed[row["image"]]
        if int(got["class"]) != int(row["class"]) or got["split"] != row["split"]:
            raise ValueError(f"SPAI label/split mismatch: {row['image']}")
        z = float(got["spai_logit"])
        if not math.isfinite(z):
            raise ValueError(f"Nonfinite SPAI logit: {row['image']}")
        scores.append(z)
    return scores


def run_spai(selected_datasets: list[str], selected_conds: list[str]) -> None:
    if not (WEIGHTS / WEIGHT_NAMES["spai"]).is_file():
        raise FileNotFoundError("SPAI checkpoint missing; run 01_setup_and_fetch_v22.sh first")
    jobs = list(pending("spai", selected_datasets, selected_conds))
    if not jobs:
        return
    from tqdm import tqdm

    repo = REPOS / "spai"
    env = dict(os.environ, PYTHONPATH=str(repo) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    tmp_root = WORK / ("spai_tmp_v22_smoke" if SMOKE else "spai_tmp_v22")
    tmp_root.mkdir(parents=True, exist_ok=True)
    for dataset, rows, cond, path in jobs:
        img_dir = tmp_root / f"{dataset}_{cond}"
        img_dir.mkdir(exist_ok=True)
        manifest = tmp_root / f"{dataset}_{cond}_manifest.csv"
        inputs = []
        ext = ".jpg" if COND_PASSES[cond] else ".png"
        for row in tqdm(rows, desc=f"Prep SPAI {dataset}/{cond}"):
            destination = img_dir / f"{row['sha256']}{ext}"
            materialize_condition(Path(row["path"]), destination, cond)
            inputs.append({"image": destination.relative_to(tmp_root).as_posix(), "class": row["label"], "split": "test"})
        with manifest.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, ["image", "class", "split"])
            writer.writeheader()
            writer.writerows(inputs)
        exported_dir = tmp_root / f"out_{dataset}_{cond}"
        exported_dir.mkdir(exist_ok=True)
        command = [
            sys.executable, str(KIT / "infer_logits.py"), "infer",
            "--input", str(manifest),
            "--input-csv-root-dir", str(tmp_root),
            "--output", str(exported_dir),
            "--model", str((WEIGHTS / WEIGHT_NAMES["spai"]).resolve()),
            "--tag", "spai_logit",
            "--batch-size", "1",
            "--opt", "DATA.NUM_WORKERS", "1",
            "--opt", "MODEL.FEATURE_EXTRACTION_BATCH", "8",
        ]
        subprocess.run(command, cwd=str(repo), env=env, check=True)
        save_csv(path, rows, spai_scores(exported_dir / manifest.name, inputs))
        for image_path in img_dir.iterdir():
            image_path.unlink()


def expected_outputs():
    for model in MODELS:
        for dataset in DATASETS:
            rows = load_png_selection(dataset)
            for cond in CONDITIONS:
                yield model, dataset, cond, OUT / f"{model}_{dataset}_{cond}.csv", rows


def verify_all() -> list[dict]:
    for model in MODELS:
        metadata = json.loads((OUT / f"{model}_metadata.json").read_text(encoding="utf-8"))
        if metadata["protocol"] != PROTOCOL or metadata["mode"] != ("smoke" if SMOKE else "full"):
            raise ValueError(f"Wrong {model} protocol or smoke/full mode")
        for dataset in DATASETS:
            if metadata["selections"][dataset] != sha256(KIT / f"{dataset}_selection.csv"):
                raise ValueError(f"Changed selection for {model}/{dataset}")
    report = []
    for model, dataset, cond, path, rows in expected_outputs():
        values = validate_csv(path, rows)
        report.append(dict(
            file=path.name,
            sha256=sha256(path),
            rows=len(rows),
            auroc=auc_score([r["label"] for r in rows], values),
        ))
    total = sum(r["rows"] for r in report)
    expected_files = len(MODELS) * len(DATASETS) * len(CONDITIONS)  # 42
    expected_scores = 4 * expected_files if SMOKE else (6000 + 1253 + 1343) * len(MODELS) * len(CONDITIONS)  # 120,344
    if len(report) != expected_files or total != expected_scores:
        raise ValueError(f"Incomplete matrix: {len(report)}/{expected_files} CSVs, {total}/{expected_scores} scores")
    print(f"VERIFIED {'SMOKE' if SMOKE else 'FULL'}: {len(report)} CSVs, {total:,} finite, identity-matched logits", flush=True)
    return report


def save_environment() -> None:
    packages = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get("Name")
        if name:
            packages[name] = dist.version
    record = dict(python=sys.version, platform=platform.platform(), packages=dict(sorted(packages.items())))
    try:
        record["gpu"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        record["gpu"] = "nvidia-smi unavailable"
    write_json(OUT / "environment.json", record)


def package_results(report: list[dict]) -> None:
    write_json(OUT / "verification.json", dict(protocol=PROTOCOL, smoke=SMOKE, files=report))
    archive = WORK / ("vastai_v22_double_jpeg_smoke.tar.gz" if SMOKE else "vastai_v22_double_jpeg_results.tar.gz")
    partial = archive.with_suffix(".part")
    with tarfile.open(partial, "w:gz") as tar:
        for item in report:
            tar.add(OUT / item["file"], arcname=item["file"])
        for name in [f"{model}_metadata.json" for model in MODELS] + ["environment.json", "verification.json"]:
            tar.add(OUT / name, arcname=name)
        for name in (
            "02_run_double_jpeg.py", "analyze_double_jpeg.py", "infer_logits.py",
            "01_setup_and_fetch_v22.sh", "run_all_v22.sh",
            "r3gan_selection.csv", "sdxl_selection.csv", "flux_selection.csv",
        ):
            p = KIT / name
            if p.is_file():
                tar.add(p, arcname="provenance/" + name)
        for relative in ("environment.txt", "repo_commits.txt", "weights/weight_sha256.json"):
            evidence = WORK / relative
            if evidence.is_file():
                tar.add(evidence, arcname="setup_evidence/" + relative)
    partial.replace(archive)
    print(f"{'SMOKE COMPLETE' if SMOKE else 'FULL V22 DOUBLE-JPEG MATRIX COMPLETE'}: {archive}\nSHA256: {sha256(archive)}", flush=True)


def main() -> None:
    global WORK, DATA, REPOS, WEIGHTS, OUT, SMOKE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="2 real + 2 fake per dataset -> 42 CSVs / 168 logits")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument("--verify-only", action="store_true", help="Verify all 42 CSVs, SHA/labels, finite logits, provenance")
    parser.add_argument("--work-dir", type=Path, default=WORK)
    args = parser.parse_args()

    WORK = args.work_dir.resolve()
    DATA, REPOS, WEIGHTS = WORK / "data", WORK / "repos", WORK / "weights"
    SMOKE = args.smoke
    OUT = WORK / ("smoke_results" if SMOKE else "results")

    if args.verify_only:
        verify_all()
        return

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable; select a CUDA-enabled PyTorch instance")

    selected_models = list(dict.fromkeys(args.models))
    selected_datasets = list(dict.fromkeys(args.datasets))
    selected_conds = list(dict.fromkeys(args.conditions))
    OUT.mkdir(parents=True, exist_ok=True)

    for model in selected_models:
        record_provenance(model)
    for dataset in selected_datasets:
        for row in load_png_selection(dataset):
            source = Path(row["path"])
            if not source.is_file():
                raise FileNotFoundError(f"Run 01_setup_and_fetch_v22.sh first; missing {source}")
            if SMOKE and sha256(source) != row["sha256"]:
                raise ValueError(f"Smoke input SHA-256 mismatch: {source}")
    save_environment()

    for model in selected_models:
        start = time.perf_counter()
        print(f"\n=== {'SMOKE' if SMOKE else 'FULL'} {model} ({','.join(selected_datasets)}) ===", flush=True)
        {"dear": run_dear, "spai": run_spai}[model](selected_datasets, selected_conds)
        print(f"{model} elapsed: {(time.perf_counter() - start) / 60:.2f} min", flush=True)

    if all(path.is_file() for _, _, _, path, _ in expected_outputs()):
        package_results(verify_all())
    else:
        done_n = sum(1 for _, _, _, path, _ in expected_outputs() if path.is_file())
        print(f"Selected run finished ({done_n}/42 CSVs ready). Run remaining jobs to build final archive.", flush=True)


if __name__ == "__main__":
    main()
