#!/usr/bin/env bash
# Stage C Setup: Repos, weights, and pinned native-PNG subsets of R3GAN, SDXL, and FLUX.1-dev on Vast.ai
# Evaluates 7 controlled single- vs. double-JPEG conditions (C0-C6) on DEAR-c and SPAI.
# No gated HF login required (HorizonTEL/AIGIBench is public; HF_TOKEN optional for faster rate limits).
set -euo pipefail

WORK="${WORK_DIR:-/workspace/jei_v22_double_jpeg}"
KIT="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$WORK"/{repos,weights,data/r3gan,data/sdxl,data/flux,results}

echo "=== [1/5] Checking CUDA and installing pinned dependencies ==="
python3 - "$WORK" "$KIT" <<'PY'
import hashlib, sys
from pathlib import Path
import torch
import torchvision

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Use a CUDA-enabled PyTorch template before running setup.")
torch.zeros(1, device="cuda").cpu()
print("CUDA OK:", torch.cuda.get_device_name(0), "torch", torch.__version__, "torchvision", torchvision.__version__)
work, kit = map(Path, sys.argv[1:])
(work / "torch-constraints.txt").write_text(
    f"torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\n", encoding="utf-8"
)
expected = {
    "r3gan_selection.csv": "81a899c8f624a65b2cc5bf32eff1f1e2227e8d4016f4ad7de91811ce646de8be",
    "sdxl_selection.csv":  "ea001a57842fce5e49ece4918e95a7c43f72fe6efe4a50c71a5123a8e34e0be1",
    "flux_selection.csv":  "8d0d05861da809f6eb14f2395e331371d97771d631a72dee1f8c9c973221d73f",
    "infer_logits.py":     "a5ec87371b37ee77095c050e87552555fe8c542f91f479af8f2be7169890f369",
}
for name, digest in expected.items():
    if hashlib.sha256((kit / name).read_bytes()).hexdigest() != digest:
        raise SystemExit(f"Pinned experiment input SHA-256 mismatch: {name}")
print("All 3 AIGIBench selection manifests and SPAI exporter hashes verified.")
PY

python3 -m pip install -q -c "$WORK/torch-constraints.txt" \
    huggingface_hub gdown "numpy==1.26.4" "pillow==10.4.0" \
    "timm==0.4.12" "opencv-python-headless==4.10.0.84" \
    "scipy==1.14.1" "pandas==2.2.3" "tqdm==4.66.6" \
    "yacs==0.1.8" "click==8.1.8" "filetype==1.2.0" \
    "neptune==1.11.1" "termcolor==2.4.0" "torchmetrics==1.4.3" \
    "albumentations==1.4.14" "albucore==0.0.16" "lmdb==1.5.1" \
    "einops==0.8.2" "seaborn==0.13.2" tensorboard PyYAML \
    onnx onnxscript ftfy regex \
    "git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
python3 -m pip freeze > "$WORK/environment.txt"

echo "=== [2/5] Cloning pinned DEAR and SPAI repos (exact v16 commits) ==="
clone_pinned() {
    local name="$1" url="$2" commit="$3" repo="$WORK/repos/$1"
    if [ ! -d "$repo" ]; then
        git clone -q "$url" "$repo"
    fi
    git -C "$repo" diff --quiet
    git -C "$repo" diff --cached --quiet
    git -C "$repo" checkout -q "$commit"
    test "$(git -C "$repo" rev-parse HEAD)" = "$commit"
    printf '%s %s\n' "$name" "$commit" >> "$WORK/repo_commits.txt"
}
: > "$WORK/repo_commits.txt"
clone_pinned dear https://github.com/anti-fake/dear.git 5e0dc665eee24b632c03be09a27a05319abc9e7f
clone_pinned spai https://github.com/mever-team/spai.git 8ff7b3b6779b4fcb43cf313471d9cb1c62d129a4

(cd "$WORK/repos/spai" && PYTHONPATH="$WORK/repos/spai${PYTHONPATH:+:$PYTHONPATH}" \
    python3 "$KIT/infer_logits.py" infer --help > "$WORK/spai_cli_check.txt")

echo "=== [3/5] Downloading and verifying pretrained weights (DEAR-c, SPAI) ==="
python3 - "$WORK" <<'PY'
import hashlib, json, os, subprocess, sys
from pathlib import Path
from huggingface_hub import hf_hub_download

work = Path(sys.argv[1])
wdir = work / "weights"
wdir.mkdir(parents=True, exist_ok=True)

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def verify(path, expected):
    if not path.is_file() or digest(path) != expected:
        raise SystemExit(f"Missing, incomplete, or incorrect checkpoint: {path}")

dear_w = wdir / "dear_c_model_best.pth"
if not dear_w.exists():
    p = hf_hub_download(
        repo_id="k-aisi-anti-deepfake/dear-checkpoints",
        filename="dear_c/model_best.pth",
        local_dir=str(wdir / "hf_dear"),
    )
    os.symlink(p, dear_w)
verify(dear_w, "c8fa321d0cac86d36def6508f787f65bf22420d4648722956ad00375a347c7bc")
print("DEAR-c weights verified:", dear_w.resolve())

spai_w = wdir / "spai.pth"
if not spai_w.exists():
    partial = spai_w.with_suffix(".pth.part")
    subprocess.run([sys.executable, "-m", "gdown", "1vvXmZqs6TVJdj8iF1oJ4L_fcgdQrp_YI", "-O", str(partial)], check=True)
    verify(partial, "24159f27d7c8c2cd0cb6c4019189eb89ad0874a0d9d15f8dc9afd39ca9648a55")
    partial.replace(spai_w)
verify(spai_w, "24159f27d7c8c2cd0cb6c4019189eb89ad0874a0d9d15f8dc9afd39ca9648a55")

spai_link = work / "repos" / "spai" / "weights" / "spai.pth"
spai_link.parent.mkdir(parents=True, exist_ok=True)
if not spai_link.exists():
    os.symlink(spai_w, spai_link)
verify(spai_link, "24159f27d7c8c2cd0cb6c4019189eb89ad0874a0d9d15f8dc9afd39ca9648a55")
print("SPAI weights verified:", spai_w)

(wdir / "weight_sha256.json").write_text(
    json.dumps({p.name: digest(p) for p in (dear_w, spai_w)}, indent=2) + "\n", encoding="utf-8"
)
PY

echo "=== [4/5] Fetching pinned native-PNG subsets: R3GAN (6,000), SDXL (1,253), FLUX (1,343) ==="
python3 - "$WORK" "$KIT" <<'PY'
import csv, hashlib, os, shutil, sys, zipfile
from pathlib import Path
from huggingface_hub import hf_hub_download

work = Path(sys.argv[1]) / "data"
kit = Path(sys.argv[2])
tmp_cache = Path(sys.argv[1]) / "tmp_hf_cache"
token = os.environ.get("HF_TOKEN") or None

def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

specs = [
    ("r3gan", "test/R3GAN.zip",     6000, 1500, 4500, None),
    ("sdxl",  "test/SDXL.zip",      1253,  253, 1000, "9a664e19d447375a37e9a5ca201eeaf580c65ddf32dab24a4a121ad2c4697020"),
    ("flux",  "test/FLUX1-dev.zip", 1343,  343, 1000, "b2c55de3a67cb1b3f5e05e2b42d530aa5a1e4314f73098052470ea348252ef07"),
]

for ds, zip_name, exp_tot, exp_real, exp_fake, exp_zip_sha in specs:
    ds_dir = work / ds
    all_rows = list(csv.DictReader((kit / f"{ds}_selection.csv").open(encoding="utf-8-sig")))
    png_rows = [r for r in all_rows if Path(r["file_name"]).suffix.lower() == ".png"]
    n_real = sum(1 for r in png_rows if int(r["label"]) == 0)
    n_fake = sum(1 for r in png_rows if int(r["label"]) == 1)
    assert len(png_rows) == exp_tot and n_real == exp_real and n_fake == exp_fake, (
        f"{ds}: expected {exp_tot} ({exp_real}R/{exp_fake}F), got {len(png_rows)} ({n_real}R/{n_fake}F)"
    )
    missing = [r for r in png_rows if not (ds_dir / r["file_name"]).is_file()]
    if missing:
        print(f"Fetching {ds.upper()} native-PNG subset ({len(missing)}/{exp_tot} missing)...", flush=True)
        tmp_cache.mkdir(parents=True, exist_ok=True)
        zpath = Path(hf_hub_download(
            repo_id="HorizonTEL/AIGIBench",
            repo_type="dataset",
            revision="e44ec40efe5117a5ccdaa6ff0e89ed934d03d310",
            filename=zip_name,
            cache_dir=str(tmp_cache),
            token=token,
        ))
        if exp_zip_sha is not None:
            got_sha = sha256(zpath)
            assert got_sha == exp_zip_sha, f"{zip_name} SHA mismatch: {got_sha}"
        (ds_dir / "images").mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as z:
            for r in missing:
                dst = ds_dir / r["file_name"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(z.read(r["archive_path"]))
        shutil.rmtree(tmp_cache, ignore_errors=True)
    bad = sum(1 for r in png_rows if sha256(ds_dir / r["file_name"]) != r["sha256"])
    assert bad == 0, f"{ds.upper()} native-PNG SHA mismatch count: {bad}"
    print(f"VERIFIED {ds.upper()} native-PNG: {len(png_rows)}/{exp_tot} ({n_real} real, {n_fake} gen) exact SHA-256.", flush=True)
PY

echo "=== [5/5] Stage C setup complete! Disk usage: ==="
df -h "$WORK"
echo "Smoke test: python3 -u $KIT/02_run_double_jpeg.py --work-dir $WORK --smoke"
echo "Full run:   python3 -u $KIT/02_run_double_jpeg.py --work-dir $WORK"
