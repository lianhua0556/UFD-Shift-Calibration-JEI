# Ranking and Fixed-Threshold Errors Under Distribution Shift in Synthetic Image Detection

Official code, deterministic SHA-256 image-selection manifests, single-environment pre-sigmoid logits (72 cells, 270,000 scores), and reproducible statistical analysis scripts accompanying our *Journal of Electronic Imaging (JEI)* manuscript.

> **Third-party dataset notice:** This repository contains **no raw third-party images** and no redistributed pretrained weights. All evaluation collections originate from third-party public or provider-authorized datasets (AIGIBench, ITW-SM, CNNDetection/ProGAN, OpenFake, and X-AIGD). Deterministic SHA-256 manifests (`manifests/*.csv`) and raw per-image pre-sigmoid logits (`data/`) are provided so every metric, confidence interval, and figure in the manuscript can be reproduced directly without re-downloading images.

---

## Repository Layout

```text
.
├── manifests/                   # Deterministic SHA-256 selection manifests (15,000 primary images)
│   ├── r3gan_selection.csv      # 4,500 real (3,000 JPG, 1,500 PNG) + 4,500 generated (PNG)
│   ├── itwsm_selection.csv      # 1,000 real + 1,000 generated (250/class across 4 social platforms)
│   ├── sdxl_selection.csv       # 1,000 real (747 JPG, 253 PNG) + 1,000 generated (PNG)
│   └── flux_selection.csv       # 1,000 real (657 JPG, 343 PNG) + 1,000 generated (PNG)
├── code/
│   ├── unified_72cell/          # End-to-end single-environment GPU inference pipeline (72 cells)
│   │   ├── 01_setup_and_fetch.sh
│   │   ├── 02_run_v16_experiments.py
│   │   ├── infer_logits.py      # Pre-sigmoid logit exporter for SPAI
│   │   └── README_v16.md
│   ├── analysis/                # Standalone statistical reproduction scripts (portable relative paths)
│   │   ├── analyze_v17_unified.py
│   │   └── compute_v18_stats.py
│   └── clip_and_secondary/      # Frozen-CLIP linear probing, ProGAN calibration, OpenFake & X-AIGD scripts
├── data/
│   ├── logits_72cell/           # 72 SHA-256-matched logit CSVs (270,000 logits) + provenance JSONs
│   │   ├── environment.json     # Exact software stack (Python 3.12.16, PyTorch 2.14.1+cu132, Pillow 10.4.0)
│   │   ├── verification.json    # Per-file SHA-256 digests and AUROC verification
│   │   └── *_metadata.json      # Pinned repo commits and checkpoint SHA-256 digests
│   └── clip_6head/              # Aligned 6-head CLIP-BCE predictions on R3GAN & ITW-SM (Clean & JPEG50)
├── results/                     # Consolidated summary CSVs corresponding directly to manuscript tables
└── figures/                     # PGFPlots (.tex) figure sources and figure source CSVs
```

---

## Quick Reproduction (Under 60 Seconds, CPU Only)

Requirements: Python >= 3.10 and `numpy` (`pip install numpy`).

```bash
python code/analysis/analyze_v17_unified.py
python code/analysis/compute_v18_stats.py
```

These two scripts read directly from `data/logits_72cell/`, `data/clip_6head/`, and `manifests/`, and regenerate all primary result CSVs in `results/`:

| Manuscript Element | Script | Generated CSV in `results/` |
| --- | --- | --- |
| Table 3 (Unified 4-paradigm ranking & paired contrasts) | `analyze_v17_unified.py` | `v17_table3_unified.csv` |
| Table 5 & Fig. 3 (JPEG50 logit shifts & KDE curves) | `analyze_v17_unified.py` | `v17_table5_logit_shift.csv`, `v17_fig3_kde_dear.csv`, `v17_fig3_kde_spai.csv` |
| Table 6 (Native-format stratification & paired drop CIs) | `analyze_v17_unified.py`, `compute_v18_stats.py` | `v17_format_stratification.csv`, `v18_spai_format_drop_ci.csv` |
| Table 7 (SPAI held-out calibration counts) | `analyze_v17_unified.py` | `v17_spai_calibration.csv` |
| Table 8 & Sec. 3.4/3.6 static-threshold bounds ($t^*$) | `analyze_v17_unified.py`, `compute_v18_stats.py` | `v17_mixed_calibration.csv`, `v19_static_bounds_all6.csv` |
| Fig. 5 (500 shared-split naive vs. split-conformal calibration) | `analyze_v17_unified.py`, `compute_v18_stats.py` | `v17_conformal_500splits.csv`, `v18_conformal_500splits_full.csv` |
| Tables 9 & 10, Figs. 6 & 7 (72-cell multi-degradation matrix & paired low-FPR CIs, incl. Clopper-Pearson zero-hit CI) | `analyze_v17_unified.py`, `compute_v18_stats.py` | `v17_72cell_unified.csv`, `v18_low_fpr_tpr_ci.csv` |
| Sec. 3.4 score-scale saturation audit | `results/` | `S40_rankings.csv` -- `S43_score_precision.csv` |

---

## Re-running GPU Inference From Scratch

To re-run all 72 cells on a CUDA GPU (verified on a single NVIDIA RTX 3090), see `code/unified_72cell/README_v16.md`:

```bash
# Authenticate to Hugging Face (required for gated dataset dkarageo/itw-sm)
hf auth login
bash code/unified_72cell/01_setup_and_fetch.sh
python3 code/unified_72cell/02_run_v16_experiments.py
```

---

## Pinned Upstream Implementations

| Upstream Project | Repository | Pinned Commit |
| --- | --- | --- |
| DEAR | `https://github.com/anti-fake/dear` | `5e0dc665eee24b632c03be09a27a05319abc9e7f` |
| SPAI | `https://github.com/mever-team/spai` | `8ff7b3b6779b4fcb43cf313471d9cb1c62d129a4` |
| CNNDetection | `https://github.com/PeterWang512/CNNDetection` | `ea0b5622365e3a9cd31d1b54b6b5971131a839ab` |
| CLIP | `https://github.com/openai/CLIP` | `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6` |
| UniversalFakeDetect | `https://github.com/WisconsinAIVision/UniversalFakeDetect` | Official release |

## License

Code and analysis scripts in this repository are released under the MIT License (`LICENSE`). Third-party datasets, pretrained checkpoints, and upstream repositories remain subject to their respective licenses.
