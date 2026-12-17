# Ranking and Fixed-Threshold Errors Under Distribution Shift in Synthetic Image Detection

Official code, deterministic SHA-256 image-selection manifests, single-environment pre-sigmoid logits (72 primary cells, 270,000 scores; plus 42 controlled single- vs. double-JPEG files, 120,344 scores), reproducible statistical analysis scripts, and publication figure generation scripts accompanying our *Journal of Electronic Imaging (JEI)* manuscript.

> **Third-party dataset notice:** This repository contains **no raw third-party images** and no redistributed pretrained weights. All evaluation collections originate from third-party public or provider-authorized datasets (AIGIBench, ITW-SM, CNNDetection/ProGAN, OpenFake, and X-AIGD). Deterministic SHA-256 manifests (`manifests/*.csv`) and raw per-image pre-sigmoid logits (`data/`) are provided so all primary 72-cell, 42-file single- vs. double-JPEG, and aligned 6-head CLIP (R3GAN/ITW-SM) metrics, confidence intervals, and figures in the manuscript can be reproduced directly without re-downloading images. Historical two-seed secondary sensitivity checks on X-AIGD and OpenFake (Sec. S5, Tables S8–S9) are archived as consolidated summary tables in `docs/Supplementary_Material.pdf` alongside their evaluation scripts in `code/clip_and_secondary/`; per-image OpenFake and X-AIGD score files are not bundled in `data/`.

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
│   ├── analysis/                # Standalone CPU statistical reproduction & plotting scripts (portable relative paths)
│   │   ├── analyze_v17_unified.py
│   │   ├── compute_v18_stats.py
│   │   ├── analyze_v22_stageA.py
│   │   ├── check_thresholds.py
│   │   └── plot_v28_figures.py  # Regenerates all 6 main-text vector PDFs (figure1_v28.pdf..figure6_v28.pdf)
│   └── clip_and_secondary/      # Frozen-CLIP linear probing, ProGAN calibration, OpenFake & X-AIGD scripts
├── data/
│   ├── logits_72cell/           # 72 SHA-256-matched logit CSVs (270,000 logits) + provenance JSONs
│   │   ├── environment.json     # Exact software stack (Python 3.12.16, PyTorch 2.14.1+cu132, Pillow 10.4.0)
│   │   ├── verification.json    # Per-file SHA-256 digests and AUROC verification
│   │   └── *_metadata.json      # Pinned repo commits and checkpoint SHA-256 digests
│   ├── double_jpeg_v22/         # 42 controlled single- vs. double-JPEG logit CSVs (120,344 logits)
│   └── clip_6head/              # Aligned 6-head CLIP-BCE predictions on R3GAN & ITW-SM (Clean & JPEG50)
├── results/                     # Consolidated summary CSVs corresponding to manuscript & archived supplementary tables
├── figures/                     # Main-text vector PDFs (figure1_v28.pdf..figure6_v28.pdf), PGFPlots sources, and figure source CSVs
└── docs/
    └── Supplementary_Material.pdf  # Complete supplementary tables and figures (Tables S1–S9, Figs. S1–S2)
```

---

## Quick Reproduction (Under 60 Seconds, CPU Only)

Requirements: Python >= 3.10, `numpy`, and `matplotlib` (for figure regeneration) (`pip install numpy matplotlib`).

```bash
python code/analysis/analyze_v17_unified.py
python code/analysis/compute_v18_stats.py
python code/analysis/analyze_v22_stageA.py
python code/analysis/check_thresholds.py
python code/analysis/plot_v28_figures.py
```

These scripts read directly from `data/logits_72cell/`, `data/double_jpeg_v22/`, `data/clip_6head/`, and `manifests/`, and regenerate or verify the primary and supplementary result tables in `results/`:

| Manuscript / Supplement Element | Script | Output / Source File in `results/` |
| --- | --- | --- |
| Table 2 (Unified 4-paradigm ranking & paired contrasts) | `analyze_v17_unified.py` | `v17_table3_unified.csv` |
| Table 3 (Fixed-threshold FP/TP counts on R3GAN & ITW-SM) | `analyze_v17_unified.py`, `analyze_v22_stageA.py` | `v17_table3_unified.csv`, `v22_format_fixed_vs_recal.csv` |
| Table 4 & Fig. 1 (JPEG50 logit shifts & format-stratified KDE curves) | `analyze_v17_unified.py`, `analyze_v22_stageA.py` | `v17_table5_logit_shift.csv`, `v22_fig3_kde_dear.csv`, `v22_fig3_kde_spai.csv` |
| Table 5 (Native-format stratification, fixed vs. recalibrated FPs, & paired drop CIs) | `analyze_v17_unified.py`, `compute_v18_stats.py`, `analyze_v22_stageA.py` | `v17_format_stratification.csv`, `v18_spai_format_drop_ci.csv`, `v22_format_fixed_vs_recal.csv` |
| Fig. 2 & Table 6 (SPAI & DEAR-c held-out calibration counts) | `analyze_v17_unified.py` | `v17_spai_calibration.csv`, `v17_mixed_calibration.csv` |
| Sec. 3.3 static-threshold bounds ($t^*$) | `compute_v18_stats.py` | `v19_static_bounds_all6.csv` |
| Table 7 & Table S3 (Simulated quality-stratified thresholding & 8-pair gap-closed range) | `analyze_v22_stageA.py`, `check_thresholds.py` | `v22_observable_calibration_per_cond.csv`, `v22_observable_calibration_summary.csv` |
| Fig. 3 (500 shared-split naive vs. split-conformal calibration) | `analyze_v17_unified.py`, `compute_v18_stats.py` | `v17_conformal_500splits.csv`, `v18_conformal_500splits_full.csv` |
| Figs. 4–5, Tables 8–9, Table S2 (72-cell multi-degradation matrix & paired low-FPR CIs) | `analyze_v17_unified.py`, `compute_v18_stats.py` | `v17_72cell_unified.csv`, `v18_low_fpr_tpr_ci.csv` |
| Fig. 6, Table 10, Tables S4–S7 (Controlled single- vs. double-JPEG ablation & exploratory fixed-Q50 check) | `check_thresholds.py` (Table S6); `data/double_jpeg_v22/` | `data/double_jpeg_v22/*.csv` |
| Sec. 3.3 archived score-precision saturation audit (`0.9570` → `0.8719`) | Archived audit CSV | `S43_score_precision.csv` (with `S40_rankings.csv`–`S42_paired_differences.csv`) |
| Supplementary Sec. S1 (Figs. S1–S2, Table S1: Frozen-CLIP hinge ablation on R3GAN & ITW-SM) | `code/clip_and_secondary/*` | `figures/figure_source_aggregate.csv`, `data/clip_6head/` |
| Supplementary Sec. S5 (Tables S8–S9: Historical X-AIGD & OpenFake two-seed checks) | `code/clip_and_secondary/*` (evaluation scripts) | Consolidated historical summary tables in `docs/Supplementary_Material.pdf` (no per-image X-AIGD/OpenFake scores in `data/`) |

### Naming Note on Simulated Quality-Stratified Thresholding

In `analyze_v22_stageA.py` and `check_thresholds.py`, quality-stratified thresholding is **simulated by routing on the known experimental JPEG condition** (Q90, Q75, Q50, Q30) while grouping unseparated `Clean` and `Resize50` inputs under a single conservative (or pooled) threshold. No byte-level JPEG quantization tables (DQT) are parsed and file-header routing errors are not evaluated; on the four JPEG conditions, `Sim-Qual-Cons` thresholds match `Oracle-Matched` by construction.

For traceability with earlier internal CSV filenames (`v22_observable_calibration_*.csv`), the manuscript v24–v26 strategy labels correspond to earlier v22 draft labels as follows:

| Manuscript v24–v26 & Updated CSV Label | Legacy v22 Draft Label | Definition |
| --- | --- | --- |
| `Sim-Qual-Cons` | `Obs-DQT-Cons` | Simulated 4-tier JPEG routing + conservative `max(t_clean, t_resize50)` |
| `Sim-Qual-Pool` | `Obs-DQT-Pool` | Simulated 4-tier JPEG routing + pooled `{Clean, Resize50}` cutoff |
| `Sim-3Tier-Cons` | `Obs-3Tier-Cons` | 3 coarse simulated tiers `{Clean, Resize50}`, `{Q90, Q75}`, `{Q50, Q30}` (conservative) |
| `Sim-3Tier-Pool` | `Obs-3Tier-Pool` | 3 coarse simulated tiers (pooled within each tier) |
| `Sim-3Tier-Collision` | `Obs-3Tier-Collision` | Exploratory container collision sensitivity check (native-JPG `Clean`/`Resize50` grouped with `{Q90, Q75}`) |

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
