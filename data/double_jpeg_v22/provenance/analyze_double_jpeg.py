#!/usr/bin/env python3
"""Analyze Stage C Controlled Same-Origin Single- vs. Double-JPEG Results (v22).

Computes for every (dataset, model, condition in C0..C6):
  - AUROC (with 95% paired-stratified bootstrap CI against C0 and single-JPEG controls)
  - Fixed clean-threshold FPR (both PNG-clean t_5% and default logit > 0)
  - TPR@5%FPR (full-collection empirical 5% FPR threshold on the native-PNG real set)
  - Real-image median logit (med_real), 95th-percentile threshold (q95_real),
    upper-tail width (q95_real - med_real), and generated-image median logit (med_gen)
  - Paired 2,000-replicate bootstrap 95% CIs (shared image indices) for all single- vs. double-JPEG contrasts:
      C3 - C1 (JPEG85->50 minus JPEG50)
      C4 - C1 (JPEG75->50 minus JPEG50)
      C5 - C2 (JPEG85->30 minus JPEG30)
      C6 - C2 (JPEG75->30 minus JPEG30)
    plus single-vs-clean baselines (C1 - C0, C2 - C0).

Optionally verifies exact bit/numerical parity of C0, C1, C2 against the native-PNG slice of v16 72-cell logits.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import numpy as np

DATASETS = ("r3gan", "sdxl", "flux")
DS_LABELS = {"r3gan": "R3GAN", "sdxl": "SDXL", "flux": "FLUX"}
MODELS = ("dear", "spai")
MODEL_LABELS = {"dear": "DEAR-c", "spai": "SPAI"}
CONDITIONS = (
    "c0_clean_png",
    "c1_jpg50",
    "c2_jpg30",
    "c3_jpg85_jpg50",
    "c4_jpg75_jpg50",
    "c5_jpg85_jpg30",
    "c6_jpg75_jpg30",
)
COND_LABELS = {
    "c0_clean_png":   "C0: Clean PNG",
    "c1_jpg50":       "C1: PNG->Q50",
    "c2_jpg30":       "C2: PNG->Q30",
    "c3_jpg85_jpg50": "C3: Q85->Q50",
    "c4_jpg75_jpg50": "C4: Q75->Q50",
    "c5_jpg85_jpg30": "C5: Q85->Q30",
    "c6_jpg75_jpg30": "C6: Q75->Q30",
}
CONTRASTS = (
    ("c3_jpg85_jpg50", "c1_jpg50", "C3-C1 (Q85->Q50 vs Q50)"),
    ("c4_jpg75_jpg50", "c1_jpg50", "C4-C1 (Q75->Q50 vs Q50)"),
    ("c5_jpg85_jpg30", "c2_jpg30", "C5-C2 (Q85->Q30 vs Q30)"),
    ("c6_jpg75_jpg30", "c2_jpg30", "C6-C2 (Q75->Q30 vs Q30)"),
    ("c1_jpg50", "c0_clean_png", "C1-C0 (Q50 vs Clean)"),
    ("c2_jpg30", "c0_clean_png", "C2-C0 (Q30 vs Clean)"),
)


def auc(y: np.ndarray, score: np.ndarray) -> float:
    neg = np.sort(score[y == 0])
    pos = score[y == 1]
    left = np.searchsorted(neg, pos, side="left")
    right = np.searchsorted(neg, pos, side="right")
    return float((left.sum() + 0.5 * (right - left).sum()) / (len(pos) * len(neg)))


def quantile_threshold(scores: np.ndarray, rate: float = 0.05) -> float:
    k = int(np.floor(rate * len(scores)))
    return float(np.partition(scores, len(scores) - k - 1)[len(scores) - k - 1])


def load_csv(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    hashes, labels, logits = [], [], []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            hashes.append(r["image_sha256"])
            labels.append(int(r["label"]))
            logits.append(float(r["logit"]))
    return hashes, np.asarray(labels, dtype=int), np.asarray(logits, dtype=float)


def paired_bootstrap_all_metrics(
    labels: np.ndarray,
    s_a: np.ndarray,
    s_b: np.ndarray,
    t_clean: float,
    n_boot: int = 2000,
    seed: int = 20261213,
) -> dict[str, tuple[float, float, float]]:
    """Jointly resample real and generated images with shared indices across conditions A and B."""
    rng = np.random.default_rng(seed)
    r_idx = np.where(labels == 0)[0]
    f_idx = np.where(labels == 1)[0]
    nr, nf = len(r_idx), len(f_idx)
    y_boot = np.concatenate([np.zeros(nr, dtype=int), np.ones(nf, dtype=int)])

    def compute_stats(sc_r: np.ndarray, sc_f: np.ndarray) -> tuple[float, float, float, float, float]:
        sc = np.concatenate([sc_r, sc_f])
        a = auc(y_boot, sc)
        fpr_fix = float((sc_r > t_clean).mean()) * 100.0
        q95 = quantile_threshold(sc_r, 0.05)
        tpr5 = float((sc_f > q95).mean()) * 100.0
        med_r = float(np.median(sc_r))
        tail_w = q95 - med_r
        return a, fpr_fix, tpr5, med_r, tail_w

    obs_a = compute_stats(s_a[r_idx], s_a[f_idx])
    obs_b = compute_stats(s_b[r_idx], s_b[f_idx])
    names = ("d_auroc", "d_fpr_clean_t", "d_tpr_at_5fpr", "d_med_real", "d_tail_width")
    obs = {k: obs_a[i] - obs_b[i] for i, k in enumerate(names)}
    boot = {k: np.empty(n_boot, dtype=float) for k in names}

    for b in range(n_boot):
        dr = rng.choice(r_idx, size=nr, replace=True)
        df = rng.choice(f_idx, size=nf, replace=True)
        sa = compute_stats(s_a[dr], s_a[df])
        sb = compute_stats(s_b[dr], s_b[df])
        for i, k in enumerate(names):
            boot[k][b] = sa[i] - sb[i]

    out = {}
    for k in names:
        lo, hi = np.percentile(boot[k], [2.5, 97.5])
        out[k] = (float(obs[k]), float(lo), float(hi))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True, help="Directory with 42 Stage-C CSV files")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory to write summary & paired-CI CSVs")
    parser.add_argument("--v16-dir", type=Path, default=None, help="Optional v16 logits_72cell dir for C0/C1/C2 parity check")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    contrast_rows = []
    parity_rows = []

    for ds in DATASETS:
        for model in MODELS:
            sc_map = {}
            ref_hashes, ref_labels = None, None
            for cond in CONDITIONS:
                p = args.results_dir / f"{model}_{ds}_{cond}.csv"
                hashes, labels, logits = load_csv(p)
                if ref_hashes is None:
                    ref_hashes, ref_labels = hashes, labels
                else:
                    if hashes != ref_hashes or not np.array_equal(labels, ref_labels):
                        raise ValueError(f"Alignment mismatch in {p}")
                sc_map[cond] = logits

            # Optional parity check against v16 72-cell native-PNG slice
            if args.v16_dir is not None:
                for c_v22, c_v16 in (("c0_clean_png", "clean"), ("c1_jpg50", "jpeg50"), ("c2_jpg30", "jpeg30")):
                    v16_p = args.v16_dir / f"{model}_{ds}_{c_v16}.csv"
                    if v16_p.is_file():
                        with v16_p.open(encoding="utf-8-sig", newline="") as f:
                            v16_map = {r["image_sha256"]: float(r["logit"]) for r in csv.DictReader(f)}
                        v16_vec = np.asarray([v16_map[h] for h in ref_hashes], dtype=float)
                        diff = np.abs(sc_map[c_v22] - v16_vec)
                        parity_rows.append({
                            "dataset": DS_LABELS[ds],
                            "model": MODEL_LABELS[model],
                            "condition": c_v22,
                            "v16_cond": c_v16,
                            "max_abs_diff": f"{float(diff.max()):.3e}",
                            "median_abs_diff": f"{float(np.median(diff)):.3e}",
                        })

            r_mask = ref_labels == 0
            f_mask = ref_labels == 1
            t_clean_png = quantile_threshold(sc_map["c0_clean_png"][r_mask], 0.05)

            for cond in CONDITIONS:
                sc = sc_map[cond]
                r_sc, f_sc = sc[r_mask], sc[f_mask]
                a = auc(ref_labels, sc)
                q95 = quantile_threshold(r_sc, 0.05)
                med_r = float(np.median(r_sc))
                med_f = float(np.median(f_sc))
                tail_w = q95 - med_r
                tpr5 = float((f_sc > q95).mean()) * 100.0
                fpr_clean = float((r_sc > t_clean_png).mean()) * 100.0
                fpr_def0 = float((r_sc > 0.0).mean()) * 100.0
                summary_rows.append({
                    "dataset": DS_LABELS[ds],
                    "model": MODEL_LABELS[model],
                    "condition": cond,
                    "label": COND_LABELS[cond],
                    "n_real_png": int(r_mask.sum()),
                    "n_gen_png": int(f_mask.sum()),
                    "auroc": f"{a:.4f}",
                    "fpr_at_clean_t5_pct": f"{fpr_clean:.2f}",
                    "fpr_at_default0_pct": f"{fpr_def0:.2f}",
                    "tpr_at_5fpr_pct": f"{tpr5:.2f}",
                    "med_real": f"{med_r:.4f}",
                    "q95_real": f"{q95:.4f}",
                    "tail_width_q95_minus_med": f"{tail_w:.4f}",
                    "med_gen": f"{med_f:.4f}",
                    "t_clean_png_5pct": f"{t_clean_png:.4f}",
                })

            for ca, cb, desc in CONTRASTS:
                res = paired_bootstrap_all_metrics(
                    ref_labels, sc_map[ca], sc_map[cb], t_clean_png, n_boot=args.n_boot, seed=args.seed
                )
                row = {
                    "dataset": DS_LABELS[ds],
                    "model": MODEL_LABELS[model],
                    "contrast": desc,
                    "cond_a": ca,
                    "cond_b": cb,
                }
                for metric, (obs, lo, hi) in res.items():
                    fmt = "+.4f" if metric in ("d_auroc", "d_med_real", "d_tail_width") else "+.2f"
                    row[metric] = f"{obs:{fmt}} [{lo:{fmt}}, {hi:{fmt}}]"
                contrast_rows.append(row)

    def write_csv(path: Path, rows: list[dict]) -> None:
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(args.out_dir / "v22_double_jpeg_summary.csv", summary_rows)
    write_csv(args.out_dir / "v22_double_jpeg_paired_ci.csv", contrast_rows)
    if parity_rows:
        write_csv(args.out_dir / "v22_double_jpeg_v16_parity.csv", parity_rows)

    print(f"Wrote {len(summary_rows)} summary rows and {len(contrast_rows)} paired-CI rows to {args.out_dir}")
    if parity_rows:
        print("v16 parity check:")
        for r in parity_rows:
            print(f"  {r['dataset']} {r['model']} {r['condition']} vs {r['v16_cond']}: max={r['max_abs_diff']} med={r['median_abs_diff']}")


if __name__ == "__main__":
    main()
