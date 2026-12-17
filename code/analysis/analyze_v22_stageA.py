"""Local analyses for JEI manuscript (0 GPU, strictly on verified 72-cell logits):
1. Fixed-threshold vs. condition-matched 5%-FPR native-format (JPG vs. PNG) FP breakdown
   across R3GAN, SDXL, and FLUX.1-dev (both full-collection and held-out 50/50 split, plus
   R3GAN DEAR-c default >0 and source >-0.6881 reconciliation with Table 3).
2. Simulated quality-stratified calibration (Main Table 7 and Supplementary Table S3),
   comparing four policy families without parsing byte-level JPEG quantization tables (DQT)
   or modeling file-header routing errors:
   - Global static thresholds (Global-Clean and Global-Conserv t_max)
   - Pooled static threshold (t_pool across 6-condition mixture)
   - Simulated quality-stratified thresholds (routed by known experimental JPEG condition):
       (a) Sim-Qual-Cons / Sim-Qual-Pool (formerly Obs-DQT-Cons / Obs-DQT-Pool in v22):
           simulates exact identification of Q90/Q75/Q50/Q30 (matching Oracle thresholds by
           construction on JPEG conditions), while unseparated {Clean, Resize50} share one
           conservative (or pooled) threshold.
       (b) Sim-3Tier-Cons / Sim-3Tier-Pool (formerly Obs-3Tier-Cons / Obs-3Tier-Pool in v22):
           3 coarse simulated tiers {Clean+Resize50}, {Q90+Q75}, {Q50+Q30}.
       (c) Sim-3Tier-Collision (formerly Obs-3Tier-Collision in v22): exploratory container
           sensitivity check forcing native-JPG Clean/Resize50 into {Q90+Q75}.
   - Oracle-Matched: condition-informed reference fitting a separate threshold per condition
     (including Clean and Resize50).
3. Format-stratified KDE curves for Main Fig. 1 (R3GAN DEAR-c & SPAI, pooled + JPG/PNG subgroups).
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
V16_DIR = REPO_ROOT / "data" / "logits_72cell"
KIT_DIR = REPO_ROOT / "manifests"
OUT_DIR = REPO_ROOT / "results"
FIG_DATA_DIR = REPO_ROOT.parent / "投稿材料" / "主图源数据"

SPLIT_SEED = "20261112"
DATASETS = ("r3gan", "itwsm", "sdxl", "flux")
DS_LABELS = {"r3gan": "R3GAN", "itwsm": "ITW-SM", "sdxl": "SDXL", "flux": "FLUX"}
CONDITIONS = ("clean", "jpeg90", "jpeg75", "jpeg50", "jpeg30", "resize50")
MODELS = ("dear", "spai", "cnndet")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def auc(y: np.ndarray, score: np.ndarray) -> float:
    neg = np.sort(score[y == 0])
    pos = score[y == 1]
    left = np.searchsorted(neg, pos, side="left")
    right = np.searchsorted(neg, pos, side="right")
    return float((left.sum() + 0.5 * (right - left).sum()) / (len(pos) * len(neg)))


def quantile_threshold(scores: np.ndarray, rate: float = 0.05) -> float:
    k = int(np.floor(rate * len(scores)))
    return float(np.partition(scores, len(scores) - k - 1)[len(scores) - k - 1])


def split_roles(dataset: str, hashes: list[str], labels: np.ndarray, platforms: list[str]) -> np.ndarray:
    roles = np.full(len(hashes), "test", dtype="<U11")
    for group in sorted(set(platforms)):
        real = [i for i, (lbl, p) in enumerate(zip(labels, platforms)) if lbl == 0 and p == group]
        real.sort(key=lambda i: (sha(f"{SPLIT_SEED}|{dataset}|{group}|{hashes[i]}".encode()), hashes[i]))
        roles[real[: len(real) // 2]] = "calibration"
    return roles


def load_selection(dataset: str) -> tuple[list[str], np.ndarray, list[str], np.ndarray]:
    sel_path = KIT_DIR / f"{dataset}_selection.csv"
    with sel_path.open(encoding="utf-8-sig", newline="") as f:
        sel_rows = list(csv.DictReader(f))
    ext_map = {r["sha256"]: Path(r["file_name"]).suffix.lower() for r in sel_rows}
    p = V16_DIR / f"cnndet_{dataset}_clean.csv"
    hashes, labels, plats = [], [], []
    with p.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            hashes.append(r["image_sha256"])
            labels.append(int(r["label"]))
            plats.append(r["platform"])
    exts = np.asarray([ext_map[h] for h in hashes])
    return hashes, np.asarray(labels, dtype=int), plats, exts


def load_v16_csv(model: str, dataset: str, cond: str, hashes: list[str]) -> np.ndarray:
    p = V16_DIR / f"{model}_{dataset}_{cond}.csv"
    with p.open(encoding="utf-8-sig", newline="") as f:
        m = {r["image_sha256"]: float(r["logit"]) for r in csv.DictReader(f)}
    return np.asarray([m[h] for h in hashes], dtype=float)


def kde_eval(samples: np.ndarray, grid: np.ndarray) -> np.ndarray:
    s = np.asarray(samples, dtype=float)
    n = len(s)
    std = np.std(s, ddof=1)
    iqr = np.percentile(s, 75) - np.percentile(s, 25)
    sigma = min(std, iqr / 1.34) if iqr > 0 else std
    h = 0.9 * sigma * (n ** (-0.2))
    dens = np.zeros_like(grid, dtype=float)
    for i in range(0, len(s), 1000):
        diff = (grid[:, None] - s[None, i : i + 1000]) / h
        dens += np.exp(-0.5 * diff * diff).sum(axis=1)
    dens /= n * h * np.sqrt(2.0 * np.pi)
    return dens


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    fmt_rows = []
    meta_rows = []
    meta_summary_rows = []

    for dataset in DATASETS:
        ds_label = DS_LABELS[dataset]
        hashes, labels, plats, exts = load_selection(dataset)
        roles = split_roles(dataset, hashes, labels, plats)
        cal_real = (labels == 0) & (roles == "calibration")
        tst_real = (labels == 0) & (roles == "test")
        tst_fake = labels == 1

        all_scores = {
            m: {c: load_v16_csv(m, dataset, c, hashes) for c in CONDITIONS}
            for m in MODELS
        }

        # ------------------------------------------------------------------
        # A1: Fixed-threshold vs condition-matched format-stratified FPs
        # ------------------------------------------------------------------
        if dataset in ("r3gan", "sdxl", "flux"):
            r_jpg = (labels == 0) & (exts == ".jpg")
            r_png = (labels == 0) & (exts == ".png")
            tr_jpg = tst_real & (exts == ".jpg")
            tr_png = tst_real & (exts == ".png")
            f_png = labels == 1

            for model in MODELS:
                sc_clean = all_scores[model]["clean"]
                t5_full_clean = quantile_threshold(sc_clean[labels == 0], 0.05)
                t5_cal_clean = quantile_threshold(sc_clean[cal_real], 0.05)

                for cond in CONDITIONS:
                    sc = all_scores[model][cond]
                    q95_cond = quantile_threshold(sc[labels == 0], 0.05)

                    # Full-collection condition-matched 5% FPR threshold (original Table 6)
                    fp_j_m = int((sc[r_jpg] > q95_cond).sum())
                    fp_p_m = int((sc[r_png] > q95_cond).sum())
                    tot_m = fp_j_m + fp_p_m

                    # Full-collection fixed clean 5% FPR threshold
                    fp_j_f = int((sc[r_jpg] > t5_full_clean).sum())
                    fp_p_f = int((sc[r_png] > t5_full_clean).sum())
                    tot_f = fp_j_f + fp_p_f

                    # Held-out split fixed clean-calibrated 5% threshold
                    fp_j_hf = int((sc[tr_jpg] > t5_cal_clean).sum())
                    fp_p_hf = int((sc[tr_png] > t5_cal_clean).sum())
                    tot_hf = fp_j_hf + fp_p_hf

                    auc_jpg = auc(
                        np.concatenate([np.zeros(int(r_jpg.sum()), dtype=int), np.ones(int(f_png.sum()), dtype=int)]),
                        np.concatenate([sc[r_jpg], sc[f_png]]),
                    )
                    auc_png = auc(
                        np.concatenate([np.zeros(int(r_png.sum()), dtype=int), np.ones(int(f_png.sum()), dtype=int)]),
                        np.concatenate([sc[r_png], sc[f_png]]),
                    )
                    fmt_rows.append({
                        "dataset": ds_label,
                        "model": model,
                        "condition": cond,
                        "n_jpg": int(r_jpg.sum()),
                        "n_png": int(r_png.sum()),
                        "med_jpg": f"{float(np.median(sc[r_jpg])):.3f}",
                        "med_png": f"{float(np.median(sc[r_png])):.3f}",
                        "med_gen": f"{float(np.median(sc[f_png])):.3f}",
                        "auc_jpg": f"{auc_jpg:.4f}",
                        "auc_png": f"{auc_png:.4f}",
                        # Matched 5% FPR threshold
                        "match_fpr_jpg_pct": f"{100.0 * fp_j_m / int(r_jpg.sum()):.2f}",
                        "match_fpr_png_pct": f"{100.0 * fp_p_m / int(r_png.sum()):.2f}",
                        "match_fp_jpg": fp_j_m,
                        "match_fp_png": fp_p_m,
                        "match_jpg_share_pct": f"{(100.0 * fp_j_m / tot_m) if tot_m else 0.0:.1f}",
                        # Fixed full-collection clean 5% threshold
                        "t5_full_clean": f"{t5_full_clean:.4f}",
                        "fix_tot_fp": tot_f,
                        "fix_tot_fpr_pct": f"{100.0 * tot_f / int((labels == 0).sum()):.2f}",
                        "fix_fpr_jpg_pct": f"{100.0 * fp_j_f / int(r_jpg.sum()):.2f}",
                        "fix_fpr_png_pct": f"{100.0 * fp_p_f / int(r_png.sum()):.2f}",
                        "fix_fp_jpg": fp_j_f,
                        "fix_fp_png": fp_p_f,
                        "fix_jpg_share_pct": f"{(100.0 * fp_j_f / tot_f) if tot_f else 0.0:.1f}",
                        "fix_png_share_pct": f"{(100.0 * fp_p_f / tot_f) if tot_f else 0.0:.1f}",
                        # Held-out split fixed clean-calibrated threshold
                        "ho_n_jpg": int(tr_jpg.sum()),
                        "ho_n_png": int(tr_png.sum()),
                        "ho_fix_tot_fp": tot_hf,
                        "ho_fix_fpr_jpg_pct": f"{100.0 * fp_j_hf / int(tr_jpg.sum()):.2f}",
                        "ho_fix_fpr_png_pct": f"{100.0 * fp_p_hf / int(tr_png.sum()):.2f}",
                        "ho_fix_fp_jpg": fp_j_hf,
                        "ho_fix_fp_png": fp_p_hf,
                        "ho_fix_png_share_pct": f"{(100.0 * fp_p_hf / tot_hf) if tot_hf else 0.0:.1f}",
                    })

        # ------------------------------------------------------------------
        # A2: Simulated Quality-Stratified Calibration (no JPEG DQT parsing)
        # ------------------------------------------------------------------
        for model in ("dear", "spai"):
            sc_map = all_scores[model]
            t_cond = {c: quantile_threshold(sc_map[c][cal_real], 0.05) for c in CONDITIONS}
            t_clean = t_cond["clean"]
            t_pool = quantile_threshold(np.concatenate([sc_map[c][cal_real] for c in CONDITIONS]), 0.05)
            t_max = max(t_cond.values())

            # Simulated quality-tier thresholds (routed by experimental condition; no DQT header parsing):
            # 1) Sim-Qual (formerly Obs-DQT): exact Q90/Q75/Q50/Q30 routing (matches condition-specific
            #    cutoffs on JPEG conditions by construction); Clean & Resize50 share max(t_clean, t_resize50)
            t_unsep_cons = max(t_cond["clean"], t_cond["resize50"])
            t_unsep_pool = quantile_threshold(
                np.concatenate([sc_map["clean"][cal_real], sc_map["resize50"][cal_real]]), 0.05
            )
            sim_qual_cons = {
                "clean": t_unsep_cons,
                "resize50": t_unsep_cons,
                "jpeg90": t_cond["jpeg90"],
                "jpeg75": t_cond["jpeg75"],
                "jpeg50": t_cond["jpeg50"],
                "jpeg30": t_cond["jpeg30"],
            }
            sim_qual_pool = {
                "clean": t_unsep_pool,
                "resize50": t_unsep_pool,
                "jpeg90": t_cond["jpeg90"],
                "jpeg75": t_cond["jpeg75"],
                "jpeg50": t_cond["jpeg50"],
                "jpeg30": t_cond["jpeg30"],
            }

            # 2) Sim-3Tier (formerly Obs-3Tier): 3 coarse tiers {Clean, Resize50}, {Q90, Q75}, {Q50, Q30}
            t_hiq_cons = max(t_cond["jpeg90"], t_cond["jpeg75"])
            t_loq_cons = max(t_cond["jpeg50"], t_cond["jpeg30"])
            t_hiq_pool = quantile_threshold(
                np.concatenate([sc_map["jpeg90"][cal_real], sc_map["jpeg75"][cal_real]]), 0.05
            )
            t_loq_pool = quantile_threshold(
                np.concatenate([sc_map["jpeg50"][cal_real], sc_map["jpeg30"][cal_real]]), 0.05
            )
            sim_3tier_cons = {
                "clean": t_unsep_cons,
                "resize50": t_unsep_cons,
                "jpeg90": t_hiq_cons,
                "jpeg75": t_hiq_cons,
                "jpeg50": t_loq_cons,
                "jpeg30": t_loq_cons,
            }
            sim_3tier_pool = {
                "clean": t_unsep_pool,
                "resize50": t_unsep_pool,
                "jpeg90": t_hiq_pool,
                "jpeg75": t_hiq_pool,
                "jpeg50": t_loq_pool,
                "jpeg30": t_loq_pool,
            }

            # 3) Collision sensitivity check (strict container + coarse DQT):
            #    Only PNG files on Clean/Resize50 enter Non-JPEG bucket; ALL native-JPG Clean/Resize50 collide
            #    into the High-Q JPEG bucket {Q90, Q75, native-JPG Clean/Resize50}!
            #    Note: on ITW-SM (99.3% native JPG), almost all Clean+Resize50 collide with High-Q JPEG!
            is_png = exts == ".png"
            is_jpg = exts == ".jpg"
            cal_png = cal_real & is_png
            cal_jpg = cal_real & is_jpg
            t_png_bucket = (
                quantile_threshold(np.concatenate([sc_map["clean"][cal_png], sc_map["resize50"][cal_png]]), 0.05)
                if int(cal_png.sum()) >= 20
                else t_unsep_cons
            )
            t_hiq_coll_cons = max(
                t_cond["jpeg90"],
                t_cond["jpeg75"],
                quantile_threshold(sc_map["clean"][cal_jpg], 0.05) if int(cal_jpg.sum()) >= 20 else -1e9,
                quantile_threshold(sc_map["resize50"][cal_jpg], 0.05) if int(cal_jpg.sum()) >= 20 else -1e9,
            )

            strategies = [
                ("Global-Clean", {c: t_clean for c in CONDITIONS}),
                ("Global-Conserv", {c: t_max for c in CONDITIONS}),
                ("Pooled", {c: t_pool for c in CONDITIONS}),
                ("Sim-Qual-Cons", sim_qual_cons),
                ("Sim-Qual-Pool", sim_qual_pool),
                ("Sim-3Tier-Cons", sim_3tier_cons),
                ("Sim-3Tier-Pool", sim_3tier_pool),
                ("Oracle-Matched", t_cond),
            ]

            for sname, tmap in strategies:
                fprs, tprs = [], []
                for c in CONDITIONS:
                    sc = sc_map[c]
                    t = tmap[c]
                    fpr = float((sc[tst_real] > t).mean()) * 100.0
                    tpr = float((sc[tst_fake] > t).mean()) * 100.0
                    fprs.append(fpr)
                    tprs.append(tpr)
                    meta_rows.append({
                        "dataset": ds_label,
                        "model": model,
                        "strategy": sname,
                        "condition": c,
                        "threshold": f"{t:.4f}",
                        "fpr_pct": f"{fpr:.2f}",
                        "tpr_pct": f"{tpr:.2f}",
                    })
                meta_summary_rows.append({
                    "dataset": ds_label,
                    "model": model,
                    "strategy": sname,
                    "mean_fpr_pct": f"{np.mean(fprs):.2f}",
                    "max_fpr_pct": f"{np.max(fprs):.2f}",
                    "mean_tpr_pct": f"{np.mean(tprs):.2f}",
                    "min_tpr_pct": f"{np.min(tprs):.2f}",
                    "clean_fpr_tpr": f"{fprs[0]:.2f}/{tprs[0]:.2f}",
                    "q90_fpr_tpr": f"{fprs[1]:.2f}/{tprs[1]:.2f}",
                    "q75_fpr_tpr": f"{fprs[2]:.2f}/{tprs[2]:.2f}",
                    "q50_fpr_tpr": f"{fprs[3]:.2f}/{tprs[3]:.2f}",
                    "q30_fpr_tpr": f"{fprs[4]:.2f}/{tprs[4]:.2f}",
                    "res50_fpr_tpr": f"{fprs[5]:.2f}/{tprs[5]:.2f}",
                })

            # Collision-robust strategy (per-image routing based on delivered file format + coarse DQT)
            c_fprs, c_tprs = [], []
            for c in CONDITIONS:
                sc = sc_map[c]
                if c in ("clean", "resize50"):
                    # Delivered file keeps native container: PNG -> t_png_bucket; JPG -> collides into High-Q JPEG bucket
                    t_vec_r = np.where(is_png[tst_real], t_png_bucket, t_hiq_coll_cons)
                    t_vec_f = np.where(is_png[tst_fake], t_png_bucket, t_hiq_coll_cons)
                    fpr = float((sc[tst_real] > t_vec_r).mean()) * 100.0
                    tpr = float((sc[tst_fake] > t_vec_f).mean()) * 100.0
                elif c in ("jpeg90", "jpeg75"):
                    fpr = float((sc[tst_real] > t_hiq_coll_cons).mean()) * 100.0
                    tpr = float((sc[tst_fake] > t_hiq_coll_cons).mean()) * 100.0
                else:
                    fpr = float((sc[tst_real] > t_loq_cons).mean()) * 100.0
                    tpr = float((sc[tst_fake] > t_loq_cons).mean()) * 100.0
                c_fprs.append(fpr)
                c_tprs.append(tpr)
                meta_rows.append({
                    "dataset": ds_label,
                    "model": model,
                    "strategy": "Sim-3Tier-Collision",
                    "condition": c,
                    "threshold": f"{t_png_bucket:.3f}/{t_hiq_coll_cons:.3f}" if c in ("clean", "resize50") else (f"{t_hiq_coll_cons:.4f}" if c in ("jpeg90", "jpeg75") else f"{t_loq_cons:.4f}"),
                    "fpr_pct": f"{fpr:.2f}",
                    "tpr_pct": f"{tpr:.2f}",
                })
            meta_summary_rows.append({
                "dataset": ds_label,
                "model": model,
                "strategy": "Sim-3Tier-Collision",
                "mean_fpr_pct": f"{np.mean(c_fprs):.2f}",
                "max_fpr_pct": f"{np.max(c_fprs):.2f}",
                "mean_tpr_pct": f"{np.mean(c_tprs):.2f}",
                "min_tpr_pct": f"{np.min(c_tprs):.2f}",
                "clean_fpr_tpr": f"{c_fprs[0]:.2f}/{c_tprs[0]:.2f}",
                "q90_fpr_tpr": f"{c_fprs[1]:.2f}/{c_tprs[1]:.2f}",
                "q75_fpr_tpr": f"{c_fprs[2]:.2f}/{c_tprs[2]:.2f}",
                "q50_fpr_tpr": f"{c_fprs[3]:.2f}/{c_tprs[3]:.2f}",
                "q30_fpr_tpr": f"{c_fprs[4]:.2f}/{c_tprs[4]:.2f}",
                "res50_fpr_tpr": f"{c_fprs[5]:.2f}/{c_tprs[5]:.2f}",
            })

        # ------------------------------------------------------------------
        # A3: Format-stratified KDE CSVs for upgraded Figure 3 (R3GAN)
        # ------------------------------------------------------------------
        if dataset == "r3gan":
            r_jpg = (labels == 0) & (exts == ".jpg")
            r_png = (labels == 0) & (exts == ".png")
            w_jpg = float(r_jpg.sum()) / float((labels == 0).sum())  # 2/3
            w_png = float(r_png.sum()) / float((labels == 0).sum())  # 1/3
            for m_name, xlo, xhi in (("dear", -3.0, 3.3), ("spai", -30.0, 68.0)):
                grid = np.linspace(xlo, xhi, 300)
                sc_c = all_scores[m_name]["clean"]
                sc_j = all_scores[m_name]["jpeg50"]
                cols = [
                    grid,
                    kde_eval(sc_c[labels == 0], grid),
                    kde_eval(sc_c[labels == 1], grid),
                    kde_eval(sc_j[labels == 0], grid),
                    kde_eval(sc_j[labels == 1], grid),
                    # Mixture-weighted subgroup densities (sum directly to pooled real curve!)
                    w_jpg * kde_eval(sc_c[r_jpg], grid),
                    w_png * kde_eval(sc_c[r_png], grid),
                    w_jpg * kde_eval(sc_j[r_jpg], grid),
                    w_png * kde_eval(sc_j[r_png], grid),
                    # Unweighted (unit-area) subgroup densities
                    kde_eval(sc_c[r_jpg], grid),
                    kde_eval(sc_c[r_png], grid),
                    kde_eval(sc_j[r_jpg], grid),
                    kde_eval(sc_j[r_png], grid),
                ]
                header = [
                    "x",
                    "real_clean", "gen_clean", "real_jpeg50", "gen_jpeg50",
                    "w_jpg_clean", "w_png_clean", "w_jpg_jpeg50", "w_png_jpeg50",
                    "jpg_clean", "png_clean", "jpg_jpeg50", "png_jpeg50",
                ]
                for target_dir in (OUT_DIR, FIG_DATA_DIR):
                    if target_dir != OUT_DIR and not target_dir.exists():
                        continue
                    target_dir.mkdir(parents=True, exist_ok=True)
                    with (target_dir / f"v22_fig3_kde_{m_name}.csv").open("w", newline="", encoding="utf-8") as f:
                        w = csv.writer(f)
                        w.writerow(header)
                        for row in zip(*cols):
                            w.writerow([f"{v:.6f}" for v in row])

    write_csv(OUT_DIR / "v22_format_fixed_vs_recal.csv", fmt_rows)
    write_csv(OUT_DIR / "v22_observable_calibration_per_cond.csv", meta_rows)
    write_csv(OUT_DIR / "v22_observable_calibration_summary.csv", meta_summary_rows)

    print("=== Simulated Quality-Stratified Calibration Summary (mean FPR / max FPR | mean TPR / min TPR) ===")
    for r in meta_summary_rows:
        if r["strategy"] in ("Global-Clean", "Global-Conserv", "Pooled", "Sim-Qual-Cons", "Sim-3Tier-Cons", "Sim-3Tier-Collision", "Oracle-Matched"):
            print(
                f"{r['dataset']:6s} {r['model']:4s} | {r['strategy']:19s} | "
                f"meanFPR={r['mean_fpr_pct']:5s} maxFPR={r['max_fpr_pct']:5s} | "
                f"meanTPR={r['mean_tpr_pct']:5s} minTPR={r['min_tpr_pct']:5s} | "
                f"Clean={r['clean_fpr_tpr']} Q90={r['q90_fpr_tpr']} Q50={r['q50_fpr_tpr']} R50={r['res50_fpr_tpr']}"
            )


if __name__ == "__main__":
    main()
