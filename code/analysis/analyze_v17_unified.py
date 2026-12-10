"""Unified single-environment v17 analysis across all 4 datasets
(R3GAN 9,000; ITW-SM 2,000; SDXL 2,000; FLUX 2,000 = 15,000 images)
x 3 pretrained detectors (DEAR-c, SPAI, CNNDetection)
x 6 degradation conditions (clean, jpeg90, jpeg75, jpeg50, jpeg30, resize50)
= 72 CSVs / 270,000 logits from outputs/vastai_v16_20261209 (single RTX 3090,
PyTorch 2.14.1+cu132, Pillow 10.4.0), plus CLIP-BCE 6-head ensemble on R3GAN & ITW-SM.
"""
from __future__ import annotations

import csv
import hashlib
import io
import math
import zipfile
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
V16_DIR = REPO_ROOT / "data" / "logits_72cell"
CLIP_DIR = REPO_ROOT / "data" / "clip_6head"
KIT_DIR = REPO_ROOT / "manifests"
OUT_DIR = REPO_ROOT / "results"

SPLIT_SEED = "20261112"
DATASETS = ("r3gan", "itwsm", "sdxl", "flux")
DS_LABELS = {"r3gan": "R3GAN", "itwsm": "ITW-SM", "sdxl": "SDXL", "flux": "FLUX"}
CONDITIONS = ("clean", "jpeg90", "jpeg75", "jpeg50", "jpeg30", "resize50")
MODELS = ("dear", "spai", "cnndet")
CLIP_GROUPS = tuple(f"{p}_seed{s}_bce" for p in "AB" for s in (1234, 2025, 31415))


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


def conformal_threshold(scores: np.ndarray, rate: float = 0.05) -> float:
    n = len(scores)
    r = min(max(int(math.ceil((1.0 - rate) * (n + 1))), 1), n)
    return float(np.partition(scores, r - 1)[r - 1])


def cohen_d_sample(r_all: np.ndarray, f_all: np.ndarray) -> float:
    sd = math.sqrt((float(np.var(r_all, ddof=1)) + float(np.var(f_all, ddof=1))) / 2.0)
    return (float(np.mean(f_all)) - float(np.mean(r_all))) / sd if sd > 0 else 0.0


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


def load_clip_bce_ensemble_logit(dataset: str, cond: str, hashes: list[str]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    p = CLIP_DIR / f"{dataset}_{cond}_predictions.csv"
    with p.open(encoding="utf-8-sig", newline="") as f:
        by_sha = {r["image_sha256"]: r for r in csv.DictReader(f)}
    per_head = {g: np.asarray([float(by_sha[h][g]) for h in hashes], dtype=float) for g in CLIP_GROUPS}
    mean_p = np.mean([per_head[g] for g in CLIP_GROUPS], axis=0)
    p_clip = np.clip(mean_p, 1e-12, 1.0 - 1e-12)
    return np.log(p_clip / (1.0 - p_clip)), per_head


def paired_auc_bootstrap(
    labels: np.ndarray,
    plats: list[str],
    s_a: np.ndarray,
    s_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261104,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    strata = []
    for p in sorted(set(plats)):
        for lbl in (0, 1):
            idx = np.asarray([i for i, (pl, l) in enumerate(zip(plats, labels)) if pl == p and l == lbl], dtype=int)
            if len(idx):
                strata.append(idx)
    diff_obs = auc(labels, s_a) - auc(labels, s_b)
    diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        draw = np.concatenate([rng.choice(idx, size=len(idx), replace=True) for idx in strata])
        y_b = labels[draw]
        diffs[b] = auc(y_b, s_a[draw]) - auc(y_b, s_b[draw])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(diff_obs), float(lo), float(hi)


def paired_rate_bootstrap(
    mask: np.ndarray,
    s_a: np.ndarray,
    t_a: float,
    s_b: np.ndarray,
    t_b: float,
    n_boot: int = 2000,
    seed: int = 20261113,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    a = (s_a[mask] > t_a).astype(float)
    b = (s_b[mask] > t_b).astype(float)
    diff = a - b
    n = len(diff)
    obs = float(diff.mean())
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return obs * 100.0, float(lo) * 100.0, float(hi) * 100.0


def kde_eval(samples: np.ndarray, grid: np.ndarray) -> np.ndarray:
    s = np.asarray(samples, dtype=float)
    n = len(s)
    std = np.std(s, ddof=1)
    iqr = np.percentile(s, 75) - np.percentile(s, 25)
    sigma = min(std, iqr / 1.34) if iqr > 0 else std
    h = 0.9 * sigma * (n ** (-0.2))
    dens = np.zeros_like(grid, dtype=float)
    for i in range(0, len(s), 1000):
        diff = (grid[:, None] - s[None, i:i + 1000]) / h
        dens += np.exp(-0.5 * diff * diff).sum(axis=1)
    dens /= (n * h * np.sqrt(2.0 * np.pi))
    return dens


def main() -> None:
    summary_rows = []
    format_rows = []
    mixed_rows = []
    conformal_rows = []
    t3_rows = []
    t5_rows = []
    spai_cal_rows = []

    for dataset in DATASETS:
        ds_label = DS_LABELS[dataset]
        hashes, labels, plats, exts = load_selection(dataset)
        roles = split_roles(dataset, hashes, labels, plats)
        cal_real_mask = (labels == 0) & (roles == "calibration")
        test_real_mask = (labels == 0) & (roles == "test")
        test_fake_mask = labels == 1

        all_scores: dict[str, dict[str, np.ndarray]] = {}
        for model in MODELS:
            sc_map = {cond: load_v16_csv(model, dataset, cond, hashes) for cond in CONDITIONS}
            all_scores[model] = sc_map
            t_clean_cal = quantile_threshold(sc_map["clean"][cal_real_mask], 0.05)

            for cond in CONDITIONS:
                sc = sc_map[cond]
                r_all, f_all = sc[labels == 0], sc[labels == 1]
                auroc_all = auc(labels, sc)
                med_r, med_f = float(np.median(r_all)), float(np.median(f_all))
                cohen_d = cohen_d_sample(r_all, f_all)
                q95_all = quantile_threshold(r_all, 0.05)
                q99_all = quantile_threshold(r_all, 0.01)
                q90_all = quantile_threshold(r_all, 0.10)
                tpr_1 = float((f_all > q99_all).mean())
                tpr_5 = float((f_all > q95_all).mean())
                tpr_10 = float((f_all > q90_all).mean())
                spread = q95_all - med_r

                fp0, tp0 = int((r_all > 0.0).sum()), int((f_all > 0.0).sum())
                fp_ct = int((sc[test_real_mask] > t_clean_cal).sum())
                tp_ct = int((sc[test_fake_mask] > t_clean_cal).sum())
                fpr_ct = fp_ct / int(test_real_mask.sum())
                tpr_ct = tp_ct / int(test_fake_mask.sum())

                t_cond_cal = quantile_threshold(sc[cal_real_mask], 0.05)
                fp_rc = int((sc[test_real_mask] > t_cond_cal).sum())
                tp_rc = int((sc[test_fake_mask] > t_cond_cal).sum())
                fpr_rc = fp_rc / int(test_real_mask.sum())
                tpr_rc = tp_rc / int(test_fake_mask.sum())

                summary_rows.append({
                    "dataset": ds_label,
                    "model": model,
                    "condition": cond,
                    "auroc": f"{auroc_all:.6f}",
                    "med_real": f"{med_r:.4f}",
                    "med_fake": f"{med_f:.4f}",
                    "cohen_d": f"{cohen_d:.4f}",
                    "q95_real_all": f"{q95_all:.4f}",
                    "real_upper_spread": f"{spread:.4f}",
                    "tpr_at_1fpr": f"{tpr_1:.4f}",
                    "tpr_at_5fpr": f"{tpr_5:.4f}",
                    "tpr_at_10fpr": f"{tpr_10:.4f}",
                    "fp_default": fp0,
                    "tp_default": tp0,
                    "fpr_default": f"{fp0 / len(r_all):.4f}",
                    "tpr_default": f"{tp0 / len(f_all):.4f}",
                    "t_clean_cal": f"{t_clean_cal:.4f}",
                    "fp_clean_t": fp_ct,
                    "tp_clean_t": tp_ct,
                    "fpr_at_clean_t": f"{fpr_ct:.4f}",
                    "tpr_at_clean_t": f"{tpr_ct:.4f}",
                    "t_cond_cal": f"{t_cond_cal:.4f}",
                    "fp_recal": fp_rc,
                    "tp_recal": tp_rc,
                    "fpr_recal": f"{fpr_rc:.4f}",
                    "tpr_recal": f"{tpr_rc:.4f}",
                })

                # Format stratification for all AIGIBench datasets (R3GAN, SDXL, FLUX)
                if dataset in ("r3gan", "sdxl", "flux"):
                    r_jpg = (labels == 0) & (exts == ".jpg")
                    r_png = (labels == 0) & (exts == ".png")
                    f_png = labels == 1
                    auc_jpg = auc(
                        np.concatenate([np.zeros(int(r_jpg.sum()), dtype=int), np.ones(int(f_png.sum()), dtype=int)]),
                        np.concatenate([sc[r_jpg], sc[f_png]]),
                    )
                    auc_png = auc(
                        np.concatenate([np.zeros(int(r_png.sum()), dtype=int), np.ones(int(f_png.sum()), dtype=int)]),
                        np.concatenate([sc[r_png], sc[f_png]]),
                    )
                    fp_jpg = int((sc[r_jpg] > q95_all).sum())
                    fp_png = int((sc[r_png] > q95_all).sum())
                    tot_fp = fp_jpg + fp_png
                    format_rows.append({
                        "dataset": ds_label,
                        "model": model,
                        "condition": cond,
                        "n_jpg": int(r_jpg.sum()),
                        "n_png": int(r_png.sum()),
                        "med_real_jpg": f"{float(np.median(sc[r_jpg])):.4f}",
                        "med_real_png": f"{float(np.median(sc[r_png])):.4f}",
                        "med_gen_png": f"{float(np.median(sc[f_png])):.4f}",
                        "auc_vs_jpg": f"{auc_jpg:.4f}",
                        "auc_vs_png": f"{auc_png:.4f}",
                        "fpr_jpg_at_global5": f"{float((sc[r_jpg] > q95_all).mean()):.4f}",
                        "fpr_png_at_global5": f"{float((sc[r_png] > q95_all).mean()):.4f}",
                        "jpg_share_of_fp": f"{(fp_jpg / tot_fp) if tot_fp else 0.0:.4f}",
                        "fp_jpg_count": fp_jpg,
                        "fp_png_count": fp_png,
                    })

            # Mixed-degradation & conservative-max calibration for DEAR-c and SPAI
            if model in ("dear", "spai"):
                pool_cal = np.concatenate([sc_map[c][cal_real_mask] for c in CONDITIONS])
                t_pool = quantile_threshold(pool_cal, 0.05)
                t_max = max(quantile_threshold(sc_map[c][cal_real_mask], 0.05) for c in CONDITIONS)
                for cond in CONDITIONS:
                    sc = sc_map[cond]
                    mixed_rows.append({
                        "dataset": ds_label,
                        "model": model,
                        "condition": cond,
                        "t_pool": f"{t_pool:.4f}",
                        "fpr_pool": f"{float((sc[test_real_mask] > t_pool).mean()):.4f}",
                        "tpr_pool": f"{float((sc[test_fake_mask] > t_pool).mean()):.4f}",
                        "t_max": f"{t_max:.4f}",
                        "fpr_max": f"{float((sc[test_real_mask] > t_max).mean()):.4f}",
                        "tpr_max": f"{float((sc[test_fake_mask] > t_max).mean()):.4f}",
                    })

                # 500-split empirical vs split-conformal on JPEG50
                n_grid = [50, 100, 250, 500, 1000, 2250] if dataset == "r3gan" else [50, 100, 250, 500]
                sc_j50 = sc_map["jpeg50"]
                r_scores, f_scores = sc_j50[labels == 0], sc_j50[labels == 1]
                rng = np.random.default_rng(20261113)
                for n_cal in n_grid:
                    emp_fprs, emp_tprs, conf_fprs, conf_tprs = [], [], [], []
                    for _ in range(500):
                        perm = rng.permutation(len(r_scores))
                        cal_s, tst_s = r_scores[perm[:n_cal]], r_scores[perm[n_cal:]]
                        t_e, t_c = quantile_threshold(cal_s, 0.05), conformal_threshold(cal_s, 0.05)
                        emp_fprs.append(float((tst_s > t_e).mean()))
                        emp_tprs.append(float((f_scores > t_e).mean()))
                        conf_fprs.append(float((tst_s > t_c).mean()))
                        conf_tprs.append(float((f_scores > t_c).mean()))
                    conformal_rows.append({
                        "dataset": ds_label,
                        "model": model,
                        "n_cal": n_cal,
                        "n_test": len(r_scores) - n_cal,
                        "emp_fpr_mean": f"{np.mean(emp_fprs)*100:.2f}",
                        "emp_fpr_sd": f"{np.std(emp_fprs, ddof=1)*100:.2f}",
                        "emp_fpr_p05": f"{np.percentile(emp_fprs, 5)*100:.2f}",
                        "emp_fpr_p95": f"{np.percentile(emp_fprs, 95)*100:.2f}",
                        "emp_tpr_mean": f"{np.mean(emp_tprs)*100:.2f}",
                        "emp_tpr_sd": f"{np.std(emp_tprs, ddof=1)*100:.2f}",
                        "conf_fpr_mean": f"{np.mean(conf_fprs)*100:.2f}",
                        "conf_fpr_sd": f"{np.std(conf_fprs, ddof=1)*100:.2f}",
                        "conf_fpr_p05": f"{np.percentile(conf_fprs, 5)*100:.2f}",
                        "conf_fpr_p95": f"{np.percentile(conf_fprs, 95)*100:.2f}",
                        "conf_tpr_mean": f"{np.mean(conf_tprs)*100:.2f}",
                        "conf_tpr_sd": f"{np.std(conf_tprs, ddof=1)*100:.2f}",
                    })

        # SPAI Clean/JPEG50 calibration summary + paired bootstrap delta
        sc_spai_c = all_scores["spai"]["clean"]
        sc_spai_j = all_scores["spai"]["jpeg50"]
        t_spai_c = quantile_threshold(sc_spai_c[cal_real_mask], 0.05)
        t_spai_j = quantile_threshold(sc_spai_j[cal_real_mask], 0.05)
        d_tpr, lo_tpr, hi_tpr = paired_rate_bootstrap(test_fake_mask, sc_spai_j, t_spai_j, sc_spai_j, t_spai_c)
        d_spai_auc, lo_sa, hi_sa = paired_auc_bootstrap(labels, plats, sc_spai_j, sc_spai_c, seed=20261113)
        spai_cal_rows.append({
            "dataset": ds_label,
            "t_clean": f"{t_spai_c:.3f}",
            "t_jpeg50": f"{t_spai_j:.3f}",
            "clean_fp": int((sc_spai_c[test_real_mask] > t_spai_c).sum()),
            "clean_tp": int((sc_spai_c[test_fake_mask] > t_spai_c).sum()),
            "j50_cleant_fp": int((sc_spai_j[test_real_mask] > t_spai_c).sum()),
            "j50_cleant_tp": int((sc_spai_j[test_fake_mask] > t_spai_c).sum()),
            "j50_recal_fp": int((sc_spai_j[test_real_mask] > t_spai_j).sum()),
            "j50_recal_tp": int((sc_spai_j[test_fake_mask] > t_spai_j).sum()),
            "recal_tpr_gain": f"{d_tpr:+.2f} [{lo_tpr:+.2f}, {hi_tpr:+.2f}]",
            "full_auc_delta": f"{d_spai_auc:+.4f} [{lo_sa:+.4f}, {hi_sa:+.4f}]",
        })

        # Table 3 (R3GAN & ITW-SM with CLIP-BCE; SDXL & FLUX without CLIP-BCE)
        if dataset in ("r3gan", "itwsm"):
            clip_c, clip_c_heads = load_clip_bce_ensemble_logit(dataset, "clean", hashes)
            clip_j, clip_j_heads = load_clip_bce_ensemble_logit(dataset, "jpeg50", hashes)
            for cond, ce, ch in (("clean", clip_c, clip_c_heads), ("jpeg50", clip_j, clip_j_heads)):
                d_db, lo_db, hi_db = paired_auc_bootstrap(labels, plats, all_scores["dear"][cond], ce)
                d_sd, lo_sd, hi_sd = paired_auc_bootstrap(labels, plats, all_scores["spai"][cond], all_scores["dear"][cond])
                t3_rows.append({
                    "dataset": ds_label,
                    "condition": cond,
                    "bce_6head_mean": f"{float(np.mean([auc(labels, ch[g]) for g in CLIP_GROUPS])):.4f}",
                    "bce_ens": f"{auc(labels, ce):.4f}",
                    "cnndet": f"{auc(labels, all_scores['cnndet'][cond]):.4f}",
                    "dear": f"{auc(labels, all_scores['dear'][cond]):.4f}",
                    "spai": f"{auc(labels, all_scores['spai'][cond]):.4f}",
                    "dear_minus_bce": f"{d_db:+.4f} [{lo_db:+.4f}, {hi_db:+.4f}]",
                    "spai_minus_dear": f"{d_sd:+.4f} [{lo_sd:+.4f}, {hi_sd:+.4f}]",
                })
            # Table 5 (logit shift under JPEG50, ddof=1)
            for name, sc_c, sc_j in (
                ("DEAR-c", all_scores["dear"]["clean"], all_scores["dear"]["jpeg50"]),
                ("SPAI", all_scores["spai"]["clean"], all_scores["spai"]["jpeg50"]),
                ("CLIP-BCE (ens.)", clip_c, clip_j),
                ("CNNDetection", all_scores["cnndet"]["clean"], all_scores["cnndet"]["jpeg50"]),
            ):
                rc, fc, rj, fj = sc_c[labels == 0], sc_c[labels == 1], sc_j[labels == 0], sc_j[labels == 1]
                t5_rows.append({
                    "dataset": ds_label,
                    "detector": name,
                    "dmed_real": f"{float(np.median(rj) - np.median(rc)):+.3f}",
                    "dmed_gen": f"{float(np.median(fj) - np.median(fc)):+.3f}",
                    "d_clean": f"{cohen_d_sample(rc, fc):.3f}",
                    "d_jpeg50": f"{cohen_d_sample(rj, fj):.3f}",
                    "t5_clean": f"{quantile_threshold(rc, 0.05):+.3f}",
                    "t5_jpeg50": f"{quantile_threshold(rj, 0.05):+.3f}",
                })
            # Regenerate Fig. 3 KDE CSVs on R3GAN from unified v16 logits
            if dataset == "r3gan":
                for m_name, xlo, xhi in (("dear", -3.0, 3.3), ("spai", -30.0, 68.0)):
                    grid = np.linspace(xlo, xhi, 300)
                    sc_c, sc_j = all_scores[m_name]["clean"], all_scores[m_name]["jpeg50"]
                    with (OUT_DIR / f"v17_fig3_kde_{m_name}.csv").open("w", newline="", encoding="utf-8") as f:
                        w = csv.writer(f)
                        w.writerow(["x", "real_clean", "gen_clean", "real_jpeg50", "gen_jpeg50"])
                        for row in zip(
                            grid,
                            kde_eval(sc_c[labels == 0], grid),
                            kde_eval(sc_c[labels == 1], grid),
                            kde_eval(sc_j[labels == 0], grid),
                            kde_eval(sc_j[labels == 1], grid),
                        ):
                            w.writerow([f"{v:.6f}" for v in row])
        else:
            # SDXL & FLUX logit shifts under JPEG50
            for name, m_key in (("DEAR-c", "dear"), ("SPAI", "spai"), ("CNNDetection", "cnndet")):
                sc_c, sc_j = all_scores[m_key]["clean"], all_scores[m_key]["jpeg50"]
                rc, fc, rj, fj = sc_c[labels == 0], sc_c[labels == 1], sc_j[labels == 0], sc_j[labels == 1]
                t5_rows.append({
                    "dataset": ds_label,
                    "detector": name,
                    "dmed_real": f"{float(np.median(rj) - np.median(rc)):+.3f}",
                    "dmed_gen": f"{float(np.median(fj) - np.median(fc)):+.3f}",
                    "d_clean": f"{cohen_d_sample(rc, fc):.3f}",
                    "d_jpeg50": f"{cohen_d_sample(rj, fj):.3f}",
                    "t5_clean": f"{quantile_threshold(rc, 0.05):+.3f}",
                    "t5_jpeg50": f"{quantile_threshold(rj, 0.05):+.3f}",
                })

    def write_csv(name: str, rows: list[dict]) -> None:
        with (OUT_DIR / name).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv("v17_72cell_unified.csv", summary_rows)
    write_csv("v17_format_stratification.csv", format_rows)
    write_csv("v17_mixed_calibration.csv", mixed_rows)
    write_csv("v17_conformal_500splits.csv", conformal_rows)
    write_csv("v17_table3_unified.csv", t3_rows)
    write_csv("v17_table5_logit_shift.csv", t5_rows)
    write_csv("v17_spai_calibration.csv", spai_cal_rows)

    print("=== TABLE 3 (R3GAN & ITW-SM UNIFIED SINGLE-ENV) ===")
    for r in t3_rows:
        print(r)
    print("\n=== SPAI CALIBRATION SUMMARY ===")
    for r in spai_cal_rows:
        print(r)
    print("\n=== TABLE 5 (ALL 4 DATASETS JPEG50 LOGIT SHIFTS, ddof=1) ===")
    for r in t5_rows:
        print(f"{r['dataset']:6s} {r['detector']:15s} | dmedR={r['dmed_real']:>7s} dmedG={r['dmed_gen']:>8s} | d={r['d_clean']}->{r['d_jpeg50']} | t5={r['t5_clean']}->{r['t5_jpeg50']}")
    print("\n=== SDXL & FLUX 36-CELL MATRIX ===")
    for r in summary_rows:
        if r["dataset"] in ("SDXL", "FLUX"):
            print(
                f"{r['dataset']:5s} {r['model']:6s} {r['condition']:8s} | "
                f"AUC={float(r['auroc']):.4f} (T@5%={float(r['tpr_at_5fpr'])*100:5.1f}%) | "
                f"Clean-t={float(r['fpr_at_clean_t'])*100:5.2f}/{float(r['tpr_at_clean_t'])*100:5.2f} | "
                f"Recal={float(r['fpr_recal'])*100:5.2f}/{float(r['tpr_recal'])*100:5.2f} | "
                f"medR={float(r['med_real']):+7.3f} medF={float(r['med_fake']):+7.3f} q95-med={float(r['real_upper_spread']):6.3f}"
            )
    print("\n=== R3GAN & ITW-SM CHECK (SPAI Clean/JPEG50) ===")
    for r in summary_rows:
        if r["dataset"] in ("R3GAN", "ITW-SM") and r["model"] == "spai" and r["condition"] in ("clean", "jpeg50"):
            print(
                f"{r['dataset']:6s} {r['model']:4s} {r['condition']:6s} | "
                f"AUC={float(r['auroc']):.4f} (T@5%={float(r['tpr_at_5fpr'])*100:5.1f}%) | "
                f"Clean-t={float(r['fpr_at_clean_t'])*100:5.2f}/{float(r['tpr_at_clean_t'])*100:5.2f} | "
                f"Recal={float(r['fpr_recal'])*100:5.2f}/{float(r['tpr_recal'])*100:5.2f}"
            )


if __name__ == "__main__":
    main()
