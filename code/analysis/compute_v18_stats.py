"""Compute v18 paired bootstrap CIs, format-subgroup drop differences,
exact static-threshold monotonicity bounds, and 500-split FPR/TPR bands
(including p05/p95 for both naive empirical and split-conformal calibration).
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
import numpy as np

from analyze_v17_unified import (
    CONDITIONS,
    OUT_DIR,
    auc,
    conformal_threshold,
    load_selection,
    load_v16_csv,
    quantile_threshold,
    split_roles,
)


def tpr_at_fpr(y: np.ndarray, s: np.ndarray, alpha: float = 0.05) -> float:
    r = s[y == 0]
    g = s[y == 1]
    t = quantile_threshold(r, alpha)
    return float(np.mean(g > t))


def paired_tpr5_bootstrap(
    y: np.ndarray,
    plats: list[str],
    s_clean: np.ndarray,
    s_deg: np.ndarray,
    alpha: float = 0.05,
    n_boot: int = 2000,
    seed: int = 20261114,
) -> tuple[float, float, float, float, float, float]:
    """Stratified paired bootstrap for full-collection T@5% (clean, deg, deg-clean)."""
    rng = np.random.default_rng(seed)
    strata = []
    for p in sorted(set(plats)):
        for lbl in (0, 1):
            idx = np.asarray([i for i, (pl, l) in enumerate(zip(plats, y)) if pl == p and l == lbl], dtype=int)
            if len(idx):
                strata.append(idx)
    t_c_obs = tpr_at_fpr(y, s_clean, alpha)
    t_d_obs = tpr_at_fpr(y, s_deg, alpha)
    diff_obs = t_d_obs - t_c_obs

    b_c = np.empty(n_boot)
    b_d = np.empty(n_boot)
    b_diff = np.empty(n_boot)
    for b in range(n_boot):
        draw = np.concatenate([rng.choice(idx, size=len(idx), replace=True) for idx in strata])
        yb = y[draw]
        tc = tpr_at_fpr(yb, s_clean[draw], alpha)
        td = tpr_at_fpr(yb, s_deg[draw], alpha)
        b_c[b] = tc
        b_d[b] = td
        b_diff[b] = td - tc
    c_lo, c_hi = np.percentile(b_c, [2.5, 97.5])
    d_lo, d_hi = np.percentile(b_d, [2.5, 97.5])
    df_lo, df_hi = np.percentile(b_diff, [2.5, 97.5])
    return (
        t_c_obs * 100, c_lo * 100, c_hi * 100,
        t_d_obs * 100, d_lo * 100, d_hi * 100,
        diff_obs * 100, df_lo * 100, df_hi * 100,
    )


def paired_recal_tpr_bootstrap(
    gen_clean: np.ndarray,
    t_clean: float,
    gen_deg: np.ndarray,
    t_deg: float,
    n_boot: int = 2000,
    seed: int = 20261113,
) -> tuple[float, float, float, float, float, float]:
    """Paired image-bootstrap for held-out recalibrated TPR (conditional on fitted thresholds)."""
    rng = np.random.default_rng(seed)
    a = (gen_clean > t_clean).astype(float)
    b = (gen_deg > t_deg).astype(float)
    diff = b - a
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    ba = a[idx].mean(axis=1)
    bb = b[idx].mean(axis=1)
    bd = diff[idx].mean(axis=1)
    return (
        float(b.mean()) * 100, float(np.percentile(bb, 2.5)) * 100, float(np.percentile(bb, 97.5)) * 100,
        float(diff.mean()) * 100, float(np.percentile(bd, 2.5)) * 100, float(np.percentile(bd, 97.5)) * 100,
    )


def paired_format_drop_bootstrap(
    y: np.ndarray,
    exts: np.ndarray,
    s_clean: np.ndarray,
    s_deg: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261115,
) -> dict[str, float]:
    """Paired bootstrap resampling shared generated images AND JPG/PNG real strata jointly."""
    rng = np.random.default_rng(seed)
    idx_jpg = np.where((y == 0) & (exts == ".jpg"))[0]
    idx_png = np.where((y == 0) & (exts == ".png"))[0]
    idx_gen = np.where(y == 1)[0]

    def calc(ij, ip, ig):
        yj = np.concatenate([np.zeros(len(ij), dtype=int), np.ones(len(ig), dtype=int)])
        yp = np.concatenate([np.zeros(len(ip), dtype=int), np.ones(len(ig), dtype=int)])
        ac_j = auc(yj, np.concatenate([s_clean[ij], s_clean[ig]]))
        ad_j = auc(yj, np.concatenate([s_deg[ij], s_deg[ig]]))
        ac_p = auc(yp, np.concatenate([s_clean[ip], s_clean[ig]]))
        ad_p = auc(yp, np.concatenate([s_deg[ip], s_deg[ig]]))
        drop_j = ac_j - ad_j
        drop_p = ac_p - ad_p
        return ac_j, ad_j, drop_j, ac_p, ad_p, drop_p, drop_p - drop_j

    ac_j, ad_j, drop_j, ac_p, ad_p, drop_p, gap = calc(idx_jpg, idx_png, idx_gen)
    b_dj = np.empty(n_boot)
    b_dp = np.empty(n_boot)
    b_gap = np.empty(n_boot)
    for b in range(n_boot):
        ij = rng.choice(idx_jpg, size=len(idx_jpg), replace=True)
        ip = rng.choice(idx_png, size=len(idx_png), replace=True)
        ig = rng.choice(idx_gen, size=len(idx_gen), replace=True)
        _, _, dj, _, _, dp, gp = calc(ij, ip, ig)
        b_dj[b] = dj
        b_dp[b] = dp
        b_gap[b] = gp
    return {
        "auc_jpg_clean": ac_j, "auc_jpg_deg": ad_j,
        "drop_jpg": drop_j, "drop_jpg_lo": float(np.percentile(b_dj, 2.5)), "drop_jpg_hi": float(np.percentile(b_dj, 97.5)),
        "auc_png_clean": ac_p, "auc_png_deg": ad_p,
        "drop_png": drop_p, "drop_png_lo": float(np.percentile(b_dp, 2.5)), "drop_png_hi": float(np.percentile(b_dp, 97.5)),
        "drop_diff_png_minus_jpg": gap,
        "drop_diff_lo": float(np.percentile(b_gap, 2.5)),
        "drop_diff_hi": float(np.percentile(b_gap, 97.5)),
    }


def main() -> None:
    print("=== 1. SPAI FORMAT-SUBGROUP AUROC DROP & PAIRED BOOTSTRAP (SHARED GEN) ===")
    fmt_rows = []
    for ds, label in (("r3gan", "R3GAN"), ("sdxl", "SDXL"), ("flux", "FLUX")):
        hashes, y, plats, exts = load_selection(ds)
        s_clean = load_v16_csv("spai", ds, "clean", hashes)
        for cond in ("jpeg50", "jpeg30"):
            s_deg = load_v16_csv("spai", ds, cond, hashes)
            res = paired_format_drop_bootstrap(y, exts, s_clean, s_deg)
            res["dataset"] = label
            res["condition"] = cond
            fmt_rows.append(res)
            print(
                f"{label:5s} {cond:6s} | JPG: {res['auc_jpg_clean']:.4f}->{res['auc_jpg_deg']:.4f} "
                f"(drop {res['drop_jpg']:+.4f} [{res['drop_jpg_lo']:+.4f},{res['drop_jpg_hi']:+.4f}]) | "
                f"PNG: {res['auc_png_clean']:.4f}->{res['auc_png_deg']:.4f} "
                f"(drop {res['drop_png']:+.4f} [{res['drop_png_lo']:+.4f},{res['drop_png_hi']:+.4f}]) | "
                f"PNG-JPG diff: {res['drop_diff_png_minus_jpg']:+.4f} "
                f"[{res['drop_diff_lo']:+.4f},{res['drop_diff_hi']:+.4f}]"
            )
    with (OUT_DIR / "v18_spai_format_drop_ci.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fmt_rows[0].keys()))
        w.writeheader()
        w.writerows(fmt_rows)

    print("\n=== 2. LOW-FPR RECALL PAIRED BOOTSTRAP CIs (HELD-OUT RECAL TPR & FULL T@5%) ===")
    tpr_rows = []
    for ds, label in (("r3gan", "R3GAN"), ("itwsm", "ITW-SM"), ("sdxl", "SDXL"), ("flux", "FLUX")):
        hashes, y, plats, exts = load_selection(ds)
        roles = split_roles(ds, hashes, y, plats)
        cal_m = (y == 0) & (roles == "calibration")
        gen_m = y == 1
        for model in ("dear", "spai"):
            sc = load_v16_csv(model, ds, "clean", hashes)
            tc = quantile_threshold(sc[cal_m], 0.05)
            for cond in ("jpeg90", "jpeg75", "jpeg50", "jpeg30", "resize50"):
                sd = load_v16_csv(model, ds, cond, hashes)
                td = quantile_threshold(sd[cal_m], 0.05)
                rc_val, rc_lo, rc_hi, rd_val, rd_lo, rd_hi = paired_recal_tpr_bootstrap(
                    sc[gen_m], tc, sd[gen_m], td
                )
                fc, fc_lo, fc_hi, fd, fd_lo, fd_hi, fdiff, fdif_lo, fdif_hi = paired_tpr5_bootstrap(
                    y, plats, sc, sd
                )
                n_gen = int(gen_m.sum())
                recal_tp = int((sd[gen_m] > td).sum())
                if recal_tp == 0:
                    # Exact two-sided 95% Clopper-Pearson binomial CI for 0/n_gen conditional on fitted threshold
                    rc_lo = 0.0
                    rc_hi = (1.0 - 0.025 ** (1.0 / n_gen)) * 100.0
                    recal_ci_method = "clopper_pearson_exact_zero"
                else:
                    recal_ci_method = "paired_bootstrap"
                if fd == 0.0:
                    fd_lo = 0.0
                    fd_hi = (1.0 - 0.025 ** (1.0 / n_gen)) * 100.0
                    full_t5_ci_method = "clopper_pearson_exact_zero"
                else:
                    full_t5_ci_method = "paired_bootstrap"
                row = {
                    "dataset": label, "model": model, "condition": cond,
                    "recal_tp": recal_tp, "recal_n_gen": n_gen,
                    "recal_tpr": round(rc_val, 2), "recal_tpr_lo": round(rc_lo, 2), "recal_tpr_hi": round(rc_hi, 2),
                    "recal_ci_method": recal_ci_method,
                    "recal_delta_vs_clean": round(rd_val, 2), "recal_delta_lo": round(rd_lo, 2), "recal_delta_hi": round(rd_hi, 2),
                    "full_t5_clean": round(fc, 2), "full_t5_clean_lo": round(fc_lo, 2), "full_t5_clean_hi": round(fc_hi, 2),
                    "full_t5_deg": round(fd, 2), "full_t5_deg_lo": round(fd_lo, 2), "full_t5_deg_hi": round(fd_hi, 2),
                    "full_t5_ci_method": full_t5_ci_method,
                    "full_t5_delta": round(fdiff, 2), "full_t5_delta_lo": round(fdif_lo, 2), "full_t5_delta_hi": round(fdif_hi, 2),
                }
                tpr_rows.append(row)
                if cond in ("jpeg75", "jpeg50", "jpeg30", "resize50"):
                    print(
                        f"{label:6s} {model:4s} {cond:8s} | Recal TPR={rc_val:5.2f}% [{rc_lo:5.2f},{rc_hi:5.2f}] ({recal_ci_method}) "
                        f"(d={rd_val:+6.2f} [{rd_lo:+6.2f},{rd_hi:+6.2f}]) | "
                        f"Full T@5%={fd:5.2f}% [{fd_lo:5.2f},{fd_hi:5.2f}] ({full_t5_ci_method})"
                    )
    with (OUT_DIR / "v18_low_fpr_tpr_ci.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tpr_rows[0].keys()))
        w.writeheader()
        w.writerows(tpr_rows)

    print("\n=== 3. ALL-6-CONDITION HELD-OUT EMPIRICAL STATIC-THRESHOLD UPPER BOUNDS ===")
    # NOTE: t_star is computed on the held-out real split (max over all 6 conditions of the 5% empirical quantile)
    # solely to characterize the empirical upper bound on recall achievable by ANY single static threshold
    # keeping all six conditions <= 5% empirical FPR on that held-out split; it is NOT an operational calibration rule.
    bound_rows = []
    for ds, label in (("r3gan", "R3GAN"), ("sdxl", "SDXL"), ("flux", "FLUX"), ("itwsm", "ITW-SM")):
        hashes, y, plats, exts = load_selection(ds)
        roles = split_roles(ds, hashes, y, plats)
        test_r = (y == 0) & (roles == "test")
        gen_m = y == 1
        n_gen = int(gen_m.sum())
        for model in ("dear", "spai"):
            sc_map = {c: load_v16_csv(model, ds, c, hashes) for c in CONDITIONS}
            t_per_cond = {c: quantile_threshold(sc_map[c][test_r], 0.05) for c in CONDITIONS}
            binding_cond = max(t_per_cond, key=t_per_cond.get)
            t_star = t_per_cond[binding_cond]
            max_fpr = max(float((sc_map[c][test_r] > t_star).mean()) * 100.0 for c in CONDITIONS)
            b_row = {
                "dataset": label,
                "model": model,
                "threshold_role": "empirical_heldout_upper_bound",
                "binding_condition": binding_cond,
                "t_star_all6": f"{t_star:.4f}",
                "max_heldout_fpr_pct": f"{max_fpr:.2f}",
                "n_gen": n_gen,
            }
            parts = []
            for c in CONDITIONS:
                tp = int((sc_map[c][gen_m] > t_star).sum())
                tpr = tp / n_gen * 100.0
                b_row[f"tpr_{c}_pct"] = f"{tpr:.2f}"
                b_row[f"tp_{c}"] = tp
                parts.append(f"{c}:{tpr:.2f}%({tp})")
            bound_rows.append(b_row)
            print(f"{label:6s} {model:4s} | t*={t_star:.4f} (binding={binding_cond}, max_FPR={max_fpr:.2f}%) | " + " | ".join(parts))
    with (OUT_DIR / "v19_static_bounds_all6.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(bound_rows[0].keys()))
        w.writeheader()
        w.writerows(bound_rows)

    print("\n=== 4. 500-SPLIT CONFORMAL & EMPIRICAL FULL BANDS (SHARED SPLITS PER DATASET FOR FIG. 5) ===")
    conf_rows = []
    for ds, label, n_grid in (
        ("r3gan", "R3GAN", (50, 100, 250, 500, 1000, 2250)),
        ("itwsm", "ITW-SM", (50, 100, 250, 500)),
        ("sdxl", "SDXL", (50, 100, 250, 500)),
        ("flux", "FLUX", (50, 100, 250, 500)),
    ):
        hashes, y, plats, exts = load_selection(ds)
        n_real = int((y == 0).sum())
        # Pre-generate one shared sequence of 500 random permutations per (dataset, n_cal)
        # using seed 20261113 so DEAR-c and SPAI are evaluated on the exact same splits.
        rng = np.random.default_rng(20261113)
        shared_perms = {n_cal: [rng.permutation(n_real) for _ in range(500)] for n_cal in n_grid}
        for model in ("dear", "spai"):
            s = load_v16_csv(model, ds, "jpeg50", hashes)
            r_all = s[y == 0]
            f_all = s[y == 1]
            for n_cal in n_grid:
                ef, et, cf, ct = [], [], [], []
                for perm in shared_perms[n_cal]:
                    rc, rt = r_all[perm[:n_cal]], r_all[perm[n_cal:]]
                    te = quantile_threshold(rc, 0.05)
                    tc = conformal_threshold(rc, 0.05)
                    ef.append(float(np.mean(rt > te)) * 100.0)
                    et.append(float(np.mean(f_all > te)) * 100.0)
                    cf.append(float(np.mean(rt > tc)) * 100.0)
                    ct.append(float(np.mean(f_all > tc)) * 100.0)
                ef_a, et_a, cf_a, ct_a = map(np.asarray, (ef, et, cf, ct))
                row = {
                    "dataset": label, "model": model, "n_cal": n_cal, "n_test": n_real - n_cal,
                    "emp_fpr_mean": f"{float(ef_a.mean()):.2f}",
                    "emp_fpr_sd": f"{float(ef_a.std(ddof=1)):.2f}",
                    "emp_fpr_p05": f"{float(np.percentile(ef_a, 5)):.2f}",
                    "emp_fpr_p95": f"{float(np.percentile(ef_a, 95)):.2f}",
                    "emp_tpr_mean": f"{float(et_a.mean()):.2f}",
                    "emp_tpr_sd": f"{float(et_a.std(ddof=1)):.2f}",
                    "emp_tpr_p05": f"{float(np.percentile(et_a, 5)):.2f}",
                    "emp_tpr_p95": f"{float(np.percentile(et_a, 95)):.2f}",
                    "conf_fpr_mean": f"{float(cf_a.mean()):.2f}",
                    "conf_fpr_sd": f"{float(cf_a.std(ddof=1)):.2f}",
                    "conf_fpr_p05": f"{float(np.percentile(cf_a, 5)):.2f}",
                    "conf_fpr_p95": f"{float(np.percentile(cf_a, 95)):.2f}",
                    "conf_tpr_mean": f"{float(ct_a.mean()):.2f}",
                    "conf_tpr_sd": f"{float(ct_a.std(ddof=1)):.2f}",
                    "conf_tpr_p05": f"{float(np.percentile(ct_a, 5)):.2f}",
                    "conf_tpr_p95": f"{float(np.percentile(ct_a, 95)):.2f}",
                }
                conf_rows.append(row)
                if label == "R3GAN":
                    print(
                        f"R3GAN {model:4s} n={n_cal:4d} | Emp FPR={row['emp_fpr_mean']} [{row['emp_fpr_p05']},{row['emp_fpr_p95']}] "
                        f"TPR={row['emp_tpr_mean']} [{row['emp_tpr_p05']},{row['emp_tpr_p95']}] | "
                        f"Conf FPR={row['conf_fpr_mean']} [{row['conf_fpr_p05']},{row['conf_fpr_p95']}] "
                        f"TPR={row['conf_tpr_mean']} [{row['conf_tpr_p05']},{row['conf_tpr_p95']}]"
                    )
    with (OUT_DIR / "v18_conformal_500splits_full.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(conf_rows[0].keys()))
        w.writeheader()
        w.writerows(conf_rows)
    print("\nSaved v18_spai_format_drop_ci.csv, v18_low_fpr_tpr_ci.csv, v18_conformal_500splits_full.csv")


if __name__ == "__main__":
    main()
