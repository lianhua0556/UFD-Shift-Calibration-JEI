"""Recompute the JEI v26 simulated quality-stratified comparison and exploratory fixed-Q50 check.

Reproduces:
  1. Main Table 7 and Supplementary Table S3 eight-pair recall-gap recovery
     (Sim-Qual-Cons vs. Global-Conserv and Oracle-Matched; range 55.5%-100.0%).
  2. Main Sec. 3.6 and Supplementary Table S6 exploratory fixed-Q50 transfer check
     (single Q50 C1 vs. double Q75->Q50 C4 at the frozen mixed-format Q50 cutoff,
     with 2,000 paired bootstrap replicates, seed 20261213).

Run with Python >= 3.10 and NumPy from the repository root:
    python code/analysis/check_thresholds.py

Reads directly from data/logits_72cell/ and data/double_jpeg_v22/.
No files are modified. Quality-tier routing is simulated from known experimental
conditions; no byte-level JPEG headers (DQT) are parsed or inferred.
"""

from pathlib import Path
import csv
import hashlib
import numpy as np


ROOT = Path(__file__).resolve().parents[2] / "data"
ORDER = ("clean", "jpeg90", "jpeg75", "jpeg50", "jpeg30", "resize50")
DATASETS = ("r3gan", "itwsm", "sdxl", "flux")


def load_scores(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    scores = {r["image_sha256"]: float(r["logit"]) for r in rows}
    meta = {r["image_sha256"]: (int(r["label"]), r["platform"]) for r in rows}
    if len(scores) != len(rows) or not np.isfinite(list(scores.values())).all():
        raise ValueError(f"Duplicate identifiers or invalid scores in {path}")
    return scores, meta


def split(dataset, meta):
    # Match the study's deterministic, platform-stratified 50/50 split of real images.
    real = [k for k in meta if meta[k][0] == 0]
    gen = sorted(k for k in meta if meta[k][0] == 1)
    cal, test = [], []
    for group in sorted({meta[k][1] for k in real}):
        keys = [k for k in real if meta[k][1] == group]
        prefix = f"20261112|{dataset}|{group}|"
        keys.sort(key=lambda k: (hashlib.sha256((prefix + k).encode()).digest(), k))
        n = len(keys) // 2
        cal.extend(keys[:n])
        test.extend(keys[n:])
    return cal, test, gen


def recall_and_fpr(scores, keys, cutoffs):
    x = np.array([[z[k] for k in keys] for z in scores])
    return 100 * (x > cutoffs[:, None]).mean(axis=1)


def fixed_q50(prefix, meta, test, gen, cutoff):
    # Both C1 (PNG->Q50) and C4 (PNG->Q75->Q50) end with Q50; hold the primary mixed-real Q50 cutoff fixed.
    path = ROOT / "double_jpeg_v22"
    a, ma = load_scores(path / f"{prefix}_c1_jpg50.csv")
    b, mb = load_scores(path / f"{prefix}_c4_jpg75_jpg50.csv")
    if ma.keys() != mb.keys() or not set(gen).issubset(ma):
        raise ValueError("Inconsistent pairing or missing generated images")
    if any(ma[k][0] != mb[k][0] or ma[k][0] != meta[k][0] for k in ma):
        raise ValueError("Class labels disagree across paired files")
    test_png = [k for k in test if k in ma]
    xy = np.array([[100.0 * (z[k] > cutoff) for k in gen] for z in (a, b)])
    delta = xy[1] - xy[0]
    # Paired bootstrap over generated image IDs, conditional on the frozen cutoff.
    rng = np.random.default_rng(20261213)
    draws = np.concatenate([
        rng.choice(delta, (100, len(gen)), replace=True).mean(axis=1)
        for _ in range(20)
    ])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    fp = [sum(z[k] > cutoff for k in test_png) for z in (a, b)]
    print(f"{prefix:13} {cutoff:9.5f} {xy[0].mean():7.2f} {xy[1].mean():7.2f}"
          f" {delta.mean():+7.2f} [{lo:+6.2f}, {hi:+6.2f}]"
          f" {fp[0]}/{len(test_png)} -> {fp[1]}/{len(test_png)}")


def main():
    pending = []
    print("Six conditions, equally weighted. All rates are in percent.")
    print("Dataset_model   Global  SimQual  Oracle   GapClosed  SimMaxFPR  JPEG=Oracle")
    for ds in DATASETS:
        for det in ("dear", "spai"):
            prefix = f"{det}_{ds}"
            parts = [load_scores(ROOT / "logits_72cell" / f"{prefix}_{c}.csv") for c in ORDER]
            meta = parts[0][1]
            if any(m != meta for _, m in parts):
                raise ValueError(f"Image identities or labels differ in {prefix}")
            scores = [s for s, _ in parts]
            cal, test, gen = split(ds, meta)
            idx = int(0.05 * len(cal))
            oracle = np.array([sorted((z[k] for k in cal), reverse=True)[idx] for z in scores])
            global_rule = np.full(len(ORDER), oracle.max())
            # Simulated quality-stratified policy (Sim-Qual-Cons) routes by known experimental JPEG condition.
            sim_qual = oracle.copy()
            sim_qual[[0, 5]] = max(oracle[0], oracle[5])
            g, p, o = [recall_and_fpr(scores, gen, t).mean() for t in (global_rule, sim_qual, oracle)]
            gap = 100 * (p - g) / (o - g) if o > g else np.nan
            worst = recall_and_fpr(scores, test, sim_qual).max()
            same = np.array_equal(sim_qual[1:5], oracle[1:5])
            print(f"{prefix:13} {g:7.2f} {p:8.2f} {o:7.2f} {gap:10.2f} {worst:10.2f}  {same}")
            if ds != "itwsm":
                pending.append((prefix, meta, test, gen, oracle[ORDER.index("jpeg50")]))
    print("\nExploratory fixed-Q50 check (Table S6). C1 vs. C4 on native-PNG subsets.")
    print("Dataset_model    Cutoff      C1      C4  dTPR pp  95% CI (pp)    FP/test PNG real")
    for args in pending:
        fixed_q50(*args)


if __name__ == "__main__":
    main()
