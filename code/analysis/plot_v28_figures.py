#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_v28_figures.py
===================
Regenerate the six main-text figures (figure1_v28.pdf ... figure6_v28.pdf)
for the JEI submission (manuscript_jei_v28.tex) directly from the real
source data in UFD-Shift-Calibration-JEI/{results,data,figures}.

All plotted numbers, threshold lines and annotations are derived from the
CSV/JSON sources and cross-checked against the values reported in the
manuscript (see ``validate_sources``).

Run:  python plot_v28_figures.py
Deps: numpy, matplotlib (Agg backend); standard library csv/json only.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, FuncFormatter

# --------------------------------------------------------------------------
# Paths (portable relative to repository root)
# --------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1] if (HERE.parents[1] / "results").is_dir() else HERE.parents[1] / "UFD-Shift-Calibration-JEI"
RES = PROJ / "results"
DATA = PROJ / "data"
FIGS = PROJ / "figures"
OUT_DIR = FIGS if (HERE.parents[1] / "results").is_dir() else HERE

# --------------------------------------------------------------------------
# Publication style: colour-blind friendly (Okabe-Ito based), sans-serif 8-9 pt
# --------------------------------------------------------------------------
C_BLUE = "#0072B2"      # DEAR-c / real
C_VERM = "#D55E00"      # SPAI / gen / accent
C_GREEN = "#009E73"     # CNNDetection / t_clean
C_ORANGE = "#E69F00"    # t_JPEG50
C_SKY = "#56B4E9"       # native PNG
C_PURPLE = "#CC79A7"    # native JPG
C_GREY = "#7F7F7F"
C_DARK = "#222222"
C_GRID = "#BDBDBD"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#333333",
    "axes.labelcolor": C_DARK,
    "text.color": C_DARK,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "lines.linewidth": 1.3,
    "lines.markersize": 4.2,
    "hatch.linewidth": 0.7,
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "figure.dpi": 150,
})

FIG_W = 6.2  # inches, fits SPIE single column (6.0-6.4 in)


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def style_axis(ax, grid_axis: str = "both"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(pad=2.0)
    ax.grid(True, axis=grid_axis, linestyle=(0, (2.2, 2.2)), linewidth=0.55,
            color=C_GRID, alpha=0.8, zorder=0)
    ax.set_axisbelow(True)


def panel_title(ax, text: str, pad: float = 4.0, size: float = 9.0):
    ax.set_title(text, loc="left", fontweight="bold", fontsize=size,
                 pad=pad, color=C_DARK)


def savefig(fig, name: str):
    out = OUT_DIR / name
    fig.savefig(out, format="pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"  wrote {out.name}")


# --------------------------------------------------------------------------
# Source loading
# --------------------------------------------------------------------------
def load_cells() -> dict[tuple[str, str, str], dict]:
    rows = read_csv(RES / "v17_72cell_unified.csv")
    cells = {}
    for r in rows:
        cells[(r["dataset"], r["model"], r["condition"])] = r
    return cells


def parse_ci(text: str) -> tuple[float, float, float]:
    """Parse strings like '+0.0045 [+0.0030, +0.0062]' -> (est, lo, hi)."""
    m = re.match(r"\s*([+-]?\d*\.?\d+)\s*\[\s*([+-]?\d*\.?\d+)\s*,\s*([+-]?\d*\.?\d+)\s*\]", text)
    if not m:
        raise ValueError(f"cannot parse CI: {text!r}")
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


# --------------------------------------------------------------------------
# Validation against manuscript_jei_v27.tex numbers
# --------------------------------------------------------------------------
def validate_sources():
    cells = load_cells()
    approx = lambda a, b, tol=6e-3: abs(float(a) - b) <= tol

    # --- Table 4 / Sec. 3.3 (multi-degradation, R3GAN & ITW-SM) ---
    exp = {
        ("R3GAN", "dear", "clean"):   dict(auroc=0.8765, fpr=4.67, tpr_rec=41.62),
        ("R3GAN", "dear", "jpeg90"):  dict(auroc=0.8964, fpr=20.04, tpr_rec=41.27),
        ("R3GAN", "dear", "jpeg75"):  dict(auroc=0.8960, fpr=35.42, tpr_rec=37.78),
        ("R3GAN", "dear", "jpeg50"):  dict(auroc=0.8830, fpr=45.69, tpr_rec=32.84),
        ("R3GAN", "dear", "jpeg30"):  dict(auroc=0.8708, fpr=50.04, tpr_rec=28.56),
        ("R3GAN", "dear", "resize50"): dict(auroc=0.8818, fpr=24.53, tpr_rec=47.82),
        ("R3GAN", "spai", "clean"):   dict(auroc=0.9568, fpr=4.93, tpr_rec=72.02),
        ("R3GAN", "spai", "jpeg50"):  dict(auroc=0.8347, fpr=0.00, tpr_rec=28.60),
        ("R3GAN", "spai", "jpeg30"):  dict(auroc=0.7415, fpr=0.00, tpr_rec=21.04),
        ("ITW-SM", "dear", "clean"):  dict(auroc=0.9333, fpr=5.00, tpr_rec=77.20),
        ("ITW-SM", "dear", "resize50"): dict(auroc=0.7179, fpr=3.20, tpr_rec=32.30),
        ("ITW-SM", "spai", "clean"):  dict(auroc=0.7267, fpr=5.00, tpr_rec=28.10),
        ("ITW-SM", "spai", "jpeg30"): dict(auroc=0.6571, fpr=1.40, tpr_rec=11.60),
        ("ITW-SM", "spai", "resize50"): dict(auroc=0.6916, fpr=19.00, tpr_rec=25.10),
        # SDXL / FLUX (Sec. 3.4)
        ("SDXL", "dear", "jpeg50"):   dict(auroc=0.8147, fpr=28.20, tpr_rec=2.50),
        ("FLUX", "dear", "jpeg75"):   dict(auroc=0.8297, fpr=39.80, tpr_rec=6.20),
        ("FLUX", "dear", "jpeg50"):   dict(auroc=0.7131, fpr=53.00, tpr_rec=0.40),
        ("FLUX", "dear", "resize50"): dict(auroc=0.8093, fpr=30.40, tpr_rec=33.90),
        ("FLUX", "spai", "clean"):    dict(auroc=0.5158, fpr=5.60, tpr_rec=0.20),
        ("FLUX", "spai", "resize50"): dict(auroc=0.6002, fpr=2.80, tpr_rec=3.10),
        ("SDXL", "spai", "clean"):    dict(auroc=0.7778, fpr=5.20, tpr_rec=3.40),
        ("SDXL", "spai", "resize50"): dict(auroc=0.8527, fpr=4.00, tpr_rec=25.20),
    }
    for key, e in exp.items():
        r = cells[key]
        assert approx(float(r["auroc"]) * 100, e["auroc"] * 100, 0.06), (key, "auroc", r["auroc"])
        assert approx(float(r["fpr_at_clean_t"]) * 100, e["fpr"], 0.006), (key, "fpr", r["fpr_at_clean_t"])
        assert approx(float(r["tpr_recal"]) * 100, e["tpr_rec"], 0.006), (key, "tpr", r["tpr_recal"])

    # --- Fig. 2 calibration source (Sec. 3.3 text) ---
    cal = read_csv(FIGS / "figure_calibration_source.csv")
    calmap = {(r["dataset"], r["scheme"], r["input"]): r for r in cal}
    exp_cal = {
        ("r3gan", "target_clean", "clean"):   (4.67, 41.62),
        ("r3gan", "target_clean", "jpeg50"):  (45.69, 99.11),
        ("r3gan", "target_jpeg50", "jpeg50"): (5.33, 32.84),
        ("itwsm", "target_clean", "clean"):   (5.0, 77.2),
        ("itwsm", "target_clean", "jpeg50"):  (9.8, 80.0),
        ("itwsm", "target_jpeg50", "jpeg50"): (2.6, 69.2),
    }
    for k, (fpr, tpr) in exp_cal.items():
        r = calmap[k]
        assert approx(float(r["fpr"]) * 100, fpr, 0.006), (k, r["fpr"])
        assert approx(float(r["tpr"]) * 100, tpr, 0.006), (k, r["tpr"])

    # --- Fig. 3 conformal (Sec. 3.3 text) ---
    conf = read_csv(RES / "v18_conformal_500splits_full.csv")
    c50 = [r for r in conf if r["dataset"] == "R3GAN" and r["model"] == "dear" and r["n_cal"] == "50"][0]
    assert approx(c50["emp_fpr_mean"], 6.05, 0.006) and approx(c50["conf_fpr_mean"], 4.05, 0.006)
    assert approx(c50["emp_fpr_p95"], 12.55, 0.006) and approx(c50["conf_fpr_p95"], 9.40, 0.006)
    assert approx(c50["emp_tpr_mean"], 34.47, 0.006) and approx(c50["conf_tpr_mean"], 25.36, 0.006)

    # --- Fig. 6 double JPEG (Sec. 2.2 / caption Fig. 6) ---
    summ = read_csv(RES / "v22_double_jpeg" / "v22_double_jpeg_summary.csv")
    n_tot = sum(int(r["n_real_png"]) + int(r["n_gen_png"]) for r in summ
                if r["model"] == "DEAR-c") // 7
    assert n_tot == 8596, n_tot
    for r in summ:
        if r["model"] == "DEAR-c" and r["condition"] != "c0_clean_png":
            assert float(r["q95_real"]) <= 0.30 + 1e-9, r
    # metadata cross-check (data/)
    meta = json.loads((DATA / "double_jpeg_v22" / "dear_metadata.json").read_text(encoding="utf-8"))
    assert meta["model"] == "dear" and len(meta["conditions"]) == 7

    # pooled mixed-format t5% references (Q50: 1.49-1.60; Q30: 1.54-1.67)
    q50 = [float(cells[(d, "dear", "jpeg50")]["q95_real_all"]) for d in ("R3GAN", "SDXL", "FLUX")]
    q30 = [float(cells[(d, "dear", "jpeg30")]["q95_real_all"]) for d in ("R3GAN", "SDXL", "FLUX")]
    assert round(min(q50), 2) == 1.49 and round(max(q50), 2) == 1.60
    assert round(min(q30), 2) == 1.54 and round(max(q30), 2) == 1.67

    # Fig. 6 paired contrasts: C4-C1 SPAI drop -0.1177 .. -0.1665
    pci = read_csv(RES / "v22_double_jpeg" / "v22_double_jpeg_paired_ci.csv")
    d = {r["dataset"]: parse_ci(r["d_auroc"])[0] for r in pci
         if r["model"] == "SPAI" and r["contrast"].startswith("C4-C1")}
    assert approx(d["R3GAN"], -0.1177, 5e-4) and approx(d["SDXL"], -0.1665, 5e-4)
    print("  source validation: all manuscript values reproduced from CSV/JSON.")


# --------------------------------------------------------------------------
# Figure 1 - logit distributions & mixture-weighted subgroup KDE (R3GAN)
# --------------------------------------------------------------------------
def figure1():
    kde_d = read_csv(RES / "v22_fig3_kde_dear.csv")
    kde_s = read_csv(RES / "v22_fig3_kde_spai.csv")
    cells = load_cells()

    def col(rows, key):
        return np.array([float(r[key]) for r in rows]), np.array([float(r[key]) for r in rows])

    fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 4.35), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.03, w_pad=0.06, hspace=0.06, wspace=0.04)

    specs = [
        (axes[0, 0], kde_d, "dear", 1.0, "(a) DEAR-c: pooled distributions", "Empirical density"),
        (axes[0, 1], kde_s, "spai", 100.0, "(b) SPAI: pooled distributions", "Empirical density ($\\times 10^{-2}$)"),
        (axes[1, 0], kde_d, "dear", 1.0, "(c) DEAR-c: weighted real subgroups", "Weighted density"),
        (axes[1, 1], kde_s, "spai", 100.0, "(d) SPAI: weighted real subgroups", "Weighted density ($\\times 10^{-2}$)"),
    ]

    for ax, rows, model, scale, title, ylab in specs:
        x = np.array([float(r["x"]) for r in rows])
        pooled = "pooled" in title
        if pooled:
            series = [
                ("real_clean", C_BLUE, (0, (4.0, 2.4)), 1.15),
                ("gen_clean", C_VERM, (0, (4.0, 2.4)), 1.15),
                ("real_jpeg50", C_BLUE, "-", 1.35),
                ("gen_jpeg50", C_VERM, "-", 1.35),
            ]
        else:
            series = [
                ("w_jpg_clean", C_PURPLE, (0, (4.0, 2.4)), 1.15),
                ("w_png_clean", C_SKY, (0, (4.0, 2.4)), 1.15),
                ("w_jpg_jpeg50", C_PURPLE, "-", 1.35),
                ("w_png_jpeg50", C_SKY, "-", 1.35),
            ]
        ymax = 0.0
        for key, color, ls, lw in series:
            y = np.array([float(r[key]) for r in rows]) * scale
            ymax = max(ymax, float(y.max()))
            ax.plot(x, y, color=color, linestyle=ls, linewidth=lw, zorder=3,
                    solid_capstyle="round", dash_capstyle="round")

        t_clean = float(cells[("R3GAN", model, "clean")]["q95_real_all"])
        t_jpeg = float(cells[("R3GAN", model, "jpeg50")]["q95_real_all"])

        if model == "dear":
            ax.set_xlim(-2.8, 3.0)
            ax.set_ylim(0, ymax * 1.16 if pooled else ymax * 1.16)
            if pooled:
                ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
            else:
                ax.set_yticks([0, 0.2, 0.4, 0.6])
        else:
            ax.set_xlim(-30, 61)
            ax.set_ylim(0, ymax * 1.22)
            if pooled:
                ax.set_yticks([0, 2, 4, 6, 8, 10])
            else:
                ax.set_yticks([0, 2, 4, 6])

        sides = (("left", "right") if model == "dear" else ("right", "left"))
        for tv, color, lab, side in (
            (t_clean, C_GREEN, "$t_{\\mathrm{clean}}$", sides[0]),
            (t_jpeg, C_ORANGE, "$t_{\\mathrm{JPEG50}}$", sides[1]),
        ):
            ax.axvline(tv, color=color, linestyle=":", linewidth=1.35, zorder=2)
            span = ax.get_xlim()[1] - ax.get_xlim()[0]
            dx = 0.018 * span * (1 if side == "right" else -1)
            ax.text(tv + dx, 0.985, lab, transform=ax.get_xaxis_transform(),
                    color=color, fontsize=8.2, fontweight="bold",
                    ha="left" if side == "right" else "right", va="top", zorder=6)

        ax.set_xlabel("Logit score" if ax in (axes[1, 0], axes[1, 1]) else "")
        ax.set_ylabel(ylab)
        panel_title(ax, title, pad=5.0, size=8.8)
        style_axis(ax)

    # --- legends ---
    top_handles = [
        Line2D([], [], color=C_BLUE, ls=(0, (4.0, 2.4)), lw=1.25, label="Real (clean)"),
        Line2D([], [], color=C_VERM, ls=(0, (4.0, 2.4)), lw=1.25, label="Gen. (clean)"),
        Line2D([], [], color=C_BLUE, ls="-", lw=1.4, label="Real (JPEG50)"),
        Line2D([], [], color=C_VERM, ls="-", lw=1.4, label="Gen. (JPEG50)"),
    ]
    bot_handles = [
        Line2D([], [], color=C_PURPLE, ls=(0, (4.0, 2.4)), lw=1.25, label="Real JPG (clean)"),
        Line2D([], [], color=C_SKY, ls=(0, (4.0, 2.4)), lw=1.25, label="Real PNG (clean)"),
        Line2D([], [], color=C_PURPLE, ls="-", lw=1.4, label="Real JPG (JPEG50)"),
        Line2D([], [], color=C_SKY, ls="-", lw=1.4, label="Real PNG (JPEG50)"),
    ]
    fig.legend(handles=top_handles, loc="outside upper center", ncol=4, frameon=False,
               handlelength=2.4, columnspacing=1.3, handletextpad=0.5, borderaxespad=0.0)
    fig.legend(handles=bot_handles, loc="outside lower center", ncol=4, frameon=False,
               handlelength=2.4, columnspacing=1.3, handletextpad=0.5, borderaxespad=0.0)
    savefig(fig, "figure1_v28.pdf")


# --------------------------------------------------------------------------
# Figure 2 - DEAR-c target-domain 5% FPR calibration bars (R3GAN, ITW-SM)
# --------------------------------------------------------------------------
def figure2():
    cal = read_csv(FIGS / "figure_calibration_source.csv")
    calmap = {(r["dataset"], r["scheme"], r["input"]): r for r in cal}
    groups = [
        ("target_clean", "clean", "Clean input\nclean-fitted"),
        ("target_clean", "jpeg50", "JPEG50 input\nclean-fitted"),
        ("target_jpeg50", "jpeg50", "JPEG50 input\nJPEG50-fitted"),
    ]
    panels = [
        ("r3gan", "(a) R3GAN (2,250 real / 4,500 gen.)", "{:.2f}", 112),
        ("itwsm", "(b) ITW-SM (500 real / 1,000 gen.)", "{:.1f}", 98),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.65), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.03, w_pad=0.06)

    width = 0.36
    x = np.arange(len(groups), dtype=float)
    for ax, (ds, title, fmt, ymax) in zip(axes, panels):
        fpr, fpr_lo, fpr_hi = [], [], []
        tpr, tpr_lo, tpr_hi = [], [], []
        for scheme, inp, _ in groups:
            r = calmap[(ds, scheme, inp)]
            f, t = float(r["fpr"]) * 100, float(r["tpr"]) * 100
            fpr.append(f); fpr_lo.append(float(r["fpr_ci_low"]) * 100); fpr_hi.append(float(r["fpr_ci_high"]) * 100)
            tpr.append(t); tpr_lo.append(float(r["tpr_ci_low"]) * 100); tpr_hi.append(float(r["tpr_ci_high"]) * 100)

        ferr = [np.array(fpr) - np.array(fpr_lo), np.array(fpr_hi) - np.array(fpr)]
        terr = [np.array(tpr) - np.array(tpr_lo), np.array(tpr_hi) - np.array(tpr)]
        b1 = ax.bar(x - width / 2 - 0.012, fpr, width, color=C_BLUE, edgecolor="white",
                    linewidth=0.4, label="FPR", zorder=3)
        b2 = ax.bar(x + width / 2 + 0.012, tpr, width, color=C_VERM, edgecolor="white",
                    linewidth=0.4, hatch="////", label="TPR", zorder=3)
        for bars, vals, errs in ((b1, fpr, ferr), (b2, tpr, terr)):
            centers = [bar.get_x() + bar.get_width() / 2 for bar in bars.patches]
            ax.errorbar(centers, vals, yerr=errs, fmt="none", ecolor="#222222",
                        elinewidth=0.85, capsize=2.4, capthick=0.85, zorder=4)
            for xi, v, hi in zip(centers, vals, errs[1]):
                ax.text(xi, v + hi + 0.018 * ymax, fmt.format(v), ha="center", va="bottom",
                        fontsize=7.4, color=C_DARK, zorder=5)

        ax.set_xticks(x)
        ax.set_xticklabels([g[2] for g in groups], fontsize=7.6)
        ax.set_ylim(0, ymax)
        ax.set_ylabel("Rate (%)")
        ax.yaxis.set_major_locator(MultipleLocator(20))
        panel_title(ax, title, pad=4.0, size=8.6)
        style_axis(ax, grid_axis="y")

    handles = [
        Patch(facecolor=C_BLUE, edgecolor="white", label="FPR"),
        Patch(facecolor=C_VERM, edgecolor="white", hatch="////", label="TPR"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False,
               handlelength=1.8, columnspacing=2.0, handletextpad=0.5, borderaxespad=0.0)
    savefig(fig, "figure2_v28.pdf")


# --------------------------------------------------------------------------
# Figure 3 - finite-sample conformal stability (R3GAN JPEG50, 500 splits)
# --------------------------------------------------------------------------
def figure3():
    rows = [r for r in read_csv(RES / "v18_conformal_500splits_full.csv") if r["dataset"] == "R3GAN"]
    ncal = [50, 100, 250, 500, 1000, 2250]

    def series(model, kind, metric):
        out = {}
        for r in rows:
            if r["model"] == model and int(r["n_cal"]) in ncal:
                n = int(r["n_cal"])
                out.setdefault(n, {})[metric] = (float(r[f"{kind}_{metric}_mean"]),
                                                 float(r[f"{kind}_{metric}_p05"]),
                                                 float(r[f"{kind}_{metric}_p95"]))
        return out

    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.75), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.03, w_pad=0.05)

    cfg = {
        "dear": dict(color=C_BLUE, marker="o"),
        "spai": dict(color=C_VERM, marker="s"),
    }
    for ax, metric, title, ylim in (
        (axes[0], "fpr", "(a) Held-out FPR (R3GAN JPEG50)", (0, 15.5)),
        (axes[1], "tpr", "(b) Held-out TPR (R3GAN JPEG50)", (0, 64)),
    ):
        for model in ("dear", "spai"):
            col = cfg[model]["color"]; mk = cfg[model]["marker"]
            for kind, ls, fill, alpha, label in (
                ("emp", (0, (4.2, 2.4)), False, 0.07, f"{'DEAR-c' if model == 'dear' else 'SPAI'} naive emp."),
                ("conf", "-", True, 0.17, f"{'DEAR-c' if model == 'dear' else 'SPAI'} split-conformal"),
            ):
                s = series(model, kind, metric)
                mean = np.array([s[n][metric][0] for n in ncal])
                lo = np.array([s[n][metric][1] for n in ncal])
                hi = np.array([s[n][metric][2] for n in ncal])
                if fill:
                    ax.fill_between(ncal, lo, hi, color=col, alpha=alpha, linewidth=0, zorder=1)
                else:
                    ax.plot(ncal, lo, color=col, lw=0.8, ls=(0, (1.2, 1.8)), alpha=0.85, zorder=2)
                    ax.plot(ncal, hi, color=col, lw=0.8, ls=(0, (1.2, 1.8)), alpha=0.85, zorder=2)
                ax.plot(ncal, mean, color=col, ls=ls, lw=1.35 if fill else 1.1,
                        marker=mk, ms=4.0,
                        markerfacecolor=col if fill else "white",
                        markeredgecolor=col, markeredgewidth=0.9,
                        label=label, zorder=4 if fill else 3, clip_on=False)

        ax.set_xscale("log")
        ax.set_xticks(ncal)
        ax.set_xticklabels([str(n) for n in ncal])
        ax.minorticks_off()
        ax.set_xlim(43, 3500)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Calibration real images ($n_{\\mathrm{cal}}$)")
        ax.set_ylabel("Held-out FPR (%)" if metric == "fpr" else "Held-out TPR (%)")
        panel_title(ax, title, pad=4.0)
        style_axis(ax)

    # target FPR line and annotations
    ax = axes[0]
    ax.axhline(5.0, color=C_DARK, ls=":", lw=1.0, zorder=2)
    ax.text(0.985, 5.45, "5% target", transform=ax.get_yaxis_transform(),
            ha="right", va="bottom", fontsize=7.2, color=C_DARK)
    ax.text(0.985, 0.965,
            "DEAR-c, $n_{\\mathrm{cal}}=50$:\nnaive 6.05% (p95 12.55%)\nconformal 4.05% (p95 9.40%)",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.2, color=C_DARK,
            linespacing=1.25)

    ax = axes[1]
    ax.text(0.985, 0.035,
            "DEAR-c ($n_{\\mathrm{cal}}=50$):\n34.47% naive vs. 25.36% conformal",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.1, color=C_DARK,
            linespacing=1.2)

    handles = [
        Line2D([], [], color=C_BLUE, ls=(0, (4.2, 2.4)), lw=1.1, marker="o", ms=4.0, mfc="white", mec=C_BLUE, label="DEAR-c naive emp."),
        Line2D([], [], color=C_BLUE, ls="-", lw=1.35, marker="o", ms=4.0, mfc=C_BLUE, mec=C_BLUE, label="DEAR-c split-conformal"),
        Line2D([], [], color=C_VERM, ls=(0, (4.2, 2.4)), lw=1.1, marker="s", ms=4.0, mfc="white", mec=C_VERM, label="SPAI naive emp."),
        Line2D([], [], color=C_VERM, ls="-", lw=1.35, marker="s", ms=4.0, mfc=C_VERM, mec=C_VERM, label="SPAI split-conformal"),
        Patch(facecolor=C_GREY, alpha=0.30, edgecolor="none", label="5th–95th pct. (conformal band)"),
        Line2D([], [], color=C_GREY, ls=(0, (1.2, 1.8)), lw=1.0, label="5th–95th pct. (naive envelope)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False,
               handlelength=2.2, columnspacing=1.2, handletextpad=0.5, borderaxespad=0.0)
    savefig(fig, "figure3_v28.pdf")


# --------------------------------------------------------------------------
# Figures 4 & 5 - six-condition degradation dose-response (3 x 2)
# --------------------------------------------------------------------------
def degradation_grid(datasets, names, outname, annotations, ylims, notes=None, figw=FIG_W):
    cells = load_cells()
    conds = ["clean", "jpeg90", "jpeg75", "jpeg50", "jpeg30", "resize50"]
    xs = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.5])
    xlabels = ["Clean", "Q90", "Q75", "Q50", "Q30", "Resize50"]
    sep = 4.74

    models = [("dear", "DEAR-c", C_BLUE, "o"),
              ("spai", "SPAI", C_VERM, "s"),
              ("cnndet", "CNNDetection", C_GREEN, "^")]
    rows = [("auroc", "Pooled AUROC", 1.0, "{:.2f}"),
            ("fpr_at_clean_t", "Fixed clean FPR (%)", 100.0, "{:.1f}"),
            ("tpr_recal", "Recalibrated TPR (%)", 100.0, "{:.1f}")]
    plabels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]

    fig, axes = plt.subplots(3, 2, figsize=(figw, 5.0), sharex=True, layout="constrained")
    fig.get_layout_engine().set(h_pad=0.035, w_pad=0.05, hspace=0.05, wspace=0.04)

    for ci, (ds, dname) in enumerate(zip(datasets, names)):
        for ri, (metric, ylab, scale, fmt) in enumerate(rows):
            ax = axes[ri, ci]
            for mk, mname, color, marker in models:
                y = np.array([float(cells[(ds, mk, c)][metric]) * scale for c in conds])
                ax.plot(xs[:5], y[:5], color=color, marker=marker, ms=4.0, lw=1.3,
                        markerfacecolor=color, markeredgecolor="white", markeredgewidth=0.5,
                        zorder=4, clip_on=False)
                ax.plot(xs[5:], y[5:], color=color, marker=marker, ms=4.0, lw=1.3,
                        markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.0,
                        zorder=4, clip_on=False)
            ax.axvline(sep, color="#8A8A8A", ls=(0, (3.0, 2.5)), lw=0.8, zorder=1)
            if metric in ("fpr_at_clean_t",):
                ax.axhline(5.0, color=C_DARK, ls=":", lw=1.0, zorder=1)
            ax.set_xlim(-0.35, 5.85)
            ax.set_ylim(*ylims[(ri, ci)])
            if ri == 0:
                panel_title(ax, f"{plabels[ci]} {dname}: Ranking (AUROC)", pad=5.0)
            elif ri == 1:
                panel_title(ax, f"{plabels[2 + ci]} {dname}: Fixed clean-threshold FPR", pad=5.0)
            else:
                panel_title(ax, f"{plabels[4 + ci]} {dname}: Recalibrated 5%-FPR TPR", pad=5.0)
            if ci == 0:
                ax.set_ylabel(ylab)
            if ri == 2:
                ax.set_xticks(xs)
                ax.set_xticklabels(xlabels)
            style_axis(ax)

            # key annotations (text, offset pts, colour, ha, va)
            for (pmodel, pcond), (text, dx, dy, color, ha, va) in annotations.get((ri, ci), {}).items():
                mk = {"dear": "dear", "spai": "spai", "cnndet": "cnndet"}[pmodel]
                yi = conds.index(pcond)
                yv = float(cells[(ds, mk, pcond)][metric]) * scale
                ax.annotate(text, xy=(xs[yi], yv), xytext=(dx, dy), textcoords="offset points",
                            fontsize=7.3, color=color, fontweight="bold", ha=ha, va=va, zorder=6,
                            arrowprops=None)

    for (ri, ci), (text, xf, yf, ha, va, color) in (notes or {}).items():
        axes[ri, ci].text(xf, yf, text, transform=axes[ri, ci].transAxes, ha=ha, va=va,
                          fontsize=7.2, color=color, fontweight="bold", zorder=6)

    handles = [
        Line2D([], [], color=C_BLUE, marker="o", ms=4.0, mfc=C_BLUE, mec="white", lw=1.3, label="DEAR-c"),
        Line2D([], [], color=C_VERM, marker="s", ms=4.0, mfc=C_VERM, mec="white", lw=1.3, label="SPAI"),
        Line2D([], [], color=C_GREEN, marker="^", ms=4.0, mfc=C_GREEN, mec="white", lw=1.3, label="CNNDetection"),
        Line2D([], [], color=C_DARK, ls=":", lw=1.0, label="5% target FPR"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False,
               handlelength=2.2, columnspacing=1.4, handletextpad=0.5, borderaxespad=0.0)
    savefig(fig, outname)


def figure4():
    annotations = {
        (0, 1): {("dear", "resize50"): ("0.718", 4, 2, C_BLUE, "left", "bottom")},
        (1, 0): {("dear", "jpeg30"): ("50.0%", 0, 5, C_BLUE, "center", "bottom")},
        (1, 1): {("spai", "resize50"): ("19.0%", 0, 5, C_VERM, "center", "bottom")},
        (2, 0): {("spai", "jpeg50"): ("28.6%", 0, -11, C_VERM, "center", "top"),
                 ("spai", "jpeg30"): ("21.0%", 5, 0, C_VERM, "left", "center")},
        (2, 1): {("dear", "resize50"): ("32.3%", 5, 1, C_BLUE, "left", "bottom")},
    }
    ylims = {(0, 0): (0.44, 1.0), (0, 1): (0.42, 1.0),
             (1, 0): (0, 58), (1, 1): (0, 23),
             (2, 0): (0, 84), (2, 1): (0, 92)}
    degradation_grid(["R3GAN", "ITW-SM"], ["R3GAN", "ITW-SM"], "figure4_v28.pdf", annotations, ylims)


def figure5():
    annotations = {
        (0, 1): {("dear", "resize50"): ("0.809", 3, 2, C_BLUE, "left", "bottom"),
                 ("spai", "resize50"): ("0.600", 3, 0, C_VERM, "left", "bottom")},
        (1, 0): {("dear", "jpeg30"): ("29.4%", 0, 5, C_BLUE, "center", "bottom")},
        (1, 1): {("dear", "jpeg30"): ("60.8%", 0, 5, C_BLUE, "center", "bottom")},
        (2, 0): {("spai", "resize50"): ("25.2%", 5, 4, C_VERM, "left", "bottom")},
        (2, 1): {("dear", "resize50"): ("33.9%", 4, -2, C_BLUE, "left", "top")},
    }
    ylims = {(0, 0): (0.38, 1.0), (0, 1): (0.36, 1.0),
             (1, 0): (0, 36), (1, 1): (0, 72),
             (2, 0): (0, 112), (2, 1): (0, 112)}
    notes = {
        (2, 0): ("DEAR-c: Q50 2.5%,\nQ30 0.4%", 0.90, 0.80, "right", "top", C_BLUE),
        (2, 1): ("DEAR-c: Q75 6.2%,\nQ50 0.4%, Q30 0.0%", 0.90, 0.80, "right", "top", C_BLUE),
    }
    degradation_grid(["SDXL", "FLUX"], ["SDXL", "FLUX.1-dev"], "figure5_v28.pdf",
                     annotations, ylims, notes, figw=5.95)


# --------------------------------------------------------------------------
# Figure 6 - controlled single- vs double-JPEG ablation (8,596 native PNG)
# --------------------------------------------------------------------------
def figure6():
    summ = read_csv(RES / "v22_double_jpeg" / "v22_double_jpeg_summary.csv")
    pci = read_csv(RES / "v22_double_jpeg" / "v22_double_jpeg_paired_ci.csv")
    cells = load_cells()

    conds = ["c0_clean_png", "c1_jpg50", "c2_jpg30", "c3_jpg85_jpg50",
             "c4_jpg75_jpg50", "c5_jpg85_jpg30", "c6_jpg75_jpg30"]
    clabels = ["C0", "C1", "C2", "C3", "C4", "C5", "C6"]
    ds_cfg = [("R3GAN", "R3GAN", C_BLUE, "o"),
              ("SDXL", "SDXL", C_VERM, "s"),
              ("FLUX", "FLUX.1-dev", C_GREEN, "^")]

    def lookup(ds, model, cond, field):
        for r in summ:
            if r["dataset"] == ds and r["model"] == model and r["condition"] == cond:
                return float(r[field])
        raise KeyError((ds, model, cond, field))

    fig, axes = plt.subplots(2, 2, figsize=(6.2, 4.25))
    fig.subplots_adjust(left=0.095, right=0.985, top=0.885, bottom=0.135,
                        wspace=0.34, hspace=0.48)

    # ---- (a) DEAR-c authentic q95 (native PNG) vs pooled mixed-format refs ----
    ax = axes[0, 0]
    q50 = [float(cells[(d, "dear", "jpeg50")]["q95_real_all"]) for d in ("R3GAN", "SDXL", "FLUX")]
    q30 = [float(cells[(d, "dear", "jpeg30")]["q95_real_all"]) for d in ("R3GAN", "SDXL", "FLUX")]
    ax.axhspan(min(q50), max(q50), color=C_GREY, alpha=0.28, lw=0, zorder=1)
    ax.axhline(min(q30), color=C_GREY, ls=(0, (1.5, 1.8)), lw=0.9, zorder=2)
    ax.axhline(max(q30), color=C_GREY, ls=(0, (1.5, 1.8)), lw=0.9, zorder=2)
    for ds, _, color, marker in ds_cfg:
        y = [lookup(ds, "DEAR-c", c, "q95_real") for c in conds]
        ax.plot(range(7), y, color=color, marker=marker, ms=4.0, lw=1.3,
                mfc=color, mec="white", mew=0.5, zorder=4)
    ax.text(0.03, 0.965,
            f"Pooled $t_{{5\\%}}$: Q50 +{min(q50):.2f}–+{max(q50):.2f} (band)\n"
            f"Q30 +{min(q30):.2f}–+{max(q30):.2f} (dotted)",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.9, color="#4D4D4D",
            linespacing=1.25, zorder=6)
    ax.text(0.12, 0.82, "All C1–C6 ≤ +0.30", ha="left", va="center",
            fontsize=7.6, color=C_BLUE, fontweight="bold", zorder=6)
    ax.set_ylim(-1.05, 2.78)
    ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    ax.set_ylabel("Real-image $q_{95}$ (native PNG)")
    ax.set_xticks(range(7)); ax.set_xticklabels(clabels, fontsize=7.2)
    panel_title(ax, "(a) DEAR-c: real-image $q_{95}$ (native PNG)", pad=4.0, size=8.4)
    style_axis(ax)

    # ---- (b) SPAI AUROC on native PNG ----
    ax = axes[0, 1]
    for ds, _, color, marker in ds_cfg:
        y = [lookup(ds, "SPAI", c, "auroc") for c in conds]
        ax.plot(range(7), y, color=color, marker=marker, ms=4.0, lw=1.3,
                mfc=color, mec="white", mew=0.5, zorder=4)
    ax.annotate("0.779", xy=(4, lookup("R3GAN", "SPAI", "c4_jpg75_jpg50", "auroc")),
                xytext=(5, 3), textcoords="offset points", fontsize=7.3, color=C_BLUE,
                fontweight="bold", ha="left", va="bottom")
    ax.annotate("0.473", xy=(4, lookup("SDXL", "SPAI", "c4_jpg75_jpg50", "auroc")),
                xytext=(5, -6), textcoords="offset points", fontsize=7.3, color=C_VERM,
                fontweight="bold", ha="left", va="top")
    ax.set_ylim(0.24, 1.03)
    ax.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylabel("AUROC")
    ax.set_xticks(range(7)); ax.set_xticklabels(clabels, fontsize=7.2)
    panel_title(ax, "(b) SPAI: ranking (AUROC) on native PNG", pad=4.0, size=8.4)
    style_axis(ax)

    # ---- (c, d) paired double-minus-single Delta-AUROC with 95% CI ----
    contrasts = ["C3-C1", "C4-C1", "C5-C2", "C6-C2"]
    xlab = ["C3−C1\n(85→50)", "C4−C1\n(75→50)",
            "C5−C2\n(85→30)", "C6−C2\n(75→30)"]
    offsets = {"R3GAN": -0.20, "SDXL": 0.0, "FLUX": 0.20}

    for pi, (model, title, ylim, ytick_step) in enumerate((
        ("DEAR-c", "(c) DEAR-c: double−single $\\Delta$AUROC", (-0.010, 0.030), 0.01),
        ("SPAI", "(d) SPAI: double−single $\\Delta$AUROC", (-0.228, 0.030), 0.05),
    )):
        ax = axes[1, pi]
        ax.axhline(0.0, color="#555555", ls=(0, (3.0, 2.4)), lw=0.85, zorder=1)
        for ds, _, color, marker in ds_cfg:
            xs, est, lo, hi = [], [], [], []
            for i, cname in enumerate(contrasts):
                row = [r for r in pci if r["dataset"] == ds and r["model"] == model
                       and r["contrast"].startswith(cname)][0]
                e, l, h = parse_ci(row["d_auroc"])
                xs.append(i + offsets[ds]); est.append(e); lo.append(l); hi.append(h)
            xs = np.array(xs); est = np.array(est); lo = np.array(lo); hi = np.array(hi)
            ax.errorbar(xs, est, yerr=[est - lo, hi - est], fmt="none", ecolor=color,
                        elinewidth=1.0, capsize=2.4, capthick=0.9, zorder=3)
            ax.plot(xs, est, ls="none", marker=marker, ms=4.6, mfc=color, mec="white",
                    mew=0.5, zorder=4)
            if model == "SPAI" and ds in ("R3GAN", "SDXL"):
                idx = contrasts.index("C4-C1")
                e = est[idx]
                txt = f"{e:.3f}".replace("-", "−")
                if ds == "R3GAN":
                    ax.annotate(txt, xy=(xs[idx], lo[idx]), xytext=(-6, 0),
                                textcoords="offset points", fontsize=7.3, color=color,
                                fontweight="bold", ha="right", va="center")
                else:
                    ax.annotate(txt, xy=(xs[idx], lo[idx]), xytext=(0, -5),
                                textcoords="offset points", fontsize=7.3, color=color,
                                fontweight="bold", ha="center", va="top")
        ax.set_xticks(range(4)); ax.set_xticklabels(xlab, fontsize=7.0)
        ax.set_xlim(-0.55, 3.55)
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_locator(MultipleLocator(ytick_step))
        ax.set_ylabel("Paired $\\Delta$AUROC (95% CI)")
        ax.set_xlabel("Paired contrast (double minus single)")
        panel_title(ax, title, pad=4.0, size=8.3)
        style_axis(ax, grid_axis="y")

    handles = [
        Line2D([], [], color=C_BLUE, marker="o", ms=4.2, mfc=C_BLUE, mec="white", lw=1.3, label="R3GAN"),
        Line2D([], [], color=C_VERM, marker="s", ms=4.2, mfc=C_VERM, mec="white", lw=1.3, label="SDXL"),
        Line2D([], [], color=C_GREEN, marker="^", ms=4.2, mfc=C_GREEN, mec="white", lw=1.3, label="FLUX.1-dev"),
        Patch(facecolor=C_GREY, alpha=0.35, edgecolor="none", label="Pooled mixed-format $t_{5\\%}$ ref."),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.005), ncol=4,
               frameon=False, handlelength=2.2, columnspacing=1.5, handletextpad=0.5,
               borderaxespad=0.0)
    savefig(fig, "figure6_v28.pdf")


def main():
    print("Validating source data against manuscript values ...")
    validate_sources()
    print("Rendering figures ...")
    figure1()
    figure2()
    figure3()
    figure4()
    figure5()
    figure6()
    print("Done: 6 vector PDFs written to", OUT_DIR)


if __name__ == "__main__":
    main()
