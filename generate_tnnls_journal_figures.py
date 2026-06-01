import os
import glob
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext
from scipy.interpolate import PchipInterpolator


RESULTS_ROOT = "tnnls_curvature_results"
OUT_DIR = os.path.join(RESULTS_ROOT, "journal_figures")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.8,
    "axes.labelsize": 7.8,
    "axes.titlesize": 7.8,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.65,
    "lines.linewidth": 1.35,
    "lines.markersize": 3.8,
    "savefig.dpi": 600,
})

BLACK = "#111111"
BLUE = "#1F4E79"
RED = "#9E2A2B"
GREEN = "#2F6B2F"
GRAY = "#6A6A6A"


def clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#CCCCCC", linewidth=0.35, alpha=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(direction="out", length=2.5, width=0.6)


def label(ax, s):
    ax.text(
        -0.18, 1.08, s,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        va="top",
    )


def smooth_curve(x, y, n=200):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    order = np.argsort(x)
    x, y = x[order], y[order]
    xs = np.linspace(x.min(), x.max(), n)
    ys = PchipInterpolator(x, y)(xs)
    return xs, ys


def normalize_model(m):
    m = str(m).lower()
    if "gpt2-medium" in m:
        return "GPT2-Med"
    if "gpt2-large" in m:
        return "GPT2-Large"
    if m == "gpt2" or m.endswith("/gpt2"):
        return "GPT-2"
    if "opt-350" in m:
        return "OPT-350M"
    if "pythia-410" in m:
        return "Pythia-410M"
    return str(m)


def metric_col(df, aliases):
    for c in aliases:
        if c in df.columns:
            return c
    raise KeyError(f"None of these columns found: {aliases}")


def load_all_results():
    files = glob.glob(os.path.join(RESULTS_ROOT, "**", "all_final_results.json"), recursive=True)
    rows = []

    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            rows.extend(data)

    if not rows:
        raise FileNotFoundError(f"No all_final_results.json found under {RESULTS_ROOT}")

    df = pd.DataFrame(rows)

    if "dataset_name" not in df.columns and "dataset" in df.columns:
        df["dataset_name"] = df["dataset"]

    df["model_clean"] = df["model_name"].apply(normalize_model)
    return df


def aggregate(df, dataset, variant, model_order, metric):
    sub = df[(df["dataset_name"] == dataset) & (df["variant"] == variant)].copy()
    means, stds = [], []

    for m in model_order:
        vals = pd.to_numeric(sub[sub["model_clean"] == m][metric], errors="coerce")
        vals = vals[np.isfinite(vals)]
        means.append(vals.mean() if len(vals) else np.nan)
        stds.append(vals.std(ddof=0) if len(vals) else np.nan)

    return np.array(means, dtype=float), np.array(stds, dtype=float)


def safe_reduction(base, full):
    out = 100.0 * (base - full) / base
    out[~np.isfinite(out)] = np.nan
    return out


df = load_all_results()

drift_col = metric_col(df, ["mean_drift", "latent_drift", "drift"])
ppl_col = metric_col(df, ["perplexity", "ppl"])
em_col = metric_col(df, ["exact_match", "em"])
extract_col = metric_col(df, ["answer_extraction_rate", "extract"])

MODEL_ORDER = ["GPT-2", "GPT2-Med", "GPT2-Large", "OPT-350M", "Pythia-410M"]
x = np.arange(len(MODEL_ORDER))

gsm_base_drift, gsm_base_drift_std = aggregate(df, "gsm8k", "baseline", MODEL_ORDER, drift_col)
gsm_full_drift, gsm_full_drift_std = aggregate(df, "gsm8k", "full", MODEL_ORDER, drift_col)
sv_base_drift, sv_base_drift_std = aggregate(df, "svamp", "baseline", MODEL_ORDER, drift_col)
sv_full_drift, sv_full_drift_std = aggregate(df, "svamp", "full", MODEL_ORDER, drift_col)

gsm_base_em, gsm_base_em_std = aggregate(df, "gsm8k", "baseline", MODEL_ORDER, em_col)
gsm_full_em, gsm_full_em_std = aggregate(df, "gsm8k", "full", MODEL_ORDER, em_col)
sv_base_em, sv_base_em_std = aggregate(df, "svamp", "baseline", MODEL_ORDER, em_col)
sv_full_em, sv_full_em_std = aggregate(df, "svamp", "full", MODEL_ORDER, em_col)

gsm_base_ext, gsm_base_ext_std = aggregate(df, "gsm8k", "baseline", MODEL_ORDER, extract_col)
gsm_full_ext, gsm_full_ext_std = aggregate(df, "gsm8k", "full", MODEL_ORDER, extract_col)
sv_base_ext, sv_base_ext_std = aggregate(df, "svamp", "baseline", MODEL_ORDER, extract_col)
sv_full_ext, sv_full_ext_std = aggregate(df, "svamp", "full", MODEL_ORDER, extract_col)

gsm_base_ppl, gsm_base_ppl_std = aggregate(df, "gsm8k", "baseline", MODEL_ORDER, ppl_col)
gsm_full_ppl, gsm_full_ppl_std = aggregate(df, "gsm8k", "full", MODEL_ORDER, ppl_col)
sv_base_ppl, sv_base_ppl_std = aggregate(df, "svamp", "baseline", MODEL_ORDER, ppl_col)
sv_full_ppl, sv_full_ppl_std = aggregate(df, "svamp", "full", MODEL_ORDER, ppl_col)

gsm_reduction = safe_reduction(gsm_base_drift, gsm_full_drift)
sv_reduction = safe_reduction(sv_base_drift, sv_full_drift)


# =========================================================
# FIGURE 2: Cross-model stability and reliability
# =========================================================

fig, axes = plt.subplots(1, 5, figsize=(14.2, 2.55))
plt.subplots_adjust(left=0.045, right=0.995, top=0.78, bottom=0.28, wspace=0.42)

ax = axes[0]
clean(ax); label(ax, "(a)")
ax.errorbar(x, gsm_base_drift, yerr=gsm_base_drift_std, fmt="-o", color=BLUE, capsize=2, label="GSM8K-B")
ax.errorbar(x, gsm_full_drift, yerr=gsm_full_drift_std, fmt="--o", color=RED, capsize=2, label="GSM8K-F")
ax.errorbar(x, sv_base_drift, yerr=sv_base_drift_std, fmt="-s", color=GREEN, capsize=2, label="SVAMP-B")
ax.errorbar(x, sv_full_drift, yerr=sv_full_drift_std, fmt="--s", color=BLACK, capsize=2, label="SVAMP-F")
ax.set_xticks(x); ax.set_xticklabels(MODEL_ORDER, rotation=25, ha="right")
ax.set_ylabel("Latent drift"); ax.set_title("Drift")
ax.legend(frameon=False, loc="best")

ax = axes[1]
clean(ax); label(ax, "(b)")
ax.plot(x, gsm_reduction, "-o", color=BLUE, label="GSM8K")
ax.plot(x, sv_reduction, "-s", color=GREEN, label="SVAMP")
ax.set_xticks(x); ax.set_xticklabels(MODEL_ORDER, rotation=25, ha="right")
ax.set_ylabel("Reduction (%)"); ax.set_title("Drift reduction")
ax.legend(frameon=False, loc="best")

ax = axes[2]
clean(ax); label(ax, "(c)")
ax.errorbar(x, gsm_base_em, yerr=gsm_base_em_std, fmt="-o", color=BLUE, capsize=2)
ax.errorbar(x, gsm_full_em, yerr=gsm_full_em_std, fmt="--o", color=RED, capsize=2)
ax.errorbar(x, sv_base_em, yerr=sv_base_em_std, fmt="-s", color=GREEN, capsize=2)
ax.errorbar(x, sv_full_em, yerr=sv_full_em_std, fmt="--s", color=BLACK, capsize=2)
ax.set_xticks(x); ax.set_xticklabels(MODEL_ORDER, rotation=25, ha="right")
ax.set_ylabel("Exact match"); ax.set_title("Accuracy")

ax = axes[3]
clean(ax); label(ax, "(d)")
ax.errorbar(x, gsm_base_ext, yerr=gsm_base_ext_std, fmt="-o", color=BLUE, capsize=2)
ax.errorbar(x, gsm_full_ext, yerr=gsm_full_ext_std, fmt="--o", color=RED, capsize=2)
ax.errorbar(x, sv_base_ext, yerr=sv_base_ext_std, fmt="-s", color=GREEN, capsize=2)
ax.errorbar(x, sv_full_ext, yerr=sv_full_ext_std, fmt="--s", color=BLACK, capsize=2)
ax.set_xticks(x); ax.set_xticklabels(MODEL_ORDER, rotation=25, ha="right")
ax.set_ylim(0.90, 1.01)
ax.set_ylabel("Extraction"); ax.set_title("Output reliability")

ax = axes[4]
clean(ax); label(ax, "(e)")
ax.errorbar(x, gsm_base_ppl, yerr=gsm_base_ppl_std, fmt="-o", color=BLUE, capsize=2)
ax.errorbar(x, gsm_full_ppl, yerr=gsm_full_ppl_std, fmt="--o", color=RED, capsize=2)
ax.errorbar(x, sv_base_ppl, yerr=sv_base_ppl_std, fmt="-s", color=GREEN, capsize=2)
ax.errorbar(x, sv_full_ppl, yerr=sv_full_ppl_std, fmt="--s", color=BLACK, capsize=2)
ax.set_xticks(x); ax.set_xticklabels(MODEL_ORDER, rotation=25, ha="right")
ax.set_ylabel("PPL"); ax.set_title("Perplexity")

fig.suptitle("Cross-Model Stability and Reliability", fontsize=10, fontweight="bold", y=0.97)
fig.savefig(os.path.join(OUT_DIR, "fig2_cross_model_stability.png"), bbox_inches="tight")
plt.close(fig)


# =========================================================
# FIGURE 4: Hyperparameter sensitivity with smooth PCHIP curves
# =========================================================

lambda_traj = np.array([1e-6, 1e-5, 1e-4])
traj_drift = np.array([53.8599, 30.9029, 17.5749])
traj_drift_std = np.array([1.3124, 0.2459, 0.6607])
traj_em = np.array([0.0244, 0.0211, 0.0200])
traj_em_std = np.array([0.0123, 0.0057, 0.0027])

lambda_dir_labels = [r"$0$", r"$10^{-6}$", r"$10^{-5}$"]
lambda_dir_x = np.arange(3)
dir_drift = np.array([31.1716, 31.1699, 30.9029])
dir_drift_std = np.array([0.5185, 0.4039, 0.2459])
dir_em = np.array([0.0156, 0.0211, 0.0211])
dir_em_std = np.array([0.0110, 0.0083, 0.0057])

fig, axes = plt.subplots(1, 4, figsize=(13.5, 2.65))
plt.subplots_adjust(left=0.055, right=0.995, top=0.80, bottom=0.28, wspace=0.40)

ax = axes[0]
clean(ax); label(ax, "(a)")
xlog = np.log10(lambda_traj)
xslog, ys = smooth_curve(xlog, traj_drift)
ax.plot(10 ** xslog, ys, color=BLACK, linewidth=1.8)
ax.errorbar(lambda_traj, traj_drift, yerr=traj_drift_std, fmt="o", color=BLACK, ecolor=GRAY, capsize=2.5, markerfacecolor="white")
ax.set_xscale("log"); ax.xaxis.set_major_formatter(LogFormatterMathtext())
ax.set_xlabel(r"$\lambda_{\mathrm{traj}}$"); ax.set_ylabel("Latent drift")
ax.set_title(r"$\lambda_{\mathrm{traj}}$ vs. drift")

ax = axes[1]
clean(ax); label(ax, "(b)")
xslog, ys = smooth_curve(xlog, traj_em)
ax.plot(10 ** xslog, ys, color=BLUE, linewidth=1.5)
ax.errorbar(lambda_traj, traj_em, yerr=traj_em_std, fmt="o", color=BLUE, ecolor=GRAY, capsize=2.5, markerfacecolor="white")
ax.set_xscale("log"); ax.xaxis.set_major_formatter(LogFormatterMathtext())
ax.set_xlabel(r"$\lambda_{\mathrm{traj}}$"); ax.set_ylabel("Exact match")
ax.set_title(r"$\lambda_{\mathrm{traj}}$ vs. EM")

ax = axes[2]
clean(ax); label(ax, "(c)")
xs, ys = smooth_curve(lambda_dir_x, dir_drift)
ax.plot(xs, ys, color=BLACK, linewidth=1.8)
ax.errorbar(lambda_dir_x, dir_drift, yerr=dir_drift_std, fmt="s", color=BLACK, ecolor=GRAY, capsize=2.5, markerfacecolor="white")
ax.set_xticks(lambda_dir_x); ax.set_xticklabels(lambda_dir_labels)
ax.set_xlabel(r"$\lambda_{\mathrm{dir}}$"); ax.set_ylabel("Latent drift")
ax.set_title(r"$\lambda_{\mathrm{dir}}$ vs. drift")

ax = axes[3]
clean(ax); label(ax, "(d)")
xs, ys = smooth_curve(lambda_dir_x, dir_em)
ax.plot(xs, ys, color=BLUE, linewidth=1.5)
ax.errorbar(lambda_dir_x, dir_em, yerr=dir_em_std, fmt="s", color=BLUE, ecolor=GRAY, capsize=2.5, markerfacecolor="white")
ax.set_xticks(lambda_dir_x); ax.set_xticklabels(lambda_dir_labels)
ax.set_xlabel(r"$\lambda_{\mathrm{dir}}$"); ax.set_ylabel("Exact match")
ax.set_title(r"$\lambda_{\mathrm{dir}}$ vs. EM")

fig.suptitle("Hyperparameter Sensitivity on GPT2-Medium (GSM8K)", fontsize=10, fontweight="bold", y=0.97)
fig.savefig(os.path.join(OUT_DIR, "fig4_hyperparameter_sensitivity.png"), bbox_inches="tight")
plt.close(fig)


# =========================================================
# FIGURE 5: Ablation from saved results when available
# =========================================================

abl_df = df[(df["model_clean"] == "GPT2-Med") & (df["dataset_name"] == "gsm8k") &
            (df["variant"].isin(["baseline", "traj_only", "traj_dir", "full"]))].copy()

variant_order = ["baseline", "traj_only", "traj_dir", "full"]
variant_labels = ["Base", "Traj", "Traj+Dir", "Full"]

metrics = [
    ("ValLoss", metric_col(df, ["best_val_loss", "val_loss"])),
    ("PPL", ppl_col),
    ("Drift", drift_col),
    ("EM", em_col),
    ("Extract", extract_col),
]

fig, axes = plt.subplots(1, 5, figsize=(14.2, 2.55))
plt.subplots_adjust(left=0.045, right=0.995, top=0.78, bottom=0.28, wspace=0.42)

vx = np.arange(len(variant_order))

for i, (name, col) in enumerate(metrics):
    ax = axes[i]
    clean(ax); label(ax, f"({chr(97+i)})")

    vals, stds = [], []
    for v in variant_order:
        tmp = pd.to_numeric(abl_df[abl_df["variant"] == v][col], errors="coerce")
        tmp = tmp[np.isfinite(tmp)]
        vals.append(tmp.mean() if len(tmp) else np.nan)
        stds.append(tmp.std(ddof=0) if len(tmp) else np.nan)

    vals = np.array(vals, dtype=float)
    stds = np.array(stds, dtype=float)

    ax.errorbar(vx, vals, yerr=stds, fmt="-o",
                color=BLACK if name in ["ValLoss", "PPL", "Drift"] else BLUE,
                ecolor=GRAY, capsize=2.2, markerfacecolor="white")
    ax.set_xticks(vx)
    ax.set_xticklabels(variant_labels, rotation=25, ha="right")
    ax.set_ylabel(name)
    ax.set_title(name)

fig.suptitle("Ablation Study on GPT2-Medium (GSM8K)", fontsize=10, fontweight="bold", y=0.97)
fig.savefig(os.path.join(OUT_DIR, "fig5_ablation.png"), bbox_inches="tight")
plt.close(fig)

print(f"Saved figures to: {OUT_DIR}")