import os
import re
import glob
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# Paths
# =========================================================

RESULTS_DIR = "tnnls_curvature_results"
SUMMARY_CSV = os.path.join(RESULTS_DIR, "summary_results.csv")
OUT_DIR = os.path.join(RESULTS_DIR, "camera_ready_figures")
os.makedirs(OUT_DIR, exist_ok=True)


# =========================================================
# Figure style: journal-oriented
# =========================================================

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.6,
    "lines.markersize": 5,
    "figure.dpi": 150,
    "savefig.dpi": 600,
})

# Main-paper representative models
MODEL_ORDER = [
    "gpt2",
    "openai-community/gpt2-medium",
    "gpt2-large",
    "facebook/opt-350m",
    "EleutherAI/pythia-410m",
]

DATASET_ORDER = ["gsm8k", "svamp"]
VARIANT_ORDER = ["baseline", "full"]


# =========================================================
# Helpers
# =========================================================

def pretty_model_name(name: str) -> str:
    mapping = {
        "gpt2": "GPT-2",
        "openai-community/gpt2-medium": "GPT2-Medium",
        "gpt2-large": "GPT2-Large",
        "facebook/opt-350m": "OPT-350M",
        "EleutherAI/pythia-410m": "Pythia-410M",
        "distilgpt2": "DistilGPT-2",
        "facebook/opt-125m": "OPT-125M",
        "EleutherAI/pythia-160m": "Pythia-160M",
    }
    return mapping.get(name, name)


def load_summary() -> pd.DataFrame:
    df = pd.read_csv(SUMMARY_CSV)

    keep_cols = [
        "model_name", "dataset", "variant",
        "best_val_loss_mean", "best_val_loss_std",
        "perplexity_mean", "perplexity_std",
        "mean_drift_mean", "mean_drift_std",
        "exact_match_mean", "exact_match_std",
        "answer_extraction_rate_mean", "answer_extraction_rate_std",
        "mean_drift_correct_mean", "mean_drift_correct_std",
        "mean_drift_incorrect_mean", "mean_drift_incorrect_std",
    ]
    missing = [c for c in keep_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in summary CSV: {missing}")

    df = df[df["model_name"].isin(MODEL_ORDER)]
    df = df[df["dataset"].isin(DATASET_ORDER)]
    df = df[df["variant"].isin(VARIANT_ORDER)]
    return df.copy()


def model_sort_key(name: str) -> int:
    try:
        return MODEL_ORDER.index(name)
    except ValueError:
        return 999


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.35)
    ax.set_axisbelow(True)


def parse_error_curve_filename(filename: str) -> Tuple[str, str, str]:
    """
    Example:
      gpt2_gsm8k_baseline_seed1_error_accumulation.csv
      openai-community_gpt2-medium_svamp_full_seed2_error_accumulation.csv
    """
    base = os.path.basename(filename)
    suffix = "_error_accumulation.csv"
    if not base.endswith(suffix):
        raise ValueError(base)

    stem = base[:-len(suffix)]
    m = re.match(r"(.+)_(gsm8k|svamp)_(baseline|full)_seed\d+$", stem)
    if m is None:
        raise ValueError(base)

    safe_model, dataset, variant = m.groups()
    model = safe_model.replace("_", "/")

    # repair known names
    repairs = {
        "openai-community/gpt2-medium": "openai-community/gpt2-medium",
        "facebook/opt-350m": "facebook/opt-350m",
        "EleutherAI/pythia-410m": "EleutherAI/pythia-410m",
        "gpt2/large": "gpt2-large",
    }
    model = repairs.get(model, model)
    return model, dataset, variant


def collect_error_curves() -> Dict[Tuple[str, str], List[pd.DataFrame]]:
    grouped: Dict[Tuple[str, str], List[pd.DataFrame]] = {}
    pattern = os.path.join(RESULTS_DIR, "**", "*_error_accumulation.csv")

    for fp in glob.glob(pattern, recursive=True):
        try:
            model, dataset, variant = parse_error_curve_filename(fp)
        except Exception:
            continue

        if model not in MODEL_ORDER or dataset not in DATASET_ORDER or variant not in VARIANT_ORDER:
            continue

        df = pd.read_csv(fp)
        if "step_idx" not in df.columns or "cumulative_error_rate" not in df.columns:
            continue

        grouped.setdefault((dataset, variant), []).append(df[["step_idx", "cumulative_error_rate"]].copy())

    return grouped


def aggregate_curves(curves: List[pd.DataFrame]) -> pd.DataFrame:
    merged = None
    for i, curve in enumerate(curves):
        tmp = curve.rename(columns={"cumulative_error_rate": f"run_{i}"})
        merged = tmp if merged is None else pd.merge(merged, tmp, on="step_idx", how="outer")

    merged = merged.sort_values("step_idx").reset_index(drop=True)
    run_cols = [c for c in merged.columns if c.startswith("run_")]
    merged["mean"] = merged[run_cols].mean(axis=1)
    merged["std"] = merged[run_cols].std(axis=1).fillna(0.0)
    return merged[["step_idx", "mean", "std"]]


# =========================================================
# Figure 1: Drift reduction (%) across models
# =========================================================

def make_fig1_drift_reduction(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8), constrained_layout=True)

    for ax, dataset in zip(axes, DATASET_ORDER):
        sub = df[df["dataset"] == dataset]
        sub = sub.sort_values("model_name", key=lambda s: s.map(model_sort_key))

        models = []
        reductions = []

        for model in MODEL_ORDER:
            base = sub[(sub["model_name"] == model) & (sub["variant"] == "baseline")]
            full = sub[(sub["model_name"] == model) & (sub["variant"] == "full")]
            if base.empty or full.empty:
                continue

            b = float(base.iloc[0]["mean_drift_mean"])
            f = float(full.iloc[0]["mean_drift_mean"])
            red = 100.0 * (b - f) / b if b > 0 else 0.0

            models.append(pretty_model_name(model))
            reductions.append(red)

        x = np.arange(len(models))
        ax.bar(x, reductions, width=0.62)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=20, ha="right")
        ax.set_ylabel("Drift Reduction (%)")
        ax.set_xlabel(dataset.upper())
        clean_axes(ax)

    fig.suptitle("Curvature Regularization Substantially Reduces Latent Drift")
    fig.savefig(os.path.join(OUT_DIR, "fig1_drift_reduction.png"), bbox_inches="tight")
    plt.close(fig)


# =========================================================
# Figure 2: EM and Extract side by side
# =========================================================

def make_fig2_em_extract(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8), constrained_layout=True)

    for ax, metric, ylabel in zip(
        axes,
        ["exact_match_mean", "answer_extraction_rate_mean"],
        ["Exact Match", "Answer Extraction Rate"],
    ):
        width = 0.18
        x = np.arange(len(MODEL_ORDER))

        for i, dataset in enumerate(DATASET_ORDER):
            for j, variant in enumerate(VARIANT_ORDER):
                vals = []
                errs = []

                for model in MODEL_ORDER:
                    row = df[
                        (df["model_name"] == model)
                        & (df["dataset"] == dataset)
                        & (df["variant"] == variant)
                    ]
                    if row.empty:
                        vals.append(np.nan)
                        errs.append(0.0)
                    else:
                        vals.append(float(row.iloc[0][metric]))
                        std_col = metric.replace("_mean", "_std")
                        errs.append(float(row.iloc[0].get(std_col, 0.0)))

                offset = (i * 2 + j - 1.5) * width
                label = f"{dataset.upper()}-{variant.capitalize()}"
                ax.bar(x + offset, vals, width=width, yerr=errs, capsize=2, label=label)

        ax.set_xticks(x)
        ax.set_xticklabels([pretty_model_name(m) for m in MODEL_ORDER], rotation=20, ha="right")
        ax.set_ylabel(ylabel)
        clean_axes(ax)

    axes[0].legend(ncol=2, frameon=False, loc="upper left")
    fig.suptitle("Answer-Level Performance and Output Reliability")
    fig.savefig(os.path.join(OUT_DIR, "fig2_em_extract.png"), bbox_inches="tight")
    plt.close(fig)


# =========================================================
# Figure 3: Error accumulation curves
# =========================================================

def make_fig3_error_accumulation():
    grouped = collect_error_curves()
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8), constrained_layout=True)

    for ax, dataset in zip(axes, DATASET_ORDER):
        for variant in VARIANT_ORDER:
            curves = grouped.get((dataset, variant), [])
            if not curves:
                continue

            agg = aggregate_curves(curves)
            x = agg["step_idx"].to_numpy(dtype=float)
            y = agg["mean"].to_numpy(dtype=float)
            s = agg["std"].to_numpy(dtype=float)

            label = variant.capitalize()
            ax.plot(x, y, label=label)
            ax.fill_between(x, y - s, y + s, alpha=0.18)

        ax.set_xlabel("Reasoning Step")
        ax.set_ylabel("Cumulative Error Rate")
        ax.set_title(dataset.upper())
        ax.set_xlim(left=1)
        ax.set_ylim(0.0, 1.05)
        clean_axes(ax)

    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle("Error Accumulation During Autoregressive Reasoning")
    fig.savefig(os.path.join(OUT_DIR, "fig3_error_accumulation.png"), bbox_inches="tight")
    plt.close(fig)


# =========================================================
# Appendix figure: Drift correct vs incorrect
# =========================================================

def make_appendix_fig_correct_incorrect(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8), constrained_layout=True)

    for ax, dataset in zip(axes, DATASET_ORDER):
        sub = df[(df["dataset"] == dataset) & (df["variant"] == "full")].copy()
        sub = sub.sort_values("model_name", key=lambda s: s.map(model_sort_key))

        labels = [pretty_model_name(m) for m in sub["model_name"].tolist()]
        correct = sub["mean_drift_correct_mean"].to_numpy(dtype=float)
        incorrect = sub["mean_drift_incorrect_mean"].to_numpy(dtype=float)

        x = np.arange(len(labels))
        width = 0.34

        ax.bar(x - width / 2, correct, width=width, label="Correct")
        ax.bar(x + width / 2, incorrect, width=width, label="Incorrect")

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylabel("Mean Drift")
        ax.set_title(dataset.upper())
        clean_axes(ax)

    axes[0].legend(frameon=False, loc="upper right")
    fig.suptitle("Drift for Correct and Incorrect Predictions (Appendix)")
    fig.savefig(os.path.join(OUT_DIR, "figA1_correct_incorrect.png"), bbox_inches="tight")
    plt.close(fig)


# =========================================================
# Main
# =========================================================

def main():
    df = load_summary()

    make_fig1_drift_reduction(df)
    make_fig2_em_extract(df)
    make_fig3_error_accumulation()
    make_appendix_fig_correct_incorrect(df)

    print(f"Saved figures to: {OUT_DIR}")
    for fn in sorted(os.listdir(OUT_DIR)):
        print(" -", fn)


if __name__ == "__main__":
    main()