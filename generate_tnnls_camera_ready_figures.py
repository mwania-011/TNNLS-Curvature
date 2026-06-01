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
# Style (restrained, journal-oriented)
# =========================================================

COLORS = {
    "baseline": "#4C78A8",   # muted blue
    "full": "#D62728",       # deep red
    "traj_only": "#72B7B2",  # muted teal
    "traj_dir": "#F58518",   # muted orange
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.8,
    "lines.markersize": 4.5,
    "figure.dpi": 150,
    "savefig.dpi": 600,
})


MAIN_MODELS = [
    "gpt2",
    "openai-community/gpt2-medium",
    "gpt2-large",
    "facebook/opt-350m",
    "EleutherAI/pythia-410m",
]

DATASETS = ["gsm8k", "svamp"]
MAIN_VARIANTS = ["baseline", "full"]

ABLATION_MODEL = "openai-community/gpt2-medium"
ABLATION_DATASET = "gsm8k"
ABLATION_VARIANTS = ["baseline", "traj_only", "traj_dir", "full"]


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


def pretty_variant_name(name: str) -> str:
    mapping = {
        "baseline": "Baseline",
        "full": "Full",
        "traj_only": "Traj Only",
        "traj_dir": "Traj + Dir",
        "full_cap": "Full + CAP",
    }
    return mapping.get(name, name)


def model_sort_key(name: str) -> int:
    try:
        return MAIN_MODELS.index(name)
    except ValueError:
        return 999


def clean_axes(ax, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="--", linewidth=0.5, alpha=0.25)
    ax.set_axisbelow(True)


def add_panel_label(ax, label: str) -> None:
    ax.text(
        -0.10, 1.03, label,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        va="top",
        ha="left",
    )


def load_summary(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing summary file: {csv_path}")

    df = pd.read_csv(csv_path)

    required = [
        "model_name", "dataset", "variant",
        "mean_drift_mean", "mean_drift_std",
        "exact_match_mean", "exact_match_std",
        "answer_extraction_rate_mean", "answer_extraction_rate_std",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    return df


def parse_error_curve_filename(filename: str) -> Tuple[str, str, str]:
    """
    Examples:
      gpt2_gsm8k_baseline_seed1_error_accumulation.csv
      openai-community_gpt2-medium_svamp_full_seed2_error_accumulation.csv
    """
    base = os.path.basename(filename)
    suffix = "_error_accumulation.csv"
    if not base.endswith(suffix):
        raise ValueError(base)

    stem = base[:-len(suffix)]
    m = re.match(
        r"(.+)_(gsm8k|svamp)_(baseline|traj_only|traj_dir|full|full_cap)_seed\d+$",
        stem,
    )
    if m is None:
        raise ValueError(base)

    safe_model, dataset, variant = m.groups()
    model = safe_model.replace("_", "/")

    repairs = {
        "openai-community/gpt2-medium": "openai-community/gpt2-medium",
        "facebook/opt-350m": "facebook/opt-350m",
        "facebook/opt-125m": "facebook/opt-125m",
        "EleutherAI/pythia-410m": "EleutherAI/pythia-410m",
        "EleutherAI/pythia-160m": "EleutherAI/pythia-160m",
        "gpt2/large": "gpt2-large",
    }
    model = repairs.get(model, model)
    return model, dataset, variant


def collect_error_curves(results_dir: str) -> Dict[Tuple[str, str], List[pd.DataFrame]]:
    grouped: Dict[Tuple[str, str], List[pd.DataFrame]] = {}
    pattern = os.path.join(results_dir, "**", "*_error_accumulation.csv")

    for fp in glob.glob(pattern, recursive=True):
        try:
            model, dataset, variant = parse_error_curve_filename(fp)
        except Exception:
            continue

        if model not in MAIN_MODELS:
            continue
        if dataset not in DATASETS:
            continue
        if variant not in MAIN_VARIANTS:
            continue

        try:
            df = pd.read_csv(fp)
        except Exception:
            continue

        if "step_idx" not in df.columns or "cumulative_error_rate" not in df.columns:
            continue

        grouped.setdefault((dataset, variant), []).append(
            df[["step_idx", "cumulative_error_rate"]].copy()
        )

    return grouped


def aggregate_curves(curves: List[pd.DataFrame]) -> pd.DataFrame:
    merged = None
    for i, curve in enumerate(curves):
        tmp = curve.rename(columns={"cumulative_error_rate": f"run_{i}"})
        merged = tmp if merged is None else pd.merge(merged, tmp, on="step_idx", how="outer")

    merged = merged.sort_values("step_idx").reset_index(drop=True)
    run_cols = [c for c in merged.columns if c.startswith("run_")]
    merged["mean"] = merged[run_cols].mean(axis=1, skipna=True)
    merged["std"] = merged[run_cols].std(axis=1, skipna=True).fillna(0.0)
    return merged[["step_idx", "mean", "std"]]


# =========================================================
# Figure 2: Drift reduction
# =========================================================

def make_fig2_drift_reduction(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0), constrained_layout=True)

    for ax, dataset, panel in zip(axes, DATASETS, ["(A)", "(B)"]):
        sub = df[
            df["model_name"].isin(MAIN_MODELS)
            & (df["dataset"] == dataset)
            & (df["variant"].isin(MAIN_VARIANTS))
        ].copy()

        models = [m for m in MAIN_MODELS if m in sub["model_name"].unique()]
        reductions = []
        errs = []

        for model in models:
            base = sub[(sub["model_name"] == model) & (sub["variant"] == "baseline")]
            full = sub[(sub["model_name"] == model) & (sub["variant"] == "full")]
            if base.empty or full.empty:
                continue

            b = float(base.iloc[0]["mean_drift_mean"])
            f = float(full.iloc[0]["mean_drift_mean"])
            b_std = float(base.iloc[0]["mean_drift_std"])
            f_std = float(full.iloc[0]["mean_drift_std"])

            reduction = 100.0 * (b - f) / b if b > 0 else 0.0
            rel_err = np.sqrt((b_std / max(b, 1e-8)) ** 2 + (f_std / max(f, 1e-8)) ** 2)
            err = reduction * rel_err

            reductions.append(reduction)
            errs.append(err)

        x = np.arange(len(models))
        ax.bar(
            x,
            reductions,
            yerr=errs,
            capsize=3,
            width=0.58,
            color=COLORS["baseline"],
            edgecolor="black",
            linewidth=0.4,
        )
        ax.set_xticks(x)
        ax.set_xticklabels([pretty_model_name(m) for m in models], rotation=18, ha="right")
        ax.set_ylabel("Drift Reduction (%)")
        ax.set_title(dataset.upper(), pad=6)
        clean_axes(ax, "y")
        add_panel_label(ax, panel)

    fig.suptitle("Drift Reduction Across Models", fontsize=13, fontweight="bold", y=1.02)
    fig.savefig(os.path.join(OUT_DIR, "fig2_drift_reduction.png"), bbox_inches="tight")
    plt.close(fig)


# =========================================================
# Figure 3: Error accumulation
# =========================================================

def make_fig3_error_accumulation() -> None:
    grouped = collect_error_curves(RESULTS_DIR)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0), constrained_layout=True)

    for ax, dataset, panel in zip(axes, DATASETS, ["(A)", "(B)"]):
        plotted_any = False

        for variant in MAIN_VARIANTS:
            curves = grouped.get((dataset, variant), [])
            if not curves:
                continue

            agg = aggregate_curves(curves)
            if agg.empty:
                continue

            x = agg["step_idx"].astype(float).to_numpy()
            y = agg["mean"].astype(float).to_numpy()
            s = agg["std"].astype(float).to_numpy()

            color = COLORS[variant]
            ax.plot(x, y, color=color, label=pretty_variant_name(variant))
            ax.fill_between(x, y - 0.5 * s, y + 0.5 * s, color=color, alpha=0.12)
            plotted_any = True

        ax.set_xlabel("Reasoning Step")
        ax.set_ylabel("Cumulative Error Rate")
        ax.set_title(dataset.upper(), pad=6)
        ax.set_xlim(left=1)
        ax.set_ylim(0.0, 1.05)
        clean_axes(ax, "y")
        add_panel_label(ax, panel)

        if not plotted_any:
            ax.text(0.5, 0.5, "No curve data available", transform=ax.transAxes,
                    ha="center", va="center", fontsize=10)

    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle("Error Accumulation During Reasoning", fontsize=13, fontweight="bold", y=1.02)
    fig.savefig(os.path.join(OUT_DIR, "fig3_error_accumulation.png"), bbox_inches="tight")
    plt.close(fig)


# =========================================================
# Figure 4: Reliability
# =========================================================

def make_fig4_reliability(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0), constrained_layout=True)

    # (A) Drift vs EM, no point annotations
    ax = axes[0]
    sub = df[
        df["model_name"].isin(MAIN_MODELS)
        & (df["dataset"].isin(DATASETS))
        & (df["variant"].isin(MAIN_VARIANTS))
    ].copy()

    markers = {"gsm8k": "o", "svamp": "s"}

    for dataset in DATASETS:
        for variant in MAIN_VARIANTS:
            sv = sub[(sub["dataset"] == dataset) & (sub["variant"] == variant)]
            if sv.empty:
                continue

            label = f"{dataset.upper()}-{pretty_variant_name(variant)}"
            ax.scatter(
                sv["mean_drift_mean"].astype(float),
                sv["exact_match_mean"].astype(float),
                marker=markers[dataset],
                color=COLORS[variant],
                s=34,
                label=label,
            )

    ax.set_xlabel("Latent Drift")
    ax.set_ylabel("Exact Match")
    clean_axes(ax, "both")
    add_panel_label(ax, "(A)")
    ax.legend(frameon=False, fontsize=8, loc="best")

    # (B) Extraction only, grouped baseline/full
    ax = axes[1]
    x = np.arange(len(MAIN_MODELS))
    width = 0.16

    offsets = {
        ("gsm8k", "baseline"): -1.5 * width,
        ("gsm8k", "full"): -0.5 * width,
        ("svamp", "baseline"): 0.5 * width,
        ("svamp", "full"): 1.5 * width,
    }

    for dataset in DATASETS:
        for variant in MAIN_VARIANTS:
            vals = []
            errs = []
            for model in MAIN_MODELS:
                row = df[
                    (df["model_name"] == model)
                    & (df["dataset"] == dataset)
                    & (df["variant"] == variant)
                ]
                if row.empty:
                    vals.append(np.nan)
                    errs.append(0.0)
                else:
                    vals.append(float(row.iloc[0]["answer_extraction_rate_mean"]))
                    errs.append(float(row.iloc[0]["answer_extraction_rate_std"]))

            ax.bar(
                x + offsets[(dataset, variant)],
                vals,
                width=width,
                yerr=errs,
                capsize=2,
                color=COLORS[variant],
                alpha=0.95 if dataset == "gsm8k" else 0.65,
                edgecolor="black",
                linewidth=0.35,
                label=f"{dataset.upper()}-{pretty_variant_name(variant)}",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([pretty_model_name(m) for m in MAIN_MODELS], rotation=18, ha="right")
    ax.set_ylabel("Answer Extraction Rate")
    ax.set_ylim(0.75, 1.02)
    clean_axes(ax, "y")
    add_panel_label(ax, "(B)")

    fig.suptitle("Output Reliability", fontsize=13, fontweight="bold", y=1.02)
    fig.savefig(os.path.join(OUT_DIR, "fig4_reliability.png"), bbox_inches="tight")
    plt.close(fig)


# =========================================================
# Figure 5: Ablation
# =========================================================

def make_fig5_ablation(df: pd.DataFrame) -> None:
    sub = df[
        (df["model_name"] == ABLATION_MODEL)
        & (df["dataset"] == ABLATION_DATASET)
        & (df["variant"].isin(ABLATION_VARIANTS))
    ].copy()

    if sub.empty:
        print("Warning: no ablation rows found; skipping fig5_ablation.png")
        return

    order_map = {v: i for i, v in enumerate(ABLATION_VARIANTS)}
    sub["variant_order"] = sub["variant"].map(order_map)
    sub = sub.sort_values("variant_order")

    labels = [pretty_variant_name(v) for v in sub["variant"].tolist()]
    drift = sub["mean_drift_mean"].astype(float).to_numpy()
    drift_std = sub["mean_drift_std"].astype(float).to_numpy()
    em = sub["exact_match_mean"].astype(float).to_numpy()
    em_std = sub["exact_match_std"].astype(float).to_numpy()

    variant_colors = [COLORS.get(v, "#888888") for v in sub["variant"].tolist()]
    x = np.arange(len(labels))

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8), constrained_layout=True)

    ax = axes[0]
    ax.bar(x, drift, yerr=drift_std, capsize=3, width=0.58,
           color=variant_colors, edgecolor="black", linewidth=0.35)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=16, ha="right")
    ax.set_ylabel("Latent Drift")
    ax.set_title("Drift", pad=6)
    clean_axes(ax, "y")
    add_panel_label(ax, "(A)")

    ax = axes[1]
    ax.bar(x, em, yerr=em_std, capsize=3, width=0.58,
           color=variant_colors, edgecolor="black", linewidth=0.35)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=16, ha="right")
    ax.set_ylabel("Exact Match")
    ax.set_title("Answer Accuracy", pad=6)
    clean_axes(ax, "y")
    add_panel_label(ax, "(B)")

    fig.suptitle("Ablation Study on GPT2-Medium (GSM8K)", fontsize=13, fontweight="bold", y=1.02)
    fig.savefig(os.path.join(OUT_DIR, "fig5_ablation.png"), bbox_inches="tight")
    plt.close(fig)


# =========================================================
# Main
# =========================================================

def main():
    df = load_summary(SUMMARY_CSV)

    make_fig2_drift_reduction(df)
    make_fig3_error_accumulation()
    make_fig4_reliability(df)
    make_fig5_ablation(df)

    print(f"Saved TNNLS-style figures to: {OUT_DIR}")
    for fn in sorted(os.listdir(OUT_DIR)):
        print(" -", fn)


if __name__ == "__main__":
    main()
