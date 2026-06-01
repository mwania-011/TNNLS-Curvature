import os
import numpy as np
import matplotlib.pyplot as plt

OUT_DIR = "tnnls_curvature_results/sweep_figures"
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.7,
    "lines.markersize": 5,
    "savefig.dpi": 600,
})

# =========================
# Your sweep results
# GPT2-Medium on GSM8K
# =========================

lambda_traj = np.array([1e-6, 1e-5, 1e-4])
traj_drift = np.array([53.8599, 30.9029, 17.5749])
traj_drift_std = np.array([1.3124, 0.2459, 0.6607])
traj_em = np.array([0.0244, 0.0211, 0.0200])
traj_em_std = np.array([0.0123, 0.0057, 0.0027])

lambda_dir = np.array([0.0, 1e-6, 1e-5])
dir_drift = np.array([31.1716, 31.1699, 30.9029])
dir_drift_std = np.array([0.5185, 0.4039, 0.2459])
dir_em = np.array([0.0156, 0.0211, 0.0211])
dir_em_std = np.array([0.0110, 0.0083, 0.0057])


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.30)
    ax.set_axisbelow(True)


def add_panel_label(ax, label):
    ax.text(
        -0.18, 1.08, label,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
        ha="left",
    )


fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8), constrained_layout=True)

# (a) lambda_traj vs drift
ax = axes[0, 0]
ax.errorbar(
    lambda_traj,
    traj_drift,
    yerr=traj_drift_std,
    marker="o",
    capsize=3,
)
ax.set_xscale("log")
ax.set_xlabel(r"$\lambda_{\mathrm{traj}}$")
ax.set_ylabel("Latent Drift")
ax.set_title("Trajectory Weight vs. Drift")
clean_axes(ax)
add_panel_label(ax, "(a)")

# (b) lambda_traj vs EM
ax = axes[0, 1]
ax.errorbar(
    lambda_traj,
    traj_em,
    yerr=traj_em_std,
    marker="o",
    capsize=3,
)
ax.set_xscale("log")
ax.set_xlabel(r"$\lambda_{\mathrm{traj}}$")
ax.set_ylabel("Exact Match")
ax.set_title("Trajectory Weight vs. EM")
clean_axes(ax)
add_panel_label(ax, "(b)")

# (c) lambda_dir vs drift
ax = axes[1, 0]
x_dir_labels = ["0", r"$10^{-6}$", r"$10^{-5}$"]
x_dir = np.arange(len(lambda_dir))
ax.errorbar(
    x_dir,
    dir_drift,
    yerr=dir_drift_std,
    marker="o",
    capsize=3,
)
ax.set_xticks(x_dir)
ax.set_xticklabels(x_dir_labels)
ax.set_xlabel(r"$\lambda_{\mathrm{dir}}$")
ax.set_ylabel("Latent Drift")
ax.set_title("Directional Weight vs. Drift")
clean_axes(ax)
add_panel_label(ax, "(c)")

# (d) lambda_dir vs EM
ax = axes[1, 1]
ax.errorbar(
    x_dir,
    dir_em,
    yerr=dir_em_std,
    marker="o",
    capsize=3,
)
ax.set_xticks(x_dir)
ax.set_xticklabels(x_dir_labels)
ax.set_xlabel(r"$\lambda_{\mathrm{dir}}$")
ax.set_ylabel("Exact Match")
ax.set_title("Directional Weight vs. EM")
clean_axes(ax)
add_panel_label(ax, "(d)")

fig.suptitle(
    "Hyperparameter Sensitivity on GPT2-Medium (GSM8K)",
    fontsize=11,
    fontweight="bold",
    y=1.02,
)

out_path = os.path.join(OUT_DIR, "fig_hyperparameter_sensitivity.png")
fig.savefig(out_path, bbox_inches="tight")
plt.close(fig)

print(f"Saved: {out_path}")
