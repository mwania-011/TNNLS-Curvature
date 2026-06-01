import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext

OUT_DIR = "tnnls_curvature_results/sweep_figures"
os.makedirs(OUT_DIR, exist_ok=True)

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

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.75,
    "lines.markersize": 4.8,
    "savefig.dpi": 600,
})

BLACK = "#111111"
GRAY = "#6A6A6A"
DARK_BLUE = "#1F4E79"

def clean_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#D0D0D0", linestyle="-", linewidth=0.35, alpha=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", direction="out", length=3, width=0.7)

def panel_label(ax, label):
    ax.text(
        -0.16, 1.08, label,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        ha="left",
        va="top",
        color=BLACK,
    )

fig, axes = plt.subplots(1, 4, figsize=(13.5, 2.9))
plt.subplots_adjust(left=0.055, right=0.995, top=0.83, bottom=0.23, wspace=0.38)

# (a)
ax = axes[0]
clean_axis(ax)
panel_label(ax, "(a)")
ax.errorbar(lambda_traj, traj_drift, yerr=traj_drift_std, fmt="-o",
            color=BLACK, ecolor=GRAY, linewidth=1.8, elinewidth=0.8,
            capsize=2.5, markerfacecolor="white", markeredgecolor=BLACK)
ax.set_xscale("log")
ax.xaxis.set_major_formatter(LogFormatterMathtext())
ax.set_xlabel(r"$\lambda_{\mathrm{traj}}$")
ax.set_ylabel("Latent drift")
ax.set_title("Trajectory weight vs. drift", pad=5)
ax.set_ylim(0, max(traj_drift + traj_drift_std) * 1.18)
ax.annotate("lowest drift", xy=(1e-4, traj_drift[-1]), xytext=(8, -2),
            textcoords="offset points", ha="left", va="center", fontsize=7.5,
            color=BLACK, arrowprops=dict(arrowstyle="-", lw=0.6, color=GRAY))

# (b)
ax = axes[1]
clean_axis(ax)
panel_label(ax, "(b)")
ax.errorbar(lambda_traj, traj_em, yerr=traj_em_std, fmt="-o",
            color=DARK_BLUE, ecolor=GRAY, linewidth=1.4, elinewidth=0.8,
            capsize=2.5, markerfacecolor="white", markeredgecolor=DARK_BLUE)
ax.set_xscale("log")
ax.xaxis.set_major_formatter(LogFormatterMathtext())
ax.set_xlabel(r"$\lambda_{\mathrm{traj}}$")
ax.set_ylabel("Exact match")
ax.set_title("Trajectory weight vs. EM", pad=5)
ax.set_ylim(0.0, max(traj_em + traj_em_std) * 1.45)
ax.text(1.15e-5, ax.get_ylim()[1] * 0.84,
        "stability--accuracy\ntrade-off", fontsize=7.2,
        ha="center", va="center", color=GRAY)

# (c)
ax = axes[2]
clean_axis(ax)
panel_label(ax, "(c)")
ax.errorbar(lambda_dir_x, dir_drift, yerr=dir_drift_std, fmt="-s",
            color=BLACK, ecolor=GRAY, linewidth=1.8, elinewidth=0.8,
            capsize=2.5, markerfacecolor="white", markeredgecolor=BLACK)
ax.set_xticks(lambda_dir_x)
ax.set_xticklabels(lambda_dir_labels)
ax.set_xlabel(r"$\lambda_{\mathrm{dir}}$")
ax.set_ylabel("Latent drift")
ax.set_title("Directional weight vs. drift", pad=5)
ax.set_ylim(29.8, 31.8)

# (d)
ax = axes[3]
clean_axis(ax)
panel_label(ax, "(d)")
ax.errorbar(lambda_dir_x, dir_em, yerr=dir_em_std, fmt="-s",
            color=DARK_BLUE, ecolor=GRAY, linewidth=1.4, elinewidth=0.8,
            capsize=2.5, markerfacecolor="white", markeredgecolor=DARK_BLUE)
ax.set_xticks(lambda_dir_x)
ax.set_xticklabels(lambda_dir_labels)
ax.set_xlabel(r"$\lambda_{\mathrm{dir}}$")
ax.set_ylabel("Exact match")
ax.set_title("Directional weight vs. EM", pad=5)
ax.set_ylim(0.0, max(dir_em + dir_em_std) * 1.45)

fig.suptitle(
    r"Hyperparameter Sensitivity of Curvature-Based Regularization",
    fontsize=9.5,
    fontweight="bold",
    y=0.985,
)

fig.text(
    0.5, 0.025,
    r"GPT2-Medium on GSM8K. Error bars denote standard deviation over three random seeds.",
    ha="center",
    va="bottom",
    fontsize=7.5,
    color=GRAY,
)

out = os.path.join(OUT_DIR, "fig_hyperparameter_sensitivity_journal.png")
fig.savefig(out, bbox_inches="tight", dpi=600)
plt.close(fig)

print(f"Saved journal-style figure: {out}")