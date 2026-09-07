"""Script 05: NoMAD vs. standard train/val split model comparison.

Compares two LFADS models trained on the same neural data but with different
train/validation chopping schemes:
  - "Standard" model: alternating 1-window train/val blocks (valid_block=1)
  - "NoMAD" model: 10 contiguous validation blocks (valid_block=10)

Produces three figures:
  1. Model convergence — validation loss curves overlaid
  2. PCA trajectories — side-by-side 3D condition-averaged trajectories
  3. PC spectrum — explained variance by top PCs for each model

This addresses reviewer concerns about potential data leakage from the
standard chopping scheme by showing that the two models learn equivalent
representations.

Prerequisites
-------------
- Both models must be trained and their outputs merged (via merge_lfads_outputs.py).
- The ``progress.csv`` files from each best_model directory must exist.

Usage
-----
    python scripts/05_nomad_comparison.py
"""

# %% Imports
import logging
import os
import sys
import types
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.cm as colormap
import numpy as np
import numpy.core
import numpy.core.multiarray
import numpy.core.numeric
import numpy.core.numerictypes
import pandas as pd
from sklearn.decomposition import PCA

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import config, ss_analysis_config
from configs.vis_config import get_subspace_vis
from configs import paths

# ---------------------------------------------------------------------------
# Pickle compatibility shims (same as 04_preprocessing_validation.py)
# ---------------------------------------------------------------------------
sys.modules["numpy._core"] = numpy.core
sys.modules["numpy._core.multiarray"] = numpy.core.multiarray
sys.modules["numpy._core.numeric"] = numpy.core.numeric
sys.modules["numpy._core.numerictypes"] = numpy.core.numerictypes

from core.nwb_dataset import NWBDataset
from core.base_dataset import BaseDataset

_snel = types.ModuleType("snel_toolkit")
_snel_datasets = types.ModuleType("snel_toolkit.datasets")
_snel_nwb = types.ModuleType("snel_toolkit.datasets.nwb")
_snel_nwb.NWBDataset = NWBDataset
_snel_nwb.BaseDataset = BaseDataset
_snel_datasets.nwb = _snel_nwb
_snel.datasets = _snel_datasets
sys.modules["snel_toolkit"] = _snel
sys.modules["snel_toolkit.datasets"] = _snel_datasets
sys.modules["snel_toolkit.datasets.nwb"] = _snel_nwb

import dill

# %% Logger
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    stream=sys.stdout,
    format="%(asctime)s %(levelname)s %(message)s",
)


# ============================================================
# Configuration: define the two models to compare
# ============================================================

# These are the merged dataset filenames and PBT run paths for the two models.
# Adjust if your naming convention differs.

BASE_DIR = config["base_dir"]
RUN_DIR = config["run_dir"]
EXPERIMENT_NAME = config["experiment_name"]  # e.g. "wilbur20210407_wake"
BIN_SIZE = config["bin_size"]

# Derive rat name (e.g. "wilbur20210407" -> "wilbur") via the same helper
# every other pipeline stage uses, so this can't silently diverge from them.
RAT_NAME = paths.rat_name_from_experiment(EXPERIMENT_NAME)

# Standard (vb1) model
STANDARD_RUN_DATE = "250225"
STANDARD_RUN_IDX = "0"
STANDARD_MERGED = os.path.join(
    BASE_DIR, "merged_datasets",
    paths.merged_dataset_filename(RAT_NAME, STANDARD_RUN_DATE, STANDARD_RUN_IDX, valid_block=1),
)
STANDARD_PROGRESS = os.path.join(
    RUN_DIR,
    f"{RAT_NAME}_{STANDARD_RUN_IDX}",
    f"TORCH_{EXPERIMENT_NAME}_chopped_0.1xcorr_10ms",
    f"{STANDARD_RUN_DATE}_{RAT_NAME}_PBT",
    "best_model", "progress.csv",
)

# NoMAD (vb10) model
NOMAD_RUN_DATE = "260723"
NOMAD_RUN_IDX = "0"
NOMAD_MERGED = os.path.join(
    BASE_DIR, "merged_datasets",
    paths.merged_dataset_filename(RAT_NAME, NOMAD_RUN_DATE, NOMAD_RUN_IDX, valid_block=10),
)
NOMAD_PROGRESS = os.path.join(
    RUN_DIR,
    f"{RAT_NAME}_{NOMAD_RUN_IDX}",
    f"TORCH_{EXPERIMENT_NAME}_chopped_0.1xcorr_10ms_10",
    f"{NOMAD_RUN_DATE}_{RAT_NAME}_PBT",
    "best_model", "progress.csv",
)

# Output directory
SESSION_TAG = f"{EXPERIMENT_NAME}_nomad_comparison"
FIG_DIR = PROJECT_ROOT / "figures" / "nomad_comparison" / SESSION_TAG
FIG_DIR.mkdir(parents=True, exist_ok=True)

# PCA configuration (from ss_analysis_config)
PC_PADDING = ss_analysis_config.get("pc_padding", 1e-10)
MIN_POKES = ss_analysis_config.get("min_pokes_per_bout", 6)
SWITCH_THRESHOLD = ss_analysis_config.get("switch_incl_thresh", -9)


# ============================================================
# Helpers
# ============================================================
def save_fig(fig: plt.Figure, name: str) -> None:
    """Save a figure as a PDF."""
    output_path = FIG_DIR / f"{name}.pdf"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    logger.info("Saved %s", output_path.name)


class CustomScaler:
    """Column-wise standardization with optional regularization."""
    def __init__(self, epsilon: float = 0.0):
        self.mean = None
        self.std = None
        self.epsilon = epsilon

    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        self.mean = np.mean(data, axis=0)
        self.std = np.std(data, axis=0)
        return (data - self.mean) / (self.std + self.epsilon)

    def transform(self, data: np.ndarray) -> np.ndarray:
        return (data - self.mean) / (self.std + self.epsilon)


def load_merged_dataset(path: str):
    """Load a merged dataset from a pickle file."""
    logger.info("Loading merged dataset: %s", os.path.basename(path))
    with open(path, "rb") as f:
        ds = dill.load(f)
    logger.info("  data shape: %s, trial_info rows: %d",
                ds.data.shape, ds.trial_info.shape[0])
    return ds


def grab_data_for_pc_space(
    input_array: np.ndarray,
    input_indices: np.ndarray,
    trial_info: pd.DataFrame,
    conditions: tuple,
    time_before_ms: int,
    time_after_ms: int,
    align_point: str = "start_time",
) -> np.ndarray:
    """Extract condition-averaged event-aligned data.

    Returns shape (n_conditions, n_bins, n_channels).
    """
    pre_td = np.timedelta64(pd.Timedelta(time_before_ms, unit="ms"), "ns")
    post_td = np.timedelta64(pd.Timedelta(time_after_ms, unit="ms"), "ns")
    n_bins = int((time_after_ms + time_before_ms) / BIN_SIZE + 1)
    n_channels = input_array.shape[1]
    data = np.zeros((len(conditions), n_bins, n_channels), dtype=np.float64)

    for cond_idx, condition in enumerate(conditions):
        cond_trials = trial_info[
            trial_info["trial_id_before_switch"] == condition
        ]
        count = 0
        for row_idx in range(cond_trials.shape[0]):
            align_time = np.timedelta64(
                cond_trials.iloc[row_idx][align_point], "ns"
            )
            start_idx = np.searchsorted(
                input_indices, align_time - pre_td, side="left"
            )
            end_idx = np.searchsorted(
                input_indices, align_time + post_td, side="left"
            ) + 1
            data_slice = input_array[start_idx:end_idx]
            if data_slice.shape != (n_bins, n_channels):
                continue
            data[cond_idx] += data_slice
            count += 1
        if count > 0:
            data[cond_idx] /= count
        else:
            data[cond_idx] = np.nan

    return data


def prepare_dataset(ds):
    """Filter trials (same as 04 script) and return trial_info + conditions."""
    # Filter to minimum pokes per bout and switch threshold
    ti = ds.trial_info.copy()
    ti = ti[ti["pokes_before_switch"] >= MIN_POKES]
    ti = ti[ti["trial_id_before_switch"] > SWITCH_THRESHOLD]
    conditions = tuple(ti["trial_id_before_switch"].unique())
    ti = ti.reset_index(drop=True)
    return ti, conditions


# ============================================================
# Subspace definitions (same as 04 script)
# ============================================================
#
# Base definitions — PCs and camera angles are resolved dynamically
# from the per-dataset registry in configs/config.py via get_subspace_vis().
_subspace_base_defs = [
    {
        "name": "Navigation",
        "t_fit_before": 0,
        "t_fit_after": 3000,
        "t_proj_before": 0,
        "t_proj_after": 3000,
        "align": "start_time",
        "dot_bins": 0,
    },
    {
        "name": "Pre-move",
        "t_fit_before": 1000,
        "t_fit_after": 400,
        "t_proj_before": 1000,
        "t_proj_after": 1500,
        "align": "start_time",
        "dot_bins": 100,
    },
    {
        "name": "Outcome",
        "t_fit_before": 0,
        "t_fit_after": 1000,
        "t_proj_before": 0,
        "t_proj_after": 3000,
        "align": "poke_in_ts",
        "dot_bins": 0,
    },
]

subspace_defs = []
for _base in _subspace_base_defs:
    vis = get_subspace_vis(EXPERIMENT_NAME, _base["name"])
    subspace_defs.append({**_base, **vis})


# ============================================================
# FIGURE 1: Model Convergence (validation loss curves)
# ============================================================
logger.info("=" * 60)
logger.info("Figure 1: Model convergence comparison")
logger.info("=" * 60)

fig_conv, ax_conv = plt.subplots(figsize=(10, 5))

for label, csv_path, color, ls in [
    ("Standard (vb=1)", STANDARD_PROGRESS, "#2196F3", "-"),
    ("NoMAD (vb=10)", NOMAD_PROGRESS, "#E91E63", "--"),
]:
    if not os.path.exists(csv_path):
        logger.warning("Progress CSV not found: %s", csv_path)
        continue
    df = pd.read_csv(csv_path)
    ax_conv.plot(
        df["cur_epoch"].values,
        df["valid/recon_smth"].values,
        label=label,
        color=color,
        linestyle=ls,
        linewidth=1.5,
        alpha=0.85,
    )

# Auto-scale y-axis: just below actual min, capped at 0.1
y_min_actual = ax_conv.get_ylim()[0]
all_y_vals = []
for line in ax_conv.get_lines():
    all_y_vals.extend(line.get_ydata())
if all_y_vals:
    y_min_actual = min(all_y_vals)
    margin = (0.1 - y_min_actual) * 0.03  # small 3% margin below min
    ax_conv.set_ylim(bottom=y_min_actual - margin, top=0.1)

ax_conv.set_xlabel("Epoch", fontsize=12)
ax_conv.set_ylabel("Validation Reconstruction Loss\n(smoothed)", fontsize=12)
ax_conv.set_title(
    f"Model Convergence Comparison — {EXPERIMENT_NAME}\n"
    "Standard vs. NoMAD train/val split",
    fontsize=13,
)
ax_conv.legend(fontsize=11, framealpha=0.9)
ax_conv.grid(True, alpha=0.3)
ax_conv.set_xlim(left=0)
fig_conv.tight_layout()
save_fig(fig_conv, "01_convergence_comparison")
plt.close(fig_conv)


# ============================================================
# Load both merged datasets
# ============================================================
logger.info("=" * 60)
logger.info("Loading merged datasets for PCA comparison")
logger.info("=" * 60)

ds_standard = load_merged_dataset(STANDARD_MERGED)
ds_nomad = load_merged_dataset(NOMAD_MERGED)

# Prepare trial info for each
ti_standard, conditions_standard = prepare_dataset(ds_standard)
ti_nomad, conditions_nomad = prepare_dataset(ds_nomad)

# Use the intersection of conditions so comparisons are apples-to-apples
shared_conditions = tuple(sorted(
    set(conditions_standard) & set(conditions_nomad)
))
logger.info(
    "Shared conditions: %d (standard had %d, NoMAD had %d)",
    len(shared_conditions), len(conditions_standard), len(conditions_nomad),
)

# Extract smoothed LFADS rates (sigma=50) and time indices
rates_standard = ds_standard.data["lfads_rates_smooth_50"].to_numpy()
time_standard = ds_standard.data.index.to_numpy()

rates_nomad = ds_nomad.data["lfads_rates_smooth_50"].to_numpy()
time_nomad = ds_nomad.data.index.to_numpy()


# ============================================================
# FIGURE 2: PCA Trajectory Comparison (side-by-side per subspace)
# ============================================================
logger.info("=" * 60)
logger.info("Figure 2: PCA trajectory comparison")
logger.info("=" * 60)

var_exp_results = {"Standard": {}, "NoMAD": {}}

for subdef in subspace_defs:
    subspace_name = subdef["name"]
    logger.info("  Subspace: %s", subspace_name)

    pcs = subdef["pcs"]
    dot_index = subdef["dot_bins"]

    n_conds = len(shared_conditions)
    cmap_array = colormap.viridis(np.linspace(0, 1, n_conds))

    fig_traj = plt.figure(figsize=(14, 6))

    for model_idx, (model_label, rates, time_idx, trial_info) in enumerate([
        ("Standard (vb=1)", rates_standard, time_standard, ti_standard),
        ("NoMAD (vb=10)", rates_nomad, time_nomad, ti_nomad),
    ]):
        ax = fig_traj.add_subplot(1, 2, model_idx + 1, projection="3d")

        # Fit PCA on condition-averaged data
        fit_data = grab_data_for_pc_space(
            rates, time_idx, trial_info, shared_conditions,
            time_before_ms=subdef["t_fit_before"],
            time_after_ms=subdef["t_fit_after"],
            align_point=subdef["align"],
        )

        pca_input = fit_data.reshape(-1, fit_data.shape[2])
        valid_rows = ~np.isnan(pca_input).any(axis=1)
        pca_input_valid = pca_input[valid_rows]

        scaler = CustomScaler(PC_PADDING)
        scaled_input = scaler.fit_transform(pca_input_valid)

        pca = PCA(n_components=10, random_state=0)
        pca.fit(scaled_input)

        # Store variance explained
        var_exp_results[
            "Standard" if model_idx == 0 else "NoMAD"
        ][subspace_name] = pca.explained_variance_ratio_

        # Project condition-averaged trajectories
        proj_data = grab_data_for_pc_space(
            rates, time_idx, trial_info, shared_conditions,
            time_before_ms=subdef["t_proj_before"],
            time_after_ms=subdef["t_proj_after"],
            align_point=subdef["align"],
        )

        for cond_idx in range(n_conds):
            trajectory = proj_data[cond_idx]
            if np.any(np.isnan(trajectory)):
                continue

            projection = pca.transform(scaler.transform(trajectory)).T
            cond_color = cmap_array[cond_idx]

            ax.plot(
                projection[pcs[0]],
                projection[pcs[1]],
                -projection[pcs[2]],
                color=cond_color,
                linewidth=1.2,
                alpha=0.8,
            )

            if dot_index < projection.shape[1]:
                ax.scatter(
                    projection[pcs[0], dot_index],
                    projection[pcs[1], dot_index],
                    -projection[pcs[2], dot_index],
                    color=cond_color,
                    s=25,
                    edgecolor="k",
                    linewidth=0.8,
                    zorder=5,
                )

        ax.set_xlabel(f"PC{pcs[0]+1}", fontsize=9)
        ax.set_ylabel(f"PC{pcs[1]+1}", fontsize=9)
        ax.set_zlabel(f"PC{pcs[2]+1}", fontsize=9)
        ax.view_init(
            elev=subdef.get("elev", 20),
            azim=subdef.get("azim", 150),
        )
        ax.set_title(model_label, fontsize=11)
        ax.tick_params(labelsize=7)

    fig_traj.suptitle(
        f"{subspace_name} subspace — PCA trajectory comparison\n"
        f"LFADS inferred rates, {n_conds} conditions "
        f"(each panel uses its own PCA fit)",
        fontsize=12, y=1.02,
    )
    fig_traj.tight_layout()
    fig_traj.subplots_adjust(top=0.85)

    safe_name = subspace_name.lower().replace(" ", "_").replace("-", "")
    save_fig(fig_traj, f"02_{safe_name}_trajectory_comparison")
    plt.close(fig_traj)


# ============================================================
# FIGURE 3: PC Spectrum Comparison
# ============================================================
logger.info("=" * 60)
logger.info("Figure 3: PC spectrum comparison")
logger.info("=" * 60)

n_subspaces = len(subspace_defs)
fig_spec, axes = plt.subplots(
    1, n_subspaces, figsize=(5 * n_subspaces, 5), sharey=False,
)
if n_subspaces == 1:
    axes = [axes]

for ax_idx, subdef in enumerate(subspace_defs):
    subspace_name = subdef["name"]
    ax = axes[ax_idx]

    n_pcs_to_show = 10
    x = np.arange(1, n_pcs_to_show + 1)

    std_var = var_exp_results["Standard"].get(subspace_name)
    nomad_var = var_exp_results["NoMAD"].get(subspace_name)

    bar_width = 0.35

    if std_var is not None:
        ax.bar(
            x - bar_width / 2, std_var[:n_pcs_to_show] * 100,
            bar_width, label="Standard (vb=1)",
            color="#2196F3", alpha=0.8, edgecolor="white",
        )
        # Cumulative line
        ax.plot(
            x, np.cumsum(std_var[:n_pcs_to_show]) * 100,
            "o-", color="#1565C0", linewidth=1.5, markersize=4,
            label="Standard cumulative",
        )

    if nomad_var is not None:
        ax.bar(
            x + bar_width / 2, nomad_var[:n_pcs_to_show] * 100,
            bar_width, label="NoMAD (vb=10)",
            color="#E91E63", alpha=0.8, edgecolor="white",
        )
        ax.plot(
            x, np.cumsum(nomad_var[:n_pcs_to_show]) * 100,
            "s--", color="#AD1457", linewidth=1.5, markersize=4,
            label="NoMAD cumulative",
        )

    ax.set_xlabel("Principal Component", fontsize=10)
    ax.set_ylabel("Variance Explained (%)", fontsize=10)
    ax.set_title(f"{subspace_name}", fontsize=11)
    ax.set_xticks(x)
    ax.grid(True, alpha=0.3, axis="y")

    if ax_idx == 0:
        ax.legend(fontsize=8, loc="upper right", framealpha=0.9)

fig_spec.suptitle(
    f"PC Spectrum Comparison — {EXPERIMENT_NAME}\n"
    "Variance explained by top PCs: Standard vs. NoMAD",
    fontsize=13, y=1.02,
)
fig_spec.tight_layout()
fig_spec.subplots_adjust(top=0.82)
save_fig(fig_spec, "03_pc_spectrum_comparison")
plt.close(fig_spec)


# ============================================================
# Summary
# ============================================================
logger.info("=" * 60)
logger.info("All figures saved to: %s", FIG_DIR)
logger.info("Done.")
