"""ARCHIVED -- not part of the active pipeline.

Introduced alongside scripts/04_preprocessing_validation.py in the same
appeal-round commit (ad836fe). This variant hardcodes PCA subspace/camera
parameters inline instead of using the configs/vis_config.py registry that
04_preprocessing_validation.py uses; it predates that registry and appears
superseded by it. Nothing in the codebase or README imports or references
this file. Moved here (not deleted) rather than silently dropped, since it
carries Xulu's name from a prior appeal round -- please confirm before
removing outright.

Original docstring follows.
---
Script 04: Preprocessing validation plots for reviewer rebuttal.

Produces three families of figures for one session:
  1. Cross-correlation analysis — full xcorr matrix, histogram, covariance
     using original un-zeroed spikes from the companion pickle.
  2. Boundary-artifact check — continuous time series and PCA trajectory.
  3. Threshold robustness — condition-averaged PCA trajectories across
     xcorr thresholds for Navigation, Pre-move, and Outcome subspaces.

Prerequisites
-------------
- Run 00_build_xcorr_companion.py first to generate the companion pickle.
- Run 02_merge_lfads_output.py first to generate the merged dataset.

Usage
-----
python scripts/04_preprocessing_validation.py
"""

# %% Imports
import copy
import logging
import os
import pickle
import sys
from pathlib import Path
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.cm as colormap
import matplotlib.pyplot as plt
import numpy as np
import numpy.core
import numpy.core.multiarray
import numpy.core.numeric
import numpy.core.numerictypes
import pandas as pd
import scipy.signal as sig
from matplotlib.collections import LineCollection
from sklearn.decomposition import PCA

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import config, ss_analysis_config
from scripts.utils.analysis_utils import load_dataset


# %% Logger
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    stream=sys.stdout,
    format="%(asctime)s %(levelname)s %(message)s",
)


# %% Paths and constants
BIN_SIZE = config["bin_size"]
XCORR_THRESHOLD = config["xcorr_threshold"]
BASE_DIR = config["base_dir"]

SESSION_TAG = (
    f"{config['experiment_name']}_"
    f"{config['run_date']}_"
    f"{config['run_idx']}"
)

FIG_DIR = PROJECT_ROOT / "figures" / "validation_metrics" / SESSION_TAG
FIG_DIR.mkdir(parents=True, exist_ok=True)

SPIKE_SMOOTH_WIDTH = 100
RATE_SMOOTH_WIDTH = 50


# Compatibility aliases for loading NumPy 2-generated pickles under NumPy 1.x.
sys.modules["numpy._core"] = numpy.core
sys.modules["numpy._core.multiarray"] = numpy.core.multiarray
sys.modules["numpy._core.numeric"] = numpy.core.numeric
sys.modules["numpy._core.numerictypes"] = numpy.core.numerictypes


# ============================================================
# Helpers
# ============================================================
def save_fig(fig: plt.Figure, name: str) -> None:
    """Save a figure as a PDF.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    name : str
        Filename without the ``.pdf`` extension.
    """
    output_path = FIG_DIR / f"{name}.pdf"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    logger.info("Saved %s", output_path.name)


class CustomScaler:
    """Column-wise standardization with optional regularization."""

    def __init__(self, epsilon: float = 0.0) -> None:
        """Initialize the scaler.

        Parameters
        ----------
        epsilon : float, default=0.0
            Value added to each standard deviation to avoid division by zero.
        """
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        self.epsilon = epsilon

    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        """Fit the scaler and transform the data.

        Parameters
        ----------
        data : numpy.ndarray, shape (n_samples, n_features)
            Input data.

        Returns
        -------
        numpy.ndarray, shape (n_samples, n_features)
            Standardized data.
        """
        self.mean = np.mean(data, axis=0)
        self.std = np.std(data, axis=0)

        return (data - self.mean) / (self.std + self.epsilon)

    def transform(self, data: np.ndarray) -> np.ndarray:
        """Transform data using previously fitted parameters.

        Parameters
        ----------
        data : numpy.ndarray, shape (n_samples, n_features)
            Input data.

        Returns
        -------
        numpy.ndarray, shape (n_samples, n_features)
            Standardized data.

        Raises
        ------
        RuntimeError
            If the scaler has not yet been fitted.
        """
        if self.mean is None or self.std is None:
            raise RuntimeError("CustomScaler must be fitted before transform().")

        return (data - self.mean) / (self.std + self.epsilon)


def gaussian_smooth(
    spikes_2d: np.ndarray,
    gauss_width_ms: float,
    bin_size_ms: float,
) -> np.ndarray:
    """Apply Gaussian smoothing along time independently for each channel.

    Parameters
    ----------
    spikes_2d : numpy.ndarray, shape (n_time, n_channels)
        Binned spike counts.
    gauss_width_ms : float
        Gaussian standard deviation in milliseconds.
    bin_size_ms : float
        Width of each time bin in milliseconds.

    Returns
    -------
    numpy.ndarray, shape (n_time, n_channels)
        Smoothed signals. Samples at the trailing filter boundary are NaN.
    """
    gauss_bin_std = gauss_width_ms / bin_size_ms
    win_len = int(6 * gauss_bin_std)

    if win_len < 1:
        raise ValueError("Gaussian smoothing window must contain at least one bin.")

    window = sig.gaussian(win_len, gauss_bin_std, sym=True)
    window /= np.sum(window)

    output = np.zeros_like(spikes_2d, dtype=np.float64)
    shift_len = len(window) // 2

    for channel_idx in range(spikes_2d.shape[1]):
        filtered = sig.lfilter(
            window,
            1.0,
            spikes_2d[:, channel_idx].astype(np.float64),
        )

        if shift_len == 0:
            output[:, channel_idx] = filtered
        else:
            output[:, channel_idx] = np.concatenate(
                [
                    filtered[shift_len:],
                    np.full(shift_len, np.nan),
                ]
            )

    return output


# ============================================================
# Load companion pickle
# ============================================================
companion_path = (
    Path(BASE_DIR)
    / "datasets"
    / f"{config['experiment_name']}_xcorr_companion.pkl"
)

logger.info("Loading companion pickle: %s", companion_path)

with companion_path.open("rb") as file:
    companion = pickle.load(file)

orig_spikes = companion["spikes"]
xcorr_matrix = companion["xcorr_matrix"]
chan_names = companion["chan_names"]
n_neurons = int(companion["n_neurons"])
rejection_masks = companion["rejection_masks"]
rejection_names = companion["rejection_names"]
orig_time_index = companion["time_index"]
thresholds = companion["thresholds"]

logger.info(
    "Companion: %d bins × %d channels",
    orig_spikes.shape[0],
    n_neurons,
)

for threshold in thresholds:
    mask = np.asarray(rejection_masks[threshold], dtype=bool)
    n_kept = int(mask.sum())
    n_rejected = n_neurons - n_kept

    logger.info(
        "Threshold %s: %d rejected, %d kept",
        threshold,
        n_rejected,
        n_kept,
    )


# ============================================================
# Load merged dataset
# ============================================================
logger.info("Loading merged dataset...")
dataset = load_dataset()

logger.info(
    "Merged: data shape=%s, trial_info rows=%d",
    dataset.data.shape,
    len(dataset.trial_info),
)

spk_smooth_col = f"spikes_smooth_{SPIKE_SMOOTH_WIDTH}"
rate_smooth_col = f"lfads_rates_smooth_{RATE_SMOOTH_WIDTH}"

if spk_smooth_col not in dataset.data.columns.get_level_values(0):
    dataset.smooth_spk(
        gauss_width=SPIKE_SMOOTH_WIDTH,
        name=f"smooth_{SPIKE_SMOOTH_WIDTH}",
        overwrite=False,
    )

if rate_smooth_col not in dataset.data.columns.get_level_values(0):
    dataset.smooth_spk(
        signal_type="lfads_rates",
        gauss_width=RATE_SMOOTH_WIDTH,
        name=f"smooth_{RATE_SMOOTH_WIDTH}",
        overwrite=False,
    )

dataset.data[rate_smooth_col] = dataset.data[rate_smooth_col].fillna(0)


# ============================================================
# Section 1 — Cross-correlation analysis
# ============================================================
logger.info(
    "Section 1: cross-correlation analysis "
    "(original un-zeroed spikes)"
)


# %% 1a: Correlation matrix heatmap
fig, ax = plt.subplots(figsize=(8, 7))

image = ax.imshow(
    xcorr_matrix,
    cmap="RdBu_r",
    vmin=-0.3,
    vmax=0.3,
    interpolation="none",
    aspect="equal",
)

plt.colorbar(
    image,
    ax=ax,
    label="Pairwise correlation",
    shrink=0.8,
)

rejected_indices_01 = np.where(~rejection_masks[0.1])[0]

for index in rejected_indices_01:
    ax.axhline(
        index,
        color="red",
        linewidth=0.3,
        alpha=0.5,
    )
    ax.axvline(
        index,
        color="red",
        linewidth=0.3,
        alpha=0.5,
    )

n_rejected_01 = int((~np.asarray(rejection_masks[0.1])).sum())

ax.set_title(
    "Pairwise spike cross-correlation matrix\n"
    f"({n_neurons} total units, red lines = "
    f"{n_rejected_01} rejected at threshold={XCORR_THRESHOLD})",
    fontsize=11,
)
ax.set_xlabel("Unit index")
ax.set_ylabel("Unit index")

fig.tight_layout()
save_fig(fig, "01a_xcorr_matrix")
plt.close(fig)


# %% 1b: Histogram of pairwise correlations
upper_tri = xcorr_matrix[np.triu_indices(n_neurons, k=1)]

fig, ax = plt.subplots(figsize=(8, 4.5))

ax.hist(
    upper_tri,
    bins=120,
    color="steelblue",
    edgecolor="none",
    alpha=0.85,
)

threshold_colors = {
    0.1: "red",
    0.2: "orange",
    0.3: "green",
}

for threshold in thresholds:
    n_above = int(np.sum(upper_tri > threshold))
    n_rejected = int(
        (~np.asarray(rejection_masks[threshold], dtype=bool)).sum()
    )

    ax.axvline(
        threshold,
        color=threshold_colors[threshold],
        linewidth=2,
        linestyle="--",
        label=(
            f"threshold={threshold} → "
            f"{n_rejected} units removed "
            f"({n_above} pairs above)"
        ),
    )

ax.set_title(
    "Pairwise correlation distribution (all original units)",
    fontsize=12,
)
ax.set_xlabel("Correlation coefficient")
ax.set_ylabel("Count")
ax.legend(fontsize=8)

fig.tight_layout()
save_fig(fig, "01b_xcorr_histogram")
plt.close(fig)


# %% 1c: Covariance matrices
cov_all = np.cov(orig_spikes.T)
vmax = np.percentile(np.abs(cov_all), 99)

fig, axes = plt.subplots(
    1,
    len(thresholds) + 1,
    figsize=(6.5 * (len(thresholds) + 1), 6),
)

image_all = axes[0].imshow(
    cov_all,
    cmap="RdBu_r",
    vmin=-vmax,
    vmax=vmax,
    interpolation="none",
    aspect="equal",
)

axes[0].set_title(
    f"All {n_neurons} units\n"
    "(before rejection)"
)

plt.colorbar(
    image_all,
    ax=axes[0],
    shrink=0.8,
)

for axis_idx, threshold in enumerate(thresholds, start=1):
    mask = np.asarray(rejection_masks[threshold], dtype=bool)
    cov_threshold = np.cov(orig_spikes[:, mask].T)

    n_kept = int(mask.sum())
    n_rejected = n_neurons - n_kept

    image_threshold = axes[axis_idx].imshow(
        cov_threshold,
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        interpolation="none",
        aspect="equal",
    )

    axes[axis_idx].set_title(
        f"threshold={threshold}\n"
        f"{n_kept} units kept, "
        f"{n_rejected} removed"
    )

    plt.colorbar(
        image_threshold,
        ax=axes[axis_idx],
        shrink=0.8,
    )

for ax in axes:
    ax.set_xlabel("Unit index")
    ax.set_ylabel("Unit index")

fig.suptitle(
    "Spike covariance matrices across xcorr rejection thresholds",
    fontsize=13,
)

fig.tight_layout()
save_fig(fig, "01c_covariance_matrices")
plt.close(fig)


# ============================================================
# Section 2 — Boundary-artifact check
# ============================================================
logger.info("Section 2: boundary artifact check")

WINDOW_MS = 500
OVERLAP_MS = 100
STRIDE_MS = WINDOW_MS - OVERLAP_MS

time_index = dataset.data.index.to_numpy()

diffs_ms = (
    np.diff(time_index)
    .astype("timedelta64[ms]")
    .astype(float)
)

gap_threshold = 2 * BIN_SIZE
gap_indices = np.where(diffs_ms > gap_threshold)[0]

run_starts = np.concatenate(
    [
        [0],
        gap_indices + 1,
    ]
)

run_ends = np.concatenate(
    [
        gap_indices + 1,
        [len(time_index)],
    ]
)

run_lengths = run_ends - run_starts

longest_run_idx = int(np.argmax(run_lengths))
run_start = int(run_starts[longest_run_idx])
run_end = int(run_ends[longest_run_idx])

logger.info(
    "Longest contiguous run: %d bins (%.1f s)",
    run_lengths[longest_run_idx],
    run_lengths[longest_run_idx] * BIN_SIZE / 1000,
)

segment_half_bins = int(7500 / BIN_SIZE)
run_center = (run_start + run_end) // 2

segment_start = max(
    run_start,
    run_center - segment_half_bins,
)

segment_end = min(
    run_end,
    run_center + segment_half_bins,
)

segment_time = time_index[segment_start:segment_end]

segment_time_ms = (
    (segment_time - segment_time[0]).astype("float64")
    / 1e6
)

merged_spikes = (
    dataset.data["spikes"]
    .values.astype(np.float64)
)

channel_energy = np.sum(
    np.abs(merged_spikes),
    axis=0,
)

active_mask = channel_energy > 0

segment_spikes = merged_spikes[segment_start:segment_end]
segment_smooth = (
    dataset.data[spk_smooth_col]
    .values[segment_start:segment_end]
)

segment_rates_smooth = (
    dataset.data[rate_smooth_col]
    .values[segment_start:segment_end]
)

session_start_ms = (
    time_index[0]
    .astype("timedelta64[ms]")
    .astype(float)
)

segment_start_ms = (
    segment_time[0]
    .astype("timedelta64[ms]")
    .astype(float)
)

segment_end_ms = (
    segment_time[-1]
    .astype("timedelta64[ms]")
    .astype(float)
)

first_boundary = (
    STRIDE_MS
    * np.ceil(
        (segment_start_ms - session_start_ms)
        / STRIDE_MS
    )
    + session_start_ms
)

boundaries_ms_absolute = np.arange(
    first_boundary,
    segment_end_ms,
    STRIDE_MS,
)

boundaries_ms_relative = (
    boundaries_ms_absolute
    - segment_start_ms
)

segment_spikes_active = segment_spikes[:, active_mask]
segment_smooth_active = segment_smooth[:, active_mask]
segment_rates_smooth_active = segment_rates_smooth[:, active_mask]

n_active = int(active_mask.sum())

sort_order = np.argsort(
    np.argmax(segment_smooth_active, axis=0)
)

boundary_bins = [
    int(np.searchsorted(segment_time_ms, boundary))
    for boundary in boundaries_ms_relative
    if 0 < boundary < segment_time_ms[-1]
]

vmax_spikes = np.percentile(
    segment_spikes_active,
    99,
)

vmax_smooth = np.percentile(
    segment_smooth_active,
    99,
)

vmax_rate = np.percentile(
    segment_rates_smooth_active,
    99,
)

vmax_shared = max(
    vmax_smooth,
    vmax_rate,
)


# %% 2a: Heatmaps
fig, axes = plt.subplots(
    3,
    1,
    figsize=(16, 12),
    sharex=True,
)

titles = [
    f"Raw spike counts (bin={BIN_SIZE} ms)",
    f"Smoothed spikes (σ={SPIKE_SMOOTH_WIDTH} ms)",
    f"Smoothed LFADS inferred rates (σ={RATE_SMOOTH_WIDTH} ms)",
]

data_panels = [
    segment_spikes_active[:, sort_order].T,
    segment_smooth_active[:, sort_order].T,
    segment_rates_smooth_active[:, sort_order].T,
]

vmax_values = [
    vmax_spikes,
    vmax_shared,
    vmax_shared,
]

colormaps = [
    "bone_r",
    "viridis",
    "viridis",
]

n_xticks = 8

tick_indices = np.linspace(
    0,
    len(segment_time_ms) - 1,
    n_xticks,
).astype(int)

for ax, panel, title, vmax_value, cmap_name in zip(
    axes,
    data_panels,
    titles,
    vmax_values,
    colormaps,
):
    ax.pcolor(
        panel,
        cmap=cmap_name,
        vmin=0,
        vmax=vmax_value,
    )

    for boundary_bin in boundary_bins:
        ax.axvline(
            boundary_bin,
            color="red",
            linewidth=0.8,
            linestyle="--",
            alpha=0.7,
        )

    ax.set_title(
        title,
        fontsize=11,
    )

    ax.set_ylabel(
        "Neurons (sorted by peak)"
    )

    ax.set_xticks(tick_indices)
    ax.set_xticklabels(
        segment_time_ms[tick_indices].astype(int)
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes[-1].set_xlabel(
    "Time (ms, relative to segment start)"
)

fig.suptitle(
    f"Boundary artifact check — all {n_active} active units, "
    "sorted by peak activity\n"
    "Red dashed lines = chop boundaries",
    fontsize=13,
)

plt.subplots_adjust(hspace=0.4)
fig.tight_layout()

save_fig(fig, "02a_boundary_timeseries")
plt.close(fig)


# %% 2b: Two-dimensional PCA trajectory
pca_2d = PCA(n_components=2)
scaler_2d = CustomScaler(1e-10)

rates_scaled = scaler_2d.fit_transform(
    segment_rates_smooth_active
)

rates_pc = pca_2d.fit_transform(
    rates_scaled
)

boundary_bin_indices = np.array(
    [
        int(
            np.searchsorted(
                segment_time_ms,
                boundary,
            )
        )
        for boundary in boundaries_ms_relative
        if 0 < boundary < segment_time_ms[-1]
    ],
    dtype=int,
)

fig, ax = plt.subplots(figsize=(8, 6))

points = rates_pc[:, :2].reshape(-1, 1, 2)

segments = np.concatenate(
    [
        points[:-1],
        points[1:],
    ],
    axis=1,
)

line_collection = LineCollection(
    segments,
    cmap="viridis",
    alpha=0.8,
    linewidth=0.8,
)

line_collection.set_array(
    segment_time_ms[:-1]
)

ax.add_collection(line_collection)

plt.colorbar(
    line_collection,
    ax=ax,
    label="Time (ms)",
)

ax.autoscale()

ax.scatter(
    rates_pc[boundary_bin_indices, 0],
    rates_pc[boundary_bin_indices, 1],
    c="red",
    s=40,
    zorder=5,
    marker="x",
    linewidths=1.5,
    label="Chop boundaries",
)

ax.set_xlabel("PC 1")
ax.set_ylabel("PC 2")

ax.set_title(
    "LFADS rate trajectory — chop boundaries highlighted\n"
    "(no jumps = no stitching artifacts)"
)

ax.legend()

fig.tight_layout()
save_fig(fig, "02b_boundary_pca_trajectory")
plt.close(fig)


# ============================================================
# Section 3 — Threshold robustness across PCA subspaces
# ============================================================
logger.info(
    "Section 3: threshold robustness across PCA subspaces"
)

minimum_pokes = ss_analysis_config["min_pokes_per_bout"]
switch_threshold = ss_analysis_config["switch_incl_thresh"]
pc_padding = ss_analysis_config["pc_padding"]

dataset.trial_info = dataset.trial_info.dropna(
    subset=["trial_id_before_switch"]
)

dataset.trial_info = dataset.trial_info[
    dataset.trial_info["pokes_before_switch"]
    >= minimum_pokes
]

dataset.trial_info = dataset.trial_info[
    dataset.trial_info["trial_id_before_switch"]
    > switch_threshold
]

pre_switch_conditions = tuple(
    dataset.trial_info[
        "trial_id_before_switch"
    ].unique()
)

dataset.trial_info = (
    dataset.trial_info
    .reset_index(drop=True)
)


def grab_data_for_pc_space(
    input_array: np.ndarray,
    input_indices: np.ndarray,
    time_before_ms: int,
    time_after_ms: int,
    align_point: str = "start_time",
    conditions: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Extract condition-averaged event-aligned data.

    Parameters
    ----------
    input_array : numpy.ndarray, shape (n_time, n_channels)
        Continuous signal array.
    input_indices : numpy.ndarray, shape (n_time,)
        Timestamp corresponding to each row of ``input_array``.
    time_before_ms : int
        Time before the alignment point in milliseconds.
    time_after_ms : int
        Time after the alignment point in milliseconds.
    align_point : str, default="start_time"
        Column in ``dataset.trial_info`` containing alignment timestamps.
    conditions : sequence of float, optional
        Values of ``trial_id_before_switch`` to average separately.

    Returns
    -------
    numpy.ndarray, shape (n_conditions, n_bins, n_channels)
        Condition-averaged event-aligned signals.
    """
    if conditions is None:
        conditions = pre_switch_conditions

    if time_before_ms % BIN_SIZE != 0:
        raise ValueError(
            "time_before_ms must be divisible by BIN_SIZE."
        )

    if time_after_ms % BIN_SIZE != 0:
        raise ValueError(
            "time_after_ms must be divisible by BIN_SIZE."
        )

    trial_info = dataset.trial_info

    pre_timedelta = np.timedelta64(
        pd.Timedelta(time_before_ms, unit="ms"),
        "ns",
    )

    post_timedelta = np.timedelta64(
        pd.Timedelta(time_after_ms, unit="ms"),
        "ns",
    )

    n_bins = int(
        (time_after_ms + time_before_ms)
        / BIN_SIZE
        + 1
    )

    n_channels = input_array.shape[1]

    data = np.zeros(
        (
            len(conditions),
            n_bins,
            n_channels,
        ),
        dtype=np.float64,
    )

    for condition_idx, condition in enumerate(conditions):
        condition_trials = trial_info[
            trial_info["trial_id_before_switch"]
            == condition
        ]

        count = 0

        for row_idx in range(condition_trials.shape[0]):
            alignment_time = np.timedelta64(
                condition_trials.iloc[row_idx][align_point],
                "ns",
            )

            start_idx = np.searchsorted(
                input_indices,
                alignment_time - pre_timedelta,
                side="left",
            )

            end_idx = (
                np.searchsorted(
                    input_indices,
                    alignment_time + post_timedelta,
                    side="left",
                )
                + 1
            )

            data_slice = input_array[start_idx:end_idx]

            if data_slice.shape != (n_bins, n_channels):
                continue

            data[condition_idx] += data_slice
            count += 1

        if count > 0:
            data[condition_idx] /= count
        else:
            data[condition_idx] = np.nan

    return data


# %% Build smoothed spike arrays at each threshold
logger.info(
    "Building smoothed spike arrays at each threshold..."
)

orig_smooth = gaussian_smooth(
    orig_spikes,
    SPIKE_SMOOTH_WIDTH,
    BIN_SIZE,
)

merged_time = dataset.data.index.to_numpy()

signal_variants = {}

for threshold in thresholds:
    mask = np.asarray(
        rejection_masks[threshold],
        dtype=bool,
    )

    signal_array = orig_smooth.copy()
    signal_array[:, ~mask] = 0.0

    minimum_length = min(
        signal_array.shape[0],
        len(merged_time),
    )

    variant_key = (
        f"smooth_spk_thresh_{threshold}"
    )

    signal_variants[variant_key] = (
        signal_array[:minimum_length]
    )

minimum_length = min(
    orig_smooth.shape[0],
    len(merged_time),
)

signal_variants["smooth_spk_no_reject"] = (
    orig_smooth[:minimum_length]
)

lfads_rates = (
    dataset.data["lfads_rates"]
    .to_numpy()
)

signal_variants["lfads_rates"] = lfads_rates

logger.info(
    "Signal variants: %s",
    list(signal_variants.keys()),
)


# %% Define PCA subspaces
subspace_defs = [
    {
        "name": "Navigation",
        "t_fit_before": 0,
        "t_fit_after": 3000,
        "t_proj_before": 0,
        "t_proj_after": 3000,
        "align": "start_time",
        "pcs": [0, 1, 3],
        "dot_bins": 0,
        "elev": 90,
        "azim": 67.52,
    },
    {
        "name": "Pre-move",
        "t_fit_before": 1000,
        "t_fit_after": 400,
        "t_proj_before": 1000,
        "t_proj_after": 1500,
        "align": "start_time",
        "pcs": [0, 1, 3],
        "dot_bins": 100,
        "elev": 20,
        "azim": 150,
    },
    {
        "name": "Outcome",
        "t_fit_before": 0,
        "t_fit_after": 1000,
        "t_proj_before": 0,
        "t_proj_after": 3000,
        "align": "poke_in_ts",
        "pcs": [0, 1, 3],
        "dot_bins": 0,
        "elev": 20,
        "azim": 150,
    },
]


# Dynamic counts used throughout the PCA-comparison figures.
n_kept_by_threshold = {
    threshold: int(
        np.asarray(
            rejection_masks[threshold],
            dtype=bool,
        ).sum()
    )
    for threshold in thresholds
}

n_rejected_by_threshold = {
    threshold: n_neurons - n_kept
    for threshold, n_kept
    in n_kept_by_threshold.items()
}

retained_fraction_by_threshold = {
    threshold: n_kept / n_neurons
    for threshold, n_kept
    in n_kept_by_threshold.items()
}


# %% Generate comparison plots
var_exp_results = {}

for subspace_definition in subspace_defs:
    subspace_name = subspace_definition["name"]

    logger.info(
        "Subspace: %s",
        subspace_name,
    )

    var_exp_results[subspace_name] = {}

    n_conditions = len(pre_switch_conditions)

    color_map_array = colormap.viridis(
        np.linspace(
            0,
            1,
            n_conditions,
        )
    )

    n_variants = len(signal_variants)

    fig = plt.figure(
        figsize=(6 * n_variants, 6)
    )

    variant_labels = {
        "smooth_spk_no_reject": (
            "Smoothed spikes\n"
            f"(No rejection, {n_neurons} units)"
        ),
        "smooth_spk_thresh_0.1": (
            "Smoothed spikes\n"
            f"(xcorr ≤ 0.1, "
            f"{n_kept_by_threshold[0.1]} units)"
        ),
        "smooth_spk_thresh_0.2": (
            "Smoothed spikes\n"
            f"(xcorr ≤ 0.2, "
            f"{n_kept_by_threshold[0.2]} units)"
        ),
        "smooth_spk_thresh_0.3": (
            "Smoothed spikes\n"
            f"(xcorr ≤ 0.3, "
            f"{n_kept_by_threshold[0.3]} units)"
        ),
        "lfads_rates": (
            "LFADS inferred rates\n"
            f"(trained at xcorr ≤ 0.1, "
            f"{n_kept_by_threshold[0.1]} units)"
        ),
    }

    pcs = subspace_definition["pcs"]
    dot_index = subspace_definition["dot_bins"]

    for variant_idx, (
        variant_key,
        variant_array,
    ) in enumerate(
        signal_variants.items()
    ):
        ax = fig.add_subplot(
            1,
            n_variants,
            variant_idx + 1,
            projection="3d",
        )

        fit_data = grab_data_for_pc_space(
            variant_array,
            merged_time[: variant_array.shape[0]],
            time_before_ms=(
                subspace_definition[
                    "t_fit_before"
                ]
            ),
            time_after_ms=(
                subspace_definition[
                    "t_fit_after"
                ]
            ),
            align_point=(
                subspace_definition["align"]
            ),
        )

        pca_input = fit_data.reshape(
            -1,
            fit_data.shape[2],
        )

        valid_rows = ~np.isnan(
            pca_input
        ).any(axis=1)

        pca_input_valid = (
            pca_input[valid_rows]
        )

        scaler = CustomScaler(pc_padding)

        scaled_input = scaler.fit_transform(
            pca_input_valid
        )

        pca = PCA(n_components=10)
        pca.fit(scaled_input)

        var_exp_results[
            subspace_name
        ][variant_key] = (
            pca.explained_variance_ratio_
        )

        projection_data = (
            grab_data_for_pc_space(
                variant_array,
                merged_time[
                    : variant_array.shape[0]
                ],
                time_before_ms=(
                    subspace_definition[
                        "t_proj_before"
                    ]
                ),
                time_after_ms=(
                    subspace_definition[
                        "t_proj_after"
                    ]
                ),
                align_point=(
                    subspace_definition[
                        "align"
                    ]
                ),
            )
        )

        for condition_idx, _ in enumerate(
            pre_switch_conditions
        ):
            trajectory = projection_data[
                condition_idx
            ]

            if np.any(np.isnan(trajectory)):
                continue

            projection = pca.transform(
                scaler.transform(trajectory)
            ).T

            condition_color = (
                color_map_array[
                    condition_idx
                ]
            )

            ax.plot(
                projection[pcs[0]],
                projection[pcs[1]],
                -projection[pcs[2]],
                color=condition_color,
                linewidth=1.2,
                alpha=0.8,
            )

            if dot_index < projection.shape[1]:
                ax.scatter(
                    projection[
                        pcs[0],
                        dot_index,
                    ],
                    projection[
                        pcs[1],
                        dot_index,
                    ],
                    -projection[
                        pcs[2],
                        dot_index,
                    ],
                    color=condition_color,
                    s=25,
                    edgecolor="k",
                    linewidth=0.8,
                    zorder=5,
                )

        ax.set_xlabel(
            f"PC{pcs[0] + 1}",
            fontsize=9,
        )

        ax.set_ylabel(
            f"PC{pcs[1] + 1}",
            fontsize=9,
        )

        ax.set_zlabel(
            f"PC{pcs[2] + 1}",
            fontsize=9,
        )

        ax.view_init(
            elev=subspace_definition.get(
                "elev",
                20,
            ),
            azim=subspace_definition.get(
                "azim",
                150,
            ),
        )

        ax.set_title(
            variant_labels.get(
                variant_key,
                variant_key,
            ),
            fontsize=10,
        )

        ax.tick_params(labelsize=7)

    n_rejected_01 = (
        n_rejected_by_threshold[0.1]
    )
    n_rejected_02 = (
        n_rejected_by_threshold[0.2]
    )
    n_rejected_03 = (
        n_rejected_by_threshold[0.3]
    )

    fig.suptitle(
        f"{subspace_name} subspace — "
        "threshold robustness comparison\n"
        f"(Units rejected: {n_rejected_01} at 0.1, "
        f"{n_rejected_02} at 0.2, "
        f"{n_rejected_03} at 0.3 out of "
        f"{n_neurons} total; each panel uses its own PCA)",
        fontsize=12,
        y=1.05,
    )

    fig.tight_layout()
    fig.subplots_adjust(top=0.85)

    safe_name = (
        subspace_name.lower()
        .replace(" ", "_")
        .replace("-", "")
    )

    save_fig(
        fig,
        f"03_{safe_name}_threshold_comparison",
    )

    plt.close(fig)


# %% Variance explained and full-space PC retention
full_pc_retention_results = {}

for subspace_definition in subspace_defs:
    subspace_name = (
        subspace_definition["name"]
    )

    full_pc_retention_results[
        subspace_name
    ] = {}

    full_variant_array = (
        signal_variants[
            "smooth_spk_no_reject"
        ]
    )

    fit_data_full = grab_data_for_pc_space(
        full_variant_array,
        merged_time[
            : full_variant_array.shape[0]
        ],
        time_before_ms=(
            subspace_definition[
                "t_fit_before"
            ]
        ),
        time_after_ms=(
            subspace_definition[
                "t_fit_after"
            ]
        ),
        align_point=(
            subspace_definition["align"]
        ),
    )

    pca_input_full = fit_data_full.reshape(
        -1,
        fit_data_full.shape[2],
    )

    valid_full = ~np.isnan(
        pca_input_full
    ).any(axis=1)

    pca_input_full_valid = (
        pca_input_full[valid_full]
    )

    scaler_full = CustomScaler(
        pc_padding
    )

    scaled_full = (
        scaler_full.fit_transform(
            pca_input_full_valid
        )
    )

    pca_full = PCA(n_components=10)
    pca_full.fit(scaled_full)

    projection_full = (
        pca_full.transform(scaled_full)
    )

    variance_full_pcs = np.var(
        projection_full,
        axis=0,
    )

    for variant_key, variant_array in (
        signal_variants.items()
    ):
        if variant_key == "lfads_rates":
            continue

        fit_data_variant = (
            grab_data_for_pc_space(
                variant_array,
                merged_time[
                    : variant_array.shape[0]
                ],
                time_before_ms=(
                    subspace_definition[
                        "t_fit_before"
                    ]
                ),
                time_after_ms=(
                    subspace_definition[
                        "t_fit_after"
                    ]
                ),
                align_point=(
                    subspace_definition[
                        "align"
                    ]
                ),
            )
        )

        pca_input_variant = (
            fit_data_variant.reshape(
                -1,
                fit_data_variant.shape[2],
            )
        )

        valid_variant = ~np.isnan(
            pca_input_variant
        ).any(axis=1)

        pca_input_variant_valid = (
            pca_input_variant[
                valid_variant
            ]
        )

        scaled_variant = (
            pca_input_variant_valid
            - scaler_full.mean
        ) / (
            scaler_full.std
            + pc_padding
        )

        projection_variant = (
            pca_full.transform(
                scaled_variant
            )
        )

        variance_variant_pcs = np.var(
            projection_variant,
            axis=0,
        )

        full_pc_retention_results[
            subspace_name
        ][variant_key] = (
            variance_variant_pcs
            / variance_full_pcs
        )


# %% Plot variance-explained comparison
fig, axes = plt.subplots(
    len(subspace_defs),
    3,
    figsize=(
        17,
        4 * len(subspace_defs),
    ),
)

if len(subspace_defs) == 1:
    axes = np.array([axes])

color_dict = {
    "smooth_spk_no_reject": "#1f77b4",
    "smooth_spk_thresh_0.3": "#2ca02c",
    "smooth_spk_thresh_0.2": "#ff7f0e",
    "smooth_spk_thresh_0.1": "#d62728",
    "lfads_rates": "#9467bd",
}

label_clean_dict = {
    "smooth_spk_no_reject": (
        f"No Rejection ({n_neurons} units)"
    ),
    "smooth_spk_thresh_0.3": (
        f"xcorr ≤ 0.3 "
        f"({n_kept_by_threshold[0.3]} units)"
    ),
    "smooth_spk_thresh_0.2": (
        f"xcorr ≤ 0.2 "
        f"({n_kept_by_threshold[0.2]} units)"
    ),
    "smooth_spk_thresh_0.1": (
        f"xcorr ≤ 0.1 "
        f"({n_kept_by_threshold[0.1]} units)"
    ),
    "lfads_rates": (
        "LFADS Rates "
        f"(xcorr ≤ 0.1, "
        f"{n_kept_by_threshold[0.1]} units)"
    ),
}

retention_legend_handles = None

for row_idx, subspace_definition in enumerate(
    subspace_defs
):
    subspace_name = (
        subspace_definition["name"]
    )

    ax_individual = axes[row_idx, 0]
    ax_cumulative = axes[row_idx, 1]
    ax_retention = axes[row_idx, 2]

    pc_axis = np.arange(1, 11)

    for variant_key, explained_ratios in (
        var_exp_results[
            subspace_name
        ].items()
    ):
        color = color_dict.get(
            variant_key,
            "black",
        )

        label = label_clean_dict.get(
            variant_key,
            variant_key,
        )

        ax_individual.plot(
            pc_axis,
            explained_ratios * 100,
            "o-",
            color=color,
            label=label,
            linewidth=1.5,
            markersize=4,
        )

        ax_cumulative.plot(
            pc_axis,
            np.cumsum(
                explained_ratios
            )
            * 100,
            "s-",
            color=color,
            label=label,
            linewidth=1.5,
            markersize=4,
        )

    for variant_key, ratios in (
        full_pc_retention_results[
            subspace_name
        ].items()
    ):
        color = color_dict.get(
            variant_key,
            "black",
        )

        ax_retention.plot(
            pc_axis,
            ratios,
            "^-",
            color=color,
            linewidth=1.5,
            markersize=4,
        )

    ax_individual.set_title(
        f"{subspace_name}: "
        "Individual PC Var Explained",
        fontsize=10,
    )

    ax_individual.set_xlabel(
        "PC Index"
    )

    ax_individual.set_ylabel(
        "Variance Explained (%)"
    )

    ax_individual.set_xticks(
        pc_axis
    )

    ax_individual.grid(
        True,
        linestyle="--",
        alpha=0.5,
    )

    ax_cumulative.set_title(
        f"{subspace_name}: "
        "Cumulative Var Explained",
        fontsize=10,
    )

    ax_cumulative.set_xlabel(
        "PC Index"
    )

    ax_cumulative.set_ylabel(
        "Cumulative Variance (%)"
    )

    ax_cumulative.set_xticks(
        pc_axis
    )

    ax_cumulative.grid(
        True,
        linestyle="--",
        alpha=0.5,
    )

    ax_retention.set_title(
        f"{subspace_name}: "
        "Variance Retention Ratio "
        "(vs. Full Space PCs)",
        fontsize=10,
    )

    ax_retention.set_xlabel(
        "Full Space PC Index"
    )

    ax_retention.set_ylabel(
        "Variance Ratio (Subset / Full)"
    )

    ax_retention.set_xticks(
        pc_axis
    )

    ax_retention.set_ylim(
        0.45,
        1.05,
    )

    retention_handles = []

    no_rejection_handle = (
        ax_retention.axhline(
            1.0,
            color=color_dict[
                "smooth_spk_no_reject"
            ],
            linestyle=":",
            alpha=0.7,
            label=(
                "No Rejection "
                f"({n_neurons}/{n_neurons} "
                "= 100%)"
            ),
        )
    )

    retention_handles.append(
        no_rejection_handle
    )

    for threshold in (
        0.3,
        0.2,
        0.1,
    ):
        n_kept = (
            n_kept_by_threshold[
                threshold
            ]
        )

        retained_fraction = (
            retained_fraction_by_threshold[
                threshold
            ]
        )

        variant_key = (
            f"smooth_spk_thresh_"
            f"{threshold}"
        )

        line_handle = (
            ax_retention.axhline(
                retained_fraction,
                color=color_dict[
                    variant_key
                ],
                linestyle=":",
                alpha=0.7,
                label=(
                    f"xcorr ≤ {threshold} "
                    f"({n_kept}/{n_neurons} "
                    f"= {retained_fraction:.1%})"
                ),
            )
        )

        retention_handles.append(
            line_handle
        )

    if row_idx == 0:
        retention_legend_handles = (
            retention_handles
        )

    ax_retention.grid(
        True,
        linestyle="--",
        alpha=0.5,
    )

axes[0, 0].legend(
    fontsize=8,
    loc="best",
)

if retention_legend_handles is not None:
    axes[0, 2].legend(
        handles=retention_legend_handles,
        fontsize=7,
        loc="lower right",
        title=(
            "Dotted = Kept Channel Fraction "
            r"($N_{\mathrm{kept}}/"
            r"N_{\mathrm{total}}$)"
        ),
    )

fig.suptitle(
    "Eigenspectra & Full-Space PC Variance Retention "
    "across Rejection Thresholds",
    fontsize=12,
    y=1.02,
)

fig.tight_layout()

save_fig(
    fig,
    "03b_variance_explained_comparison",
)

plt.close(fig)


# ============================================================
# Section 4 — Rejection curve and correlated-pair rasters
# ============================================================
logger.info(
    "Section 4: rejection curve and raster plots"
)


# %% 4a: Threshold versus rejection curve
fine_thresholds = np.linspace(
    0.01,
    0.5,
    50,
)

rejection_counts = []

for threshold in fine_thresholds:
    pair_corr_tmp = copy.deepcopy(
        companion["pair_xcorr"]
    )

    pair_corr_tmp.sort(
        key=lambda item: item[1],
        reverse=False,
    )

    drop_set = set()

    while pair_corr_tmp:
        pair, correlation = (
            pair_corr_tmp.pop(-1)
        )

        if correlation <= threshold:
            break

        channel_1_count = sum(
            1
            for candidate_pair
            in pair_corr_tmp
            if (
                pair[0]
                in candidate_pair[0]
                and candidate_pair[1]
                > threshold
            )
        )

        channel_2_count = sum(
            1
            for candidate_pair
            in pair_corr_tmp
            if (
                pair[1]
                in candidate_pair[0]
                and candidate_pair[1]
                > threshold
            )
        )

        if channel_1_count > channel_2_count:
            channel_to_drop = pair[0]
        elif channel_1_count < channel_2_count:
            channel_to_drop = pair[1]
        else:
            channel_to_drop = pair[0]

        drop_set.add(channel_to_drop)

        pair_corr_tmp = [
            candidate_pair
            for candidate_pair
            in pair_corr_tmp
            if channel_to_drop
            not in candidate_pair[0]
        ]

    rejection_counts.append(
        len(drop_set)
    )

fig, ax = plt.subplots(
    figsize=(6, 4)
)

ax.plot(
    fine_thresholds,
    rejection_counts,
    color="k",
    linewidth=2,
)

threshold_index_01 = int(
    np.argmin(
        np.abs(
            fine_thresholds - 0.1
        )
    )
)

ax.axvline(
    0.1,
    color="red",
    linestyle="--",
    label=(
        "0.1 threshold "
        f"({rejection_counts[threshold_index_01]} dropped)"
    ),
)

ax.set_xlabel(
    "Cross-correlation Threshold"
)

ax.set_ylabel(
    "Number of Units Rejected"
)

ax.set_title(
    "Unit Rejection vs. Threshold "
    f"(Total units: {n_neurons})"
)

ax.legend()

fig.tight_layout()
save_fig(fig, "04a_rejection_curve")
plt.close(fig)


# %% 4b: Raster plots for highly correlated pairs
def pair_activity(
    unit_1: int,
    unit_2: int,
) -> float:
    """Calculate mean combined spike count for a pair.

    Parameters
    ----------
    unit_1 : int
        First unit index.
    unit_2 : int
        Second unit index.

    Returns
    -------
    float
        Mean combined spikes per bin.
    """
    return float(
        (
            orig_spikes[:, unit_1].sum()
            + orig_spikes[:, unit_2].sum()
        )
        / orig_spikes.shape[0]
    )


above_01 = [
    pair_entry
    for pair_entry in companion["pair_xcorr"]
    if (
        pair_entry[1] > 0.1
        and pair_activity(
            pair_entry[0][0],
            pair_entry[0][1],
        )
        > 0.05
    )
]

above_01_sorted = sorted(
    above_01,
    key=lambda item: item[1],
)

just_above_01_pairs = (
    above_01_sorted[:5]
)

active_pair_entries = [
    pair_entry
    for pair_entry in companion["pair_xcorr"]
    if pair_activity(
        pair_entry[0][0],
        pair_entry[0][1],
    )
    > 0.05
]

highest_pairs = sorted(
    active_pair_entries,
    key=lambda item: item[1],
    reverse=True,
)[:5]

example_pairs = (
    just_above_01_pairs
    + highest_pairs
)

window_bins = int(
    3000 / BIN_SIZE
)

time_axis_seconds = (
    np.arange(window_bins)
    * (BIN_SIZE / 1000.0)
)

fig, axes = plt.subplots(
    len(example_pairs),
    1,
    figsize=(
        10,
        1.5 * len(example_pairs),
    ),
    sharex=True,
)

if len(example_pairs) == 1:
    axes = [axes]

for ax, (
    (unit_1, unit_2),
    correlation,
) in zip(
    axes,
    example_pairs,
):
    combined_spikes = (
        orig_spikes[:, unit_1]
        + orig_spikes[:, unit_2]
    )

    smoothed_activity = np.convolve(
        combined_spikes,
        np.ones(window_bins),
        mode="valid",
    )

    best_start = int(
        np.argmax(smoothed_activity)
    )

    segment_end_idx = (
        best_start + window_bins
    )

    spikes_1 = orig_spikes[
        best_start:segment_end_idx,
        unit_1,
    ]

    spikes_2 = orig_spikes[
        best_start:segment_end_idx,
        unit_2,
    ]

    vmax = max(
        np.percentile(spikes_1, 99),
        np.percentile(spikes_2, 99),
    )

    if vmax <= 0:
        vmax = 1

    ax.imshow(
        spikes_2[np.newaxis, :],
        aspect="auto",
        cmap="viridis",
        vmin=0,
        vmax=vmax,
        extent=[
            time_axis_seconds[0],
            time_axis_seconds[-1],
            0,
            0.4,
        ],
        origin="lower",
    )

    image = ax.imshow(
        spikes_1[np.newaxis, :],
        aspect="auto",
        cmap="viridis",
        vmin=0,
        vmax=vmax,
        extent=[
            time_axis_seconds[0],
            time_axis_seconds[-1],
            0.6,
            1.0,
        ],
        origin="lower",
    )

    ax.set_ylim(0, 1.0)

    ax.set_yticks(
        [0.2, 0.8]
    )

    ax.set_yticklabels(
        [
            f"Unit {unit_2}",
            f"Unit {unit_1}",
        ]
    )

    ax.set_title(
        f"Pair ({unit_1}, {unit_2}) — "
        f"Correlation: {correlation:.3f}",
        fontsize=10,
        pad=3,
    )

    plt.colorbar(
        image,
        ax=ax,
        label="Spikes / Bin",
        pad=0.02,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

axes[-1].set_xlabel("Time (s)")

fig.suptitle(
    "Spike Trains for 10 Unit Pairs "
    "(5 Near 0.1 Correlation, 5 Highest Correlation)",
    y=1.01,
)

fig.tight_layout()
save_fig(fig, "04b_correlated_rasters")
plt.close(fig)


# ============================================================
# Section 5 — Single-trial and condition-averaged validation
# ============================================================
logger.info(
    "Section 5: single-trial and condition-averaged "
    "signal validation"
)

mean_rates = (
    dataset.data["spikes"]
    .values.mean(axis=0)
)

neuron_order = np.argsort(
    mean_rates
)[::-1]


def extract_trial_data(
    signal_name: str,
    align_col: str,
    time_before_ms: int,
    time_after_ms: int,
    trial_mask: Optional[pd.Series] = None,
) -> tuple:
    """Extract event-aligned data for individual trials.

    Parameters
    ----------
    signal_name : str
        Signal group in ``dataset.data``.
    align_col : str
        Alignment timestamp column in ``dataset.trial_info``.
    time_before_ms : int
        Time before the alignment point in milliseconds.
    time_after_ms : int
        Time after the alignment point in milliseconds.
    trial_mask : pandas.Series, optional
        Boolean mask selecting trials.

    Returns
    -------
    trials_data : numpy.ndarray, shape
        (n_trials, n_bins, n_channels)
        Extracted event-aligned signals.
    valid_trials : list of int
        Trial dataframe indices for successfully extracted trials.
    """
    if trial_mask is None:
        trial_dataframe = (
            dataset.trial_info
        )
    else:
        trial_dataframe = (
            dataset.trial_info[
                trial_mask
            ]
        )

    if signal_name == "spikes_smooth_100":
        available_signal_names = (
            dataset.data.columns
            .get_level_values(0)
        )

        if (
            "spikes_smooth_100"
            in available_signal_names
        ):
            signal_values = (
                dataset.data[
                    "spikes_smooth_100"
                ].values
            )
        else:
            signal_values = orig_smooth
    else:
        signal_values = (
            dataset.data[
                signal_name
            ].values
        )

    pre_timedelta = np.timedelta64(
        pd.Timedelta(
            time_before_ms,
            unit="ms",
        ),
        "ns",
    )

    post_timedelta = np.timedelta64(
        pd.Timedelta(
            time_after_ms,
            unit="ms",
        ),
        "ns",
    )

    n_bins = int(
        (
            time_before_ms
            + time_after_ms
        )
        / BIN_SIZE
        + 1
    )

    trials_data = []
    valid_trials = []

    for trial_idx, row in (
        trial_dataframe.iterrows()
    ):
        alignment_time = np.timedelta64(
            row[align_col],
            "ns",
        )

        start_idx = np.searchsorted(
            merged_time,
            alignment_time - pre_timedelta,
            side="left",
        )

        end_idx = (
            np.searchsorted(
                merged_time,
                alignment_time
                + post_timedelta,
                side="left",
            )
            + 1
        )

        signal_slice = signal_values[
            start_idx:end_idx
        ]

        if signal_slice.shape[0] != n_bins:
            continue

        trials_data.append(
            signal_slice[:, neuron_order]
        )

        valid_trials.append(
            trial_idx
        )

    return (
        np.asarray(trials_data),
        valid_trials,
    )


alignments = [
    {
        "name": (
            "Poke-In Alignment "
            "(-500 ms to +1500 ms)"
        ),
        "col": "poke_in_ts",
        "before": 500,
        "after": 1500,
        "mask": None,
        "file_prefix": "05a_poke_in",
    },
    {
        "name": (
            "Reward Administration "
            "(-500 ms to +2500 ms)"
        ),
        "col": "poke_in_ts",
        "before": 500,
        "after": 2500,
        "mask": (
            dataset.trial_info["Reward"]
            == 1
        ),
        "file_prefix": "05b_reward",
    },
]

signal_types = [
    (
        "spikes",
        "Raw Binned Spikes (10 ms)",
        "bone_r",
        0,
        1,
    ),
    (
        "spikes_smooth_100",
        "Gaussian Smoothed Spikes (100 ms)",
        "viridis",
        None,
        None,
    ),
    (
        "lfads_rates",
        "LFADS Inferred Rates (raw)",
        "viridis",
        None,
        None,
    ),
    (
        "lfads_rates_smooth_50",
        "LFADS Inferred Rates (50 ms smooth)",
        "viridis",
        None,
        None,
    ),
]

for alignment in alignments:
    logger.info(
        "Generating pcolor validation for %s...",
        alignment["name"],
    )

    _, valid_trial_indices = (
        extract_trial_data(
            "spikes",
            alignment["col"],
            alignment["before"],
            alignment["after"],
            alignment["mask"],
        )
    )

    if len(valid_trial_indices) >= 3:
        sample_trial_indices = [
            valid_trial_indices[
                len(valid_trial_indices) // 4
            ],
            valid_trial_indices[
                len(valid_trial_indices) // 2
            ],
            valid_trial_indices[
                3
                * len(valid_trial_indices)
                // 4
            ],
        ]
    else:
        sample_trial_indices = (
            valid_trial_indices[:3]
        )

    for trial_plot_idx, trial_idx in enumerate(
        sample_trial_indices
    ):
        fig, axes = plt.subplots(
            len(signal_types),
            1,
            figsize=(
                10,
                2.5 * len(signal_types),
            ),
            sharex=True,
        )

        time_axis = np.linspace(
            -alignment["before"],
            alignment["after"],
            int(
                (
                    alignment["before"]
                    + alignment["after"]
                )
                / BIN_SIZE
                + 1
            ),
        )

        trial_selection_mask = (
            dataset.trial_info.index
            == trial_idx
        )

        for ax, (
            signal_key,
            signal_title,
            cmap_name,
            vmin,
            vmax,
        ) in zip(
            axes,
            signal_types,
        ):
            trial_data, _ = (
                extract_trial_data(
                    signal_key,
                    alignment["col"],
                    alignment["before"],
                    alignment["after"],
                    trial_selection_mask,
                )
            )

            if len(trial_data) == 0:
                continue

            matrix = trial_data[0].T

            if vmax is None:
                vmax_value = (
                    np.percentile(
                        matrix,
                        99,
                    )
                    or 1
                )
            else:
                vmax_value = vmax

            if vmin is None:
                vmin_value = 0
            else:
                vmin_value = vmin

            image = ax.imshow(
                matrix,
                aspect="auto",
                cmap=cmap_name,
                origin="lower",
                extent=[
                    time_axis[0],
                    time_axis[-1],
                    0,
                    matrix.shape[0],
                ],
                vmin=vmin_value,
                vmax=vmax_value,
            )

            ax.set_ylabel(
                "Neuron (sorted)"
            )

            ax.set_title(
                f"{signal_title} — "
                f"Trial #{trial_idx}",
                fontsize=10,
            )

            plt.colorbar(
                image,
                ax=ax,
                label="Rate / Count",
            )

        axes[-1].set_xlabel(
            "Time relative to event (ms)"
        )

        fig.suptitle(
            "Single-Trial Signal Comparison — "
            f"{alignment['name']} "
            f"(Trial #{trial_idx})",
            y=1.01,
            fontsize=12,
        )

        fig.tight_layout()

        save_fig(
            fig,
            (
                f"{alignment['file_prefix']}_"
                f"singletrial_"
                f"{trial_plot_idx + 1}"
            ),
        )

        plt.close(fig)

    fig, axes = plt.subplots(
        len(signal_types),
        1,
        figsize=(
            10,
            2.5 * len(signal_types),
        ),
        sharex=True,
    )

    time_axis = np.linspace(
        -alignment["before"],
        alignment["after"],
        int(
            (
                alignment["before"]
                + alignment["after"]
            )
            / BIN_SIZE
            + 1
        ),
    )

    for ax, (
        signal_key,
        signal_title,
        cmap_name,
        vmin,
        vmax,
    ) in zip(
        axes,
        signal_types,
    ):
        trial_data, _ = (
            extract_trial_data(
                signal_key,
                alignment["col"],
                alignment["before"],
                alignment["after"],
                alignment["mask"],
            )
        )

        if len(trial_data) == 0:
            continue

        average_matrix = np.mean(
            trial_data,
            axis=0,
        ).T

        if vmax is None:
            vmax_value = (
                np.percentile(
                    average_matrix,
                    99,
                )
                or 1
            )
        else:
            vmax_value = vmax

        if vmin is None:
            vmin_value = 0
        else:
            vmin_value = vmin

        image = ax.imshow(
            average_matrix,
            aspect="auto",
            cmap=cmap_name,
            origin="lower",
            extent=[
                time_axis[0],
                time_axis[-1],
                0,
                average_matrix.shape[0],
            ],
            vmin=vmin_value,
            vmax=vmax_value,
        )

        ax.set_ylabel(
            "Neuron (sorted)"
        )

        ax.set_title(
            f"{signal_title} "
            f"(Trial Average, N={len(trial_data)})",
            fontsize=10,
        )

        plt.colorbar(
            image,
            ax=ax,
            label="Mean Rate / Count",
        )

    axes[-1].set_xlabel(
        "Time relative to event (ms)"
    )

    fig.suptitle(
        "Trial-Averaged Signal Comparison — "
        f"{alignment['name']}",
        y=1.01,
        fontsize=12,
    )

    fig.tight_layout()

    save_fig(
        fig,
        f"{alignment['file_prefix']}_trial_avg",
    )

    plt.close(fig)


# ============================================================
# Summary
# ============================================================
logger.info(
    "All figures saved to: %s",
    FIG_DIR,
)

logger.info("Done.")