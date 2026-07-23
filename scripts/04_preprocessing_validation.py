"""Script 04: Preprocessing validation plots for reviewer rebuttal.

Produces three families of figures for one session:
  1. Cross-correlation analysis — full xcorr matrix, histogram, covariance
     (using ORIGINAL un-zeroed spikes from the companion pkl)
  2. Boundary-artifact check — continuous time-series + PCA trajectory
  3. Threshold robustness — condition-averaged PCA trajectories across
     xcorr thresholds for Navigation, Pre-move, and Outcome subspaces

Prerequisites:
  - Run 00_build_xcorr_companion.py first to generate the companion pkl
  - Run 02_merge_lfads_output.py first to generate the merged dataset

Usage:
    python scripts/04_preprocessing_validation.py
    (or run interactively with # %% cell markers)
"""

# %% Imports
import sys, os, copy, logging, pickle
import numpy as np
import pandas as pd
import dill
import scipy.signal as sig
from pathlib import Path
from sklearn.decomposition import PCA
from tqdm import tqdm
from mpl_toolkits.mplot3d import Axes3D

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as colormap
import matplotlib.gridspec as gridspec

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import config, ss_analysis_config
from scripts.utils.analysis_utils import load_dataset

# %% Logger
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                    format="%(asctime)s %(levelname)s %(message)s")

# %% Paths & constants
BIN_SIZE = config["bin_size"]
XCORR_THRESHOLD = config["xcorr_threshold"]
base_dir = config["base_dir"]
_session_tag = f"{config['experiment_name']}_{config['run_date']}_{config['run_idx']}"
FIG_DIR = os.path.join(PROJECT_ROOT, "figures", "validation_metrics", _session_tag)
os.makedirs(FIG_DIR, exist_ok=True)

SPIKE_SMOOTH_WIDTH = 100
RATE_SMOOTH_WIDTH = 50

# Helper: save figure as PDF
def save_fig(fig, name):
    fig.savefig(os.path.join(FIG_DIR, f"{name}.pdf"), dpi=300, bbox_inches="tight")
    logger.info(f"Saved {name}.pdf")


# %% Load companion pkl (original un-zeroed spikes + xcorr data)
companion_path = os.path.join(
    base_dir, "datasets",
    f"{config['experiment_name']}_xcorr_companion.pkl",
)
logger.info(f"Loading companion pkl: {companion_path}")
with open(companion_path, "rb") as f:
    companion = pickle.load(f)

orig_spikes = companion["spikes"]           # (T, N) — ALL original channels
xcorr_matrix = companion["xcorr_matrix"]    # (N, N)
chan_names = companion["chan_names"]
n_neurons = companion["n_neurons"]
rejection_masks = companion["rejection_masks"]  # {thresh: bool[N], True=keep}
rejection_names = companion["rejection_names"]  # {thresh: [names]}
orig_time_index = companion["time_index"]       # timedelta64[ns]
thresholds = companion["thresholds"]

logger.info(f"Companion: {orig_spikes.shape[0]} bins × {n_neurons} channels")
for t in thresholds:
    n_rej = len(rejection_names[t])
    logger.info(f"  threshold {t}: {n_rej} rejected, {n_neurons - n_rej} kept")

# %% Load merged dataset
logger.info("Loading merged dataset...")
dataset = load_dataset()
logger.info(f"Merged: data shape={dataset.data.shape}, "
            f"trial_info rows={len(dataset.trial_info)}")

# Ensure smoothed columns exist
spk_smooth_col = f"spikes_smooth_{SPIKE_SMOOTH_WIDTH}"
rate_smooth_col = f"lfads_rates_smooth_{RATE_SMOOTH_WIDTH}"
if spk_smooth_col not in dataset.data.columns.get_level_values(0):
    dataset.smooth_spk(gauss_width=SPIKE_SMOOTH_WIDTH,
                       name=f"smooth_{SPIKE_SMOOTH_WIDTH}", overwrite=False)
if rate_smooth_col not in dataset.data.columns.get_level_values(0):
    dataset.smooth_spk(signal_type="lfads_rates", gauss_width=RATE_SMOOTH_WIDTH,
                       name=f"smooth_{RATE_SMOOTH_WIDTH}", overwrite=False)
    dataset.data[rate_smooth_col] = dataset.data[rate_smooth_col].fillna(0)


# ============================================================
# Helper: custom scaler (from 03)
# ============================================================
class CustomScaler:
    def __init__(self, epsilon=0):
        self.mean = self.std = None
        self.epsilon = epsilon
    def fit_transform(self, data):
        self.mean = np.mean(data, axis=0)
        self.std = np.std(data, axis=0)
        return (data - self.mean) / (self.std + self.epsilon)
    def transform(self, data):
        return (data - self.mean) / (self.std + self.epsilon)


# ============================================================
# SECTION 1 — Cross-correlation analysis (ALL original units)
# ============================================================
# %% 1a: Correlation matrix heatmap
logger.info("Section 1: cross-correlation analysis (original un-zeroed spikes)")

fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(xcorr_matrix, cmap="RdBu_r", vmin=-0.3, vmax=0.3,
               interpolation="none", aspect="equal")
plt.colorbar(im, ax=ax, label="Pairwise correlation", shrink=0.8)

# Mark rejected channels on the axes
rejected_ixs_01 = np.where(~rejection_masks[0.1])[0]
for ix in rejected_ixs_01:
    ax.axhline(ix, color="red", lw=0.3, alpha=0.5)
    ax.axvline(ix, color="red", lw=0.3, alpha=0.5)

n_rej_01 = len(rejection_names[0.1])
ax.set_title(f"Pairwise spike cross-correlation matrix\n"
             f"({n_neurons} total units, red lines = {n_rej_01} rejected "
             f"at threshold={XCORR_THRESHOLD})", fontsize=11)
ax.set_xlabel("Unit index")
ax.set_ylabel("Unit index")
fig.tight_layout()
save_fig(fig, "01a_xcorr_matrix")
plt.close(fig)

# %% 1b: Histogram of pairwise correlations
upper_tri = xcorr_matrix[np.triu_indices(n_neurons, k=1)]

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.hist(upper_tri, bins=120, color="steelblue", edgecolor="none", alpha=0.85)

colors_thresh = {0.1: "red", 0.2: "orange", 0.3: "green"}
for thresh in thresholds:
    n_above = int(np.sum(upper_tri > thresh))
    n_rej = len(rejection_names[thresh])
    ax.axvline(thresh, color=colors_thresh[thresh], lw=2, ls="--",
               label=f"threshold={thresh} → {n_rej} units removed ({n_above} pairs above)")

ax.set_title("Pairwise correlation distribution (all original units)", fontsize=12)
ax.set_xlabel("Correlation coefficient")
ax.set_ylabel("Count")
ax.legend(fontsize=8)
fig.tight_layout()
save_fig(fig, "01b_xcorr_histogram")
plt.close(fig)

# %% 1c: Covariance matrices — all units and each threshold
cov_all = np.cov(orig_spikes.T)
vmax = np.percentile(np.abs(cov_all), 99)

fig, axes = plt.subplots(1, 4, figsize=(26, 6))

im0 = axes[0].imshow(cov_all, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                      interpolation="none", aspect="equal")
axes[0].set_title(f"All {n_neurons} units\n(before rejection)")
plt.colorbar(im0, ax=axes[0], shrink=0.8)

for ax_i, thresh in enumerate(thresholds):
    mask = rejection_masks[thresh]
    cov_t = np.cov(orig_spikes[:, mask].T)
    n_kept = int(mask.sum())
    im = axes[ax_i + 1].imshow(cov_t, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                                interpolation="none", aspect="equal")
    axes[ax_i + 1].set_title(f"threshold={thresh}\n"
                              f"{n_kept} units kept, "
                              f"{len(rejection_names[thresh])} removed")
    plt.colorbar(im, ax=axes[ax_i + 1], shrink=0.8)

for ax in axes:
    ax.set_xlabel("Unit index")
    ax.set_ylabel("Unit index")
fig.suptitle("Spike covariance matrices across xcorr rejection thresholds",
             fontsize=13)
fig.tight_layout()
save_fig(fig, "01c_covariance_matrices")
plt.close(fig)


# ============================================================
# SECTION 2 — Boundary artifact check
# ============================================================
# %% 2: Extract continuous segment and mark chop boundaries
logger.info("Section 2: boundary artifact check")

WINDOW_MS = 500
OVERLAP_MS = 100
STRIDE_MS = WINDOW_MS - OVERLAP_MS  # 400 ms

time_index = dataset.data.index.to_numpy()

# Find contiguous runs (gaps > 2*BIN_SIZE indicate discontinuities)
diffs_ms = np.diff(time_index).astype("timedelta64[ms]").astype(float)
gap_thresh = 2 * BIN_SIZE
gap_ixs = np.where(diffs_ms > gap_thresh)[0]
run_starts = np.concatenate([[0], gap_ixs + 1])
run_ends = np.concatenate([gap_ixs + 1, [len(time_index)]])
run_lengths = run_ends - run_starts

longest_run = np.argmax(run_lengths)
run_s, run_e = run_starts[longest_run], run_ends[longest_run]
logger.info(f"Longest contiguous run: {run_lengths[longest_run]} bins "
            f"({run_lengths[longest_run] * BIN_SIZE / 1000:.1f}s)")

# Pick ~15s segment from center
SEG_HALF_BINS = int(7500 / BIN_SIZE)
run_center = (run_s + run_e) // 2
seg_s = max(run_s, run_center - SEG_HALF_BINS)
seg_e = min(run_e, run_center + SEG_HALF_BINS)

seg_time = time_index[seg_s:seg_e]
seg_t_ms = (seg_time - seg_time[0]).astype("float64") / 1e6

# Identify which channels are active in the merged dataset
merged_spikes = dataset.data["spikes"].values.astype(np.float64)
chan_energy = np.sum(np.abs(merged_spikes), axis=0)
active_mask = chan_energy > 0

seg_spikes = merged_spikes[seg_s:seg_e]
seg_smooth = dataset.data[spk_smooth_col].values[seg_s:seg_e]

# Chop boundary times within segment
session_start_ms = time_index[0].astype("timedelta64[ms]").astype(float)
seg_start_ms = seg_time[0].astype("timedelta64[ms]").astype(float)
seg_end_ms = seg_time[-1].astype("timedelta64[ms]").astype(float)

first_boundary = STRIDE_MS * np.ceil((seg_start_ms - session_start_ms) / STRIDE_MS) + session_start_ms
boundaries_ms_abs = np.arange(first_boundary, seg_end_ms, STRIDE_MS)
boundaries_ms_rel = boundaries_ms_abs - seg_start_ms

# Segment data for all active channels
seg_spikes_active = seg_spikes[:, active_mask]       # (T, N_active)
seg_smooth_active = seg_smooth[:, active_mask]
seg_rates_smooth = dataset.data[rate_smooth_col].values[seg_s:seg_e]
seg_rates_smooth_active = seg_rates_smooth[:, active_mask]

n_active = int(active_mask.sum())

# Sort all neurons by peak activity time (same as Step 6)
sort_order = np.argsort(np.argmax(seg_smooth_active, axis=0))

# Compute chop boundary bin positions
boundary_bins = [int(np.searchsorted(seg_t_ms, b))
                 for b in boundaries_ms_rel if 0 < b < seg_t_ms[-1]]

vmax_spk = np.percentile(seg_spikes_active, 99)
vmax_smooth = np.percentile(seg_smooth_active, 99)
vmax_rate = np.percentile(seg_rates_smooth_active, 99)
vmax_shared = max(vmax_smooth, vmax_rate)

# %% 2a: Pcolor heatmaps — all neurons, sorted by peak activity
fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)

titles = [
    f"Raw spike counts (bin={BIN_SIZE} ms)",
    f"Smoothed spikes (σ={SPIKE_SMOOTH_WIDTH} ms)",
    f"Smoothed LFADS inferred rates (σ={RATE_SMOOTH_WIDTH} ms)",
]
data_panels = [
    seg_spikes_active[:, sort_order].T,
    seg_smooth_active[:, sort_order].T,
    seg_rates_smooth_active[:, sort_order].T,
]
vmaxs = [vmax_spk, vmax_shared, vmax_shared]
cmaps = ["bone_r", "viridis", "viridis"]

# x-tick labels in ms
n_xticks = 8
tick_ixs = np.linspace(0, len(seg_t_ms) - 1, n_xticks).astype(int)

for i, (ax, panel, title, vmax_i, cmap_i) in enumerate(
        zip(axes, data_panels, titles, vmaxs, cmaps)):
    ax.pcolor(panel, cmap=cmap_i, vmin=0, vmax=vmax_i)
    for bb in boundary_bins:
        ax.axvline(bb, color="red", lw=0.8, ls="--", alpha=0.7)
    ax.set_title(title, fontsize=11)
    ax.set_ylabel("Neurons (sorted by peak)")
    ax.set_xticks(tick_ixs)
    ax.set_xticklabels(seg_t_ms[tick_ixs].astype(int))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes[-1].set_xlabel("Time (ms, relative to segment start)")
fig.suptitle(
    f"Boundary artifact check — all {n_active} active units, sorted by peak activity\n"
    "Red dashed lines = chop boundaries",
    fontsize=13)
plt.subplots_adjust(hspace=0.4)
fig.tight_layout()
save_fig(fig, "02a_boundary_timeseries")
plt.close(fig)

# %% 2b: 2D PCA trajectory (line) with boundary points highlighted
# Use smoothed LFADS rates for cleaner trajectory
pca_2d = PCA(n_components=2)
scaler_2d = CustomScaler(1e-10)
rates_scaled = scaler_2d.fit_transform(seg_rates_smooth_active)
rates_pc = pca_2d.fit_transform(rates_scaled)

boundary_bin_ixs = np.array([
    int(np.searchsorted(seg_t_ms, b))
    for b in boundaries_ms_rel if 0 < b < seg_t_ms[-1]
])

fig, ax = plt.subplots(figsize=(8, 6))

# Draw trajectory as colored line segments (color = time)
from matplotlib.collections import LineCollection
points = rates_pc[:, :2].reshape(-1, 1, 2)
segs = np.concatenate([points[:-1], points[1:]], axis=1)
lc = LineCollection(segs, cmap="viridis", alpha=0.8, linewidth=0.8)
lc.set_array(seg_t_ms[:-1])
ax.add_collection(lc)
plt.colorbar(lc, ax=ax, label="Time (ms)")
ax.autoscale()

# Mark boundary bins with red x
ax.scatter(rates_pc[boundary_bin_ixs, 0], rates_pc[boundary_bin_ixs, 1],
           c="red", s=40, zorder=5, marker="x", linewidths=1.5,
           label="Chop boundaries")

ax.set_xlabel("PC 1")
ax.set_ylabel("PC 2")
ax.set_title("LFADS rate trajectory — chop boundaries highlighted\n"
             "(no jumps = no stitching artifacts)")
ax.legend()
fig.tight_layout()
save_fig(fig, "02b_boundary_pca_trajectory")
plt.close(fig)


# ============================================================
# SECTION 3 — Threshold robustness across PCA subspaces
# ============================================================
# %% 3: Setup
logger.info("Section 3: threshold robustness across PCA subspaces")

# Trial info filtering (same as 03)
MIN_POKES = ss_analysis_config["min_pokes_per_bout"]
SWITCH_THRESH = ss_analysis_config["switch_incl_thresh"]
PC_PAD = ss_analysis_config["pc_padding"]

dataset.trial_info = dataset.trial_info.dropna(subset=["trial_id_before_switch"])
dataset.trial_info = dataset.trial_info[
    dataset.trial_info["pokes_before_switch"] >= MIN_POKES
]
dataset.trial_info = dataset.trial_info[
    dataset.trial_info.trial_id_before_switch > SWITCH_THRESH
]
pre_switch_conditions = tuple(dataset.trial_info.trial_id_before_switch.unique())
dataset.trial_info = dataset.trial_info.reset_index(drop=True)


# %% Condition-averaged data extraction (from 03)
def grab_data_for_PC_space(input_array, input_indices, time_before_ms,
                           time_after_ms, align_point="start_time",
                           conditions=None):
    if conditions is None:
        conditions = pre_switch_conditions

    assert time_before_ms % BIN_SIZE == 0
    assert time_after_ms % BIN_SIZE == 0

    trial_info = dataset.trial_info
    pre_td = np.timedelta64(pd.Timedelta(time_before_ms, unit="ms"), "ns")
    post_td = np.timedelta64(pd.Timedelta(time_after_ms, unit="ms"), "ns")

    num_bins = int((time_after_ms + time_before_ms) / BIN_SIZE + 1)
    num_channels = input_array.shape[1]
    data = np.zeros((len(conditions), num_bins, num_channels))

    for ci, cond in enumerate(conditions):
        ct = trial_info[trial_info.trial_id_before_switch == cond]
        count = 0
        for i in range(ct.shape[0]):
            at = np.timedelta64(ct.iloc[i][align_point], "ns")
            si = np.searchsorted(input_indices, at - pre_td, side="left")
            ei = np.searchsorted(input_indices, at + post_td, side="left") + 1
            sl = input_array[si:ei]
            try:
                data[ci] += sl
                count += 1
            except ValueError:
                continue
        if count > 0:
            data[ci] /= count

    return data


# %% Build smoothed spike arrays at each threshold from original spikes
# We smooth the original un-zeroed spikes, then mask channels per threshold
logger.info("Building smoothed spike arrays at each threshold...")

def gaussian_smooth(spikes_2d, gauss_width_ms, bin_size_ms):
    """Apply the same Gaussian smoothing as BaseDataset.smooth_spk."""
    gauss_bin_std = gauss_width_ms / bin_size_ms
    win_len = int(6 * gauss_bin_std)
    window = sig.gaussian(win_len, gauss_bin_std, sym=True)
    window /= np.sum(window)
    out = np.zeros_like(spikes_2d, dtype=np.float64)
    shift_len = len(window) // 2
    for ch in range(spikes_2d.shape[1]):
        y = sig.lfilter(window, 1.0, spikes_2d[:, ch].astype(np.float64))
        out[:, ch] = np.concatenate([y[shift_len:], np.full(shift_len, np.nan)])
    return out

# Smooth the original (un-zeroed) spikes once
orig_smooth = gaussian_smooth(orig_spikes, SPIKE_SMOOTH_WIDTH, BIN_SIZE)

# Align time indices between companion and merged dataset
# The companion has the same wake-filtered time index as the merged dataset
merged_time = dataset.data.index.to_numpy()

# Build signal arrays for each threshold variant
# Each is (T_merged, N) — aligned to the merged dataset's time index
signal_variants = {}

for thresh in thresholds:
    mask = rejection_masks[thresh]  # True = keep
    # Start from the original smoothed spikes, zero out rejected channels
    arr = orig_smooth.copy()
    arr[:, ~mask] = 0.0
    # Trim/align to merged dataset length (handle any minor mismatch)
    min_len = min(arr.shape[0], len(merged_time))
    signal_variants[f"smooth_spk_thresh_{thresh}"] = arr[:min_len]

# Include no-rejection variant
min_len = min(orig_smooth.shape[0], len(merged_time))
signal_variants["smooth_spk_no_reject"] = orig_smooth[:min_len]

# Also include LFADS rates from merged dataset (only exists at threshold=0.1)
lfads_rates = dataset.data["lfads_rates"].to_numpy()
signal_variants["lfads_rates"] = lfads_rates

logger.info(f"Signal variants: {list(signal_variants.keys())}")


# %% Define PCA subspaces
# %% Define PCA subspaces matching state_space_analysis.py exactly
subspace_defs = [
    {
        "name": "Navigation",
        "t_fit_before": 0, "t_fit_after": 3000,
        "t_proj_before": 0, "t_proj_after": 3000,
        "align": "start_time",
        "pcs": [0, 1, 3],
        "dot_bins": 0,
        "elev": 90, "azim": 67.52,
    },
    {
        "name": "Pre-move",
        "t_fit_before": 1000, "t_fit_after": 400,
        "t_proj_before": 1000, "t_proj_after": 1500,
        "align": "start_time",
        "pcs": [0, 1, 3],
        "dot_bins": 100,  # 1000ms into trajectory = t=0
        "elev": 20, "azim": 150,
    },
    {
        "name": "Outcome",
        "t_fit_before": 0, "t_fit_after": 1000,
        "t_proj_before": 0, "t_proj_after": 3000,
        "align": "poke_in_ts",
        "pcs": [0, 1, 3],
        "dot_bins": 0,
        "elev": 20, "azim": 150,
    },
]


# %% Generate comparison plots and variance explained plots for each subspace
var_exp_results = {}  # ss_name -> {var_key: array of variance explained}

for ss_def in subspace_defs:
    ss_name = ss_def["name"]
    logger.info(f"  Subspace: {ss_name}")
    var_exp_results[ss_name] = {}

    # Build color map for conditions
    n_conds = len(pre_switch_conditions)
    cmap_arr = colormap.viridis(np.linspace(0, 1, n_conds))

    # Create figure: one 3D subplot per signal variant
    n_variants = len(signal_variants)
    fig = plt.figure(figsize=(6 * n_variants, 6))

    variant_labels = {
        "smooth_spk_no_reject": f"Smoothed spikes\n(No rejection, {n_neurons} units)",
        "smooth_spk_thresh_0.1": f"Smoothed spikes\n(xcorr ≤ 0.1, {n_neurons - len(rejection_names[0.1])} units)",
        "smooth_spk_thresh_0.2": f"Smoothed spikes\n(xcorr ≤ 0.2, {n_neurons - len(rejection_names[0.2])} units)",
        "smooth_spk_thresh_0.3": f"Smoothed spikes\n(xcorr ≤ 0.3, {n_neurons - len(rejection_names[0.3])} units)",
        "lfads_rates": "LFADS inferred rates\n(trained at xcorr ≤ 0.1)",
    }

    pcs = ss_def["pcs"]
    dot_idx = ss_def["dot_bins"]

    for vi, (var_key, var_arr) in enumerate(signal_variants.items()):
        ax = fig.add_subplot(1, n_variants, vi + 1, projection="3d")

        # 1. Fit PCA on fitting window data
        fit_data = grab_data_for_PC_space(
            var_arr, merged_time[:var_arr.shape[0]],
            time_before_ms=ss_def["t_fit_before"],
            time_after_ms=ss_def["t_fit_after"],
            align_point=ss_def["align"],
        )
        pca_input = fit_data.reshape(-1, fit_data.shape[2])
        valid = ~np.isnan(pca_input).any(axis=1)
        pca_input_v = pca_input[valid]
        scaler_v = CustomScaler(PC_PAD)
        scaled_v = scaler_v.fit_transform(pca_input_v)
        pca_v = PCA(n_components=10)
        pca_v.fit(scaled_v)

        # Store variance explained ratio (top 10 PCs)
        var_exp_results[ss_name][var_key] = pca_v.explained_variance_ratio_

        # 2. Extract trajectory data to project
        proj_data = grab_data_for_PC_space(
            var_arr, merged_time[:var_arr.shape[0]],
            time_before_ms=ss_def["t_proj_before"],
            time_after_ms=ss_def["t_proj_after"],
            align_point=ss_def["align"],
        )

        for ci, cond in enumerate(pre_switch_conditions):
            traj = proj_data[ci]
            if np.any(np.isnan(traj)):
                continue
            proj = pca_v.transform(scaler_v.transform(traj)).T
            col = cmap_arr[ci]
            
            # Plot projected PCs (PC1, PC2, PC4 via pcs=[0, 1, 3])
            # Match state_space_analysis Z-axis negation: -1 * projected[pcs[2]]
            ax.plot(proj[pcs[0]], proj[pcs[1]], -1 * proj[pcs[2]], color=col, lw=1.2, alpha=0.8)
            
            if dot_idx < proj.shape[1]:
                ax.scatter(proj[pcs[0], dot_idx], proj[pcs[1], dot_idx], -1 * proj[pcs[2], dot_idx],
                           color=col, s=25, edgecolor="k", linewidth=0.8, zorder=5)

        ax.set_xlabel(f"PC{pcs[0]+1}", fontsize=9)
        ax.set_ylabel(f"PC{pcs[1]+1}", fontsize=9)
        ax.set_zlabel(f"PC{pcs[2]+1}", fontsize=9)
        ax.view_init(elev=ss_def.get("elev", 20), azim=ss_def.get("azim", 150))
        ax.set_title(variant_labels.get(var_key, var_key), fontsize=10)
        ax.tick_params(labelsize=7)

    n_rej_01 = len(rejection_names[0.1])
    n_rej_02 = len(rejection_names[0.2])
    n_rej_03 = len(rejection_names[0.3])
    fig.suptitle(
        f"{ss_name} subspace — threshold robustness comparison\n"
        f"(Units rejected: {n_rej_01} at 0.1, {n_rej_02} at 0.2, "
        f"{n_rej_03} at 0.3 out of {n_neurons} total; each panel uses its own PCA)",
        fontsize=12, y=1.05)
    fig.tight_layout()
    fig.subplots_adjust(top=0.85)
    safe_name = ss_name.lower().replace(" ", "_").replace("-", "")
    save_fig(fig, f"03_{safe_name}_threshold_comparison")
    plt.close(fig)

# %% Variance Explained & Full-Space PC Retention Ratio Plots across Subspaces
full_pc_retention_results = {}  # ss_name -> {var_key: array of retention ratios}

for ss_def in subspace_defs:
    ss_name = ss_def["name"]
    full_pc_retention_results[ss_name] = {}
    
    # 1. Fit PCA on Full Data (No Rejection, 397 units)
    full_var_arr = signal_variants["smooth_spk_no_reject"]
    fit_data_full = grab_data_for_PC_space(
        full_var_arr, merged_time[:full_var_arr.shape[0]],
        time_before_ms=ss_def["t_fit_before"],
        time_after_ms=ss_def["t_fit_after"],
        align_point=ss_def["align"],
    )
    pca_input_full = fit_data_full.reshape(-1, fit_data_full.shape[2])
    valid_full = ~np.isnan(pca_input_full).any(axis=1)
    pca_input_full_v = pca_input_full[valid_full]
    
    scaler_full = CustomScaler(PC_PAD)
    scaled_full = scaler_full.fit_transform(pca_input_full_v)
    pca_full = PCA(n_components=10)
    pca_full.fit(scaled_full)
    
    proj_full = pca_full.transform(scaled_full)
    var_full_pcs = np.var(proj_full, axis=0)
    
    # 2. For each variant, project into Full Data PCA space and compute variance ratio
    for vk, var_arr in signal_variants.items():
        if vk == "lfads_rates":
            continue  # LFADS rates have different latent/channel dimensions
            
        fit_data_v = grab_data_for_PC_space(
            var_arr, merged_time[:var_arr.shape[0]],
            time_before_ms=ss_def["t_fit_before"],
            time_after_ms=ss_def["t_fit_after"],
            align_point=ss_def["align"],
        )
        pca_input_v = fit_data_v.reshape(-1, fit_data_v.shape[2])
        valid_v = ~np.isnan(pca_input_v).any(axis=1)
        pca_input_v_valid = pca_input_v[valid_v]
        
        # Scale using full dataset mean & std
        scaled_v = (pca_input_v_valid - scaler_full.mean) / (scaler_full.std + PC_PAD)
        proj_v = pca_full.transform(scaled_v)
        var_v_pcs = np.var(proj_v, axis=0)
        
        full_pc_retention_results[ss_name][vk] = var_v_pcs / var_full_pcs

# Plot 3-column comparison
fig, axes = plt.subplots(len(subspace_defs), 3, figsize=(17, 4 * len(subspace_defs)))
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
    "smooth_spk_no_reject": "No Rejection (397 units)",
    "smooth_spk_thresh_0.3": "xcorr ≤ 0.3 (385 units)",
    "smooth_spk_thresh_0.2": "xcorr ≤ 0.2 (375 units)",
    "smooth_spk_thresh_0.1": "xcorr ≤ 0.1 (314 units)",
    "lfads_rates": "LFADS Rates (xcorr ≤ 0.1)",
}

for row_i, ss_def in enumerate(subspace_defs):
    ss_name = ss_def["name"]
    ax_indiv = axes[row_i, 0]
    ax_cum = axes[row_i, 1]
    ax_ratio = axes[row_i, 2]
    
    pc_axis = np.arange(1, 11)
    
    # Column 1 & 2: Independent PCA Eigenspectra
    for vk, ev_ratios in var_exp_results[ss_name].items():
        c = color_dict.get(vk, "black")
        lbl = label_clean_dict.get(vk, vk)
        ax_indiv.plot(pc_axis, ev_ratios * 100, "o-", color=c, label=lbl, lw=1.5, ms=4)
        ax_cum.plot(pc_axis, np.cumsum(ev_ratios) * 100, "s-", color=c, label=lbl, lw=1.5, ms=4)
        
    # Column 3: Full Space PC Variance Retention Ratio (omit solid handles from legend)
    for vk, ratios in full_pc_retention_results[ss_name].items():
        c = color_dict.get(vk, "black")
        ax_ratio.plot(pc_axis, ratios, "^-", color=c, lw=1.5, ms=4)

    ax_indiv.set_title(f"{ss_name}: Individual PC Var Explained", fontsize=10)
    ax_indiv.set_xlabel("PC Index")
    ax_indiv.set_ylabel("Variance Explained (%)")
    ax_indiv.set_xticks(pc_axis)
    ax_indiv.grid(True, linestyle="--", alpha=0.5)
    
    ax_cum.set_title(f"{ss_name}: Cumulative Var Explained", fontsize=10)
    ax_cum.set_xlabel("PC Index")
    ax_cum.set_ylabel("Cumulative Variance (%)")
    ax_cum.set_xticks(pc_axis)
    ax_cum.grid(True, linestyle="--", alpha=0.5)

    ax_ratio.set_title(f"{ss_name}: Variance Retention Ratio (vs. Full Space PCs)", fontsize=10)
    ax_ratio.set_xlabel("Full Space PC Index")
    ax_ratio.set_ylabel("Variance Ratio (Subset / Full)")
    ax_ratio.set_xticks(pc_axis)
    ax_ratio.set_ylim(0.45, 1.05)
    
    # Baseline expected channel retention fractions
    l1 = ax_ratio.axhline(1.0, color="#1f77b4", linestyle=":", alpha=0.7, label="No Rejection (397/397 = 100%)")
    l2 = ax_ratio.axhline(385/397, color="#2ca02c", linestyle=":", alpha=0.7, label="xcorr ≤ 0.3 (385/397 = 97.0%)")
    l3 = ax_ratio.axhline(375/397, color="#ff7f0e", linestyle=":", alpha=0.7, label="xcorr ≤ 0.2 (375/397 = 94.5%)")
    l4 = ax_ratio.axhline(314/397, color="#d62728", linestyle=":", alpha=0.7, label="xcorr ≤ 0.1 (314/397 = 79.1%)")
    
    ax_ratio.grid(True, linestyle="--", alpha=0.5)

axes[0, 0].legend(fontsize=8, loc="best")
axes[0, 2].legend(handles=[l1, l2, l3, l4], fontsize=7, loc="lower right", title="Dotted = Kept Channel Fraction ($N_{kept}/N_{total}$)")
fig.suptitle("Eigenspectra & Full-Space PC Variance Retention across Rejection Thresholds", fontsize=12, y=1.02)
fig.tight_layout()
save_fig(fig, "03b_variance_explained_comparison")
plt.close(fig)


# ============================================================
# SECTION 4 — Rejection curve & Raster plots for highly correlated pairs
# ============================================================
# %% 4a: Threshold vs Rejection Curve
logger.info("Section 4: Rejection curve and raster plots")

# Compute rejection counts for fine-grained thresholds
fine_thresholds = np.linspace(0.01, 0.5, 50)
rejection_counts = []

for t in fine_thresholds:

    pair_corr_tmp = copy.deepcopy(companion["pair_xcorr"])
    pair_corr_tmp.sort(key=lambda x: x[1], reverse=False)
    drop_set = set()
    while pair_corr_tmp:
        pair, corr = pair_corr_tmp.pop(-1)
        if corr > t:
            c1 = sum(1 for p in pair_corr_tmp if pair[0] in p[0] and p[1] > t)
            c2 = sum(1 for p in pair_corr_tmp if pair[1] in p[0] and p[1] > t)
            if c1 > c2:
                drop_set.add(pair[0])
                pair_corr_tmp = [p for p in pair_corr_tmp if pair[0] not in p[0]]
            elif c1 < c2:
                drop_set.add(pair[1])
                pair_corr_tmp = [p for p in pair_corr_tmp if pair[1] not in p[0]]
            else:
                drop_set.add(pair[0])
                pair_corr_tmp = [p for p in pair_corr_tmp if pair[0] not in p[0]]
        else:
            break
    rejection_counts.append(len(drop_set))

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(fine_thresholds, rejection_counts, color="k", lw=2)
idx_01 = np.searchsorted(fine_thresholds, 0.1)
if idx_01 < len(fine_thresholds):
    ax.axvline(0.1, color="red", ls="--", label=f"0.1 threshold ({rejection_counts[idx_01]} dropped)")
ax.set_xlabel("Cross-correlation Threshold")
ax.set_ylabel("Number of Units Rejected")
ax.set_title(f"Unit Rejection vs. Threshold (Total units: {n_neurons})")
ax.legend()
fig.tight_layout()
save_fig(fig, "04a_rejection_curve")
plt.close(fig)

# %% 4b: Raster plots for highly correlated pairs
def pair_activity(u1, u2):
    return (orig_spikes[:, u1].sum() + orig_spikes[:, u2].sum()) / orig_spikes.shape[0]

# Find 5 pairs with correlation just above 0.1 AND minimum activity (e.g. >0.05 spikes/bin combined)
above_01 = [p for p in companion["pair_xcorr"] if p[1] > 0.1 and pair_activity(p[0][0], p[0][1]) > 0.05]
above_01_sorted = sorted(above_01, key=lambda x: x[1])
just_above_01_pairs = above_01_sorted[:5]

# Find the 5 highest correlated pairs AND minimum activity
highest_pairs = sorted([p for p in companion["pair_xcorr"] if pair_activity(p[0][0], p[0][1]) > 0.05], key=lambda x: x[1], reverse=True)[:5]

# Combine them for plotting
example_pairs = just_above_01_pairs + highest_pairs

win_bins = int(3000 / BIN_SIZE)
time_axis = np.arange(win_bins) * (BIN_SIZE / 1000.0)

fig, axes = plt.subplots(len(example_pairs), 1, figsize=(10, 1.5 * len(example_pairs)), sharex=True)
if len(example_pairs) == 1:
    axes = [axes]

for ax, ((u1, u2), corr) in zip(axes, example_pairs):
    # Find the most active 3s window for this specific pair
    combined_spikes = orig_spikes[:, u1] + orig_spikes[:, u2]
    smoothed_activity = np.convolve(combined_spikes, np.ones(win_bins), mode='valid')
    best_start = np.argmax(smoothed_activity)
    
    seg_start_idx = best_start
    seg_end_idx = best_start + win_bins
    
    spikes1 = orig_spikes[seg_start_idx:seg_end_idx, u1]
    spikes2 = orig_spikes[seg_start_idx:seg_end_idx, u2]
    
    # We use imshow for each unit separately to leave a gap in the middle.
    vmax = max(np.percentile(spikes1, 99), np.percentile(spikes2, 99))
    if vmax <= 0: vmax = 1
    
    # Use viridis colormap so it's obviously a heatmap (0 is purple, >0 is green/yellow)
    # Plot Unit 2 on the bottom (y=0 to 0.4)
    ax.imshow(spikes2[np.newaxis, :], aspect='auto', cmap='viridis', vmin=0, vmax=vmax,
              extent=[time_axis[0], time_axis[-1], 0, 0.4], origin='lower')
              
    # Plot Unit 1 on the top (y=0.6 to 1.0)
    im = ax.imshow(spikes1[np.newaxis, :], aspect='auto', cmap='viridis', vmin=0, vmax=vmax,
                   extent=[time_axis[0], time_axis[-1], 0.6, 1.0], origin='lower')
    
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.8])
    ax.set_yticklabels([f"Unit {u2}", f"Unit {u1}"])
    ax.set_title(f"Pair ({u1}, {u2}) — Correlation: {corr:.3f}", fontsize=10, pad=3)
    
    # Add a colorbar for each subplot to make sure the user knows it's a heatmap
    plt.colorbar(im, ax=ax, label="Spikes / Bin", pad=0.02)
    
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

axes[-1].set_xlabel("Time (s)")
fig.suptitle("Spike Trains for 10 Unit Pairs (5 ~0.1 Correlation, 5 Highest Correlation)", y=1.01)
fig.tight_layout()
save_fig(fig, "04b_correlated_rasters")
plt.close(fig)


# ============================================================
# SECTION 5 — Single-Trial & Condition-Averaged Signal Validation (pcolor)
# ============================================================
logger.info("Section 5: Single-Trial & Condition-Averaged Signal Validation (pcolor)")

# Sort neurons by overall mean firing rate for cleaner pcolor visualization
mean_rates = dataset.data["spikes"].values.mean(axis=0)
neuron_order = np.argsort(mean_rates)[::-1]  # highest firing rates at top

def extract_trial_data(signal_name, align_col, time_before_ms, time_after_ms, trial_mask=None):
    """Extract 3D tensor (n_trials, n_bins, n_channels) aligned to an event."""
    trial_df = dataset.trial_info if trial_mask is None else dataset.trial_info[trial_mask]
    
    if signal_name == "spikes_smooth_100":
        if "spikes_smooth_100" in dataset.data.columns.levels[0]:
            sig_vals = dataset.data["spikes_smooth_100"].values
        else:
            sig_vals = orig_smooth
    else:
        sig_vals = dataset.data[signal_name].values
        
    pre_td = np.timedelta64(pd.Timedelta(time_before_ms, unit="ms"), "ns")
    post_td = np.timedelta64(pd.Timedelta(time_after_ms, unit="ms"), "ns")
    num_bins = int((time_after_ms + time_before_ms) / BIN_SIZE + 1)
    
    trials_data = []
    valid_trials = []
    
    for idx, row in trial_df.iterrows():
        at = np.timedelta64(row[align_col], "ns")
        si = np.searchsorted(merged_time, at - pre_td, side="left")
        ei = np.searchsorted(merged_time, at + post_td, side="left") + 1
        sl = sig_vals[si:ei]
        if sl.shape[0] == num_bins:
            trials_data.append(sl[:, neuron_order])
            valid_trials.append(idx)
            
    return np.array(trials_data), valid_trials

# Alignment configs
alignments = [
    {
        "name": "Poke-In Alignment (-500ms to +1500ms)",
        "col": "poke_in_ts",
        "before": 500,
        "after": 1500,
        "mask": None,
        "file_prefix": "05a_poke_in",
    },
    {
        "name": "Reward Administration (-500ms to +2500ms)",
        "col": "poke_in_ts",
        "before": 500,
        "after": 2500,
        "mask": dataset.trial_info["Reward"] == 1,
        "file_prefix": "05b_reward",
    },
]

signal_types = [
    ("spikes", "Raw Binned Spikes (10ms)", "bone_r", 0, 1),
    ("spikes_smooth_100", "Gaussian Smoothed Spikes (100ms)", "viridis", None, None),
    ("lfads_rates", "LFADS Inferred Rates (raw)", "viridis", None, None),
    ("lfads_rates_smooth_50", "LFADS Inferred Rates (50ms smooth)", "viridis", None, None),
]

for align in alignments:
    logger.info(f"  Generating pcolor validation for {align['name']}...")
    
    # 1. Single-Trial Comparison (Plot 3 representative trials)
    _, valid_trial_indices = extract_trial_data("spikes", align["col"], align["before"], align["after"], align["mask"])
    if len(valid_trial_indices) >= 3:
        sample_trial_indices = [valid_trial_indices[len(valid_trial_indices) // 4],
                                valid_trial_indices[len(valid_trial_indices) // 2],
                                valid_trial_indices[3 * len(valid_trial_indices) // 4]]
    else:
        sample_trial_indices = valid_trial_indices[:3]
        
    for t_i, trial_idx in enumerate(sample_trial_indices):
        fig, axes = plt.subplots(len(signal_types), 1, figsize=(10, 2.5 * len(signal_types)), sharex=True)
        t_before = align["before"]
        t_after = align["after"]
        time_axis = np.linspace(-t_before, t_after, int((t_before + t_after) / BIN_SIZE + 1))
        
        for ax, (sig_key, sig_title, cmap, vmin, vmax) in zip(axes, signal_types):
            t_data, _ = extract_trial_data(sig_key, align["col"], align["before"], align["after"], dataset.trial_info.index == trial_idx)
            if len(t_data) > 0:
                mat = t_data[0].T  # (neurons, time)
                vm_high = vmax if vmax is not None else (np.percentile(mat, 99) or 1)
                vm_low = vmin if vmin is not None else 0
                im = ax.imshow(mat, aspect="auto", cmap=cmap, origin="lower",
                               extent=[time_axis[0], time_axis[-1], 0, mat.shape[0]],
                               vmin=vm_low, vmax=vm_high)
                ax.set_ylabel("Neuron (sorted)")
                ax.set_title(f"{sig_title} — Trial #{trial_idx}", fontsize=10)
                plt.colorbar(im, ax=ax, label="Rate / Count")
                
        axes[-1].set_xlabel("Time relative to event (ms)")
        fig.suptitle(f"Single-Trial Signal Comparison — {align['name']} (Trial #{trial_idx})", y=1.01, fontsize=12)
        fig.tight_layout()
        save_fig(fig, f"{align['file_prefix']}_singletrial_{t_i+1}")
        plt.close(fig)
        
    # 2. Condition-Averaged Comparison
    fig, axes = plt.subplots(len(signal_types), 1, figsize=(10, 2.5 * len(signal_types)), sharex=True)
    time_axis = np.linspace(-align["before"], align["after"], int((align["before"] + align["after"]) / BIN_SIZE + 1))
    
    for ax, (sig_key, sig_title, cmap, vmin, vmax) in zip(axes, signal_types):
        t_data, _ = extract_trial_data(sig_key, align["col"], align["before"], align["after"], align["mask"])
        if len(t_data) > 0:
            avg_mat = np.mean(t_data, axis=0).T  # (neurons, time)
            vm_high = vmax if vmax is not None else (np.percentile(avg_mat, 99) or 1)
            vm_low = vmin if vmin is not None else 0
            im = ax.imshow(avg_mat, aspect="auto", cmap=cmap, origin="lower",
                           extent=[time_axis[0], time_axis[-1], 0, avg_mat.shape[0]],
                           vmin=vm_low, vmax=vm_high)
            ax.set_ylabel("Neuron (sorted)")
            ax.set_title(f"{sig_title} (Trial Average, N={len(t_data)})", fontsize=10)
            plt.colorbar(im, ax=ax, label="Mean Rate / Count")
            
    axes[-1].set_xlabel("Time relative to event (ms)")
    fig.suptitle(f"Trial-Averaged Signal Comparison — {align['name']}", y=1.01, fontsize=12)
    fig.tight_layout()
    save_fig(fig, f"{align['file_prefix']}_trial_avg")
    plt.close(fig)


# %% Summary
logger.info(f"\nAll figures saved to: {FIG_DIR}")
logger.info("Done.")
