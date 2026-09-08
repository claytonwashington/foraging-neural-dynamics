"""Function library for scripts/05_nomad_comparison.py.

Extracted from that script so it can focus on the NoMAD-vs-standard model
comparison workflow (loading, calling, plotting) while these reusable pieces
live here. Every function takes its dependencies as explicit parameters
rather than closing over the calling script's module-level state.
"""

import logging
import os
from pathlib import Path

import dill
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

logger = logging.getLogger(__name__)


def save_fig(fig: Figure, name: str, fig_dir) -> None:
    """Save a figure as a PDF into ``fig_dir``."""
    output_path = Path(fig_dir) / f"{name}.pdf"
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
    logger.info(
        "  data shape: %s, trial_info rows: %d", ds.data.shape, ds.trial_info.shape[0]
    )
    return ds


def grab_data_for_pc_space(
    input_array: np.ndarray,
    input_indices: np.ndarray,
    trial_info: pd.DataFrame,
    conditions: tuple,
    time_before_ms: int,
    time_after_ms: int,
    bin_size: int,
    align_point: str = "start_time",
) -> np.ndarray:
    """Extract condition-averaged event-aligned data.

    Returns shape (n_conditions, n_bins, n_channels).
    """
    pre_td = np.timedelta64(pd.Timedelta(time_before_ms, unit="ms"), "ns")
    post_td = np.timedelta64(pd.Timedelta(time_after_ms, unit="ms"), "ns")
    n_bins = int((time_after_ms + time_before_ms) / bin_size + 1)
    n_channels = input_array.shape[1]
    data = np.zeros((len(conditions), n_bins, n_channels), dtype=np.float64)

    for cond_idx, condition in enumerate(conditions):
        cond_trials = trial_info[trial_info["trial_id_before_switch"] == condition]
        count = 0
        for row_idx in range(cond_trials.shape[0]):
            align_time = np.timedelta64(cond_trials.iloc[row_idx][align_point], "ns")
            start_idx = np.searchsorted(
                input_indices, align_time - pre_td, side="left"
            )
            end_idx = (
                np.searchsorted(input_indices, align_time + post_td, side="left") + 1
            )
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


def prepare_dataset(ds, min_pokes: int, switch_threshold: float):
    """Filter trials (same filtering as script 04) and return trial_info + conditions."""
    ti = ds.trial_info.copy()
    ti = ti[ti["pokes_before_switch"] >= min_pokes]
    ti = ti[ti["trial_id_before_switch"] > switch_threshold]
    conditions = tuple(ti["trial_id_before_switch"].unique())
    ti = ti.reset_index(drop=True)
    return ti, conditions
