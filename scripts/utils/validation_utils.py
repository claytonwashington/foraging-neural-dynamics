"""Function library for scripts/04_preprocessing_validation.py.

Extracted from that script so it can focus on generating the preprocessing
validation figures while these reusable pieces live here. Every function
takes its dependencies as explicit parameters rather than closing over the
calling script's module-level state (dataset, orig_spikes, BIN_SIZE, etc.).

CustomScaler lives in scripts/utils/analysis_utils.py (shared with scripts
03/05 -- see DESIGN_RULES.md); grab_data_for_pc_space is NOT shared with 03/05
despite the similar name, since it genuinely differs from theirs (different
arity, no single-trial/override support, closes over a fixed dataset rather
than taking trial_info as a parameter in 05's case) -- see DESIGN_RULES.md
for why unifying them would have been the wrong call.
"""

import logging
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import scipy.signal as sig
from matplotlib.figure import Figure

logger = logging.getLogger(__name__)


def save_fig(fig: Figure, name: str, fig_dir) -> None:
    """Save a figure as a PDF into ``fig_dir``.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    name : str
        Filename without the ``.pdf`` extension.
    fig_dir : str or pathlib.Path
        Directory to save into.
    """
    output_path = Path(fig_dir) / f"{name}.pdf"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    logger.info("Saved %s", output_path.name)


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


def grab_data_for_pc_space(
    input_array: np.ndarray,
    input_indices: np.ndarray,
    trial_info: pd.DataFrame,
    bin_size: int,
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
    trial_info : pandas.DataFrame
        Trial metadata with a ``trial_id_before_switch`` column and an
        ``align_point`` column.
    bin_size : int
        Bin width in milliseconds.
    time_before_ms : int
        Time before the alignment point in milliseconds.
    time_after_ms : int
        Time after the alignment point in milliseconds.
    align_point : str, default="start_time"
        Column in ``trial_info`` containing alignment timestamps.
    conditions : sequence of float
        Values of ``trial_id_before_switch`` to average separately.

    Returns
    -------
    numpy.ndarray, shape (n_conditions, n_bins, n_channels)
        Condition-averaged event-aligned signals.
    """
    if conditions is None:
        raise ValueError("conditions must be provided (no implicit default in this module).")

    if time_before_ms % bin_size != 0:
        raise ValueError("time_before_ms must be divisible by bin_size.")

    if time_after_ms % bin_size != 0:
        raise ValueError("time_after_ms must be divisible by bin_size.")

    pre_timedelta = np.timedelta64(pd.Timedelta(time_before_ms, unit="ms"), "ns")
    post_timedelta = np.timedelta64(pd.Timedelta(time_after_ms, unit="ms"), "ns")
    n_bins = int((time_after_ms + time_before_ms) / bin_size + 1)
    n_channels = input_array.shape[1]

    data = np.zeros((len(conditions), n_bins, n_channels), dtype=np.float64)

    for condition_idx, condition in enumerate(conditions):
        condition_trials = trial_info[trial_info["trial_id_before_switch"] == condition]
        count = 0

        for row_idx in range(condition_trials.shape[0]):
            alignment_time = np.timedelta64(condition_trials.iloc[row_idx][align_point], "ns")
            start_idx = np.searchsorted(input_indices, alignment_time - pre_timedelta, side="left")
            end_idx = np.searchsorted(input_indices, alignment_time + post_timedelta, side="left") + 1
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


def pair_activity(orig_spikes: np.ndarray, unit_1: int, unit_2: int) -> float:
    """Calculate mean combined spike count for a pair.

    Parameters
    ----------
    orig_spikes : numpy.ndarray, shape (n_time, n_channels)
        Original (un-zeroed) binned spike counts.
    unit_1 : int
        First unit index.
    unit_2 : int
        Second unit index.

    Returns
    -------
    float
        Mean combined spikes per bin.
    """
    return float((orig_spikes[:, unit_1].sum() + orig_spikes[:, unit_2].sum()) / orig_spikes.shape[0])


def extract_trial_data(
    dataset,
    signal_name: str,
    align_col: str,
    time_before_ms: int,
    time_after_ms: int,
    bin_size: int,
    merged_time: np.ndarray,
    neuron_order: np.ndarray,
    orig_smooth: Optional[np.ndarray] = None,
    trial_mask: Optional[pd.Series] = None,
) -> tuple:
    """Extract event-aligned data for individual trials.

    Parameters
    ----------
    dataset : core.base_dataset.BaseDataset
        Merged dataset with ``.data`` and ``.trial_info``.
    signal_name : str
        Signal group in ``dataset.data``. If ``"spikes_smooth_100"`` isn't
        already a column, falls back to ``orig_smooth``.
    align_col : str
        Alignment timestamp column in ``dataset.trial_info``.
    time_before_ms : int
        Time before the alignment point in milliseconds.
    time_after_ms : int
        Time after the alignment point in milliseconds.
    bin_size : int
        Bin width in milliseconds.
    merged_time : numpy.ndarray
        Timestamp corresponding to each row of ``dataset.data``.
    neuron_order : numpy.ndarray
        Column order to apply to the extracted signal (e.g. sorted by mean
        firing rate).
    orig_smooth : numpy.ndarray, optional
        Companion-pickle-derived smoothed spikes, used as a fallback when
        ``"spikes_smooth_100"`` isn't present in ``dataset.data``.
    trial_mask : pandas.Series, optional
        Boolean mask selecting trials. Defaults to all trials.

    Returns
    -------
    trials_data : numpy.ndarray, shape (n_trials, n_bins, n_channels)
        Extracted event-aligned signals.
    valid_trials : list of int
        Trial dataframe indices for successfully extracted trials.
    """
    if trial_mask is None:
        trial_dataframe = dataset.trial_info
    else:
        trial_dataframe = dataset.trial_info[trial_mask]

    if signal_name == "spikes_smooth_100":
        available_signal_names = dataset.data.columns.get_level_values(0)
        if "spikes_smooth_100" in available_signal_names:
            signal_values = dataset.data["spikes_smooth_100"].values
        else:
            signal_values = orig_smooth
    else:
        signal_values = dataset.data[signal_name].values

    pre_timedelta = np.timedelta64(pd.Timedelta(time_before_ms, unit="ms"), "ns")
    post_timedelta = np.timedelta64(pd.Timedelta(time_after_ms, unit="ms"), "ns")
    n_bins = int((time_before_ms + time_after_ms) / bin_size + 1)

    trials_data = []
    valid_trials = []

    for trial_idx, row in trial_dataframe.iterrows():
        alignment_time = np.timedelta64(row[align_col], "ns")
        start_idx = np.searchsorted(merged_time, alignment_time - pre_timedelta, side="left")
        end_idx = np.searchsorted(merged_time, alignment_time + post_timedelta, side="left") + 1
        signal_slice = signal_values[start_idx:end_idx]

        if signal_slice.shape[0] != n_bins:
            continue

        trials_data.append(signal_slice[:, neuron_order])
        valid_trials.append(trial_idx)

    return np.asarray(trials_data), valid_trials
