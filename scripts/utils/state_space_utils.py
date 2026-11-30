"""Function library for scripts/03_state_space_analysis.py.

Extracted from that script so it can focus on the state-space analysis
workflow (loading, calling, plotting) while these reusable pieces live here.
Every function takes its dependencies as explicit parameters rather than
closing over the calling script's module-level state (dataset, BIN_SIZE,
condition-tuple registries, color_map, etc.) -- these are genuinely large
parameter lists in a couple of cases (grab_data_for_PC_space, make_3d_plot),
which is a deliberate, faithful trade-off: the alternative was hiding the
same dependencies as implicit globals, which is exactly what created the
04-vs-05-vs-here duplication and drift problem this cleanup pass exists to
fix (see DESIGN_RULES.md). CustomScaler lives in
scripts/utils/analysis_utils.py (shared with scripts 04/05); note
grab_data_for_PC_space here is NOT the same function as validation_utils' or
nomad_utils' grab_data_for_pc_space -- they genuinely differ (this one alone
supports single-trial extraction, trial_info override, and reward-condition
filtering) -- see DESIGN_RULES.md for why unifying them would have been the
wrong call.
"""

import logging
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as colormap
import plotly.graph_objects as go
import ipywidgets as widgets
from IPython.display import display
from tqdm import tqdm

logger = logging.getLogger(__name__)


def get_cartesian_product(array1, array2):
    """Compute cartesian product of two arrays as tuple of tuples."""
    grid1, grid2 = np.meshgrid(array1, array2)
    cartesian_product = np.vstack([grid1.ravel(), grid2.ravel()]).T
    return tuple(map(tuple, cartesian_product))


def grab_data_for_PC_space(
    input_array,
    input_indices,
    time_before_ms,
    time_after_ms,
    *,
    dataset,
    bin_size,
    pre_switch_conditions,
    align_point="start_time",
    conditions=None,
    single_trial=False,
    trial_info_override=None,
    reward_condition="all",
    trial_info_full=False,
    trial_info_orig=None,
    patch_id_conditions=None,
    patch_id_conditions_orig=None,
    action_conditions=None,
    action_conditions_orig=None,
    reward_conditions_noswitch=None,
    reward_conditions=None,
):
    """Extract neural data aligned to events, grouped by conditions.

    Parameters
    ----------
    input_array : np.ndarray
        T x N array of neural features (e.g., smoothed LFADS rates).
    input_indices : np.ndarray
        TimeDelta index array matching input_array rows.
    time_before_ms : int
        Time before alignment point (must be multiple of bin_size).
    time_after_ms : int
        Time after alignment point (must be multiple of bin_size).
    dataset : core.base_dataset.BaseDataset
        Merged dataset; used for ``dataset.trial_info`` (default trial
        source) and ``dataset.data.spikes.shape[1]`` (channel count).
    bin_size : int
        Bin width in milliseconds.
    pre_switch_conditions : tuple
        Default value of ``conditions`` when not otherwise specified.
    align_point : str
        Trial info field name for temporal alignment.
    conditions : tuple, optional
        Conditions to group trials by. Defaults to pre_switch_conditions.
        Which of the condition-tuple registries below (if any) this matches
        by value determines how a condition is interpreted when selecting
        trials (patch ID, action/side, reward, or plain
        trial_id_before_switch) -- this mirrors the original script's
        dispatch exactly.
    single_trial : bool
        If True, return list of individual trial trajectories.
    trial_info_override : pd.DataFrame, optional
        Use this trial info instead of dataset.trial_info.
    reward_condition : str
        'all', 'reward', or 'no_reward' -- filter trials by reward.
    trial_info_full : bool
        If True, use trial_info_orig (unfiltered).
    trial_info_orig : pd.DataFrame, optional
        Unfiltered trial info, used when trial_info_full=True.
    patch_id_conditions, patch_id_conditions_orig : tuple, optional
        Condition-tuple registries recognized as "patch ID" conditions.
    action_conditions, action_conditions_orig : tuple, optional
        Condition-tuple registries recognized as "action/side" conditions.
    reward_conditions_noswitch, reward_conditions : tuple, optional
        Condition-tuple registries recognized as "reward" conditions.

    Returns
    -------
    np.ndarray or tuple
        If single_trial=False: (n_conditions x n_bins x n_channels) array.
        If single_trial=True: (trajectories, conditions, trial_indices) tuple.
    """
    if conditions is None:
        conditions = pre_switch_conditions

    assert time_before_ms % bin_size == 0, "time_before_ms must be a multiple of bin_size"
    assert time_before_ms >= 0, "time_before_ms must be >= 0"
    assert time_after_ms % bin_size == 0, "time_after_ms must be a multiple of bin_size"

    trial_info = (
        trial_info_override
        if trial_info_override is not None
        else (dataset.trial_info if not trial_info_full else trial_info_orig)
    )

    pre_align_td = np.timedelta64(pd.Timedelta(time_before_ms, unit="ms"), "ns")
    post_align_td = np.timedelta64(pd.Timedelta(time_after_ms, unit="ms"), "ns")

    # Filter by reward condition
    if reward_condition == "all":
        trial_df = trial_info
        reward_time_type = "Reward" if align_point == "poke_in_ts" else "RewardPrevious"
    else:
        if align_point == "poke_in_ts":
            reward_time_type = "Reward"
        else:
            reward_time_type = "RewardPrevious"
        if reward_condition == "no_reward":
            trial_df = trial_info[trial_info[reward_time_type] == False]
        elif reward_condition == "reward":
            trial_df = trial_info[trial_info[reward_time_type] == True]
        else:
            raise ValueError("Invalid reward condition")

    if not single_trial:
        num_bins = int((time_after_ms + time_before_ms) / bin_size + 1)
        num_conditions = len(conditions)
        num_channels = dataset.data.spikes.shape[1]
        data = np.zeros((num_conditions, num_bins, num_channels))
    else:
        trajectories = []
        trial_conditions = []
        trial_indices = []

    for cond_ix, condition in enumerate(conditions):
        # Select trials matching this condition
        if conditions in (patch_id_conditions, patch_id_conditions_orig):
            condition_trials = trial_df[trial_df.StartStem == condition[0]]
            condition_trials = condition_trials[
                condition_trials.trial_id_before_switch == float(condition[1])
            ]
        elif conditions in (action_conditions, action_conditions_orig):
            if condition[0] == "left":
                condition_trials = trial_df[trial_df.StartLeaf % 2 == 1]
            else:
                condition_trials = trial_df[trial_df.StartLeaf % 2 == 0]
            condition_trials = condition_trials[
                condition_trials.trial_id_before_switch == float(condition[1])
            ]
        elif conditions in (reward_conditions_noswitch, reward_conditions):
            if condition[0] == "reward":
                condition_trials = trial_df[trial_df[reward_time_type] == 1]
            else:
                condition_trials = trial_df[trial_df[reward_time_type] == 0]
            condition_trials = condition_trials[
                condition_trials.trial_id_before_switch == float(condition[1])
            ]
        else:
            condition_trials = trial_df[trial_df.trial_id_before_switch == condition]

        if single_trial:
            trial_indices.extend(condition_trials.index)
            for i in tqdm(range(condition_trials.shape[0])):
                align_time = np.timedelta64(condition_trials.iloc[i][align_point], "ns")
                start_time = np.timedelta64(align_time, "ns") - pre_align_td
                start_ix = np.searchsorted(input_indices, start_time, side="left")
                end_time = np.timedelta64(align_time, "ns") + post_align_td
                end_ix = np.searchsorted(input_indices, end_time, side="left") + 1
                data_slice = input_array[start_ix:end_ix]
                trajectories.append(data_slice)
                trial_conditions.append(condition)
        else:
            for i in tqdm(
                range(condition_trials.shape[0]),
                desc=f"Processing condition {condition}",
            ):
                align_time = np.timedelta64(condition_trials.iloc[i][align_point], "ns")
                start_time = np.timedelta64(align_time, "ns") - pre_align_td
                start_ix = np.searchsorted(input_indices, start_time, side="left")
                end_time = np.timedelta64(align_time, "ns") + post_align_td
                end_ix = np.searchsorted(input_indices, end_time, side="left") + 1
                data_slice = input_array[start_ix:end_ix]
                try:
                    data[cond_ix, :, :] += data_slice
                except ValueError:
                    continue
            data[cond_ix, :, :] /= condition_trials.shape[0]

    if single_trial:
        return (
            np.array(trajectories),
            np.array(trial_conditions, dtype=object),
            np.array(trial_indices),
        )
    else:
        return data


def eye_to_elev_azim(eye):
    """Convert Plotly camera eye coordinates to elevation/azimuth angles."""
    x, y, z = float(eye.x), float(eye.y), float(eye.z)
    azim = np.degrees(np.arctan2(y, x))
    elev = np.degrees(np.arctan2(z, np.sqrt(x**2 + y**2)))
    return elev, azim


def make_3d_plot(
    neural_trajectories,
    conditions,
    pca,
    scaler,
    title,
    pcs_to_include,
    *,
    color_map,
    color_style="condition",
    zero_offset_dot=0,
    reward_trials=None,
    dot_size_mult=1,
    add_halo=True,
    skip_nan=False,
    non_reward_begin_offset=None,
    plot_style="plotly",
    azim=0,
    elev=0,
    save_fig=False,
    base_dir=None,
    skip_conditions=None,
    set_mpl_axes_equal_to_plotly_scale=True,
    extra_traces=None,
    extra_names=None,
    extra_color=None,
    extra_linewidth=3.0,
    extra_alpha=0.6,
    extra_halo=False,
    show=True,
):
    """Plot 3D PCA-projected neural trajectories.

    Parameters
    ----------
    neural_trajectories : iterable of np.ndarray
        List of (time x channels) arrays, one per condition.
    conditions : iterable
        Condition labels matching trajectories.
    pca : PCA
        Fitted PCA object for projection.
    scaler : CustomScaler
        Fitted scaler for standardization before projection.
    title : str
        Plot title.
    pcs_to_include : list of int
        Which 3 PC indices to plot (e.g., [0, 1, 3]).
    color_map : dict
        Mapping from condition label to RGB(A) color, used when
        color_style="condition". Required -- pass the calling script's
        fully-built color_map explicitly (previously this was an implicit
        default bound to a module-level global; see DESIGN_RULES.md).
    color_style : str
        'condition' or 'reward' for coloring strategy.
    zero_offset_dot : int
        Time index at which to place the colored start dot.
    reward_trials : array-like, optional
        Trial IDs that received reward (for reward coloring).
    plot_style : str
        'plotly' for interactive, 'mpl' for publication-quality static.
    save_fig : bool
        Save the figure to {base_dir}/figures/state_space/. Requires
        base_dir to be provided.
    base_dir : str, optional
        Base data directory; only used (and required) when save_fig=True.
    extra_traces : iterable, optional
        Additional trajectories to overlay.

    Returns
    -------
    tuple
        (fig, ax) where ax is None for plotly.
    """
    assert color_style in ["condition", "reward"]
    assert plot_style in ["plotly", "mpl"]

    fig = None
    ax = None

    if plot_style == "plotly":
        fig = go.FigureWidget()
        out = widgets.Output()
        read_btn = widgets.Button(description="Read camera (elev/azim)")

        def read_camera(_):
            cam = fig.layout.scene.camera
            elev, azim = eye_to_elev_azim(cam.eye)
            with out:
                out.clear_output()
                print(f"elev={elev:.2f}°, azim={azim:.2f}°  |  eye=({cam.eye.x:.3f}, {cam.eye.y:.3f}, {cam.eye.z:.3f})")

        read_btn.on_click(read_camera)
    elif plot_style == "mpl":
        fig = plt.figure(figsize=(8, 8), dpi=300)
        ax = fig.add_subplot(111, projection="3d")

    sample_space_local = np.linspace(
        0, 1, int(len(neural_trajectories) * 2) + 2
    )
    blues_local = colormap.Blues(sample_space_local)[2::2]
    reds_local = colormap.Reds(sample_space_local)[2::2]

    projected_allcond = []

    def _project(traj_2d):
        projected_ = pca.transform(scaler.transform(traj_2d)).T
        if non_reward_begin_offset is not None and color_style != "reward":
            projected_[:, :non_reward_begin_offset] = np.nan
        return projected_

    norm_conditions = []
    for c in conditions:
        if isinstance(c, np.ndarray):
            c = tuple(c.tolist())
        elif isinstance(c, list):
            c = tuple(c)
        norm_conditions.append(c)

    # Main trajectories
    for i, (traj, cond) in enumerate(zip(neural_trajectories, norm_conditions)):
        if skip_nan and np.sum(np.isnan(traj)) > 0:
            continue
        if skip_conditions is not None and cond in skip_conditions:
            continue

        projected = _project(traj)
        projected_allcond.append(projected)

        if color_style == "condition":
            plot_col = color_map[cond]
            if plot_style == "plotly":
                plot_col_rgb = f"rgba({plot_col[0]*255}, {plot_col[1]*255}, {plot_col[2]*255}, 1.0)"
            else:
                plot_col_rgb = tuple(plot_col)
            if type(cond) == tuple and "no_reward" in cond and non_reward_begin_offset is not None:
                projected[:, :non_reward_begin_offset] = np.nan
        elif color_style == "reward":
            trial_prox = -1 * int(cond)
            if cond in reward_trials:
                plot_col = reds_local[trial_prox]
            else:
                if non_reward_begin_offset is not None:
                    projected[:, :non_reward_begin_offset] = np.nan
                plot_col = blues_local[trial_prox]
            plot_col_rgb = (
                f"rgba({plot_col[0]*255}, {plot_col[1]*255}, {plot_col[2]*255}, 1.0)"
                if plot_style == "plotly"
                else tuple(plot_col)
            )

        if plot_style == "mpl":
            dsm = dot_size_mult * 1.5
            if add_halo:
                ax.plot(
                    projected[pcs_to_include[0], :],
                    projected[pcs_to_include[1], :],
                    -1 * projected[pcs_to_include[2], :],
                    color="black", linewidth=2, alpha=0.5,
                )
            ax.plot(
                projected[pcs_to_include[0], :],
                projected[pcs_to_include[1], :],
                -1 * projected[pcs_to_include[2], :],
                color=plot_col_rgb,
            )
            ax.scatter(
                projected[pcs_to_include[0], zero_offset_dot],
                projected[pcs_to_include[1], zero_offset_dot],
                -1 * projected[pcs_to_include[2], zero_offset_dot],
                color=plot_col_rgb, s=9 * dsm, edgecolor="black", linewidth=1.5,
            )
        else:
            if add_halo:
                fig.add_trace(go.Scatter3d(
                    x=projected[pcs_to_include[0], :],
                    y=projected[pcs_to_include[1], :],
                    z=-1 * projected[pcs_to_include[2], :],
                    mode="lines",
                    line=dict(color="rgba(0, 0, 0, 0.5)", width=8),
                    showlegend=False,
                ))
            fig.add_trace(go.Scatter3d(
                x=projected[pcs_to_include[0], :],
                y=projected[pcs_to_include[1], :],
                z=-1 * projected[pcs_to_include[2], :],
                mode="lines+markers",
                line=dict(color=plot_col_rgb, width=5),
                marker=dict(size=2),
                name=str(cond),
                showlegend=True,
            ))
            marker_dict = (
                dict(color=plot_col_rgb, size=9 * dot_size_mult, line=dict(color="black", width=5))
                if add_halo
                else dict(color=plot_col_rgb, size=9 * dot_size_mult)
            )
            fig.add_trace(go.Scatter3d(
                x=[projected[pcs_to_include[0], zero_offset_dot]],
                y=[projected[pcs_to_include[1], zero_offset_dot]],
                z=[-1 * projected[pcs_to_include[2], zero_offset_dot]],
                mode="markers",
                marker=marker_dict,
                name=f"{cond} start",
                showlegend=False,
            ))

    # Overlay extra traces if provided
    if extra_traces is not None:
        if extra_names is None:
            extra_names = [f"extra_{i}" for i, _ in enumerate(extra_traces)]
        for ix, (xt, name) in enumerate(zip(extra_traces, extra_names)):
            if xt is None:
                continue
            projected = _project(xt)
            if isinstance(extra_color, (tuple, list, np.ndarray)):
                col = tuple(extra_color[ix])
            else:
                col = extra_color
            if col is None:
                col = "rgba(100,100,100,0.8)" if plot_style == "plotly" else (0.4, 0.4, 0.4, extra_alpha)

            if plot_style == "mpl":
                lc = col if isinstance(col, tuple) and len(col) == 4 else (0.4, 0.4, 0.4, extra_alpha)
                if extra_halo:
                    ax.plot(
                        projected[pcs_to_include[0], :], projected[pcs_to_include[1], :],
                        -1 * projected[pcs_to_include[2], :],
                        color="black", linewidth=extra_linewidth + 1.5, alpha=0.35,
                    )
                ax.plot(
                    projected[pcs_to_include[0], :], projected[pcs_to_include[1], :],
                    -1 * projected[pcs_to_include[2], :],
                    color=lc, linewidth=extra_linewidth, alpha=extra_alpha, label=str(name),
                )
            else:
                if isinstance(col, tuple):
                    cstr = f"rgba({int(col[0]*255)},{int(col[1]*255)},{int(col[2]*255)},{col[3] if len(col)==4 else extra_alpha})"
                else:
                    cstr = col
                if extra_halo:
                    fig.add_trace(go.Scatter3d(
                        x=projected[pcs_to_include[0], :], y=projected[pcs_to_include[1], :],
                        z=-1 * projected[pcs_to_include[2], :],
                        mode="lines", line=dict(color="rgba(0,0,0,0.4)", width=extra_linewidth + 2),
                        showlegend=False,
                    ))
                fig.add_trace(go.Scatter3d(
                    x=projected[pcs_to_include[0], :], y=projected[pcs_to_include[1], :],
                    z=-1 * projected[pcs_to_include[2], :],
                    mode="lines", line=dict(color=cstr, width=extra_linewidth),
                    name=str(name), showlegend=True,
                ))

    # Final layout
    if plot_style == "mpl":
        fig.suptitle(title, y=0.95, fontsize=16)
        plt.tight_layout()
        ax.set_xlabel(f"PC {pcs_to_include[0] + 1}")
        ax.set_ylabel(f"PC {pcs_to_include[1] + 1}")
        ax.set_zlabel(f"PC {pcs_to_include[2] + 1}")
        ax.view_init(elev, azim)
        ax.set_axis_off()

        if set_mpl_axes_equal_to_plotly_scale:
            def set_axes_equal(ax):
                x_limits = ax.get_xlim3d()
                y_limits = ax.get_ylim3d()
                z_limits = ax.get_zlim3d()
                x_range = abs(x_limits[1] - x_limits[0])
                y_range = abs(y_limits[1] - y_limits[0])
                z_range = abs(z_limits[1] - z_limits[0])
                plot_radius = 0.5 * max([x_range, y_range, z_range])
                ax.set_xlim3d([np.mean(x_limits) - plot_radius, np.mean(x_limits) + plot_radius])
                ax.set_ylim3d([np.mean(y_limits) - plot_radius, np.mean(y_limits) + plot_radius])
                ax.set_zlim3d([np.mean(z_limits) - plot_radius, np.mean(z_limits) + plot_radius])
            set_axes_equal(ax)

        if save_fig:
            if base_dir is None:
                raise ValueError("base_dir is required when save_fig=True.")
            fig_dir = os.path.join(base_dir, "figures", "state_space")
            os.makedirs(fig_dir, exist_ok=True)
            logger.info(f"Saving {title}")
            plt.savefig(
                os.path.join(fig_dir, "_".join(title.split(" ")) + ".pdf"),
                dpi=600, format="pdf", transparent=True,
            )
        if show:
            plt.show()
    else:
        fig.update_layout(
            scene=dict(
                xaxis_title=f"PC{pcs_to_include[0] + 1}",
                yaxis_title=f"PC{pcs_to_include[1] + 1}",
                zaxis_title=f"PC{pcs_to_include[2] + 1}",
            ),
            title=title,
            height=500,
        )
        if show:
            display(widgets.VBox([fig, read_btn, out]))

    return fig, projected_allcond


def single_trial_outcome_space(
    bout_start,
    *,
    dataset,
    trial_info_orig,
    df_to_slice,
    index_array,
    pre_switch_conditions_orig,
    pc_obj,
    scaler_obj,
    color_map,
    bin_size,
    num_bouts_to_include=1,
    reward_style="previous",
    trial_info_full=False,
    non_reward_begin_offset=None,
    plot_style="plotly",
    title=None,
    time_before_ms=200,
    zero_offset_dot=0,
    azim=0,
    elev=0,
    save_fig=False,
    base_dir=None,
    add_halo=True,
):
    """Plot single-trial trajectories for specific bout(s) in pre-move PC space.

    Not called anywhere in scripts/03_state_space_analysis.py's default cell
    flow -- kept for ad-hoc interactive bout-level exploration, matching how
    it existed (defined but unused) in the original script.

    Parameters
    ----------
    bout_start : int
        Index of the first bout to visualize (0-indexed).
    dataset : core.base_dataset.BaseDataset
        Merged dataset.
    trial_info_orig : pd.DataFrame
        Unfiltered trial info, used when trial_info_full=True.
    df_to_slice : np.ndarray
        Neural feature array to extract trajectories from.
    index_array : np.ndarray
        Timestamp index matching df_to_slice rows.
    pre_switch_conditions_orig : tuple
        Full (unfiltered) condition registry passed to grab_data_for_PC_space.
    pc_obj : sklearn.decomposition.PCA
        Fitted PCA object for the pre-move/outcome subspace.
    scaler_obj : CustomScaler
        Fitted scaler paired with pc_obj.
    color_map : dict
        Passed through to make_3d_plot (unused when color_style="reward",
        but still a required parameter there).
    bin_size : int
        Bin width in milliseconds.
    num_bouts_to_include : int
        How many consecutive bouts to include.
    reward_style : str
        'previous' or 'current' -- determines which reward field to use for
        coloring trials as rewarded vs. non-rewarded.
    trial_info_full : bool
        If True, use the unfiltered trial_info_orig.
    non_reward_begin_offset : int or None
        If set, blank the first N samples of non-reward trajectories.
    plot_style : str
        'plotly' or 'mpl'.
    title : str or None
        Custom title; auto-generated if None.
    time_before_ms : int
        Time before alignment point in ms.
    zero_offset_dot : int
        Sample index for the colored start dot.
    azim, elev : float
        Camera angles for matplotlib.
    save_fig : bool
        Save the figure (requires base_dir).
    base_dir : str, optional
        Passed through to make_3d_plot.
    add_halo : bool
        Draw black halo behind trajectories.

    Returns
    -------
    tuple
        (outcome_trajectories, outcome_conditions, projected_all,
         trial_indices, trial_ids)
    """
    if title is None:
        title = (
            f"Single trial state space: bout {bout_start} to "
            f"{bout_start + num_bouts_to_include - 1} in pre-move PC space"
        )

    trial_df = dataset.trial_info if not trial_info_full else trial_info_orig
    switch_trial_idxs = trial_df[trial_df.trial_id_before_switch == 0]

    bout_end = bout_start + num_bouts_to_include - 1
    begin = 0 if bout_start == 0 else switch_trial_idxs.index[bout_start - 1] + 1
    end = switch_trial_idxs.index[bout_end] + 1
    chosen_trials = list(range(begin, end))

    if reward_style == "current":
        reward_trials = (
            trial_df.loc[chosen_trials]
            .query("Reward == True")
            .trial_id_before_switch.values
        )
    elif reward_style == "previous":
        reward_trials = (
            trial_df.loc[chosen_trials]
            .query("RewardPrevious == True")
            .trial_id_before_switch.values
        )
    else:
        raise ValueError(f"Invalid reward_style: {reward_style}")

    align_p = "start_time"
    outcome_PCs = [0, 1, 2]

    outcome_trajectories, outcome_conditions, trial_indices = grab_data_for_PC_space(
        df_to_slice,
        index_array,
        time_before_ms,
        0,
        dataset=dataset,
        bin_size=bin_size,
        pre_switch_conditions=pre_switch_conditions_orig,
        align_point=align_p,
        conditions=pre_switch_conditions_orig,
        trial_info_full=trial_info_full,
        trial_info_orig=trial_info_orig,
        single_trial=True,
    )

    trial_ids = np.where(np.isin(trial_indices, chosen_trials))

    _, projected_all = make_3d_plot(
        outcome_trajectories[trial_ids],
        outcome_conditions[trial_ids],
        pc_obj,
        scaler_obj,
        title,
        outcome_PCs,
        color_map=color_map,
        color_style="reward",
        reward_trials=reward_trials,
        dot_size_mult=1.5,
        add_halo=add_halo,
        zero_offset_dot=zero_offset_dot,
        non_reward_begin_offset=non_reward_begin_offset,
        plot_style=plot_style,
        azim=azim,
        elev=elev,
        save_fig=save_fig,
        base_dir=base_dir,
    )

    return outcome_trajectories, outcome_conditions, projected_all, trial_indices, trial_ids


def cosine_angle(v1, v2):
    """Compute cosine of angle between two vectors."""
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    return np.dot(v1, v2) / denom if denom > 0 else np.nan


def polar_angle_histogram_two_groups(
    V1: np.ndarray,
    V2: np.ndarray,
    *,
    n_bins: int = 30,
    density: bool = True,
    color1: str = "tab:blue",
    color2: str = "tab:orange",
    alpha1: float = 0.6,
    alpha2: float = 0.6,
    label1: str = "Group 1",
    label2: str = "Group 2",
    r_max: float = 0.5,
    title: str = "",
) -> None:
    """Overlay two polar (rose) histograms of 2D vector angles.

    Parameters
    ----------
    V1, V2 : np.ndarray, shape (n, 2)
        2D vectors for each group.
    n_bins : int
        Number of angular bins.
    density : bool
        If True, normalize to probability density.
    color1, color2 : str
        Colors for the two groups.
    alpha1, alpha2 : float
        Transparency for the bars.
    label1, label2 : str
        Legend labels.
    r_max : float
        Maximum radial extent.
    title : str
        Plot title.
    """
    V1 = np.asarray(V1, dtype=float)
    V2 = np.asarray(V2, dtype=float)
    if V1.ndim != 2 or V1.shape[1] != 2:
        raise ValueError("V1 must have shape (n, 2)")
    if V2.ndim != 2 or V2.shape[1] != 2:
        raise ValueError("V2 must have shape (n, 2)")

    theta1 = np.arctan2(V1[:, 1], V1[:, 0])
    theta2 = np.arctan2(V2[:, 1], V2[:, 0])

    bins = np.linspace(-np.pi, np.pi, n_bins + 1)
    c1, edges = np.histogram(theta1, bins=bins, density=density)
    c2, _ = np.histogram(theta2, bins=bins, density=density)

    centers = 0.5 * (edges[:-1] + edges[1:])
    width = edges[1] - edges[0]

    fig_polar = plt.figure(figsize=(5, 5))
    ax_polar = fig_polar.add_subplot(111, projection="polar")
    ax_polar.bar(
        centers, c1, width=width, color=color1, alpha=alpha1,
        align="center", label=label1,
    )
    ax_polar.bar(
        centers, c2, width=width, color=color2, alpha=alpha2,
        align="center", label=label2,
    )
    ax_polar.set_rlim(0, r_max)
    ax_polar.set_yticks(np.arange(0.1, r_max + 1e-6, 0.1))
    ax_polar.set_title(title)
    ax_polar.legend(frameon=False, loc="upper right")
    plt.tight_layout()
    plt.show()
