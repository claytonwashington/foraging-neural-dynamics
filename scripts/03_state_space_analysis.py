"""Script 3: State space analysis — 3D neural trajectory visualization

Generates Plotly and Matplotlib 3D plots of neural state space trajectories,
including:
- Trial-averaged spirals in navigation and pre-move subspaces
- Condition-averaged trajectories split by reward vs. no-reward
- Single-trial trajectories colored by reward history
- Single-trial outcome effects analysis (initial-state shifts, cosine angles,
  bootstrapping, and polar angle histograms)

Usage:
    Run cells interactively in VS Code or Jupyter (file uses # %% cell markers).

    python scripts/03_state_space_analysis.py
"""

# %% Imports
import sys
import os
import math
import logging
import functools
import numpy as np
import pandas as pd
import dill
from pathlib import Path
from sklearn.decomposition import PCA

import matplotlib.pyplot as plt
import matplotlib.cm as colormap
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import config, ss_analysis_config
from scripts.utils.analysis_utils import load_dataset, CustomScaler
from scripts.utils import state_space_utils

# %% Configuration
BIN_SIZE = config["bin_size"]
MIN_POKES_PER_BOUT = ss_analysis_config["min_pokes_per_bout"]
PC_padding = ss_analysis_config["pc_padding"]
SWITCH_THRESH_TO_INCLUDE = ss_analysis_config["switch_incl_thresh"]
PLOT_ALL_TRIALS = ss_analysis_config["plot_all_trials"]
base_dir = config["base_dir"]
results_dir = os.path.join(base_dir, "results")
os.makedirs(results_dir, exist_ok=True)

# %% Setup logger
logger = logging.getLogger()
logger.setLevel(logging.INFO)
handler = logging.StreamHandler(sys.stdout)
handler.setLevel(logging.INFO)
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
handler.setFormatter(formatter)
logger.addHandler(handler)

# %% Load merged dataset
dataset = load_dataset()

# %% Drop trials with NaN switches
dataset.trial_info = dataset.trial_info.dropna(subset=["trial_id_before_switch"])

# %% Preserve original trial info before filtering
trial_info_orig = dataset.trial_info.copy()

# %% Filter: require minimum pokes before switch
dataset.trial_info = dataset.trial_info[
    dataset.trial_info["pokes_before_switch"] >= MIN_POKES_PER_BOUT
]

# %% Establish condition constants
# get_cartesian_product now lives in scripts/utils/state_space_utils.py.
get_cartesian_product = state_space_utils.get_cartesian_product

dataset.trial_info = dataset.trial_info[
    dataset.trial_info.trial_id_before_switch > SWITCH_THRESH_TO_INCLUDE
]

pre_switch_conditions = tuple(dataset.trial_info.trial_id_before_switch.unique())
pre_switch_conditions_noswitch = (-5.0, -4.0, -3.0, -2.0, -1.0, -8.0, -7.0, -6.0)
pre_switch_conditions_orig = tuple(trial_info_orig.trial_id_before_switch.unique())

action_conditions = get_cartesian_product(
    np.array(["left", "right"]), pre_switch_conditions
)
action_conditions_orig = get_cartesian_product(
    np.array(["left", "right"]), pre_switch_conditions_orig
)
patch_id_conditions = get_cartesian_product(
    np.array(["A", "B", "C"]), pre_switch_conditions
)
patch_id_conditions_orig = get_cartesian_product(
    np.array(["A", "B", "C"]), pre_switch_conditions_orig
)
reward_conditions_noswitch = get_cartesian_product(
    np.array(["reward", "no_reward"]), pre_switch_conditions_noswitch
)
reward_conditions = get_cartesian_product(
    np.array(["reward", "no_reward"]), pre_switch_conditions
)

# %% Reset index after filtering
dataset.trial_info = dataset.trial_info.reset_index(drop=True)


# %% Core function: extract condition-averaged or single-trial data
# grab_data_for_PC_space now lives in scripts/utils/state_space_utils.py,
# fully parameterized (dataset, BIN_SIZE, and all six condition-tuple
# registries are explicit parameters there instead of closed-over globals --
# see DESIGN_RULES.md). Bind those once here via functools.partial so every
# call site below is completely unchanged from the original script.
grab_data_for_PC_space = functools.partial(
    state_space_utils.grab_data_for_PC_space,
    dataset=dataset,
    bin_size=BIN_SIZE,
    pre_switch_conditions=pre_switch_conditions,
    trial_info_orig=trial_info_orig,
    patch_id_conditions=patch_id_conditions,
    patch_id_conditions_orig=patch_id_conditions_orig,
    action_conditions=action_conditions,
    action_conditions_orig=action_conditions_orig,
    reward_conditions_noswitch=reward_conditions_noswitch,
    reward_conditions=reward_conditions,
)


# %% Set data field and extract arrays for PCA
data_field = "lfads_rates_smooth_50"
df_to_slice = dataset.data[data_field].to_numpy()
index_array = dataset.data.index.to_numpy()

# %% Grab condition-averaged data for fitting PCA subspaces
nav_data = grab_data_for_PC_space(
    df_to_slice, index_array, time_before_ms=0, time_after_ms=3000, align_point="start_time"
)
pre_move_data = grab_data_for_PC_space(
    df_to_slice, index_array, time_before_ms=800, time_after_ms=200, align_point="start_time"
)
outcome_data = grab_data_for_PC_space(
    df_to_slice, index_array, time_before_ms=0, time_after_ms=1000, align_point="poke_in_ts"
)
pre_move_outcome_data = grab_data_for_PC_space(
    df_to_slice, index_array, time_before_ms=1000, time_after_ms=400,
    align_point="start_time", conditions=reward_conditions,
)
nav_action_trajectories = grab_data_for_PC_space(
    df_to_slice, index_array, time_before_ms=0, time_after_ms=3000,
    align_point="start_time", conditions=action_conditions,
)
nav_patch_trajectories = grab_data_for_PC_space(
    df_to_slice, index_array, time_before_ms=0, time_after_ms=3000,
    align_point="start_time", conditions=patch_id_conditions,
)


# %% Custom scaler (avoids division-by-zero for constant channels)
# CustomScaler now lives in scripts/utils/analysis_utils.py (shared with
# scripts 04/05 -- see DESIGN_RULES.md), imported at the top of this file.


# %% Reshape for PCA and fit
nav_pca_input = nav_data.reshape(-1, nav_data.shape[2])
pre_move_pca_input = pre_move_data.reshape(-1, pre_move_data.shape[2])
outcome_pca_input = outcome_data.reshape(-1, outcome_data.shape[2])

nav_action_pca_input = nav_action_trajectories.reshape(-1, nav_action_trajectories.shape[2])
nav_patch_pca_input = nav_patch_trajectories.reshape(-1, nav_patch_trajectories.shape[2])
pre_move_outcome_pca_input = pre_move_outcome_data.reshape(-1, pre_move_outcome_data.shape[2])

# Scale data
nav_scaler = CustomScaler(PC_padding)
pre_move_scaler = CustomScaler(PC_padding)
nav_action_scaler = CustomScaler(PC_padding)
nav_patch_scaler = CustomScaler(PC_padding)
outcome_scaler = CustomScaler(PC_padding)

pre_move_outcome_scaler = CustomScaler(PC_padding)

nav_pca_input_scaled = nav_scaler.fit_transform(nav_pca_input)
pre_move_pca_input_scaled = pre_move_scaler.fit_transform(pre_move_pca_input)
nav_action_pca_input_scaled = nav_action_scaler.fit_transform(nav_action_pca_input)
nav_patch_pca_input_scaled = nav_patch_scaler.fit_transform(nav_patch_pca_input)
outcome_pca_input_scaled = outcome_scaler.fit_transform(outcome_pca_input)


# Remove NaN rows (can occur from reward=-1 trials)
pre_move_outcome_pca_input = pre_move_outcome_pca_input[
    ~np.isnan(pre_move_outcome_pca_input).any(axis=1)
]
pre_move_outcome_pca_input_scaled = pre_move_outcome_scaler.fit_transform(
    pre_move_outcome_pca_input
)

# Fit PCA models
n_pca = PCA(n_components=5, random_state=0)
pm_pca = PCA(n_components=5, random_state=0)
na_pca = PCA(n_components=5, random_state=0)
np_pca = PCA(n_components=5, random_state=0)
o_pca = PCA(n_components=5, random_state=0)

pmr_pca = PCA(n_components=5, random_state=0)

nav_pca = n_pca.fit_transform(nav_pca_input_scaled)
pre_move_pca = pm_pca.fit_transform(pre_move_pca_input_scaled)
nav_action_pca = na_pca.fit_transform(nav_action_pca_input_scaled)
nav_patch_pca = np_pca.fit_transform(nav_patch_pca_input_scaled)
outcome_pca = o_pca.fit_transform(outcome_pca_input_scaled)

pre_move_outcome_pca = pmr_pca.fit_transform(pre_move_outcome_pca_input_scaled)

# %% Grab data for projection / plotting
PLOT_ALL_TRIALS = False  # When True, includes trials not used for PCA fitting
conds = pre_switch_conditions_orig if PLOT_ALL_TRIALS else pre_switch_conditions
conds_act = action_conditions_orig if PLOT_ALL_TRIALS else action_conditions
conds_patch = patch_id_conditions_orig if PLOT_ALL_TRIALS else patch_id_conditions
ti_full = True if PLOT_ALL_TRIALS else False

if ss_analysis_config["trial_condition"] == "all" and PLOT_ALL_TRIALS == False:
    pass
else:
    nav_data = grab_data_for_PC_space(
        df_to_slice, index_array, time_before_ms=0, time_after_ms=3000,
        align_point="start_time", reward_condition=ss_analysis_config["trial_condition"],
        conditions=conds, trial_info_full=ti_full,
    )
nav_trajectories_by_condition = {
    condition: nav_data[i, :, :] for i, condition in enumerate(conds)
}

pre_move_data_to_project = grab_data_for_PC_space(
    df_to_slice, index_array, time_before_ms=1000, time_after_ms=1500,
    align_point="start_time", reward_condition="all",
    conditions=conds, trial_info_full=ti_full,
)
pre_move_trajectories_by_condition = {
    condition: pre_move_data_to_project[i, :, :]
    for i, condition in enumerate(conds)
}

outcome_data_to_project = grab_data_for_PC_space(
    df_to_slice, index_array, time_before_ms=0, time_after_ms=3000,
    align_point="poke_in_ts", reward_condition="all",
    conditions=pre_switch_conditions_noswitch, trial_info_full=ti_full,
)
outcome_trajectories_by_condition = {
    condition: outcome_data_to_project[i, :, :]
    for i, condition in enumerate(pre_switch_conditions_noswitch)
}

# K99 figure data: both reward conditions in pre-move subspace
outcome_data_both_conditions_pre_move = grab_data_for_PC_space(
    df_to_slice, index_array, time_before_ms=5000, time_after_ms=2500,
    align_point="start_time", reward_condition="all",
    conditions=reward_conditions, trial_info_full=ti_full,
)
outcome_trajectories_both_conditions_by_condition_pre_move = {
    condition: outcome_data_both_conditions_pre_move[i, :, :]
    for i, condition in enumerate(reward_conditions)
}

# K99 figure data: both reward conditions in outcome subspace
outcome_data_both_conditions_outcome = grab_data_for_PC_space(
    df_to_slice, index_array, time_before_ms=0, time_after_ms=3000,
    align_point="poke_in_ts", reward_condition="all",
    conditions=reward_conditions_noswitch, trial_info_full=ti_full,
)
outcome_trajectories_both_conditions_by_condition_outcome = {
    condition: outcome_data_both_conditions_outcome[i, :, :]
    for i, condition in enumerate(reward_conditions_noswitch)
}

# Action and patch ID data
if ss_analysis_config["trial_condition"] == "all" and PLOT_ALL_TRIALS == False:
    pass
else:
    nav_action_trajectories = grab_data_for_PC_space(
        df_to_slice, index_array, time_before_ms=0, time_after_ms=3000,
        align_point="start_time", conditions=conds_act, trial_info_full=ti_full,
        reward_condition=ss_analysis_config["trial_condition"],
    )
nav_action_trajectories_by_condition = {
    condition: nav_action_trajectories[i, :, :]
    for i, condition in enumerate(conds_act)
}

if ss_analysis_config["trial_condition"] == "all" and PLOT_ALL_TRIALS == False:
    pass
else:
    nav_patch_trajectories = grab_data_for_PC_space(
        df_to_slice, index_array, time_before_ms=0, time_after_ms=3000,
        conditions=conds_patch, trial_info_full=ti_full,
        align_point="start_time", reward_condition=ss_analysis_config["trial_condition"],
    )
nav_patch_trajectories_by_condition = {
    condition: nav_patch_trajectories[i, :, :]
    for i, condition in enumerate(conds_patch)
}


# %% Build color maps
sample_space = np.linspace(0, 1, int(len(pre_switch_conditions)))
sample_space_part = np.linspace(0.25, 1, int(len(pre_switch_conditions)))
sample_space_noswitch = np.linspace(0, 1, len(pre_switch_conditions) - 1)
sample_space_orig = np.linspace(0, 1, len(pre_switch_conditions_orig))

colors = colormap.viridis(sample_space)
color_map = {condition: colors[i] for i, condition in enumerate(sorted(pre_switch_conditions))}

colors_noswitch = colormap.viridis(sample_space_noswitch)
color_map_noswitch = {
    condition: colors_noswitch[i]
    for i, condition in enumerate(sorted(pre_switch_conditions_noswitch))
}

colors_orig = colormap.viridis(sample_space_orig)
color_map_orig = {
    condition: colors_orig[i]
    for i, condition in enumerate(sorted(pre_switch_conditions_orig))
}

# Build reward/action/patch color maps
reds = colormap.Reds(sample_space)
blues = colormap.Blues(sample_space)
greens = colormap.Greens(sample_space)
reds_part = colormap.Reds(sample_space_part)
blues_part = colormap.Blues(sample_space_part)
reds_noswitch = colormap.Reds(sample_space_noswitch)
blues_noswitch = colormap.Blues(sample_space_noswitch)

# Action maps
reds_map = {c: reds[i] for i, c in enumerate(sorted([a for a in action_conditions if "left" in a]))}
blues_map = {c: blues[i] for i, c in enumerate(sorted([a for a in action_conditions if "right" in a]))}

# Patch maps
reds_map_2 = {c: reds[i] for i, c in enumerate(sorted([p for p in patch_id_conditions if "A" in p]))}
blues_map_2 = {c: blues[i] for i, c in enumerate(sorted([p for p in patch_id_conditions if "B" in p]))}
greens_map = {c: greens[i] for i, c in enumerate(sorted([p for p in patch_id_conditions if "C" in p]))}

# Reward maps
reds_map_3 = {c: reds_part[i] for i, c in enumerate(sorted([r for r in reward_conditions if "reward" in r and "no_" not in r]))}
blues_map_3 = {c: blues_part[i] for i, c in enumerate(sorted([r for r in reward_conditions if "no_reward" in r]))}
reds_map_noswitch = {c: reds_noswitch[i] for i, c in enumerate(sorted([r for r in reward_conditions_noswitch if "reward" in r and "no_" not in r]))}
blues_map_noswitch = {c: blues_noswitch[i] for i, c in enumerate(sorted([r for r in reward_conditions_noswitch if "no_reward" in r]))}

# Merge all into unified color map
color_map.update(reds_map)
color_map.update(reds_map_2)
color_map.update(reds_map_3)
color_map.update(blues_map)
color_map.update(blues_map_2)
color_map.update(blues_map_3)
color_map.update(greens_map)
color_map_noswitch.update(reds_map_noswitch)
color_map_noswitch.update(blues_map_noswitch)


# %% eye_to_elev_azim and make_3d_plot now live in
# scripts/utils/state_space_utils.py -- see DESIGN_RULES.md.



# %% Choose color map based on PLOT_ALL_TRIALS
cm = color_map_orig if PLOT_ALL_TRIALS else color_map

# %% Figure 3A Top Panel: Navigation PC space
title = "Path progression: move init to move init +3s in Nav. PC space"
nav_PCs = [0, 1, 3]
_fig, _ax = state_space_utils.make_3d_plot(
    nav_trajectories_by_condition.values(),
    nav_trajectories_by_condition.keys(),
    n_pca, nav_scaler, title, nav_PCs,
    color_map=cm, plot_style="plotly", elev=90, azim=67.52,
)

# %% Figure 3A Bottom Panel: Pre-move PC space
title = "-1s to +1.5s in Pre-move PC space: all reward conds"
pre_move_PCs = [0, 1, 3]
_fig, _ax = state_space_utils.make_3d_plot(
    pre_move_trajectories_by_condition.values(),
    pre_move_trajectories_by_condition.keys(),
    pm_pca, pre_move_scaler, title, pre_move_PCs,
    color_map=cm, zero_offset_dot=100, add_halo=False,
)

# %% Outcome PC space (without switch trial)
outcome_trajectories_by_condition_sans_last = {
    k: v for k, v in outcome_trajectories_by_condition.items() if k != -1.0
}
title = "poke-in 0s to poke-in +3s in outcome PC space"
outcome_PCs = [0, 1, 3]
_fig, _ax = state_space_utils.make_3d_plot(
    outcome_trajectories_by_condition_sans_last.values(),
    outcome_trajectories_by_condition_sans_last.keys(),
    o_pca, outcome_scaler, title, outcome_PCs,
    color_map=color_map_noswitch, add_halo=False, skip_nan=True,
    plot_style="plotly", elev=20, azim=150, save_fig=False,
)

# %% Both outcome conditions in outcome PC space
elev = 20
azim = 150
title = "poke-in aligned outcome | all conds (0,3) | e{}a{}".format(elev, azim)
pmr_PCs = [0, 1, 3]
_fig, _ax = state_space_utils.make_3d_plot(
    outcome_trajectories_both_conditions_by_condition_outcome.values(),
    outcome_trajectories_both_conditions_by_condition_outcome.keys(),
    o_pca, outcome_scaler, title, pmr_PCs,
    color_map=cm, add_halo=False, skip_nan=True,
    plot_style="plotly", non_reward_begin_offset=0,
    zero_offset_dot=0, elev=elev, azim=azim, save_fig=False,
)

# %% Both reward conditions in pre-move PC space
elev = 30
azim = -30
title = "poke-out aligned pre-move | rew: (-5,2.5) | no rew: (-0.9,2.5) | e{}a{}".format(elev, azim)
blacklist = ["0.0"]
skip_conds = [
    key for key in outcome_trajectories_both_conditions_by_condition_pre_move.keys()
    if key[1] in blacklist
]
pmr_PCs = [0, 1, 2]
_fig, _ax = state_space_utils.make_3d_plot(
    outcome_trajectories_both_conditions_by_condition_pre_move.values(),
    outcome_trajectories_both_conditions_by_condition_pre_move.keys(),
    pm_pca, pre_move_scaler, title, pmr_PCs,
    color_map=cm, add_halo=False, skip_nan=True,
    plot_style="plotly", non_reward_begin_offset=0,
    zero_offset_dot=0, skip_conditions=skip_conds,
    elev=elev, azim=azim, save_fig=False,
)

# %% Action in Nav PC space
title = "Path progression + action in Nav. PC space"
PCs = [0, 1, 2]
_fig, _ax = state_space_utils.make_3d_plot(
    nav_action_trajectories_by_condition.values(),
    nav_action_trajectories_by_condition.keys(),
    na_pca, nav_action_scaler, title, PCs, color_map=cm,
)

# %% Patch ID in Nav PC space
title = "Path progression + patch ID in Nav. PC space"
PCs = [0, 1, 2]
_fig, _ax = state_space_utils.make_3d_plot(
    nav_patch_trajectories_by_condition.values(),
    nav_patch_trajectories_by_condition.keys(),
    np_pca, nav_patch_scaler, title, PCs, color_map=cm,
)

# %% Single-trial navigation trajectories
title = "SINGLE TRIAL Path progression: move init to move init +3s in Nav. PC space"
nav_PCs = [0, 1, 3]
nav_data_to_project, nav_conditions, _ = grab_data_for_PC_space(
    df_to_slice, index_array, time_before_ms=0, time_after_ms=3000,
    align_point="start_time", single_trial=True,
)
_fig, _ = state_space_utils.make_3d_plot(
    nav_data_to_project, nav_conditions, n_pca, nav_scaler, title, nav_PCs,
    color_map=color_map,
)

# %% Single-trial pre-move trajectories
title = "SINGLE TRIAL Move init -1s to Move init +3s in Pre-move PC space"
pre_move_PCs = [0, 1, 3]
pre_move_trajectories, pre_move_conditions, _ = grab_data_for_PC_space(
    df_to_slice, index_array, time_before_ms=1000, time_after_ms=1000,
    align_point="start_time", single_trial=True,
)
_fig, _ = state_space_utils.make_3d_plot(
    pre_move_trajectories, pre_move_conditions, pm_pca, pre_move_scaler, title, pre_move_PCs,
    color_map=color_map,
)


# ===========================================================================
# SINGLE-TRIAL OUTCOME EFFECTS ANALYSIS
# ===========================================================================


# single_trial_outcome_space now lives in scripts/utils/state_space_utils.py
# -- unused in this script's cell flow (kept there for ad-hoc interactive
# bout-level exploration, matching how it existed here). See DESIGN_RULES.md.


# %% All single trials in pre-move PC space (outcome effects analysis)
title = "SINGLE TRIAL Move init -0.2s to Move init in pre-move PC space"
outcome_PCs = [0, 1, 2]
outcome_trajectories_st, outcome_conditions_st, trial_indices_st = grab_data_for_PC_space(
    df_to_slice,
    index_array,
    time_before_ms=200,
    time_after_ms=0,
    align_point="start_time",
    single_trial=True,
)
_, single_traj = state_space_utils.make_3d_plot(
    outcome_trajectories_st, outcome_conditions_st, o_pca, outcome_scaler,
    title, outcome_PCs,
    color_map=color_map,
)

# %% Trial-averaged trajectories in pre-move PC space
outcome_PCs = [0, 1, 2]
title = f"-1s to +4s in Pre-move PC space (PCs {outcome_PCs}): all reward conds"
_, average_traj = state_space_utils.make_3d_plot(
    outcome_trajectories_by_condition.values(),
    outcome_trajectories_by_condition.keys(),
    o_pca,
    outcome_scaler,
    title,
    outcome_PCs,
    color_map=cm,
    zero_offset_dot=100,
    add_halo=False,
)

# %% Reorder trials by behavioral order and extract initial states
expected_shape = single_traj[0].shape
assert all(
    arr.shape == expected_shape for arr in single_traj
), "Not all projected trajectories have the same shape."

order = np.argsort(trial_indices_st)
trial_indices_sorted = trial_indices_st[order]
single_traj_sorted = np.array(single_traj)[order]
single_conds_sorted = outcome_conditions_st[order]

# Initial states are the last timepoint of each trajectory
init_traj = [traj[:, -1] for traj in single_traj_sorted]
initial_states = pd.DataFrame(
    {"initial_states": init_traj}, index=dataset.trial_info.index
)
dataset.trial_info = pd.concat((dataset.trial_info, initial_states), axis=1)

# %% Compute trial-to-trial changes in initial states
init_state_diff = [np.nan]
for i in range(1, len(initial_states)):
    diff = initial_states.iloc[i, 0] - initial_states.iloc[i - 1, 0]
    init_state_diff.append(diff)

dataset.trial_info["init_state_diff"] = init_state_diff

# %% Separate changes for post-reward vs. post-omission trials
sessions = [2, 4, 6, 8]
trial_thres = 50
best_patch_only = False

base_mask = (
    np.array(dataset.trial_info.epoch.isin(sessions))
    & np.array(dataset.trial_info.trial_number_by_epoch > trial_thres)
    & np.array(dataset.trial_info.IsSwitchPrevious == 0)
)

if best_patch_only:
    patch_mask = np.array(
        dataset.trial_info.EndStem == dataset.trial_info.BestStem
    )
    base_mask = base_mask & patch_mask

rewarded_diff = dataset.trial_info[
    np.array(dataset.trial_info.RewardPrevious == 1) & base_mask
].init_state_diff

omission_diff = dataset.trial_info[
    np.array(dataset.trial_info.RewardPrevious == 0) & base_mask
].init_state_diff

# %% Compute cosine angles between outcome effect vectors
total_diff_r = rewarded_diff.sum(axis=0, skipna=True)
total_diff_o = omission_diff.sum(axis=0, skipna=True)
mean_diff_r = rewarded_diff.mean(axis=0, skipna=True)
mean_diff_o = omission_diff.mean(axis=0, skipna=True)

logger.info(f"Total diff (reward):  {total_diff_r}")
logger.info(f"Total diff (omission): {total_diff_o}")
logger.info(f"Mean diff (reward):  {mean_diff_r}")
logger.info(f"Mean diff (omission): {mean_diff_o}")


# cosine_angle now lives in scripts/utils/state_space_utils.py.
cosine_angle = state_space_utils.cosine_angle

outcome_effect_all = cosine_angle(total_diff_r, total_diff_o)
outcome_effect_23 = cosine_angle(total_diff_r[[1, 2]], total_diff_o[[1, 2]])
outcome_effect_24 = cosine_angle(total_diff_r[[1, 3]], total_diff_o[[1, 3]])
outcome_effect_34 = cosine_angle(total_diff_r[[2, 3]], total_diff_o[[2, 3]])

logger.info(f"Cosine angle PCs 1-5: {outcome_effect_all:.4f}")
logger.info(f"Cosine angle PCs 2+3: {outcome_effect_23:.4f}")
logger.info(f"Cosine angle PCs 2+4: {outcome_effect_24:.4f}")
logger.info(f"Cosine angle PCs 3+4: {outcome_effect_34:.4f}")


# %% Bootstrap 95% CI for cosine angle
save_results = False
PC_indices = [1, 3]

rewarded_arr = np.vstack(rewarded_diff.dropna().to_numpy())
omission_arr = np.vstack(omission_diff.dropna().to_numpy())
n_boot = 10_000
rng = np.random.default_rng(seed=0)

n_r, n_pc = rewarded_arr.shape
n_o, _ = omission_arr.shape

boot_cos_pcs = np.zeros(n_boot)
for b in range(n_boot):
    idx_r = rng.integers(0, n_r, size=n_r)
    idx_o = rng.integers(0, n_o, size=n_o)
    total_r = rewarded_arr[idx_r].sum(axis=0)
    total_o = omission_arr[idx_o].sum(axis=0)
    boot_cos_pcs[b] = cosine_angle(total_r[PC_indices], total_o[PC_indices])

ci_cos_pcs = np.nanpercentile(boot_cos_pcs, [2.5, 97.5])
logger.info(
    f"Bootstrap cosine angle (PCs {PC_indices[0]+1},{PC_indices[1]+1}): "
    f"95% CI = [{ci_cos_pcs[0]:.4f}, {ci_cos_pcs[1]:.4f}]"
)

if save_results:
    file_name = dataset.trial_info.nwb_file_name.unique()[0]
    results_file = os.path.join(
        results_dir,
        f"{file_name[:-5]}_cosine_angle_reward_vs_omission_"
        f"PCs{PC_indices[0]+1}{PC_indices[1]+1}.npz",
    )
    np.savez(results_file, boot_cos_pcs=boot_cos_pcs, ci_cos_pcs=ci_cos_pcs)
    logger.info(f"Saved bootstrap results to {results_file}")

# %% Plot cosine angle mean + CI
cos_mean = np.nanmean(boot_cos_pcs)
ci_low, ci_high = ci_cos_pcs
yerr = np.array([[cos_mean - ci_low], [ci_high - cos_mean]])

fig_ci, ax_ci = plt.subplots(figsize=(3, 4))
ax_ci.errorbar(0, cos_mean, yerr=yerr, fmt="o", capsize=4)
ax_ci.axhline(0, linestyle="--", linewidth=1)
ax_ci.set_xlim(-0.5, 0.5)
ax_ci.set_ylabel(f"Cosine angle (PC{PC_indices[0]+1}–PC{PC_indices[1]+1})")
ax_ci.set_xticks([])
ax_ci.set_title("Outcome effect")
plt.tight_layout()
plt.show()


# %% Polar angle histogram of neural-state shifts
# polar_angle_histogram_two_groups now lives in scripts/utils/state_space_utils.py.
polar_angle_histogram_two_groups = state_space_utils.polar_angle_histogram_two_groups


# %% Normalize state-shift vectors and plot polar distribution
X_rew = np.vstack(rewarded_diff.to_numpy())[:, PC_indices]
norms_r = np.linalg.norm(X_rew, axis=1, keepdims=True)
X_rew_norm = np.divide(X_rew, norms_r, where=norms_r != 0)

X_omi = np.vstack(omission_diff.to_numpy())[:, PC_indices]
norms_o = np.linalg.norm(X_omi, axis=1, keepdims=True)
X_omi_norm = np.divide(X_omi, norms_o, where=norms_o != 0)

polar_angle_histogram_two_groups(
    X_rew_norm,
    X_omi_norm,
    n_bins=36,
    color1="firebrick",
    color2="royalblue",
    label1="Reward",
    label2="Omission",
    r_max=0.5,
    title=f"{trial_info_orig.nwb_file_name.unique()[0][:-5]}",
)

outcome_effect_norm = cosine_angle(
    X_rew_norm.sum(axis=0), X_omi_norm.sum(axis=0)
)
logger.info(f"Cosine angle (normalized shift vectors): {outcome_effect_norm:.4f}")

# %%
