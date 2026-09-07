"""Centralized filesystem path construction for the pipeline.

Every derived path (NWB file, intermediate datasets, LFADS run directories,
merged analysis dataset) is built here from explicit arguments or from a
``config`` dict, so the script that WRITES a file and the script(s) that READ
it agree on its name by construction instead of by independently re-deriving
it. Previously, ``scripts/02_merge_lfads_output.py``, ``scripts/utils/
analysis_utils.py``, and ``scripts/05_nomad_comparison.py`` each rebuilt the
merged-dataset filename convention separately, and the writer had drifted
from what the readers (and every real file on disk) expected -- see
DESIGN_RULES.md for the full history. This module exists to make that class
of bug structurally impossible going forward.
"""

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def rat_name_from_experiment(experiment_name: str) -> str:
    """Derive the animal name from an experiment identifier.

    Handles both shapes used in this pipeline's history:
    - NWB-style, animal name directly followed by an 8-digit date
      (no underscore before the date): "wilbur20210407_wake" -> "wilbur"
    - short/merged-output-style, already underscore-separated from its date:
      "wilbur_210408" -> "wilbur"
    """
    prefix = experiment_name.split("_")[0]
    return prefix[:-8] if len(prefix) > 8 else prefix


def valid_block_suffix(valid_block) -> str:
    """Filename suffix for NoMAD-style contiguous validation blocks.

    Returns "" for the standard scheme (valid_block == 1 or unset), else
    e.g. "_10" for valid_block=10.
    """
    return f"_{valid_block}" if valid_block and valid_block != 1 else ""


def merged_dataset_filename(rat_name: str, run_date: str, run_idx: str, valid_block=1) -> str:
    """Canonical merged-dataset filename for one specific LFADS run.

    Convention: {rat_name}_{run_date}_{run_idx}[_{valid_block}]_full_merged_output.pkl
    Verified against every merged-dataset file in the lab's internal data
    store and against the public Dropbox demo artifact -- this is the one
    true convention actually used on disk.
    """
    return f"{rat_name}_{run_date}_{run_idx}{valid_block_suffix(valid_block)}_full_merged_output.pkl"


def nwb_path(config: dict) -> Path:
    return Path(config["base_dir"]) / "NWB" / f"{config['experiment_name']}.nwb"


def dataset_dir(config: dict) -> Path:
    return Path(config["base_dir"]) / "datasets"


def merged_dataset_dir(config: dict) -> Path:
    return Path(config["base_dir"]) / "merged_datasets"


def xcorr_companion_path(config: dict) -> Path:
    return dataset_dir(config) / f"{config['experiment_name']}_xcorr_companion.pkl"


def chopped_h5_path(config: dict) -> Path:
    return dataset_dir(config) / "{}_chopped_{}xcorr_{}ms.h5".format(
        config["experiment_name"], config["xcorr_threshold"], config["bin_size"]
    )


def cache_dataset_path(config: dict) -> Path:
    return dataset_dir(config) / "{}_dataset_{}xcorr_{}ms.pkl".format(
        config["experiment_name"], config["xcorr_threshold"], config["bin_size"]
    )


def interface_path(config: dict) -> Path:
    return dataset_dir(config) / "{}_interface_{}xcorr_{}ms.pkl".format(
        config["experiment_name"], config["xcorr_threshold"], config["bin_size"]
    )


def dataset_str(config: dict) -> str:
    """LFADS-torch dataset identifier used in run-directory naming."""
    return "TORCH_{}_chopped_{}xcorr_{}ms".format(
        config["experiment_name"], config["xcorr_threshold"], config["bin_size"]
    )


def run_dir(config: dict) -> Path:
    """Directory holding one LFADS-torch (PBT) training run's outputs."""
    rat_name = rat_name_from_experiment(config["experiment_name"])
    run_tag = f"{config['run_date']}_{rat_name}_PBT"
    return Path(config["run_dir"]) / f"{rat_name}_{config['run_idx']}" / dataset_str(config) / run_tag


def merged_dataset_path(config: dict) -> Path:
    """Canonical merged-dataset path for the run identified by ``config``."""
    rat_name = rat_name_from_experiment(config["experiment_name"])
    fname = merged_dataset_filename(
        rat_name, config["run_date"], config["run_idx"], config.get("valid_block", 1)
    )
    return merged_dataset_dir(config) / fname


def resolve_merged_dataset_path(config: dict) -> Path:
    """Find the merged dataset, tolerating a run_date/run_idx mismatch.

    Tries the canonical path first (see ``merged_dataset_path``). If that's
    missing -- e.g. a Quick Start demo user set ``experiment_name`` but not
    ``run_date``/``run_idx`` to match the downloaded file -- glob for files
    matching this experiment's rat_name. If exactly one candidate exists,
    use it (with a logged warning so the mismatch doesn't go unnoticed).
    Otherwise raise a clear, actionable error listing what's actually on
    disk, rather than a bare FileNotFoundError from inside dill.load.
    """
    canonical = merged_dataset_path(config)
    if canonical.exists():
        return canonical

    rat_name = rat_name_from_experiment(config["experiment_name"])
    mdir = merged_dataset_dir(config)
    candidates = sorted(mdir.glob(f"{rat_name}_*_full_merged_output.pkl")) if mdir.exists() else []

    if len(candidates) == 1:
        logger.warning(
            "Merged dataset not found at expected path %s (check config['run_date'], "
            "config['run_idx'], config['valid_block']). Found a single unambiguous "
            "match for rat '%s' instead: %s -- using it.",
            canonical, rat_name, candidates[0],
        )
        return candidates[0]

    existing = sorted(p.name for p in mdir.glob("*_full_merged_output.pkl")) if mdir.exists() else []
    raise FileNotFoundError(
        f"Could not resolve a unique merged dataset for experiment_name="
        f"'{config['experiment_name']}' (derived rat_name='{rat_name}').\n"
        f"  Expected: {canonical}\n"
        f"  Candidates matching rat_name '{rat_name}': {[str(c) for c in candidates]}\n"
        f"  All merged datasets present in {mdir}: {existing}\n"
        f"Check config['experiment_name'], config['run_date'], config['run_idx'], "
        f"and config['valid_block'] against the file you actually have."
    )
