"""Analysis utilities for the foraging neural dynamics pipeline.

Provides helper functions for loading merged datasets.
"""

import os
import types

import dill

import sys
from pathlib import Path

# Add project root and configs to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "configs"))
sys.path.insert(0, str(PROJECT_ROOT))
from config import config

# ---------------------------------------------------------------------------
# Shim: register core classes under the snel_toolkit namespace so that
# pickled datasets created with the original snel_toolkit can be loaded
# without having snel_toolkit installed.
# ---------------------------------------------------------------------------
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


def load_dataset():
    """Load the merged dataset (NWBDataset with LFADS outputs) from pickle.

    Uses the experiment_name from config to locate the merged output file
    in ``{base_dir}/merged_datasets/``.

    Returns
    -------
    BaseDataset
        The merged dataset object containing spikes, LFADS rates,
        LFADS factors, and trial info.
    """
    base_dir = config["base_dir"]
    dataset_load_dir = os.path.join(base_dir, "merged_datasets")
    if not os.path.exists(dataset_load_dir):
        os.makedirs(dataset_load_dir)
    dataset_load_path = os.path.join(
        dataset_load_dir,
        "{}_0_full_merged_output.pkl".format(config["experiment_name"]),
    )
    if not os.path.exists(dataset_load_path):
        # Try the ucsf-foraging naming convention: {rat_name}_{run_date}_{run_idx}_full_merged_output.pkl
        rat_name = config["experiment_name"].split('_')[0]
        if rat_name.endswith("20210407"): # specific hack for wilbur20210407_wake
            rat_name = "wilbur"
        # actually, ucsf-foraging does: rat_name = config['experiment_name'].split('_')[0][:-8]
        # which means 'wilbur20210407' -> 'wilbur'
        rat_name = config['experiment_name'].split('_')[0][:-8] if len(config['experiment_name'].split('_')[0]) > 8 else config['experiment_name'].split('_')[0]
        
        # valid_block suffix: e.g. "_10" for NoMAD-style contiguous val blocks
        valid_block = config.get("valid_block", 1)
        vb_suffix = f"_{valid_block}" if valid_block and valid_block != 1 else ""

        alt_path = os.path.join(
            dataset_load_dir,
            f"{rat_name}_{config['run_date']}_{config['run_idx']}{vb_suffix}_full_merged_output.pkl"
        )
        if os.path.exists(alt_path):
            dataset_load_path = alt_path

    with open(dataset_load_path, "rb") as f:
        dataset = dill.load(f)
    return dataset
