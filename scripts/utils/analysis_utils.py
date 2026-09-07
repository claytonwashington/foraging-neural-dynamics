"""Analysis utilities for the foraging neural dynamics pipeline.

Provides helper functions for loading merged datasets.
"""

import types

import dill

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from configs.config import config
from configs import paths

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

    Resolves the merged-output path via ``configs.paths.resolve_merged_dataset_path``
    -- the single source of truth also used by the writer
    (``scripts/02_merge_lfads_output.py``) -- so the file this function looks
    for is guaranteed to match what that script actually produces.

    Returns
    -------
    BaseDataset
        The merged dataset object containing spikes, LFADS rates,
        LFADS factors, and trial info.
    """
    dataset_load_dir = paths.merged_dataset_dir(config)
    dataset_load_dir.mkdir(parents=True, exist_ok=True)
    dataset_load_path = paths.resolve_merged_dataset_path(config)

    with open(dataset_load_path, "rb") as f:
        dataset = dill.load(f)
    return dataset
