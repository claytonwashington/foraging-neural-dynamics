"""Analysis utilities for the foraging neural dynamics pipeline.

Provides helper functions for loading merged datasets, plus CustomScaler --
shared by scripts 03/04/05 since its standardization math is identical
across all three (unlike grab_data_for_pc_space, which genuinely differs
between them; see DESIGN_RULES.md).
"""

import types
from typing import Optional

import dill
import numpy as np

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


class CustomScaler:
    """Column-wise standardization with optional regularization.

    Superset of the three near-identical copies previously defined inline in
    scripts 03/04/05: includes 03's ``inverse_transform`` and 04's
    fitted-state check in ``transform``, since neither changes behavior for
    any of the three scripts' actual call sequences (all fit before
    transforming).
    """

    def __init__(self, epsilon: float = 0.0) -> None:
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        self.epsilon = epsilon

    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        self.mean = np.mean(data, axis=0)
        self.std = np.std(data, axis=0)
        return (data - self.mean) / (self.std + self.epsilon)

    def transform(self, data: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("CustomScaler must be fitted before transform().")
        return (data - self.mean) / (self.std + self.epsilon)

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        return data * (self.std + self.epsilon) + self.mean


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
