"""Visualization configuration and per-dataset PC/camera angle registry.

Centralized configuration for PCA visualization settings per dataset and per subspace.
"""

_DEFAULT_VIS = {
    "Navigation": {"pcs": [0, 1, 3], "elev": 90.0,   "azim": 67.52,   "eye": (0.0, 0.0, 2.0)},
    "Pre-move":   {"pcs": [0, 1, 3], "elev": 28.76,  "azim": -21.23,  "eye": (1.795, -0.697, 1.057)},
    "Outcome":    {"pcs": [0, 1, 3], "elev": 3.66,   "azim": -172.00, "eye": (-2.140, -0.301, 0.138)},
}

visualization_overrides = {
    # Wilbur day 4
    "wilbur20210407_wake": {
        "Navigation": {"pcs": [0, 1, 3], "elev": 8.75,   "azim": -55.05,  "eye": (1.215, -1.738, 0.326)},
        "Outcome":    {"pcs": [0, 1, 3], "elev": 13.84,  "azim": -178.50, "eye": (-2.101, -0.055, 0.518)},
        "Pre-move":   {"pcs": [0, 1, 3], "elev": 7.69,   "azim": 2.03,    "eye": (2.310, 0.082, 0.312)},
    },

    # Wilbur day 1
    "wilbur20210404_wake": {
        "Navigation": {"pcs": [0, 1, 3], "elev": 15.47,  "azim": 99.71,   "eye": (-0.352, 2.057, 0.578)},
        "Outcome":    {"pcs": [0, 1, 2], "elev": -8.79,  "azim": -178.59, "eye": (-2.139, -0.052, -0.331)},
        "Pre-move":   {"pcs": [0, 1, 2], "elev": 41.41,  "azim": -0.87,   "eye": (1.624, -0.025, 1.432)},
    },

    # Peanut
    "peanut20201209_wake": {
        "Navigation": {"pcs": [0, 1, 2], "elev": -8.79,  "azim": -178.59, "eye": (-2.139, -0.052, -0.331)},
        "Outcome":    {"pcs": [0, 1, 2], "elev": 2.31,   "azim": -153.78, "eye": (-1.941, -0.956, 0.087)},
        "Pre-move":   {"pcs": [0, 1, 2], "elev": -17.87, "azim": -114.96, "eye": (-0.869, -1.868, -0.664)},
    },

}


def get_subspace_vis(experiment_name: str, subspace_name: str) -> dict:
    """Look up visualization overrides for a given experiment and subspace.

    Returns a dict with keys "pcs", "elev", "azim", "eye" — merging dataset-specific
    overrides on top of defaults so callers always get a complete set.

    Parameters
    ----------
    experiment_name : str
        The experiment identifier (e.g. "wilbur20210407_wake").
    subspace_name : str
        The subspace name (e.g. "Navigation", "Pre-move", "Outcome").

    Returns
    -------
    dict
        Merged visualization parameters with keys "pcs", "elev", "azim", "eye".
    """
    defaults = _DEFAULT_VIS.get(subspace_name, {"pcs": [0, 1, 3], "elev": 20.0, "azim": 150.0, "eye": (1.0, 1.0, 1.0)})
    dataset_overrides = visualization_overrides.get(experiment_name, {}).get(subspace_name, {})
    return {**defaults, **dataset_overrides}
