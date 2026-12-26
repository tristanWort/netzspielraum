"""Load the config, the SimBench grid and its time series."""

from pathlib import Path

import simbench as sb
import yaml


def load_config(path: str | Path) -> dict:
    """Read a YAML config file."""
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_network(grid_code: str):
    """Return the pandapower net and its absolute profiles for one year.

    Profiles are a dict {(element, column): DataFrame}. The DataFrame index is
    the time step, the columns are the element indices in the net.
    """
    net = sb.get_simbench_net(grid_code)
    profiles = sb.get_absolute_values(net, profiles_instead_of_study_cases=True)
    return net, profiles


def slice_profiles(profiles: dict, start_step: int, n_steps: int) -> dict:
    """Cut a time window. Step labels stay absolute.

    Profiles without any element are dropped.
    """
    if start_step < 0 or n_steps <= 0:
        raise ValueError("start_step must be >= 0 and n_steps > 0")

    window = {}
    for key, frame in profiles.items():
        if frame.shape[1] == 0:
            continue
        if start_step + n_steps > len(frame):
            raise ValueError(f"Window exceeds the data of profile {key}")
        window[key] = frame.iloc[start_step : start_step + n_steps]
    return window


def apply_time_step(net, profiles: dict, step: int) -> None:
    """Write the profile values of one time step into the net (in place)."""
    for (element, column), frame in profiles.items():
        if frame.shape[1] == 0:
            continue
        values = frame.loc[step]
        if values.isna().any():
            raise ValueError(f"Missing values in {element}.{column} at step {step}")
        unknown = values.index.difference(net[element].index)
        if not unknown.empty:
            raise KeyError(f"Unknown {element} indices: {list(unknown)}")
        net[element].loc[values.index, column] = values.to_numpy()
