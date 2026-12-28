"""Identify base cases and capacity runs and describe their inputs.

baseline_id covers everything that determines the power flow without a new
plant. Limits, tolerances, search settings and connection buses are not part
of it. run_id is unique per run, inputs_hash is equal for equal inputs.
"""

import copy
import hashlib
import json
import platform
import secrets
import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

MANIFEST_VERSION = 1
PACKAGES = (
    "netzspielraum",
    "pandapower",
    "simbench",
    "pandas",
    "numpy",
    "scipy",
    "numba",
)
SOURCE_DIR = Path(__file__).parent
# Modules that determine the base case. Any edit changes the baseline_id.
BASELINE_SOURCES = ("grid.py", "solver.py")
# Net tables without influence on runpp defaults. controller holds objects
# without a stable text form.
SKIPPED_TABLES = ("controller",)
NET_SCALARS = ("f_hz", "sn_mva", "user_pf_options")


@dataclass(frozen=True)
class BaselineIdentity:
    """baseline_id and the description it was derived from."""

    baseline_id: str
    inputs: dict


def _digest(chunks: Iterable[bytes]) -> str:
    """SHA-256 over length-prefixed chunks."""
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(len(chunk).to_bytes(8, "little"))
        digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value) -> str:
    """Text form that does not depend on key order. NaN and inf are rejected."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def hash_network(net, profiles: Mapping) -> str:
    """Hash all element tables of the net.

    Values that apply_time_step overwrites are blanked, so the applied time
    step has no influence. Result tables and private entries are ignored. Use
    the net before adding a new connection.
    """
    chunks = []
    for name in sorted(net.keys()):
        table = net[name]
        if (
            not isinstance(table, pd.DataFrame)
            or name.startswith(("res_", "_"))
            or name in SKIPPED_TABLES
            or table.empty
        ):
            continue
        table = table.copy()
        for (element, column), frame in profiles.items():
            if element == name and frame.shape[1] > 0:
                unknown = frame.columns.difference(table.index)
                if not unknown.empty:
                    raise KeyError(f"Unknown {element} indices: {list(unknown)}")
                table.loc[frame.columns, column] = 0.0
        table = table.sort_index()[sorted(table.columns)]
        dtypes = [str(dtype) for dtype in table.dtypes]
        chunks.append(canonical_json([name, list(table.columns), dtypes]).encode())
        chunks.append(table.to_csv(lineterminator="\n").encode())

    scalars = {name: net.get(name) for name in NET_SCALARS}
    chunks.append(canonical_json(scalars).encode())
    return _digest(chunks)


def hash_profiles(profiles: Mapping, time_axis: pd.Series) -> str:
    """Hash the absolute profiles together with their time stamps.

    A time step is identified by its index label. Time stamps are local time
    and may repeat when daylight saving time ends.
    """
    if time_axis.isna().any():
        raise ValueError("Time stamps must be complete")
    if not time_axis.index.is_unique:
        raise ValueError("Time step labels must be unique")

    chunks = [canonical_json([str(stamp) for stamp in time_axis]).encode()]
    for key in sorted(profiles):
        frame = profiles[key]
        if frame.shape[1] == 0:
            continue
        if not frame.index.equals(time_axis.index):
            raise ValueError(f"Profile {key} does not match the time axis")
        frame = frame[sorted(frame.columns)]
        values = np.ascontiguousarray(frame.to_numpy(dtype="float64"))
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite values in profile {key}")
        header = [list(key), [int(c) for c in frame.columns]]
        chunks.append(canonical_json(header).encode())
        chunks.append(np.ascontiguousarray(frame.index, dtype="int64").tobytes())
        chunks.append(values.tobytes())
    return _digest(chunks)


def hash_sources(paths: Iterable[Path]) -> str:
    """Hash source files by name and content, independent of line endings."""
    chunks = []
    for path in sorted(paths, key=lambda p: p.name):
        chunks.append(path.name.encode())
        chunks.append(path.read_bytes().replace(b"\r\n", b"\n"))
    return _digest(chunks)


def software_versions() -> dict:
    """Return the versions of Python and the packages used for the results."""
    versions = {"python": platform.python_version()}
    for package in PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def git_state(repo_dir: Path) -> dict:
    """Return commit and dirty flag, or None for both outside a repository."""

    def run(*args):
        return subprocess.run(
            ["git", "-C", str(repo_dir), *args],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    try:
        return {
            "commit": run("rev-parse", "HEAD"),
            "dirty": bool(run("status", "--porcelain")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def compute_baseline_identity(
    net, profiles: Mapping, time_axis: pd.Series
) -> BaselineIdentity:
    """Derive the baseline_id from the physical inputs of the base case.

    Pass the unsliced profiles: the computed window does not change the
    physics, the time step is the second part of a cache key.
    """
    versions = software_versions()
    inputs = {
        "network_hash": hash_network(net, profiles),
        "profiles_hash": hash_profiles(profiles, time_axis),
        "source_hash": hash_sources(SOURCE_DIR / name for name in BASELINE_SOURCES),
        "versions": {k: v for k, v in versions.items() if k != "netzspielraum"},
    }
    return BaselineIdentity(_digest([canonical_json(inputs).encode()]), inputs)


def build_manifest(
    config: Mapping,
    baseline: BaselineIdentity,
    repo_dir: Path,
    now: datetime | None = None,
) -> dict:
    """Describe one capacity run with all its effective inputs."""
    lock_file = Path(repo_dir) / "uv.lock"
    inputs = {
        "config": copy.deepcopy(dict(config)),
        "baseline": copy.deepcopy(baseline.inputs),
        "source_hash": hash_sources(SOURCE_DIR.glob("*.py")),
        "lock_hash": hash_sources([lock_file]) if lock_file.exists() else None,
        "versions": software_versions(),
    }
    inputs_hash = _digest([canonical_json(inputs).encode()])
    now = now or datetime.now(UTC)
    run_id = f"{now:%Y%m%dT%H%M%SZ}-{inputs_hash[:8]}-{secrets.token_hex(3)}"
    return {
        "manifest_version": MANIFEST_VERSION,
        "run_id": run_id,
        "baseline_id": baseline.baseline_id,
        "inputs_hash": inputs_hash,
        "created_utc": now.isoformat(),
        "git": git_state(repo_dir),
        "inputs": inputs,
    }


def write_manifest(manifest: Mapping, output_dir: Path) -> Path:
    """Write output_dir/<run_id>/manifest.json. Existing runs are kept."""
    run_dir = Path(output_dir) / manifest["run_id"]
    run_dir.mkdir(parents=True, exist_ok=False)
    path = run_dir / "manifest.json"
    text = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")
    return path
