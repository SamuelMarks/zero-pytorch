"""Generates and validates top-level zero_torch and ATen API snapshots against ml-ecosystem-snapshots v0.0.11."""

from __future__ import annotations

import inspect
import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from types import BuiltinFunctionType, FunctionType, MethodType, ModuleType
from typing import TYPE_CHECKING, Union

from ml_ecosystem_snapshots import (
    ProvenSnapshot,
    SnapshotNotFoundFault,
    Valid,
    prove_envelope_valid,
    upgrade_to_hydrated,
)
from ml_ecosystem_snapshots.proofs import EnvelopeAndHydratedPhase
from ml_switcheroo_types import Err, Ok, Result

if TYPE_CHECKING:
    from typing import TypeAlias

InspectableCallable: TypeAlias = Union[
    type, FunctionType, MethodType, BuiltinFunctionType, Callable[[], None]
]
InspectableMember: TypeAlias = Union[InspectableCallable, ModuleType]
SignatureFn: TypeAlias = Callable[[InspectableCallable], inspect.Signature]
SnapshotResolverResult: TypeAlias = Union[str, Result[SnapshotNotFoundFault, str]]
SnapshotResolverFn: TypeAlias = Callable[[str], SnapshotResolverResult]

TORCH_SNAPSHOT_FILENAME = "torch_v2.16.0_cpu.json"
ATEN_SNAPSHOT_FILENAME = "aten_v2.16.0_cpu.json"


def generate_snapshot(
    members_override: Sequence[tuple[str, InspectableMember]] | None = None,
    force_import_fallback: bool = False,
    signature_fn: SignatureFn = inspect.signature,
) -> str:
    """Generates a sorted newline-delimited snapshot of public zero_torch top-level APIs.

    Args:
        members_override: Optional synthetic `(name, obj)` pairs for testing.
        force_import_fallback: If True, exercises the relative path bootstrap branch.
        signature_fn: Signature extraction function (defaults to `inspect.signature`).

    Returns:
        Sorted newline-delimited string of public functions and classes with signatures.
    """
    try:
        if force_import_fallback:
            raise ImportError("forced fallback")
        import zero_torch
    except ImportError:
        sys.path.insert(
            0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
        )
        import zero_torch

    excluded_type_aliases = {"NestedSequence", "Sequence"}
    apis: list[str] = []
    members: Sequence[tuple[str, InspectableMember]] = (
        members_override
        if members_override is not None
        else inspect.getmembers(zero_torch)
    )
    for name, obj in members:
        if (
            not name.startswith("_")
            and name not in excluded_type_aliases
            and (inspect.isfunction(obj) or inspect.isclass(obj))
        ):
            if name in ("DType", "dtype"):
                apis.append(
                    f"{name}(value, names=None, *, module=None, qualname=None, type=None, start=1)"
                )
                continue
            try:
                sig = signature_fn(obj)
                apis.append(f"{name}{sig}")
            except ValueError:
                apis.append(f"{name}(...)")
    nl = chr(10)
    return nl.join(sorted(apis)) + nl


def generate_aten_exported_names(
    members_override: Sequence[tuple[str, InspectableMember]] | None = None,
) -> set[str]:
    """Collects public callable ATen operator names exported by `zero_torch.ops.aten`.

    Args:
        members_override: Optional synthetic `(name, obj)` pairs for testing.

    Returns:
        Set of exported ATen operator symbol names.
    """
    import zero_torch.ops.aten as zt_aten

    members: Sequence[tuple[str, InspectableMember]] = (
        members_override
        if members_override is not None
        else inspect.getmembers(zt_aten)
    )
    return {
        name
        for name, obj in members
        if not name.startswith("_")
        and (inspect.isfunction(obj) or inspect.isclass(obj))
    }


def _try_resolve_via_package(
    filename: str,
    resolver_fn: SnapshotResolverFn | None = None,
) -> Path | None:
    """Resolves `filename` via the installed `ml_ecosystem_snapshots` package resolver.

    Args:
        filename: Target snapshot filename (`torch_v2.16.0_cpu.json` or `aten_v2.16.0_cpu.json`).
        resolver_fn: Optional override returning either a path string or `Result[SnapshotNotFoundFault, str]`.

    Returns:
        Existing `Path` to the snapshot file if resolved, otherwise `None`.
    """
    try:
        if resolver_fn is not None:
            raw_res = resolver_fn(filename)
        else:
            from ml_ecosystem_snapshots.cli.resolver import resolve_snapshot_path

            raw_res = resolve_snapshot_path(filename)
        if isinstance(raw_res, Err):
            return None
        resolved_str = raw_res.value if isinstance(raw_res, Ok) else raw_res
        resolved = Path(resolved_str)
        if resolved.exists():
            return resolved
    except ImportError:
        return None
    return None


def _resolve_snapshot_candidate(
    home_dir: Path | None = None,
    resolver_fn: SnapshotResolverFn | None = None,
    filename: str = TORCH_SNAPSHOT_FILENAME,
) -> Path | None:
    """Resolves the path to a canonical JSON snapshot prioritizing `resolve_snapshot_path` unless `home_dir` is overridden.

    Args:
        home_dir: Optional override for user home directory path (checked first when explicitly provided).
        resolver_fn: Optional override returning either a path string or `Result[SnapshotNotFoundFault, str]`.
        filename: Target snapshot filename.

    Returns:
        Existing `Path` to the snapshot file if found, otherwise `None`.
    """
    if home_dir is not None:
        override_cache = (
            home_dir / ".cache" / "ml_ecosystem_snapshots" / "snapshots" / filename
        )
        if override_cache.exists():
            return override_cache
        return _try_resolve_via_package(filename, resolver_fn=resolver_fn)

    pkg_path = _try_resolve_via_package(filename, resolver_fn=resolver_fn)
    if pkg_path is not None:
        return pkg_path
    default_cache = (
        Path.home() / ".cache" / "ml_ecosystem_snapshots" / "snapshots" / filename
    )
    return default_cache if default_cache.exists() else None


def _extract_from_proven(
    proven: ProvenSnapshot[EnvelopeAndHydratedPhase],
    root_prefix: str = "torch",
) -> tuple[str, set[str]]:
    """Extracts `(version, top_level_symbols)` for `root_prefix` from a hydrated `ProvenSnapshot`.

    Args:
        proven: Certified `ProvenSnapshot[EnvelopeAndHydratedPhase]` witness.
        root_prefix: Expected leading namespace prefix (`'torch'` or `'aten'`).

    Returns:
        Tuple of `(version_str, expected_top_level_names)`.
    """
    top_level: set[str] = set()
    for _cat_name, refs in proven.hydrated_categories:
        for ref in refs:
            if ref.api_path:
                parts = ref.api_path.split(".")
                if len(parts) == 2 and parts[0] == root_prefix:
                    top_level.add(parts[1])
    return str(proven.version), top_level


def _load_snapshot_for_prefix(
    filename: str,
    root_prefix: str,
    home_dir: Path | None = None,
    resolver_fn: SnapshotResolverFn | None = None,
) -> tuple[str | None, set[str]]:
    """Loads `(version, top_level_symbols)` for `filename` and `root_prefix`.

    Args:
        filename: Snapshot filename (`torch_v2.16.0_cpu.json` or `aten_v2.16.0_cpu.json`).
        root_prefix: Leading namespace token (`'torch'` or `'aten'`).
        home_dir: Optional override for user home directory path.
        resolver_fn: Optional override for `resolve_snapshot_path`.

    Returns:
        Tuple of `(version_string_or_none, set_of_expected_symbol_names)`.
    """
    snap_path = _resolve_snapshot_candidate(
        home_dir=home_dir,
        resolver_fn=resolver_fn,
        filename=filename,
    )
    if snap_path is None:
        return None, set()

    raw = json.loads(snap_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return None, set()

    env_val = prove_envelope_valid(raw)
    if isinstance(env_val, Valid):
        hyd_val = upgrade_to_hydrated(env_val.value)
        if isinstance(hyd_val, Valid):
            return _extract_from_proven(hyd_val.value, root_prefix=root_prefix)

    ver_obj = raw.get("version")
    ver = ver_obj if isinstance(ver_obj, str) else None
    top_level: set[str] = set()
    categories = raw.get("categories")
    if isinstance(categories, dict):
        for items in categories.values():
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        api_path = item.get("api_path")
                        if isinstance(api_path, str):
                            parts = api_path.split(".")
                            if len(parts) == 2 and parts[0] == root_prefix:
                                top_level.add(parts[1])
    return ver, top_level


def load_ecosystem_snapshot(
    home_dir: Path | None = None,
    resolver_fn: SnapshotResolverFn | None = None,
) -> tuple[str | None, set[str]]:
    """Loads the canonical PyTorch snapshot version and top-level API names from ml-ecosystem-snapshots v0.0.11.

    Args:
        home_dir: Optional override for user home directory path.
        resolver_fn: Optional override for `resolve_snapshot_path`.

    Returns:
        Tuple of `(version_string_or_none, set_of_expected_top_level_symbol_names)`.
    """
    return _load_snapshot_for_prefix(
        TORCH_SNAPSHOT_FILENAME,
        "torch",
        home_dir=home_dir,
        resolver_fn=resolver_fn,
    )


def load_aten_snapshot(
    home_dir: Path | None = None,
    resolver_fn: SnapshotResolverFn | None = None,
) -> tuple[str | None, set[str]]:
    """Loads the canonical ATen snapshot version and operator names from ml-ecosystem-snapshots v0.0.11.

    Args:
        home_dir: Optional override for user home directory path.
        resolver_fn: Optional override for `resolve_snapshot_path`.

    Returns:
        Tuple of `(version_string_or_none, set_of_expected_aten_symbol_names)`.
    """
    return _load_snapshot_for_prefix(
        ATEN_SNAPSHOT_FILENAME,
        "aten",
        home_dir=home_dir,
        resolver_fn=resolver_fn,
    )


def load_ecosystem_snapshot_version(
    home_dir: Path | None = None,
    resolver_fn: SnapshotResolverFn | None = None,
) -> str | None:
    """Loads the canonical PyTorch snapshot version from ml-ecosystem-snapshots v0.0.11.

    Args:
        home_dir: Optional override for user home directory path.
        resolver_fn: Optional override for `resolve_snapshot_path`.

    Returns:
        The snapshot version string if available, otherwise None.
    """
    ver, _ = load_ecosystem_snapshot(home_dir=home_dir, resolver_fn=resolver_fn)
    return ver


def main(
    snapshot_text: str | None = None,
    eco_data: tuple[str | None, set[str]] | None = None,
    aten_exported: set[str] | None = None,
    aten_eco_data: tuple[str | None, set[str]] | None = None,
) -> None:
    """Validates `zero_torch` top-level and `aten` API snapshots against `ml-ecosystem-snapshots` v0.0.11.

    Args:
        snapshot_text: Optional pre-generated API snapshot string.
        eco_data: Optional pre-loaded `(version, expected_top_level)` tuple.
        aten_exported: Optional pre-collected exported ATen symbol set.
        aten_eco_data: Optional pre-loaded `(aten_version, expected_aten_symbols)` tuple.
    """
    api_snapshot = generate_snapshot() if snapshot_text is None else snapshot_text
    exported_names = {
        line.split("(", 1)[0] for line in api_snapshot.splitlines() if "(" in line
    }
    eco_version, expected_top_level = (
        load_ecosystem_snapshot() if eco_data is None else eco_data
    )
    if eco_version is not None:
        print(f"Loaded ml-ecosystem-snapshots v0.0.11 target: torch {eco_version}")

    eff_aten_exported = (
        generate_aten_exported_names() if aten_exported is None else aten_exported
    )
    aten_version, expected_aten = (
        load_aten_snapshot()
        if (aten_eco_data is None and eco_data is None)
        else ((None, set()) if aten_eco_data is None else aten_eco_data)
    )
    if aten_version is not None:
        print(f"Loaded ml-ecosystem-snapshots v0.0.11 target: aten {aten_version}")

    missing_torch = sorted(expected_top_level - exported_names)
    missing_aten = sorted(expected_aten - eff_aten_exported)
    if not exported_names or missing_torch or missing_aten:
        print("API mismatch against ml-ecosystem-snapshots!")
        for symbol in missing_torch[:10]:
            print(f"  Missing top-level API: torch.{symbol}")
        for symbol in missing_aten[:10]:
            print(f"  Missing ATen API: torch.ops.aten.{symbol}")
        sys.exit(1)

    print("API matches snapshot.")
    sys.exit(0)


if __name__ == "__main__":
    main()
