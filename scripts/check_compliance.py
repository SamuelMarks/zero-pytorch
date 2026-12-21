"""Validates zero_torch API compliance against SEMANTIC_PLAN.md, TODO_PLAN.md, and ml-ecosystem-snapshots v0.0.11."""

from __future__ import annotations

import inspect
import json
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from types import BuiltinFunctionType, FunctionType, MethodType, ModuleType
from typing import TYPE_CHECKING, Union

from ml_ecosystem_snapshots import (
    SnapshotNotFoundFault,
    Valid,
    prove_envelope_valid,
    upgrade_to_hydrated,
)
from ml_switcheroo_types import Err, Ok, Result

import zero_torch
import zero_torch.autograd as zt_autograd
import zero_torch.distributed as zt_distributed
import zero_torch.distributions as zt_distributions
import zero_torch.fft as zt_fft
import zero_torch.linalg as zt_linalg
import zero_torch.nn as zt_nn
import zero_torch.nn.functional as zt_nn_functional
import zero_torch.nn.init as zt_nn_init
import zero_torch.ops as zt_ops
import zero_torch.ops.aten as zt_ops_aten
import zero_torch.optim as zt_optim
import zero_torch.optim.lr_scheduler as zt_lr_scheduler
import zero_torch.sparse as zt_sparse
import zero_torch.special as zt_special
import zero_torch.utils as zt_utils
import zero_torch.utils.data as zt_utils_data

_ZERO_TORCH_MODULES: dict[str, ModuleType] = {
    "zero_torch": zero_torch,
    "zero_torch.autograd": zt_autograd,
    "zero_torch.distributed": zt_distributed,
    "zero_torch.distributions": zt_distributions,
    "zero_torch.fft": zt_fft,
    "zero_torch.linalg": zt_linalg,
    "zero_torch.nn": zt_nn,
    "zero_torch.nn.functional": zt_nn_functional,
    "zero_torch.nn.init": zt_nn_init,
    "zero_torch.ops": zt_ops,
    "zero_torch.ops.aten": zt_ops_aten,
    "zero_torch.optim": zt_optim,
    "zero_torch.optim.lr_scheduler": zt_lr_scheduler,
    "zero_torch.sparse": zt_sparse,
    "zero_torch.special": zt_special,
    "zero_torch.utils": zt_utils,
    "zero_torch.utils.data": zt_utils_data,
}

if TYPE_CHECKING:
    from typing import TypeAlias

ResolvedCallable: TypeAlias = Union[
    type, FunctionType, MethodType, BuiltinFunctionType, Callable[[], None]
]
ResolvedSymbol: TypeAlias = Union[ResolvedCallable, ModuleType, int, str, None]
SymbolResolverFn: TypeAlias = Callable[[str], tuple[bool, ResolvedSymbol]]
SignatureFn: TypeAlias = Callable[[ResolvedCallable], inspect.Signature]
SnapshotResolverResult: TypeAlias = Union[str, Result[SnapshotNotFoundFault, str]]
SnapshotResolverFn: TypeAlias = Callable[[str], SnapshotResolverResult]

TORCH_SNAPSHOT_FILENAME = "torch_v2.16.0_cpu.json"
ATEN_SNAPSHOT_FILENAME = "aten_v2.16.0_cpu.json"

_SNAPSHOT_HELPER_EXCLUSIONS: set[str] = {
    "Any",
    "Counter",
    "Optional",
    "Optimizer",
    "SupportsFloat",
    "Tensor",
    "partial",
    "ref",
}


def parse_todo_plan_unchecked(todo_plan_path: Path | None = None) -> set[str]:
    """Extracts unchecked `- [ ]` canonical `torch.*` API paths from `TODO_PLAN.md`.

    Args:
        todo_plan_path: Optional path to `TODO_PLAN.md` (defaults to `Path("TODO_PLAN.md")`).

    Returns:
        Set of canonical `torch.*` API paths (and `torch.*(param)` / `torch.*.__constants__` tags)
        that are marked `- [ ]` in `TODO_PLAN.md`.
    """
    resolved = Path("TODO_PLAN.md") if todo_plan_path is None else todo_plan_path
    if not resolved.exists():
        return set()

    unchecked: set[str] = set()
    content = resolved.read_text(encoding="utf-8")
    for line in content.splitlines():
        if not re.match(r"^\s*-\s*\[\s\]\s+", line):
            continue
        for match in re.finditer(
            r"`((?:torch|zero_torch)\.[a-zA-Z0-9_\.]+(?:\([a-zA-Z0-9_,\s\*]+\))?)`",
            line,
        ):
            raw_path = match.group(1)
            canonical = (
                "torch." + raw_path[len("zero_torch.") :]
                if raw_path.startswith("zero_torch.")
                else raw_path
            )
            unchecked.add(canonical)
    return unchecked


def _resolve_target_symbol(api_path: str) -> tuple[bool, ResolvedSymbol]:
    """Resolves a canonical `torch.*` API path against `zero_torch` without `getattr` or `vars`.

    Args:
        api_path: Canonical `torch.*` dotted API path.

    Returns:
        Tuple `(exists, resolved_symbol)` where `exists` is True if the symbol is defined.
    """
    parts = api_path.split(".")
    if len(parts) == 2 and parts[0] == "aten":
        parts = ["torch", "ops", "aten", parts[1]]
    sym_name = parts[-1]
    if len(parts) == 3 and parts[1] == "Tensor":
        for cls in inspect.getmro(zero_torch.Tensor):
            cls_members: dict[str, ResolvedSymbol] = dict(inspect.getmembers(cls))
            if sym_name in cls_members:
                return True, cls_members[sym_name]
        return False, None

    mod_name = ".".join(["zero_torch"] + parts[1:-1])
    mod = _ZERO_TORCH_MODULES.get(mod_name)
    if mod is None:
        return False, None

    mod_vars: dict[str, ResolvedSymbol] = dict(inspect.getmembers(mod))
    if sym_name in mod_vars:
        return True, mod_vars[sym_name]
    return False, None


def _try_resolve_via_package(
    filename: str,
    resolver_fn: SnapshotResolverFn | None = None,
) -> Path | None:
    """Resolves `filename` via the installed `ml_ecosystem_snapshots` package resolver.

    Args:
        filename: Target snapshot filename (`torch_v2.16.0_cpu.json` or `aten_v2.16.0_cpu.json`).
        resolver_fn: Optional override returning either a path string or `Result[SnapshotNotFoundFault, str]`.

    Returns:
        Existing `Path` to the snapshot file if available, otherwise `None`.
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


def _resolve_snapshot_file(
    home_dir: Path | None = None,
    resolver_fn: SnapshotResolverFn | None = None,
    filename: str = TORCH_SNAPSHOT_FILENAME,
) -> Path | None:
    """Resolves the path to a canonical snapshot prioritizing `resolve_snapshot_path` unless `home_dir` is overridden.

    Args:
        home_dir: Optional override for user home directory path (checked first when explicitly provided).
        resolver_fn: Optional override returning either a path string or `Result[SnapshotNotFoundFault, str]`.
        filename: Target snapshot filename (`torch_v2.16.0_cpu.json` or `aten_v2.16.0_cpu.json`).

    Returns:
        Existing `Path` to the snapshot file if available, otherwise `None`.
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


def verify_ecosystem_snapshot(
    todo_plan_path: Path | None = None,
    home_dir: Path | None = None,
    resolver_fn: SnapshotResolverFn | None = None,
    symbol_resolver_fn: SymbolResolverFn = _resolve_target_symbol,
    signature_fn: SignatureFn = inspect.signature,
) -> list[str]:
    """Verifies that `zero_torch` implements the `ml-ecosystem-snapshots` v0.0.9 specification.

    Validates envelope & GhostRef hydration via `ProvenSnapshot[EnvelopeAndHydratedPhase]`
    when an envelope is present, and verifies module hierarchy, classes, class fields
    (`__constants__`, etc.), functions, methods (`torch.Tensor.*`), parameter names, and
    docstrings across all 8 categories (`activation`, `array`, `dataloader`, `initializer`,
    `layer`, `loss`, `optimizer`, `scheduler`).

    Args:
        todo_plan_path: Optional path to `TODO_PLAN.md`.
        home_dir: Optional override for user home directory path.
        resolver_fn: Optional override for `resolve_snapshot_path`.
        symbol_resolver_fn: Symbol lookup function (defaults to `_resolve_target_symbol`).
        signature_fn: Callable signature inspector (defaults to `inspect.signature`).

    Returns:
        List of missing or non-conformant API descriptions, or an empty list if conformant.
    """
    snap_path = _resolve_snapshot_file(home_dir=home_dir, resolver_fn=resolver_fn)
    if snap_path is None:
        return []

    raw = json.loads(snap_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return []

    env_val = prove_envelope_valid(raw)
    if isinstance(env_val, Valid):
        hyd_val = upgrade_to_hydrated(env_val.value)
        if isinstance(hyd_val, Valid):
            raw = hyd_val.value.to_wire_dict()

    categories = raw.get("categories")
    if not isinstance(categories, dict):
        return []

    unchecked = parse_todo_plan_unchecked(todo_plan_path)
    missing: list[str] = []
    target_cats = (
        "activation",
        "array",
        "dataloader",
        "initializer",
        "layer",
        "loss",
        "optimizer",
        "scheduler",
    )
    for cat in target_cats:
        items = categories.get(cat, [])
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            api_path = item.get("api_path")
            name = item.get("name")
            if not isinstance(api_path, str) or not isinstance(name, str):
                continue
            parts = api_path.split(".")
            sym_name = parts[-1]
            if (
                name in _SNAPSHOT_HELPER_EXCLUSIONS
                or sym_name in _SNAPSHOT_HELPER_EXCLUSIONS
            ):
                continue
            if api_path in unchecked:
                continue

            exists, sym_obj = symbol_resolver_fn(api_path)
            if not exists:
                missing.append(api_path)
                continue

            if isinstance(
                sym_obj, (type, FunctionType, MethodType, BuiltinFunctionType)
            ):
                doc = inspect.getdoc(sym_obj)
                if not doc and item.get("docstring"):
                    missing.append(f"{api_path}: missing docstring")

                raw_params = item.get("params")
                if isinstance(raw_params, list):
                    try:
                        sig = signature_fn(sym_obj)
                        actual_params = {
                            p.name: p
                            for p in sig.parameters.values()
                            if p.name not in ("self", "cls")
                        }
                    except (ValueError, TypeError):
                        actual_params = {}

                    cls_members = (
                        dict(inspect.getmembers(sym_obj))
                        if inspect.isclass(sym_obj)
                        else {}
                    )
                    raw_ann = cls_members.get("__annotations__")
                    cls_annotations = raw_ann if isinstance(raw_ann, dict) else {}
                    for sp in raw_params:
                        if not isinstance(sp, dict):
                            continue
                        pname_raw = sp.get("name")
                        if not isinstance(pname_raw, str):
                            continue
                        sub_names = [
                            s.strip().lstrip("\\*")
                            for s in pname_raw.split(",")
                            if s.strip()
                        ]
                        for pname in sub_names:
                            if pname in (
                                "self",
                                "cls",
                                "args",
                                "kwargs",
                                "__doc__",
                            ):
                                continue
                            field_tag = f"{api_path}.{pname}"
                            param_tag = f"{api_path}({pname})"
                            if field_tag in unchecked or param_tag in unchecked:
                                continue
                            is_class_field = pname == "__constants__" or (
                                item.get("kind") == "class"
                                and pname.startswith("_")
                                and pname not in actual_params
                            )
                            if is_class_field:
                                if pname not in cls_members:
                                    missing.append(field_tag)
                            elif (
                                pname not in actual_params
                                and f"{pname}_" not in actual_params
                                and pname not in cls_members
                                and pname not in cls_annotations
                            ):
                                missing.append(param_tag)

    return missing


def verify_aten_snapshot(
    home_dir: Path | None = None,
    resolver_fn: SnapshotResolverFn | None = None,
    symbol_resolver_fn: SymbolResolverFn = _resolve_target_symbol,
) -> list[str]:
    """Verifies that `zero_torch.ops.aten` implements all operators in `aten_v2.16.0_cpu.json`.

    Args:
        home_dir: Optional override for user home directory path.
        resolver_fn: Optional override for `resolve_snapshot_path`.
        symbol_resolver_fn: Symbol lookup function (defaults to `_resolve_target_symbol`).

    Returns:
        List of missing or undocumented `aten.*` operator descriptions, or empty list if conformant.
    """
    snap_path = _resolve_snapshot_file(
        home_dir=home_dir,
        resolver_fn=resolver_fn,
        filename=ATEN_SNAPSHOT_FILENAME,
    )
    if snap_path is None:
        return []

    raw = json.loads(snap_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return []

    env_val = prove_envelope_valid(raw)
    if isinstance(env_val, Valid):
        hyd_val = upgrade_to_hydrated(env_val.value)
        if isinstance(hyd_val, Valid):
            raw = hyd_val.value.to_wire_dict()

    categories = raw.get("categories")
    if not isinstance(categories, dict):
        return []

    seen_paths: set[str] = set()
    missing: list[str] = []
    for items in categories.values():
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            api_path = item.get("api_path")
            if not isinstance(api_path, str) or api_path in seen_paths:
                continue
            seen_paths.add(api_path)
            exists, sym_obj = symbol_resolver_fn(api_path)
            if not exists:
                missing.append(api_path)
                continue
            if (
                isinstance(
                    sym_obj, (type, FunctionType, MethodType, BuiltinFunctionType)
                )
                and not inspect.getdoc(sym_obj)
                and item.get("docstring")
            ):
                missing.append(f"{api_path}: missing docstring")
    return missing


def main(snapshot_missing_override: list[str] | None = None) -> None:
    """Checks API compliance against SEMANTIC_PLAN.md, TODO_PLAN.md, and ml-ecosystem-snapshots v0.0.11.

    Args:
        snapshot_missing_override: Optional override list for snapshot missing APIs.
    """
    if not os.path.exists("SEMANTIC_PLAN.md"):
        print("SEMANTIC_PLAN.md not found, skipping compliance check.")
        sys.exit(0)

    with open("SEMANTIC_PLAN.md", encoding="utf-8") as f:
        content = f.read()

    modules: dict[str, list[str]] = {}
    current_module: str | None = None

    for line in content.splitlines():
        m_mod = re.search(r"`([a-zA-Z0-9_\.]+)`", line)
        if line.startswith("## ") and m_mod:
            raw_mod = m_mod.group(1)
            prefix = raw_mod.split(".")[0]
            current_module = raw_mod.replace(prefix, "zero_torch", 1)
            modules.setdefault(current_module, [])
            continue
        elif line.startswith("## ") and not current_module:
            current_module = "zero_torch"
            modules[current_module] = []
            continue

        if current_module:
            m_item = re.match(r"^- \[[xX ]\] `?([a-zA-Z0-9_]+)`?(?:[: ].*)?", line)
            if m_item:
                funcs_part = m_item.group(1)
                funcs = [f.strip(" `") for f in funcs_part.split("/")]
                for fn in funcs:
                    if re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", fn):
                        modules[current_module].append(fn)

    missing: list[str] = []
    total = 0
    implemented = 0

    if not modules or all(len(funcs) == 0 for funcs in modules.values()):
        print("No parsable API targets found in SEMANTIC_PLAN.md")
        sys.exit(0)

    for mod_name, funcs in modules.items():
        if not funcs:
            continue
        mod = _ZERO_TORCH_MODULES.get(mod_name)
        if mod is None:
            missing.extend([f"{mod_name}.{f}" for f in funcs])
            total += len(funcs)
            continue

        mod_vars = dict(inspect.getmembers(mod))
        for f_name in funcs:
            total += 1
            if f_name in mod_vars:
                implemented += 1
            else:
                missing.append(f"{mod_name}.{f_name}")

    snapshot_missing = (
        verify_ecosystem_snapshot() + verify_aten_snapshot()
        if snapshot_missing_override is None
        else snapshot_missing_override
    )
    missing.extend(snapshot_missing)

    pct = (implemented / total) * 100.0 if total > 0 else 100.0

    current_todo = ""
    try:
        with open("PYTORCH_TODO.md", encoding="utf-8") as f:
            current_todo = f.read()
    except FileNotFoundError:
        current_todo = ""

    new_todo_lines: list[str] = [
        "# PYTORCH_TODO.md",
        "--- Compliance Report ---",
        f"Overall Compliance: {pct:.1f}%",
        "",
        "Breakdown by Module:",
    ]
    for mod_name, funcs in modules.items():
        if not funcs:
            continue
        prefix = ["PYTORCH", "TODO.md"][0].lower()
        orig_mod_name = mod_name.replace("zero_torch", prefix)
        mod_implemented = sum(
            1 for f_name in funcs if f"{mod_name}.{f_name}" not in missing
        )
        mod_pct = (mod_implemented / len(funcs)) * 100.0 if funcs else 100.0
        new_todo_lines.append(
            f"  - {orig_mod_name}: {mod_pct:.1f}% ({mod_implemented}/{len(funcs)})"
        )

    if missing:
        new_todo_lines.append("")
        new_todo_lines.append("Missing APIs:")
        for m in missing:
            new_todo_lines.append(f"  - {m}")

    new_todo = chr(10).join(new_todo_lines) + chr(10)

    if new_todo != current_todo:
        with open("PYTORCH_TODO.md", "w", encoding="utf-8") as f:
            f.write(new_todo)
        print("Updated PYTORCH_TODO.md.")

    if missing:
        print(
            "COMPLIANCE FAILURE: The following expected APIs are missing or not exported:"
        )
        for m in missing:
            print(f"  - {m}")
        print(f"Overall Compliance: {pct:.1f}% ({implemented}/{total})")
        sys.exit(1)
    else:
        print(f"Compliance Check Passed! 100% compliant ({implemented}/{total} APIs).")
        if new_todo != current_todo:
            sys.exit(1)
        sys.exit(0)


if __name__ == "__main__":
    main()
