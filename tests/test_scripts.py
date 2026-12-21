"""Comprehensive unit tests covering 100% of functions, lines, and branches in `scripts/`."""

from __future__ import annotations

import ast
import inspect
import json
import runpy
import subprocess
import sys
import types
from collections.abc import Callable
from pathlib import Path

import pytest
from ml_ecosystem_snapshots import SnapshotNotFoundFault
from ml_switcheroo_ir import Err, Ok, Result

import zero_torch
from scripts import (
    check_api_snapshots,
    check_compliance,
    check_dependencies,
    check_function_coverage,
    check_typing_and_docs,
    lint_typing,
    update_badges,
)
from scripts.check_api_snapshots import InspectableCallable
from scripts.check_compliance import ResolvedCallable, ResolvedSymbol

NL = chr(10)


class _FakeResolverModule(types.ModuleType):
    """Typed fake `ml_ecosystem_snapshots.cli.resolver` module avoiding `setattr` reflection."""

    def __init__(
        self,
        fn: Callable[[str], Result[SnapshotNotFoundFault, str] | str],
    ) -> None:
        """Initializes the fake resolver module with a typed `resolve_snapshot_path` callable.

        Args:
            fn: Resolver callable returning a path string or `Result`.
        """
        super().__init__("ml_ecosystem_snapshots.cli.resolver")
        self._fn = fn

    def resolve_snapshot_path(
        self, path: str
    ) -> Result[SnapshotNotFoundFault, str] | str:
        """Resolves a requested snapshot filename using the injected callback.

        Args:
            path: Requested snapshot filename.

        Returns:
            Resolved path string or `Result`.
        """
        return self._fn(path)


def test_check_api_snapshots_generate() -> None:
    """Covers `generate_snapshot` including ImportError fallback and `ValueError` signature fallback."""
    orig_signature = inspect.signature
    fake_calls = {"count": 0}

    def normal_fn() -> None:
        """Sample function."""

    class NormalClass:
        """Sample class."""

    def fake_signature(obj: InspectableCallable) -> inspect.Signature:
        """Raises `ValueError` on the second call to test the `except ValueError` branch.

        Args:
            obj: Callable or class to inspect.

        Returns:
            Inspect signature.
        """
        if fake_calls["count"] > 0:
            raise ValueError("no signature")
        fake_calls["count"] += 1
        assert callable(obj)
        return orig_signature(obj)

    snap = check_api_snapshots.generate_snapshot(
        members_override=[
            ("_private", normal_fn),
            ("NestedSequence", NormalClass),
            ("DType", NormalClass),
            ("normal_fn", normal_fn),
            ("bad_sig_fn", normal_fn),
        ],
        force_import_fallback=True,
        signature_fn=fake_signature,
    )
    assert (
        "DType(value, names=None, *, module=None, qualname=None, type=None, start=1)"
        in snap
    )
    assert "normal_fn()" in snap
    assert "bad_sig_fn(...)" in snap


def test_check_api_snapshots_load_version(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Covers all branches of `load_ecosystem_snapshot` and `load_ecosystem_snapshot_version`.

    Args:
        monkeypatch: Pytest fixture for patching `sys.modules`.
        tmp_path: Temporary directory path fixture.
    """
    # 1. Valid v2.0.0 envelope exercising `ProvenSnapshot[EnvelopeAndHydratedPhase]` branch
    proven_file = tmp_path / "proven_torch.json"
    proven_file.write_text(
        json.dumps(
            {
                "schema_version": "2.0.0",
                "target": "torch",
                "version": "2.16.0+cpu",
                "categories": {
                    "array": [
                        {
                            "name": "abs",
                            "api_path": "torch.abs",
                            "kind": "function",
                            "params": [],
                        },
                        {
                            "name": "inv",
                            "api_path": "torch.linalg.inv",
                            "kind": "function",
                            "params": [],
                        },
                        {
                            "name": "empty_path",
                            "api_path": "",
                            "kind": "function",
                            "params": [],
                        },
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    ver_p, top_p = check_api_snapshots.load_ecosystem_snapshot(
        home_dir=tmp_path,
        resolver_fn=lambda _name: Ok(str(proven_file)),
    )
    assert ver_p == "2.16.0+cpu"
    assert top_p == {"abs"}

    # 1b. Envelope valid (`schema_version == 2.0.0`), but hydration invalid (bad category name) -> falls back cleanly
    hyd_invalid_file = tmp_path / "hyd_invalid.json"
    hyd_invalid_file.write_text(
        json.dumps(
            {
                "schema_version": "2.0.0",
                "target": "torch",
                "version": "2.16.0",
                "categories": {
                    "INVALID CATEGORY!": [
                        {
                            "name": "abs",
                            "api_path": "torch.abs",
                            "kind": "function",
                            "params": [],
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    ver_hi, top_hi = check_api_snapshots.load_ecosystem_snapshot(
        home_dir=tmp_path,
        resolver_fn=lambda _name: str(hyd_invalid_file),
    )
    assert ver_hi == "2.16.0"
    assert top_hi == {"abs"}

    # 2. Fallback synthetic JSON dict without schema_version envelope
    resolved_file = tmp_path / "resolved_torch.json"
    resolved_file.write_text(
        json.dumps(
            {
                "version": "2.16.0",
                "categories": {
                    "array": [
                        {"api_path": "torch.abs"},
                        {"api_path": "torch.linalg.inv"},
                        {"api_path": 123},
                        "not_a_dict",
                    ],
                    "bad_cat": "not_a_list",
                },
            }
        ),
        encoding="utf-8",
    )
    assert (
        check_api_snapshots.load_ecosystem_snapshot_version(
            home_dir=tmp_path,
            resolver_fn=lambda _name: str(resolved_file),
        )
        == "2.16.0"
    )
    ver, top_level = check_api_snapshots.load_ecosystem_snapshot(
        home_dir=tmp_path,
        resolver_fn=lambda _name: str(resolved_file),
    )
    assert ver == "2.16.0"
    assert top_level == {"abs"}

    # 3. Resolver returns `Err(SnapshotNotFoundFault)`
    assert (
        check_api_snapshots.load_ecosystem_snapshot_version(
            home_dir=tmp_path,
            resolver_fn=lambda name: Err(
                SnapshotNotFoundFault(target=name, version=None, searched_paths=())
            ),
        )
        is None
    )

    # 4. Resolver resolves to non-existent file
    assert (
        check_api_snapshots.load_ecosystem_snapshot_version(
            home_dir=tmp_path,
            resolver_fn=lambda _name: str(tmp_path / "nonexistent.json"),
        )
        is None
    )

    # 5. Resolver raises ImportError
    def raise_import_err(_name: str) -> str:
        """Simulates `ImportError` inside `load_ecosystem_snapshot`.

        Args:
            _name: Snapshot name.

        Returns:
            Never returns.
        """
        raise ImportError("no resolver")

    assert (
        check_api_snapshots.load_ecosystem_snapshot_version(
            home_dir=tmp_path,
            resolver_fn=raise_import_err,
        )
        is None
    )

    # 6. Default resolver branch when `resolver_fn is None`
    fake_resolver = _FakeResolverModule(lambda _name: Ok(str(resolved_file)))
    monkeypatch.setitem(
        sys.modules, "ml_ecosystem_snapshots.cli.resolver", fake_resolver
    )
    assert (
        check_api_snapshots.load_ecosystem_snapshot_version(home_dir=tmp_path)
        == "2.16.0"
    )

    # 7. Cache file exists directly under ~/.cache/...
    cache_dir = tmp_path / ".cache" / "ml_ecosystem_snapshots" / "snapshots"
    cache_dir.mkdir(parents=True)
    cache_file = cache_dir / check_api_snapshots.TORCH_SNAPSHOT_FILENAME

    # Non-dict JSON
    cache_file.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    assert (
        check_api_snapshots.load_ecosystem_snapshot_version(home_dir=tmp_path) is None
    )

    # Dict with non-str version and non-dict categories
    cache_file.write_text(
        json.dumps({"version": 123, "categories": []}), encoding="utf-8"
    )
    assert (
        check_api_snapshots.load_ecosystem_snapshot_version(home_dir=tmp_path) is None
    )

    # 8. home_dir is None: package resolver prioritized over ~/.cache, with ~/.cache fallback
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    assert (
        check_api_snapshots.load_ecosystem_snapshot_version(
            home_dir=None,
            resolver_fn=lambda _name: Ok(str(resolved_file)),
        )
        == "2.16.0"
    )
    cache_file.write_text(
        json.dumps({"version": "2.16.0-cache", "categories": {}}),
        encoding="utf-8",
    )
    assert (
        check_api_snapshots.load_ecosystem_snapshot_version(
            home_dir=None,
            resolver_fn=lambda name: Err(
                SnapshotNotFoundFault(target=name, version=None, searched_paths=())
            ),
        )
        == "2.16.0-cache"
    )
    cache_file.unlink()
    assert (
        check_api_snapshots.load_ecosystem_snapshot_version(
            home_dir=None,
            resolver_fn=lambda name: Err(
                SnapshotNotFoundFault(target=name, version=None, searched_paths=())
            ),
        )
        is None
    )

    # 9. ATen snapshot loading & exported names helper
    aten_names = check_api_snapshots.generate_aten_exported_names()
    assert "abs" in aten_names and "softshrink_backward" in aten_names
    aten_sample = tmp_path / "aten_sample.json"
    aten_sample.write_text(
        json.dumps(
            {
                "schema_version": "2.0.0",
                "target": "aten",
                "version": "2.16.0+cpu",
                "categories": {
                    "array": [
                        {
                            "name": "abs",
                            "api_path": "aten.abs",
                            "kind": "function",
                            "params": [],
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    aten_ver, aten_syms = check_api_snapshots.load_aten_snapshot(
        resolver_fn=lambda _name: Ok(str(aten_sample)),
    )
    assert aten_ver == "2.16.0+cpu"
    assert aten_syms == {"abs"}


def test_check_api_snapshots_main(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Covers all branches of `check_api_snapshots.main` and `__main__` entrypoint.

    Args:
        monkeypatch: Pytest fixture for patching working directory.
        tmp_path: Temporary directory path fixture.
    """
    monkeypatch.chdir(tmp_path)
    sample_snap = "fn()" + NL + "no_parens" + NL

    with pytest.raises(SystemExit) as exc:
        check_api_snapshots.main(
            snapshot_text=sample_snap,
            eco_data=("2.16.0", {"fn"}),
            aten_exported={"abs"},
            aten_eco_data=("2.16.0+cpu", {"abs"}),
        )
    assert exc.value.code == 0

    with pytest.raises(SystemExit) as exc2:
        check_api_snapshots.main(snapshot_text=sample_snap, eco_data=(None, {"fn"}))
    assert exc2.value.code == 0

    with pytest.raises(SystemExit) as exc3:
        check_api_snapshots.main(
            snapshot_text=sample_snap, eco_data=("2.16.0", {"fn", "missing_fn"})
        )
    assert exc3.value.code == 1

    with pytest.raises(SystemExit) as exc_aten:
        check_api_snapshots.main(
            snapshot_text=sample_snap,
            eco_data=("2.16.0", {"fn"}),
            aten_exported={"abs"},
            aten_eco_data=("2.16.0+cpu", {"abs", "missing_aten_op"}),
        )
    assert exc_aten.value.code == 1

    with pytest.raises(SystemExit) as exc4:
        runpy.run_path(
            str(Path(check_api_snapshots.__file__).resolve()), run_name="__main__"
        )
    assert exc4.value.code == 0


def test_check_compliance_verify_ecosystem_snapshot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Covers all branches of `check_compliance.verify_ecosystem_snapshot` and `_resolve_target_symbol`.

    Args:
        monkeypatch: Pytest fixture for patching `sys.modules`.
        tmp_path: Temporary directory path fixture.
    """
    # Direct tests of `_resolve_target_symbol`
    ok_t, _ = check_compliance._resolve_target_symbol("torch.Tensor.reshape")
    assert ok_t is True
    ok_aten, _ = check_compliance._resolve_target_symbol("aten.abs")
    assert ok_aten is True
    miss_t, _ = check_compliance._resolve_target_symbol(
        "torch.Tensor.nonexistent_method_xyz"
    )
    assert miss_t is False
    ok_nn, _ = check_compliance._resolve_target_symbol("torch.nn.ReLU")
    assert ok_nn is True
    miss_nn, _ = check_compliance._resolve_target_symbol("torch.nn.NonExistentSymXyz")
    assert miss_nn is False
    miss_mod, _ = check_compliance._resolve_target_symbol(
        "torch.nonexistent_submod.Sym"
    )
    assert miss_mod is False

    # 1. Cache missing and resolver raises ImportError
    def raise_import_err(_name: str) -> str:
        """Simulates `ImportError` inside `verify_ecosystem_snapshot`.

        Args:
            _name: Snapshot name.

        Returns:
            Never returns.
        """
        raise ImportError("no resolver")

    assert (
        check_compliance.verify_ecosystem_snapshot(
            home_dir=tmp_path,
            resolver_fn=raise_import_err,
        )
        == []
    )

    # 1b. Resolver returns `Err(SnapshotNotFoundFault)`
    assert (
        check_compliance.verify_ecosystem_snapshot(
            home_dir=tmp_path,
            resolver_fn=lambda name: Err(
                SnapshotNotFoundFault(target=name, version=None, searched_paths=())
            ),
        )
        == []
    )

    # 2. Resolver returns non-existent path via default `resolver_fn is None`
    fake_resolver = _FakeResolverModule(lambda _name: str(tmp_path / "missing.json"))
    monkeypatch.setitem(
        sys.modules, "ml_ecosystem_snapshots.cli.resolver", fake_resolver
    )
    assert check_compliance.verify_ecosystem_snapshot(home_dir=tmp_path) == []

    # 3. Resolver returns existing file with non-dict JSON
    resolved_file = tmp_path / "resolved.json"
    resolved_file.write_text(json.dumps([1, 2]), encoding="utf-8")
    assert (
        check_compliance.verify_ecosystem_snapshot(
            home_dir=tmp_path,
            resolver_fn=lambda _name: Ok(str(resolved_file)),
        )
        == []
    )

    # 3b. Valid v2.0.0 envelope exercising `ProvenSnapshot` hydration branch in `verify_ecosystem_snapshot`
    proven_comp = tmp_path / "proven_comp.json"
    proven_comp.write_text(
        json.dumps(
            {
                "schema_version": "2.0.0",
                "target": "torch",
                "version": "2.16.0+cpu",
                "categories": {
                    "activation": [
                        {
                            "name": "ReLU",
                            "api_path": "torch.nn.ReLU",
                            "kind": "class",
                            "docstring": "ReLU.",
                            "params": [
                                {"name": "inplace", "kind": "POSITIONAL_OR_KEYWORD"}
                            ],
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    assert (
        check_compliance.verify_ecosystem_snapshot(
            home_dir=tmp_path,
            resolver_fn=lambda _name: Ok(str(proven_comp)),
        )
        == []
    )

    # 3c. Valid envelope (`schema_version == 2.0.0`) with invalid category hydration -> falls back to raw dict
    hyd_bad_comp = tmp_path / "hyd_bad_comp.json"
    hyd_bad_comp.write_text(
        json.dumps(
            {
                "schema_version": "2.0.0",
                "target": "torch",
                "version": "2.16.0",
                "categories": {"BAD CAT!": []},
            }
        ),
        encoding="utf-8",
    )
    assert (
        check_compliance.verify_ecosystem_snapshot(
            home_dir=tmp_path,
            resolver_fn=lambda _name: str(hyd_bad_comp),
        )
        == []
    )

    # 4. Cache exists directly, categories not a dict
    cache_dir = tmp_path / ".cache" / "ml_ecosystem_snapshots" / "snapshots"
    cache_dir.mkdir(parents=True)
    cache_file = cache_dir / check_compliance.TORCH_SNAPSHOT_FILENAME
    cache_file.write_text(json.dumps({"categories": "bad"}), encoding="utf-8")
    assert check_compliance.verify_ecosystem_snapshot(home_dir=tmp_path) == []

    # 4b. home_dir is None package-first & ~/.cache fallback + verify_aten_snapshot branches
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    assert (
        check_compliance.verify_ecosystem_snapshot(
            home_dir=None,
            resolver_fn=lambda _name: Ok(str(proven_comp)),
        )
        == []
    )
    assert (
        check_compliance.verify_ecosystem_snapshot(
            home_dir=None,
            resolver_fn=lambda name: Err(
                SnapshotNotFoundFault(target=name, version=None, searched_paths=())
            ),
        )
        == []
    )
    cache_file.unlink()
    assert (
        check_compliance.verify_ecosystem_snapshot(
            home_dir=None,
            resolver_fn=lambda name: Err(
                SnapshotNotFoundFault(target=name, version=None, searched_paths=())
            ),
        )
        == []
    )

    assert (
        check_compliance.verify_aten_snapshot(
            home_dir=tmp_path,
            resolver_fn=lambda name: Err(
                SnapshotNotFoundFault(target=name, version=None, searched_paths=())
            ),
        )
        == []
    )
    assert (
        check_compliance.verify_aten_snapshot(
            home_dir=tmp_path,
            resolver_fn=lambda _name: str(resolved_file),
        )
        == []
    )
    aten_bad_cat = tmp_path / "aten_bad_cat.json"
    aten_bad_cat.write_text(json.dumps({"categories": "bad"}), encoding="utf-8")
    assert (
        check_compliance.verify_aten_snapshot(
            home_dir=tmp_path,
            resolver_fn=lambda _name: str(aten_bad_cat),
        )
        == []
    )
    aten_hyd_bad = tmp_path / "aten_hyd_bad.json"
    aten_hyd_bad.write_text(
        json.dumps(
            {
                "schema_version": "2.0.0",
                "target": "aten",
                "version": "2.16.0+cpu",
                "categories": {"BAD CAT!": []},
            }
        ),
        encoding="utf-8",
    )
    assert (
        check_compliance.verify_aten_snapshot(
            home_dir=tmp_path,
            resolver_fn=lambda _name: str(aten_hyd_bad),
        )
        == []
    )

    aten_proven = tmp_path / "aten_proven.json"
    aten_proven.write_text(
        json.dumps(
            {
                "schema_version": "2.0.0",
                "target": "aten",
                "version": "2.16.0+cpu",
                "categories": {
                    "array": [
                        {
                            "name": "abs",
                            "api_path": "aten.abs",
                            "kind": "function",
                            "docstring": "ATen abs.",
                            "params": [],
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    assert (
        check_compliance.verify_aten_snapshot(
            home_dir=tmp_path,
            resolver_fn=lambda _name: Ok(str(aten_proven)),
        )
        == []
    )

    def _no_doc_fn() -> None:
        """Temporary docstring cleared at runtime to test missing docstring detection."""
        return None

    _no_doc_fn.__doc__ = None

    aten_synth = tmp_path / "aten_synth.json"
    aten_synth.write_text(
        json.dumps(
            {
                "categories": {
                    "bad_list": "not_a_list",
                    "array": [
                        "not_a_dict",
                        {"api_path": 123},
                        {
                            "api_path": "aten.abs",
                            "docstring": "ok",
                        },
                        {
                            "api_path": "aten.abs",
                            "docstring": "duplicate_skipped",
                        },
                        {
                            "api_path": "aten.nonexistent_xyz",
                            "docstring": "missing",
                        },
                        {
                            "api_path": "aten.undoc_op",
                            "docstring": "needs doc",
                        },
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    aten_issues = check_compliance.verify_aten_snapshot(
        home_dir=tmp_path,
        resolver_fn=lambda _name: str(aten_synth),
        symbol_resolver_fn=lambda p: (
            (True, _no_doc_fn)
            if p == "aten.undoc_op"
            else check_compliance._resolve_target_symbol(p)
        ),
    )
    assert aten_issues == ["aten.nonexistent_xyz", "aten.undoc_op: missing docstring"]

    # 5. Categories with all item variants, TODO_PLAN.md unchecked items, Tensor methods, docstrings, fields, and params
    todo_plan = tmp_path / "TODO_PLAN.md"
    todo_plan.write_text(
        NL.join(
            [
                "# Heading",
                "- [x] `torch.nn.ReLU`",
                "- [ ] `torch.nn.PlannedSym`",
                "- [ ] `zero_torch.nn.CELU.__constants__`",
                "- [ ] `torch.nn.CELU(planned_param)`",
            ]
        )
        + NL,
        encoding="utf-8",
    )
    assert check_compliance.parse_todo_plan_unchecked(todo_plan) == {
        "torch.nn.PlannedSym",
        "torch.nn.CELU.__constants__",
        "torch.nn.CELU(planned_param)",
    }
    assert check_compliance.parse_todo_plan_unchecked(tmp_path / "no_todo.md") == set()

    def undoc_callable() -> None:
        """Temporary docstring cleared at runtime to test missing docstring detection."""
        return None

    undoc_callable.__doc__ = None

    synthetic_symbols: dict[str, tuple[bool, ResolvedSymbol]] = {
        "torch.nn._test_undoc_fn": (True, undoc_callable),
        "torch.nn._test_builtin_int": (True, int),
        "torch.nn._test_non_callable": (True, 42),
    }

    def custom_symbol_resolver(api_path: str) -> tuple[bool, ResolvedSymbol]:
        """Resolves synthetic test symbols or delegates to `_resolve_target_symbol`.

        Args:
            api_path: Canonical `torch.*` API path.

        Returns:
            Tuple `(exists, symbol)`.
        """
        if api_path in synthetic_symbols:
            return synthetic_symbols[api_path]
        return check_compliance._resolve_target_symbol(api_path)

    orig_sig = inspect.signature

    def fake_sig(obj: ResolvedCallable) -> inspect.Signature:
        """Raises `ValueError` for `int` to cover the `except (ValueError, TypeError)` branch.

        Args:
            obj: Callable being inspected.

        Returns:
            Signature object.
        """
        if obj is int:
            raise ValueError("no signature for builtin int")
        return orig_sig(obj)

    payload = {
        "categories": {
            "activation": "not_a_list",
            "dataloader": [
                "not_a_dict",
                {"api_path": 123, "name": "bad"},
                {"api_path": "torch.nn.Foo", "name": 123},
                {"api_path": "torch.nn.Tensor", "name": "Tensor"},
                {"api_path": "torch.nn.Tensor", "name": "AliasForTensor"},
                {"api_path": "torch.nn.PlannedSym", "name": "PlannedSym"},
                {"api_path": "torch.Tensor.reshape", "name": "reshape"},
                {
                    "api_path": "torch.Tensor.nonexistent_method",
                    "name": "nonexistent_method",
                },
                {
                    "api_path": "torch.nn._test_undoc_fn",
                    "name": "_test_undoc_fn",
                    "docstring": "Expected doc.",
                    "params": "not_a_list",
                },
                {
                    "api_path": "torch.nn._test_builtin_int",
                    "name": "_test_builtin_int",
                    "docstring": "",
                    "params": [{"name": "x"}],
                },
                {
                    "api_path": "torch.nn._test_non_callable",
                    "name": "_test_non_callable",
                },
                {
                    "api_path": "torch.nn.ReLU",
                    "name": "ReLU",
                    "kind": "class",
                    "docstring": "ReLU doc.",
                    "params": [
                        "not_a_dict",
                        {"name": 123},
                        {"name": "self"},
                        {"name": "inplace"},
                        {"name": "__module__"},
                        {"name": "_missing_const"},
                    ],
                },
                {
                    "api_path": "torch.nn.CELU",
                    "name": "CELU",
                    "kind": "class",
                    "docstring": "CELU doc.",
                    "params": [
                        {"name": "__constants__"},
                        {"name": "planned_param"},
                        {"name": "missing_param"},
                        {"name": "forward"},
                    ],
                },
                {"api_path": "torch.nn.NonExistentSym", "name": "NonExistentSym"},
                {
                    "api_path": "torch.nonexistent_submod.Sym",
                    "name": "Sym",
                },
            ],
        }
    }
    cache_file.write_text(json.dumps(payload), encoding="utf-8")
    missing = check_compliance.verify_ecosystem_snapshot(
        todo_plan_path=todo_plan,
        home_dir=tmp_path,
        symbol_resolver_fn=custom_symbol_resolver,
        signature_fn=fake_sig,
    )
    assert missing == [
        "torch.Tensor.nonexistent_method",
        "torch.nn._test_undoc_fn: missing docstring",
        "torch.nn._test_builtin_int(x)",
        "torch.nn.ReLU._missing_const",
        "torch.nn.CELU(missing_param)",
        "torch.nn.NonExistentSym",
        "torch.nonexistent_submod.Sym",
    ]


def test_check_compliance_main(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Covers all branches of `check_compliance.main` and `__main__` entrypoint.

    Args:
        monkeypatch: Pytest fixture for patching working directory.
        tmp_path: Temporary directory path fixture.
    """
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit) as exc1:
        check_compliance.main(snapshot_missing_override=[])
    assert exc1.value.code == 0

    (tmp_path / "SEMANTIC_PLAN.md").write_text(
        NL.join(["## Overview", "## `torch.nn`", "- [x] `123invalid`", "Just text"]),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exc2:
        check_compliance.main(snapshot_missing_override=[])
    assert exc2.value.code == 0

    plan_pass = NL.join(
        [
            "- [x] `ignored_before_header`",
            "## General",
            "## SecondHeaderWithoutModule",
            "## `torch.nn`",
            "## `torch`",
            "## `torch`",
            "- [x] `abs`",
            "- [x] `123bad`",
            "Not a list item",
        ]
    )
    (tmp_path / "SEMANTIC_PLAN.md").write_text(plan_pass, encoding="utf-8")
    with pytest.raises(SystemExit) as exc3:
        check_compliance.main(snapshot_missing_override=[])
    assert exc3.value.code == 1
    assert (tmp_path / "PYTORCH_TODO.md").exists()

    with pytest.raises(SystemExit) as exc4:
        check_compliance.main(snapshot_missing_override=[])
    assert exc4.value.code == 0

    plan_fail = NL.join(
        [
            "## `torch.nonexistent_mod`",
            "- [ ] `foo`",
            "## `torch`",
            "- [x] `abs`",
            "- [ ] `missing_fn`",
        ]
    )
    (tmp_path / "SEMANTIC_PLAN.md").write_text(plan_fail, encoding="utf-8")
    with pytest.raises(SystemExit) as exc5:
        check_compliance.main(snapshot_missing_override=[])
    assert exc5.value.code == 1

    with pytest.raises(SystemExit) as exc5b:
        check_compliance.main(snapshot_missing_override=[])
    assert exc5b.value.code == 1

    (tmp_path / "SEMANTIC_PLAN.md").unlink()
    with pytest.raises(SystemExit) as exc7:
        runpy.run_path(
            str(Path(check_compliance.__file__).resolve()), run_name="__main__"
        )
    assert exc7.value.code == 0


def test_check_dependencies(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Covers 100% of functions, lines, and branches in `scripts/check_dependencies.py`.

    Args:
        monkeypatch: Pytest fixture for patching working directory.
        tmp_path: Temporary directory path fixture.
    """
    assert check_dependencies.is_std_lib("") is True
    assert check_dependencies.is_std_lib("importlib") is True
    assert (
        check_dependencies.is_std_lib("math", stdlib_names=frozenset({"math", "os"}))
        is True
    )
    assert (
        check_dependencies.is_std_lib(
            "nonexistent_third_party_pkg", stdlib_names=frozenset({"math", "os"})
        )
        is False
    )

    assert check_dependencies.is_std_lib("os", stdlib_names=frozenset()) is True
    assert (
        check_dependencies.is_std_lib("unknown_pkg", stdlib_names=frozenset()) is False
    )

    assert (
        check_dependencies.extract_constant_string(ast.Constant(value="abc")) == "abc"
    )
    assert check_dependencies.extract_constant_string(ast.Constant(value=123)) is None

    syntax_err_file = tmp_path / "syntax_err.py"
    syntax_err_file.write_text("def broken(:" + NL, encoding="utf-8")
    assert check_dependencies.check_file(syntax_err_file) is True

    clean_file = tmp_path / "clean.py"
    clean_file.write_text(
        NL.join(
            [
                "import os",
                "import pydantic.main",
                "from . import sibling",
                "from os import path",
                "__import__('os')",
                "builtins.__import__('json')",
                "importlib.import_module('zero_torch')",
                "sys.modules.get('os')",
                "sys.modules['os']",
                "other_func('foo')",
            ]
        )
        + NL,
        encoding="utf-8",
    )
    assert check_dependencies.check_file(clean_file) is True

    bad_file = tmp_path / "bad.py"
    bad_file.write_text(
        NL.join(
            [
                "import disallowed_pkg",
                "from disallowed_pkg2 import something",
                "__import__('disallowed_pkg3')",
                "builtins.__import__('disallowed_pkg4')",
                "__import__(var_name)",
                "__import__()",
                "importlib.import_module('disallowed_pkg5')",
                "sys.modules.get('disallowed_pkg6')",
                "sys.modules.pop(var_name)",
                "sys.modules['disallowed_pkg7']",
                "sys.modules[var_name]",
            ]
        )
        + NL,
        encoding="utf-8",
    )
    assert check_dependencies.check_file(bad_file) is False

    monkeypatch.chdir(tmp_path)
    assert check_dependencies.main() == 0

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "ok.py").write_text("import os" + NL, encoding="utf-8")

    # Verify `ml_ecosystem_snapshots` and `ml_switcheroo` are forbidden in `src/`
    src_eco = src_dir / "bad_eco.py"
    src_eco.write_text("import ml_ecosystem_snapshots" + NL, encoding="utf-8")
    assert check_dependencies.check_file(src_eco) is False
    src_eco.unlink()

    src_sw = src_dir / "bad_sw.py"
    src_sw.write_text("import ml_switcheroo" + NL, encoding="utf-8")
    assert check_dependencies.check_file(src_sw) is False
    src_sw.unlink()

    with pytest.raises(SystemExit) as exc0:
        check_dependencies.main()
    assert exc0.value.code == 0

    # Verify `ml_ecosystem_snapshots` is allowed in `scripts/` and `tests/`, while `ml_switcheroo` is rejected
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    script_eco = scripts_dir / "ok_eco.py"
    script_eco.write_text("import ml_ecosystem_snapshots" + NL, encoding="utf-8")
    assert check_dependencies.check_file(script_eco) is True

    parity_dir = tmp_path / "tests" / "pytorch_official"
    parity_dir.mkdir(parents=True)
    parity_file = parity_dir / "test_parity.py"
    parity_file.write_text(
        "import pytest"
        + NL
        + "import ml_ecosystem_snapshots"
        + NL
        + "import torch as real_torch"
        + NL,
        encoding="utf-8",
    )
    assert check_dependencies.check_file(parity_file) is True

    non_parity_test = tmp_path / "tests" / "test_other.py"
    non_parity_test.write_text("import ml_switcheroo" + NL, encoding="utf-8")
    assert check_dependencies.check_file(non_parity_test) is False
    non_parity_test.unlink()

    with pytest.raises(SystemExit) as exc1:
        check_dependencies.main()
    assert exc1.value.code == 0

    (src_dir / "bad.py").write_text("import forbidden_mod" + NL, encoding="utf-8")
    with pytest.raises(SystemExit) as exc2:
        check_dependencies.main()
    assert exc2.value.code == 1

    (src_dir / "bad.py").unlink()
    with pytest.raises(SystemExit) as exc3:
        runpy.run_path(
            str(Path(check_dependencies.__file__).resolve()), run_name="__main__"
        )
    assert exc3.value.code == 0


def test_check_typing_and_docs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Covers 100% of functions, lines, and branches in `scripts/check_typing_and_docs.py`.

    Args:
        monkeypatch: Pytest fixture for patching working directory.
        tmp_path: Temporary directory path fixture.
    """
    assert check_typing_and_docs._is_none_return(None) is True
    assert check_typing_and_docs._is_none_return(ast.Constant(value=None)) is True
    assert check_typing_and_docs._is_none_return(ast.Constant(value="None")) is True
    assert check_typing_and_docs._is_none_return(ast.Name(id="None")) is True
    assert check_typing_and_docs._is_none_return(ast.Name(id="NoReturn")) is True
    assert check_typing_and_docs._is_none_return(ast.Name(id="int")) is False

    doc_sample = NL.join(
        [
            "Summary.",
            "",
            "Args:",
            "    a (int): First arg.",
            "      continuation line",
            "",
            "    *args: Varargs.",
            "    **kwargs: Kwargs.",
            "Returns:",
            "    int: Result.",
        ]
    )
    assert check_typing_and_docs._extract_documented_args(doc_sample) == {
        "a",
        "args",
        "kwargs",
    }

    viol_file = tmp_path / "test_violations.py"
    ti_tag = ": ".join(["type", "ignore"])
    pnc_tag = ": ".join(["pragma", "no cover"])
    noqa_tag = "# " + "noqa"
    viol_lines = [
        "# " + ti_tag,
        "# " + pnc_tag,
        noqa_tag,
        "from typing import " + "Any, " + "cast, List",
        "from operator import " + "attrgetter",
        "x = " + "Any",
        "d = " + "__dict__",
        "a = obj." + "__dict__",
        "cls_ref = obj." + "__class__",
        "c = " + "cast(int, 1)",
        "v = " + "vars(obj)",
        "ag = operator." + "attrgetter('x')",
        "g = typing." + "cast(int, 1)",
        "g2 = (1)." + "getattr('x')",
        "ok_call = len([])",
        "_" + "pass = 1",
        "_ = 1",
        "assert " + "True",
        "y = 1",
        "class UndocClass:",
        "    pass",
        "class DocClass:",
        '    """Doc."""',
        "    def " + "__getattr__(self, name: str) -> int:",
        '        """Doc.'
        + NL
        + NL
        + "        Args:"
        + NL
        + "            name: n."
        + NL
        + NL
        + "        Returns:"
        + NL
        + "            int."
        + NL
        + '        """',
        "        return 1",
        "    @overload",
        "    def ov(self, x: int) -> int: ...",
        "def undoc_fn(a, b: " + "object, *args, **kwargs):",
        "    return 1",
        "def bad_doc_fn(a: int, *args: int, **kwargs: int) -> int:",
        '    """Summary without Args or Returns."""',
        "    return a",
        "def bad_tg_true(x: int) -> TypeGuard[int]:",
        '    """Doc.'
        + NL
        + NL
        + "    Args:"
        + NL
        + "        x: val."
        + NL
        + NL
        + "    Returns:"
        + NL
        + "        bool."
        + NL
        + '        """',
        "    x = 1",
        "    return True",
        "def bad_tg_boolop(x: int) -> TypeGuard[int]:",
        '    """Doc.'
        + NL
        + NL
        + "    Args:"
        + NL
        + "        x: val."
        + NL
        + NL
        + "    Returns:"
        + NL
        + "        bool."
        + NL
        + '    """',
        "    return x > 0 or True",
    ]
    viol_file.write_text(NL.join(viol_lines) + NL, encoding="utf-8")
    errs = check_typing_and_docs.check_file(viol_file)
    assert len(errs) >= 22

    stub_viol = tmp_path / "bad_stub.pyi"
    stub_viol.write_text(
        NL.join(
            [
                '"""Stub doc."""',
                "class Foo:",
                '    def __init__(self, x: int | None = "```(None)```") -> None: ...',
            ]
        )
        + NL,
        encoding="utf-8",
    )
    stub_errs = check_typing_and_docs.check_file(stub_viol)
    assert len(stub_errs) == 1
    assert "malformed scraped docstring default" in stub_errs[0]
    stub_viol.unlink()

    exempt_dir = tmp_path / "exempt"
    exempt_dir.mkdir()
    exempt_file = exempt_dir / "check_typing_and_docs.py"
    exempt_file.write_text(
        NL.join(
            [
                '"""Module doc."""',
                "# " + ti_tag,
                "# " + pnc_tag,
                noqa_tag,
            ]
        )
        + NL,
        encoding="utf-8",
    )
    assert check_typing_and_docs.check_file(exempt_file) == []

    nn_mod_file = exempt_dir / "module.py"
    nn_mod_file.write_text(
        NL.join(
            [
                '"""NN module doc."""',
                "class Mod:",
                '    """Doc."""',
                "    def " + "__getattr__(self, name: str) -> int:",
                '        """Doc.'
                + NL
                + NL
                + "        Args:"
                + NL
                + "            name: n."
                + NL
                + NL
                + "        Returns:"
                + NL
                + "            int."
                + NL
                + '        """',
                "        return 1",
                "    def " + "__setattr__(self, name: str, val: int) -> None:",
                '        """Doc.'
                + NL
                + NL
                + "        Args:"
                + NL
                + "            name: n."
                + NL
                + "            val: v."
                + NL
                + '        """',
                "        super()." + "__setattr__(name, val)",
            ]
        )
        + NL,
        encoding="utf-8",
    )
    assert check_typing_and_docs.check_file(nn_mod_file) == []

    nn_mod_bad = exempt_dir / "module.py"
    nn_mod_bad.write_text(
        NL.join(
            [
                '"""NN module doc."""',
                "class ModBad:",
                '    """Doc."""',
                "    def " + "__delattr__(self, name: str) -> None:",
                '        """Doc.'
                + NL
                + NL
                + "        Args:"
                + NL
                + "            name: n."
                + NL
                + '        """',
                "        _ = self." + "__dict__",
            ]
        )
        + NL,
        encoding="utf-8",
    )
    assert len(check_typing_and_docs.check_file(nn_mod_bad)) == 2
    nn_mod_bad.unlink()

    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc1:
        check_typing_and_docs.main()
    assert exc1.value.code == 0

    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    many_viols = ["x = " + "Any" for _ in range(205)]
    (scripts_dir / "many.py").write_text(NL.join(many_viols) + NL, encoding="utf-8")
    with pytest.raises(SystemExit) as exc2:
        check_typing_and_docs.main()
    assert exc2.value.code == 1

    (scripts_dir / "many.py").write_text("x = " + "Any" + NL, encoding="utf-8")
    with pytest.raises(SystemExit) as exc2b:
        check_typing_and_docs.main()
    assert exc2b.value.code == 1

    (scripts_dir / "many.py").write_text('"""Clean module."""' + NL, encoding="utf-8")
    with pytest.raises(SystemExit) as exc3:
        runpy.run_path(
            str(Path(check_typing_and_docs.__file__).resolve()), run_name="__main__"
        )
    assert exc3.value.code == 0


def test_update_badges(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Covers 100% of functions, lines, and branches in `scripts/update_badges.py`.

    Args:
        monkeypatch: Pytest fixture for patching working directory.
        tmp_path: Temporary directory path fixture.
    """
    assert update_badges.get_color(100.0) == "brightgreen"
    assert update_badges.get_color(95.0) == "green"
    assert update_badges.get_color(85.0) == "yellowgreen"
    assert update_badges.get_color(75.0) == "yellow"
    assert update_badges.get_color(65.0) == "orange"
    assert update_badges.get_color(50.0) == "red"

    assert update_badges.format_cov(100.0) == "100"
    assert update_badges.format_cov(98.5) == "98.5"
    assert update_badges.get_doc_coverage() == 100.0

    # Exercise `_default_run_coverage` safely with a fast builtin command
    proc = update_badges._default_run_coverage([sys.executable, "-c", "pass"])
    assert proc.returncode == 0

    def noop_run(cmd: list[str]) -> subprocess.CompletedProcess[bytes]:
        """No-op subprocess runner avoiding invoking `coverage json` on `tmp_path`.

        Args:
            cmd: Command argument vector.

        Returns:
            Completed process with return code 0.
        """
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.chdir(tmp_path)
    assert update_badges.get_test_coverage(run_fn=noop_run) == 0.0

    cov_json = tmp_path / "coverage.json"
    cov_json.write_text(json.dumps([1, 2]), encoding="utf-8")
    assert update_badges.get_test_coverage(run_fn=noop_run) == 0.0

    cov_json.write_text(json.dumps({"totals": "bad"}), encoding="utf-8")
    assert update_badges.get_test_coverage(run_fn=noop_run) == 0.0

    cov_json.write_text(
        json.dumps({"totals": {"percent_covered": "bad"}}), encoding="utf-8"
    )
    assert update_badges.get_test_coverage(run_fn=noop_run) == 0.0

    cov_json.write_text(
        json.dumps({"totals": {"percent_covered": 100.0}}), encoding="utf-8"
    )
    assert update_badges.get_test_coverage(run_fn=noop_run) == 100.0

    assert update_badges.get_api_compliance() == 0.0

    todo_file = tmp_path / "PYTORCH_TODO.md"
    todo_file.write_text(NL.join(["# Header", "No compliance line"]), encoding="utf-8")
    assert update_badges.get_api_compliance() == 0.0

    todo_file.write_text("Overall Compliance: bad%" + NL, encoding="utf-8")
    assert update_badges.get_api_compliance() == 0.0

    todo_file.write_text("Overall Compliance: 100.0%" + NL, encoding="utf-8")
    assert update_badges.get_api_compliance() == 100.0

    update_badges.update_readme(run_fn=noop_run)

    readme = tmp_path / "README.md"
    readme.write_text(
        NL.join(
            [
                "[![Test Coverage](https://img.shields.io/badge/test_coverage-0%25-red.svg)](#)",
                "[![Doc Coverage](https://img.shields.io/badge/doc_coverage-0%25-red.svg)](#)",
                "[![API Compliance](https://img.shields.io/badge/api_compliance-0%25-red.svg)](#)",
                "[![Version](https://img.shields.io/badge/version-0.0.0-blue.svg)](#)",
            ]
        )
        + NL,
        encoding="utf-8",
    )
    update_badges.update_readme(run_fn=noop_run)
    updated = readme.read_text(encoding="utf-8")
    assert "test_coverage-100%25-brightgreen.svg" in updated
    assert "doc_coverage-100%25-brightgreen.svg" in updated
    assert "api_compliance-100%25-brightgreen.svg" in updated
    assert f"version-{zero_torch.__version__}-blue.svg" in updated

    readme.write_text(
        "[![Doc Coverage](https://img.shields.io/badge/doc_coverage-100%25-brightgreen.svg)](#)"
        + NL,
        encoding="utf-8",
    )
    update_badges.update_readme(run_fn=noop_run)
    assert "api_compliance-100%25-brightgreen.svg" in readme.read_text(encoding="utf-8")

    readme.write_text("# Title only" + NL, encoding="utf-8")
    runpy.run_path(str(Path(update_badges.__file__).resolve()), run_name="__main__")
    assert readme.read_text(encoding="utf-8") == "# Title only" + NL


def test_lint_typing_entrypoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verifies `scripts/lint_typing.py` `run_cli` delegation and `__main__` entrypoint.

    Args:
        monkeypatch: Pytest fixture for patching working directory.
        tmp_path: Temporary directory path fixture.
    """
    assert lint_typing.run_cli(main_fn=lambda: 0) == 0

    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(Path(lint_typing.__file__).resolve()), run_name="__main__")
    assert exc.value.code == 0


def test_version_packaging_and_ci_configuration() -> None:
    """Verifies `__version__`, dynamic `pyproject.toml` metadata, externalized requirements, and singular `ci.yml`."""
    repo_root = Path(__file__).resolve().parent.parent
    expected_minor = ".".join(
        check_api_snapshots.TORCH_SNAPSHOT_FILENAME.removeprefix("torch_v")
        .removesuffix("_cpu.json")
        .split(".")[:2]
    )
    assert zero_torch.__version__.startswith(f"{expected_minor}.")
    assert zero_torch.__version__ == "2.16.0"

    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    assert f'"{zero_torch.__version__}"' not in pyproject_text
    assert 'dynamic = ["version", "dependencies", "optional-dependencies"]' in (
        pyproject_text
    )
    assert "[tool.hatch.version]" in pyproject_text
    assert 'path = "src/zero_torch/__init__.py"' in pyproject_text
    assert 'files = ["requirements.txt"]' in pyproject_text
    assert 'dev = ["requirements-test.txt", "requirements-dev.txt"]' in pyproject_text
    assert 'test = ["requirements-test.txt"]' in pyproject_text

    assert (repo_root / "requirements.txt").is_file()
    assert (repo_root / "requirements-test.txt").is_file()
    assert (repo_root / "requirements-dev.txt").is_file()

    workflows = sorted((repo_root / ".github" / "workflows").glob("*.yml"))
    assert [w.name for w in workflows] == ["ci.yml"]
    ci_text = workflows[0].read_text(encoding="utf-8")
    assert "tags: [ 'v*' ]" in ci_text
    assert "startsWith(github.ref, 'refs/tags/v')" in ci_text
    assert "*-py3-none-any.whl" in ci_text
    assert "gh release" in ci_text
    assert "python -m build --no-isolation" in ci_text

    precommit_text = (repo_root / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    assert "python3 -m build --no-isolation" in precommit_text
    assert "$PWD/.venv/bin:$PATH" in precommit_text


def test_check_function_coverage_complete(tmp_path: Path) -> None:
    """Covers 100% of functions, lines, and branches in `scripts/check_function_coverage.py`.

    Args:
        tmp_path: Temporary directory path fixture.
    """
    sample_py = tmp_path / "mod_sample.py"
    sample_py.write_text(
        NL.join(
            [
                '"""Sample module."""',
                "import typing",
                "from typing import Protocol, TYPE_CHECKING, overload",
                "if TYPE_CHECKING:",
                "    def tc_only() -> int:",
                "        return 1",
                "if not TYPE_CHECKING:",
                "    def not_tc_only() -> int:",
                "        return 2",
                "class ProtoA(Protocol):",
                "    def p_ellipsis(self) -> int:",
                '        """Doc."""',
                "        ...",
                "    def p_doc_only(self) -> int:",
                '        """Doc only."""',
                "class ProtoB(typing.Protocol):",
                "    def p_concrete(self) -> int:",
                "        return 7",
                "class Concrete:",
                "    def method(self) -> int:",
                '        """Doc."""',
                "        return 42",
                "@overload",
                "def ov(x: int) -> int: ...",
                "@typing.overload",
                "def ov(x: str) -> str: ...",
                "def ov(x: int | str) -> int | str:",
                "    if isinstance(x, int):",
                "        return x + 1",
                "    return x",
                "X_CONST = 10",
            ]
        )
        + NL,
        encoding="utf-8",
    )
    parsed = ast.parse(sample_py.read_text(encoding="utf-8"))
    funcs = check_function_coverage._collect_executable_functions(parsed)
    qualnames = [q for q, _, _ in funcs]
    assert qualnames == ["ProtoB.p_concrete", "Concrete.method", "ov"]

    assert (
        check_function_coverage._extract_int_set(
            {"missing_lines": "bad"}, "missing_lines"
        )
        == set()
    )
    assert check_function_coverage._extract_int_set(
        {"executed_lines": [1, True, 3]}, "executed_lines"
    ) == {1, 3}

    # Valid 100% coverage payload (including non-existent file skip branch & non-mapping entry)
    ok_cov = tmp_path / "cov_ok.json"
    ok_payload: dict[str, check_function_coverage.JsonValue] = {
        "files": {
            str(sample_py): {
                "executed_lines": list(range(1, 35)),
                "missing_lines": [],
                "missing_branches": [],
            },
            "ghost_missing.py": {
                "executed_lines": [1],
                "missing_lines": [],
                "missing_branches": [],
            },
            "non_mapping_entry": "ignored",
        },
        "totals": {"percent_covered": 100.0},
    }
    ok_cov.write_text(json.dumps(ok_payload), encoding="utf-8")
    assert (
        check_function_coverage.verify_coverage_data(ok_payload, repo_root=tmp_path)
        == []
    )
    assert check_function_coverage.main(["--coverage-json", str(ok_cov)]) == 0

    # Failing coverage payload (missing lines, missing branches, uncovered function, < 100% total)
    bad_cov = tmp_path / "cov_bad.json"
    bad_payload: dict[str, check_function_coverage.JsonValue] = {
        "files": {
            "mod_sample.py": {
                "executed_lines": [1],
                "missing_lines": [22, 29],
                "missing_branches": [[28, 30]],
            }
        },
        "totals": {"percent_covered": 75.0},
    }
    bad_cov.write_text(json.dumps(bad_payload), encoding="utf-8")
    errs = check_function_coverage.verify_coverage_data(bad_payload, repo_root=tmp_path)
    assert len(errs) >= 4
    assert check_function_coverage.main(["--coverage-json", str(bad_cov)]) == 1

    # Empty files mapping
    assert check_function_coverage.verify_coverage_data({"files": {}}) == [
        "No measured files found in coverage report."
    ]
    # Totals not a mapping & percent_covered non-numeric branches
    assert (
        check_function_coverage.verify_coverage_data(
            {
                "files": {"ghost.py": {"executed_lines": [1], "missing_lines": []}},
                "totals": "none",
            },
            repo_root=tmp_path,
        )
        == []
    )
    assert (
        check_function_coverage.verify_coverage_data(
            {
                "files": {"ghost.py": {"executed_lines": [1], "missing_lines": []}},
                "totals": {"percent_covered": "n/a"},
            },
            repo_root=tmp_path,
        )
        == []
    )

    # Bad JSON root (list instead of dict) via file path
    list_json = tmp_path / "list.json"
    list_json.write_text("[1, 2]", encoding="utf-8")
    assert check_function_coverage.main(["--coverage-json", str(list_json)]) == 1

    # Subprocess export branches (success, non-dict JSON, and non-zero returncode)
    def ok_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        """Writes a valid JSON object to `-o` target path and returns exit code 0.

        Args:
            cmd: Subprocess command list.

        Returns:
            CompletedProcess with exit code 0.
        """
        out_path = Path(cmd[-1])
        out_path.write_text(json.dumps(ok_payload), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    gen_ok = check_function_coverage._load_or_generate_coverage_json(
        None, runner_fn=ok_runner
    )
    assert "files" in gen_ok

    def list_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        """Writes a JSON list to `-o` target path to exercise root-dict validation.

        Args:
            cmd: Subprocess command list.

        Returns:
            CompletedProcess with exit code 0.
        """
        Path(cmd[-1]).write_text("[1]", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with pytest.raises(RuntimeError):
        check_function_coverage._load_or_generate_coverage_json(
            None, runner_fn=list_runner
        )

    def fail_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        """Simulates a failed `coverage json` subprocess invocation.

        Args:
            cmd: Subprocess command list.

        Returns:
            CompletedProcess with exit code 1.
        """
        os_path = Path(cmd[-1])
        if os_path.exists():
            os_path.unlink()
        return subprocess.CompletedProcess(cmd, 1, "", "no .coverage data")

    with pytest.raises(RuntimeError):
        check_function_coverage._load_or_generate_coverage_json(
            None, runner_fn=fail_runner
        )
