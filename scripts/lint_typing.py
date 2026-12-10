"""AST-based static typing and anti-reflection linter entrypoint for zero-pytorch."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.check_typing_and_docs import main


def run_cli(main_fn: Callable[[], int] = main) -> int:
    """Execute the static typing and docstring linter entrypoint.

    Args:
        main_fn: Linter entrypoint callable returning an integer exit code.

    Returns:
        Integer exit code returned by `main_fn`.
    """
    return main_fn()


__all__ = ["main", "run_cli"]


if __name__ == "__main__":
    run_cli()
