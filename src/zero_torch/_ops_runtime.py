"""Domain module for global runtime state, RNG, threads, and deterministic mode."""

from __future__ import annotations

from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_ir import is_non_bool_int

from zero_torch._algebra.runtime_state import (
    DeterministicDebugMode,
    apply_runtime_endo,
    get_runtime_config,
    with_default_device,
    with_default_dtype,
    with_deterministic_algorithms,
    with_deterministic_debug_mode,
    with_num_interop_threads,
    with_num_threads,
)
from zero_torch._types import OpArg


def _get_default_device() -> str:
    """Returns the current default device string.

    Returns:
        Default device string (e.g. `'cpu'`).
    """
    return get_runtime_config().default_device


def _set_default_device(device: OpArg) -> None:
    """Sets the default device string via a pure `Endo[RuntimeConfigRecord]` transition.

    Args:
        device: Target device identifier.
    """
    resolved = str(device) if device is not None else "cpu"
    apply_runtime_endo(with_default_device(resolved))


def _get_default_dtype() -> DType:
    """Returns the current default floating-point `DType`.

    Returns:
        Default `DType`.
    """
    return get_runtime_config().default_dtype


def _set_default_dtype(d: OpArg) -> None:
    """Sets the default floating-point `DType` via a pure `Endo[RuntimeConfigRecord]` transition.

    Args:
        d: Target `DType` or dtype string.
    """
    if isinstance(d, DType):
        apply_runtime_endo(with_default_dtype(d))
        config.default_float_dtype = d
    else:
        try:
            dt = DType(str(d))
            apply_runtime_endo(with_default_dtype(dt))
            config.default_float_dtype = dt
        except ValueError:
            apply_runtime_endo(with_default_dtype(DType.Float32))


def _get_deterministic_debug_mode() -> str:
    """Returns the current deterministic debug mode (`'default'`, `'warn'`, `'error'`).

    Returns:
        Deterministic debug mode string.
    """
    return get_runtime_config().deterministic_debug_mode


def _set_deterministic_debug_mode(debug_mode: OpArg) -> None:
    """Sets the deterministic debug mode via a pure `Endo[RuntimeConfigRecord]` transition.

    Args:
        debug_mode: Mode int (`0`, `1`, `2`) or string (`'default'`, `'warn'`, `'error'`).
    """
    mode: DeterministicDebugMode
    if debug_mode in (1, "warn"):
        mode = "warn"
    elif debug_mode in (2, "error"):
        mode = "error"
    else:
        mode = "default"
    apply_runtime_endo(with_deterministic_debug_mode(mode))


def _are_deterministic_algorithms_enabled() -> bool:
    """Returns True if deterministic algorithms mode is enabled.

    Returns:
        Boolean flag.
    """
    return get_runtime_config().deterministic_algorithms


def _use_deterministic_algorithms(mode: OpArg) -> None:
    """Enables or disables deterministic algorithms mode.

    Args:
        mode: Boolean flag.
    """
    apply_runtime_endo(with_deterministic_algorithms(bool(mode)))


def _get_num_threads() -> int:
    """Returns the number of intra-op parallelism threads.

    Returns:
        Thread count (`>= 1`).
    """
    return get_runtime_config().num_threads


def _set_num_threads(num: OpArg) -> None:
    """Sets the number of intra-op parallelism threads.

    Args:
        num: Positive integer thread count.
    """
    resolved = num if is_non_bool_int(num) and num >= 1 else 1
    apply_runtime_endo(with_num_threads(resolved))


def _get_num_interop_threads() -> int:
    """Returns the number of inter-op parallelism threads.

    Returns:
        Inter-op thread count (`>= 1`).
    """
    return get_runtime_config().num_interop_threads


def _set_num_interop_threads(num: OpArg) -> None:
    """Sets the number of inter-op parallelism threads.

    Args:
        num: Positive integer thread count.
    """
    resolved = num if is_non_bool_int(num) and num >= 1 else 1
    apply_runtime_endo(with_num_interop_threads(resolved))


def _is_anomaly_enabled() -> bool:
    """Returns True if autograd anomaly detection is enabled.

    Returns:
        Boolean flag.
    """
    return get_runtime_config().anomaly_enabled
