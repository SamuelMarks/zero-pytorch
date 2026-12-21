"""Immutable algebraic RuntimeConfigRecord and pure Endo state transitions for zero-pytorch."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from ml_switcheroo_types import (
    DTYPE_EQ,
    DTYPE_STR_CODEC,
    DType,
    Endo,
    Eq,
    Ok,
    Pretty,
    parse_dtype_result,
)
from ml_switcheroo_types.device import (
    DEVICE_EQ,
    DEVICE_PRETTY,
    DEVICE_STR_CODEC,
    Device,
    DeviceType,
    parse_device_spec,
)

if TYPE_CHECKING:
    from typing import TypeAlias

DeterministicDebugMode: TypeAlias = Literal["default", "warn", "error"]


@dataclass(frozen=True)
class RuntimeConfigRecord:
    """Strongly typed immutable snapshot of `zero_torch` global runtime configuration.

    Attributes:
        default_device: Canonical default device string (e.g. `"cpu"`, `"cuda:0"`).
        default_dtype: Default floating-point Tier-0 `DType`.
        deterministic_debug_mode: Deterministic debug policy (`"default"`, `"warn"`, `"error"`).
        deterministic_algorithms: Whether deterministic algorithm enforcement is active.
        num_threads: Intra-op parallelism thread count (`>= 1`).
        num_interop_threads: Inter-op parallelism thread count (`>= 1`).
        anomaly_enabled: Whether autograd anomaly detection is enabled.
        rng_seed: Current deterministic PRNG seed integer.
    """

    default_device: str = "cpu"
    default_dtype: DType = DType.float32
    deterministic_debug_mode: DeterministicDebugMode = "default"
    deterministic_algorithms: bool = False
    num_threads: int = 1
    num_interop_threads: int = 1
    anomaly_enabled: bool = False
    rng_seed: int = 0


def _canonicalize_runtime_device(device: str | Device | DeviceType) -> str:
    """Canonicalize a candidate runtime device into a PyTorch device string via Tier-0 `parse_device_spec`.

    Args:
        device: Candidate device string, Tier-0 `Device`, or `DeviceType`.

    Returns:
        Canonical PyTorch device string (`'cpu'`, `'cuda:0'`, `'mps'`, `'meta'`, `'xpu'`, `'rocm'`).
    """
    if isinstance(device, DeviceType):
        return device.value
    if isinstance(device, Device):
        return DEVICE_STR_CODEC.encode(device)
    stripped = device.strip()
    parsed = parse_device_spec(stripped)
    if isinstance(parsed, Ok):
        return (
            DEVICE_PRETTY.render(parsed.value) if ":" in stripped else parsed.value.type
        )
    return stripped or "cpu"


def _canonicalize_runtime_dtype(dtype: DType | str) -> DType:
    """Canonicalize a `DType` or string alias into a Tier-0 `DType` via `parse_dtype_result`.

    Args:
        dtype: Candidate `DType` or dtype string.

    Returns:
        Canonical `DType` (falling back to `DType.float32` if unparseable).
    """
    if isinstance(dtype, DType):
        return dtype
    parsed = parse_dtype_result(dtype.strip().removeprefix("torch."))
    return parsed.value if isinstance(parsed, Ok) else DType.float32


def with_default_device(
    device: str | Device | DeviceType,
) -> Endo[RuntimeConfigRecord]:
    """Build a pure `Endo` transition setting `default_device`.

    Args:
        device: Target canonical device string, Tier-0 `Device`, or `DeviceType`.

    Returns:
        Endomorphism updating `default_device`.
    """
    resolved = _canonicalize_runtime_device(device)
    return Endo(app=lambda cfg: replace(cfg, default_device=resolved))


def with_default_dtype(dtype: DType | str) -> Endo[RuntimeConfigRecord]:
    """Build a pure `Endo` transition setting `default_dtype`.

    Args:
        dtype: Target default floating-point `DType` or dtype string.

    Returns:
        Endomorphism updating `default_dtype`.
    """
    resolved = _canonicalize_runtime_dtype(dtype)
    return Endo(app=lambda cfg: replace(cfg, default_dtype=resolved))


def with_deterministic_debug_mode(
    mode: DeterministicDebugMode,
) -> Endo[RuntimeConfigRecord]:
    """Build a pure `Endo` transition setting `deterministic_debug_mode`.

    Args:
        mode: Target deterministic debug mode literal.

    Returns:
        Endomorphism updating `deterministic_debug_mode`.
    """
    return Endo(app=lambda cfg: replace(cfg, deterministic_debug_mode=mode))


def with_deterministic_algorithms(enabled: bool) -> Endo[RuntimeConfigRecord]:
    """Build a pure `Endo` transition setting `deterministic_algorithms`.

    Args:
        enabled: Boolean flag enabling or disabling deterministic algorithms.

    Returns:
        Endomorphism updating `deterministic_algorithms`.
    """
    return Endo(app=lambda cfg: replace(cfg, deterministic_algorithms=enabled))


def with_num_threads(count: int) -> Endo[RuntimeConfigRecord]:
    """Build a pure `Endo` transition clamping `num_threads` to `>= 1`.

    Args:
        count: Requested intra-op thread count.

    Returns:
        Endomorphism updating `num_threads`.
    """
    clamped = count if count >= 1 else 1
    return Endo(app=lambda cfg: replace(cfg, num_threads=clamped))


def with_num_interop_threads(count: int) -> Endo[RuntimeConfigRecord]:
    """Build a pure `Endo` transition clamping `num_interop_threads` to `>= 1`.

    Args:
        count: Requested inter-op thread count.

    Returns:
        Endomorphism updating `num_interop_threads`.
    """
    clamped = count if count >= 1 else 1
    return Endo(app=lambda cfg: replace(cfg, num_interop_threads=clamped))


def with_anomaly_enabled(enabled: bool) -> Endo[RuntimeConfigRecord]:
    """Build a pure `Endo` transition setting `anomaly_enabled`.

    Args:
        enabled: Boolean flag enabling or disabling autograd anomaly mode.

    Returns:
        Endomorphism updating `anomaly_enabled`.
    """
    return Endo(app=lambda cfg: replace(cfg, anomaly_enabled=enabled))


def with_rng_seed(seed: int) -> Endo[RuntimeConfigRecord]:
    """Build a pure `Endo` transition setting `rng_seed`.

    Args:
        seed: Integer PRNG seed.

    Returns:
        Endomorphism updating `rng_seed`.
    """
    return Endo(app=lambda cfg: replace(cfg, rng_seed=seed))


def format_runtime_config(cfg: RuntimeConfigRecord) -> str:
    """Format a `RuntimeConfigRecord` into a deterministic diagnostic string.

    Args:
        cfg: Runtime configuration record.

    Returns:
        Human-readable summary string.
    """
    dtype_str = DTYPE_STR_CODEC.encode(cfg.default_dtype)
    return (
        f"RuntimeConfigRecord(device={cfg.default_device!r}, dtype={dtype_str!r}, "
        f"debug_mode={cfg.deterministic_debug_mode!r}, deterministic={cfg.deterministic_algorithms}, "
        f"threads={cfg.num_threads}/{cfg.num_interop_threads}, anomaly={cfg.anomaly_enabled}, "
        f"seed={cfg.rng_seed})"
    )


def _runtime_configs_equal(lhs: RuntimeConfigRecord, rhs: RuntimeConfigRecord) -> bool:
    """Compare two `RuntimeConfigRecord` values using Tier-0 `DTYPE_EQ` and `DEVICE_EQ` when applicable.

    Args:
        lhs: Left runtime configuration snapshot.
        rhs: Right runtime configuration snapshot.

    Returns:
        `True` when all runtime configuration fields agree.
    """
    return (
        lhs.default_device == rhs.default_device
        and DTYPE_EQ.eq(lhs.default_dtype, rhs.default_dtype)
        and lhs.deterministic_debug_mode == rhs.deterministic_debug_mode
        and lhs.deterministic_algorithms == rhs.deterministic_algorithms
        and lhs.num_threads == rhs.num_threads
        and lhs.num_interop_threads == rhs.num_interop_threads
        and lhs.anomaly_enabled == rhs.anomaly_enabled
        and lhs.rng_seed == rhs.rng_seed
    )


RUNTIME_CONFIG_EQ: Eq[RuntimeConfigRecord] = Eq(eq=_runtime_configs_equal)
RUNTIME_CONFIG_PRETTY: Pretty[RuntimeConfigRecord] = Pretty(
    render=format_runtime_config
)


@dataclass
class _RuntimeStateCell:
    """Single-field typed state cell holding the current `RuntimeConfigRecord`."""

    current: RuntimeConfigRecord


_GLOBAL_RUNTIME_CELL = _RuntimeStateCell(current=RuntimeConfigRecord())


def get_runtime_config() -> RuntimeConfigRecord:
    """Read the current immutable `RuntimeConfigRecord`.

    Returns:
        Current `RuntimeConfigRecord` snapshot.
    """
    return _GLOBAL_RUNTIME_CELL.current


def apply_runtime_endo(transition: Endo[RuntimeConfigRecord]) -> RuntimeConfigRecord:
    """Atomically apply a pure `Endo[RuntimeConfigRecord]` transition to the runtime state cell.

    Args:
        transition: Pure endomorphism over `RuntimeConfigRecord`.

    Returns:
        Updated `RuntimeConfigRecord` snapshot.
    """
    updated = transition.app(_GLOBAL_RUNTIME_CELL.current)
    _GLOBAL_RUNTIME_CELL.current = updated
    return updated


def reset_runtime_config() -> RuntimeConfigRecord:
    """Reset global runtime configuration back to default `RuntimeConfigRecord()`.

    Returns:
        Fresh default `RuntimeConfigRecord`.
    """
    default_cfg = RuntimeConfigRecord()
    _GLOBAL_RUNTIME_CELL.current = default_cfg
    return default_cfg


__all__ = [
    "DEVICE_EQ",
    "DEVICE_PRETTY",
    "DEVICE_STR_CODEC",
    "DTYPE_EQ",
    "DTYPE_STR_CODEC",
    "RUNTIME_CONFIG_EQ",
    "RUNTIME_CONFIG_PRETTY",
    "DeterministicDebugMode",
    "Device",
    "DeviceType",
    "RuntimeConfigRecord",
    "apply_runtime_endo",
    "format_runtime_config",
    "get_runtime_config",
    "reset_runtime_config",
    "with_anomaly_enabled",
    "with_default_device",
    "with_default_dtype",
    "with_deterministic_algorithms",
    "with_deterministic_debug_mode",
    "with_num_interop_threads",
    "with_num_threads",
    "with_rng_seed",
]
