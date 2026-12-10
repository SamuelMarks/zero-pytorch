"""Closed algebraic ZeroTorchDomainError sum type, catamorphisms, and PyTorch boundary projection."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar, Union

from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    format_compiler_domain_error,
)
from ml_switcheroo_ir import (
    Eq,
    Err,
    IrDomainError,
    NonEmpty,
    Pretty,
    Result,
    format_ir_domain_error,
)

if TYPE_CHECKING:
    from typing import TypeAlias

_R = TypeVar("_R")
_T = TypeVar("_T")


@dataclass(frozen=True)
class IrUpstreamDomainFault:
    """Upstream `ml-switcheroo-ir` domain failure embedded into `ZeroTorchDomainError`.

    Attributes:
        error: Closed `IrDomainError` variant from `ml-switcheroo-ir`.
    """

    error: IrDomainError


@dataclass(frozen=True)
class CompilerUpstreamDomainFault:
    """Upstream `ml-switcheroo-compiler` domain failure embedded into `ZeroTorchDomainError`.

    Attributes:
        error: Closed `CompilerDomainError` variant from `ml-switcheroo-compiler`.
    """

    error: CompilerDomainError


@dataclass(frozen=True)
class ShapeBroadcastFault:
    """Tensor shape or broadcast incompatibility variant of `ZeroTorchDomainError`.

    Attributes:
        lhs_shape: Left-hand operand shape tuple.
        rhs_shape: Right-hand operand shape tuple.
        operation: Canonical PyTorch or ATen operation name.
        detail: Human-readable explanation of the shape mismatch.
    """

    lhs_shape: tuple[int, ...]
    rhs_shape: tuple[int, ...]
    operation: str
    detail: str


@dataclass(frozen=True)
class DTypePromotionFault:
    """Element data-type promotion or conversion failure variant of `ZeroTorchDomainError`.

    Attributes:
        dtypes: Participating dtype identifier strings.
        detail: Human-readable explanation of the dtype failure.
    """

    dtypes: tuple[str, ...]
    detail: str


@dataclass(frozen=True)
class DimensionBoundsFault:
    """Out-of-range or invalid dimension index failure variant of `ZeroTorchDomainError`.

    Attributes:
        dim: Requested integer dimension index.
        ndim: Tensor rank against which `dim` was validated.
        operation: Operation name where dimension validation failed.
    """

    dim: int
    ndim: int
    operation: str


@dataclass(frozen=True)
class DeviceSpecFault:
    """Invalid PyTorch device specification variant of `ZeroTorchDomainError`.

    Attributes:
        raw_device: Unparsed raw device string.
        detail: Diagnostic explanation of why device parsing failed.
    """

    raw_device: str
    detail: str


@dataclass(frozen=True)
class StateDictKeyFault:
    """`nn.Module` `state_dict` missing or unexpected key mismatch variant of `ZeroTorchDomainError`.

    Attributes:
        missing_keys: Tuple of expected parameter/buffer keys absent from the state dict.
        unexpected_keys: Tuple of unknown keys present in the state dict.
        context: Module name or loading context description.
    """

    missing_keys: tuple[str, ...]
    unexpected_keys: tuple[str, ...]
    context: str


@dataclass(frozen=True)
class AutogradGraphFault:
    """Reverse-mode autograd graph invariant failure variant of `ZeroTorchDomainError`.

    Attributes:
        operation: Backward or autograd engine operation name.
        detail: Diagnostic explanation of the autograd graph error.
    """

    operation: str
    detail: str


@dataclass(frozen=True)
class GeneratorSeedFault:
    """PRNG generator seed or canonical state shape failure variant of `ZeroTorchDomainError`.

    Attributes:
        seed_shape: Observed seed tensor shape tuple.
        detail: Diagnostic explanation of the generator seed violation.
    """

    seed_shape: tuple[int, ...]
    detail: str


@dataclass(frozen=True)
class DistributedCollectiveFault:
    """Distributed process-group rank or collective topology failure variant of `ZeroTorchDomainError`.

    Attributes:
        group_size: Declared distributed world/group size.
        rank: Observed or requested process rank.
        detail: Diagnostic explanation of the distributed topology error.
    """

    group_size: int
    rank: int
    detail: str


@dataclass(frozen=True)
class BatchZeroTorchFault:
    """Non-empty applicative batch of `ZeroTorchDomainError` faults lifted into `Result`.

    Attributes:
        errors: Non-empty collection of constituent domain errors.
    """

    errors: NonEmpty[ZeroTorchDomainError]


ZeroTorchDomainError: TypeAlias = Union[
    IrUpstreamDomainFault,
    CompilerUpstreamDomainFault,
    ShapeBroadcastFault,
    DTypePromotionFault,
    DimensionBoundsFault,
    DeviceSpecFault,
    StateDictKeyFault,
    AutogradGraphFault,
    GeneratorSeedFault,
    DistributedCollectiveFault,
    BatchZeroTorchFault,
]


def fold_zero_torch_error(
    err: ZeroTorchDomainError,
    *,
    on_ir: Callable[[IrUpstreamDomainFault], _R],
    on_compiler: Callable[[CompilerUpstreamDomainFault], _R],
    on_shape: Callable[[ShapeBroadcastFault], _R],
    on_dtype: Callable[[DTypePromotionFault], _R],
    on_dim: Callable[[DimensionBoundsFault], _R],
    on_device: Callable[[DeviceSpecFault], _R],
    on_state_dict: Callable[[StateDictKeyFault], _R],
    on_autograd: Callable[[AutogradGraphFault], _R],
    on_generator: Callable[[GeneratorSeedFault], _R],
    on_distributed: Callable[[DistributedCollectiveFault], _R],
    on_batch: Callable[[BatchZeroTorchFault], _R],
) -> _R:
    """Exhaustively fold a closed `ZeroTorchDomainError` value into `_R`.

    Static union exhaustiveness is enforced by narrowing the first ten variants and
    passing the remaining statically narrowed `BatchZeroTorchFault` directly to `on_batch`.

    Args:
        err: Closed `ZeroTorchDomainError` value to fold.
        on_ir: Eliminator for `IrUpstreamDomainFault`.
        on_compiler: Eliminator for `CompilerUpstreamDomainFault`.
        on_shape: Eliminator for `ShapeBroadcastFault`.
        on_dtype: Eliminator for `DTypePromotionFault`.
        on_dim: Eliminator for `DimensionBoundsFault`.
        on_device: Eliminator for `DeviceSpecFault`.
        on_state_dict: Eliminator for `StateDictKeyFault`.
        on_autograd: Eliminator for `AutogradGraphFault`.
        on_generator: Eliminator for `GeneratorSeedFault`.
        on_distributed: Eliminator for `DistributedCollectiveFault`.
        on_batch: Eliminator for `BatchZeroTorchFault`.

    Returns:
        Result value produced by the matching variant eliminator.
    """
    if isinstance(err, IrUpstreamDomainFault):
        return on_ir(err)
    if isinstance(err, CompilerUpstreamDomainFault):
        return on_compiler(err)
    if isinstance(err, ShapeBroadcastFault):
        return on_shape(err)
    if isinstance(err, DTypePromotionFault):
        return on_dtype(err)
    if isinstance(err, DimensionBoundsFault):
        return on_dim(err)
    if isinstance(err, DeviceSpecFault):
        return on_device(err)
    if isinstance(err, StateDictKeyFault):
        return on_state_dict(err)
    if isinstance(err, AutogradGraphFault):
        return on_autograd(err)
    if isinstance(err, GeneratorSeedFault):
        return on_generator(err)
    if isinstance(err, DistributedCollectiveFault):
        return on_distributed(err)
    return on_batch(err)


def format_zero_torch_error(err: ZeroTorchDomainError) -> str:
    """Render any `ZeroTorchDomainError` variant into a deterministic human-readable string.

    Args:
        err: Closed algebraic domain error value.

    Returns:
        Deterministic diagnostic string.
    """
    return fold_zero_torch_error(
        err,
        on_ir=lambda f: f"IrUpstreamDomainFault({format_ir_domain_error(f.error)})",
        on_compiler=lambda f: (
            f"CompilerUpstreamDomainFault({format_compiler_domain_error(f.error)})"
        ),
        on_shape=lambda f: (
            f"ShapeBroadcastFault(op={f.operation}, lhs={f.lhs_shape}, rhs={f.rhs_shape}): {f.detail}"
        ),
        on_dtype=lambda f: f"DTypePromotionFault(dtypes={f.dtypes}): {f.detail}",
        on_dim=lambda f: (
            f"DimensionBoundsFault(op={f.operation}, dim={f.dim}, ndim={f.ndim})"
        ),
        on_device=lambda f: f"DeviceSpecFault(device={f.raw_device!r}): {f.detail}",
        on_state_dict=lambda f: (
            f"StateDictKeyFault({f.context}: missing={f.missing_keys}, unexpected={f.unexpected_keys})"
        ),
        on_autograd=lambda f: f"AutogradGraphFault(op={f.operation}): {f.detail}",
        on_generator=lambda f: f"GeneratorSeedFault(shape={f.seed_shape}): {f.detail}",
        on_distributed=lambda f: (
            f"DistributedCollectiveFault(world_size={f.group_size}, rank={f.rank}): {f.detail}"
        ),
        on_batch=lambda f: (
            f"BatchZeroTorchFault({len(f.errors)}): "
            + " | ".join(format_zero_torch_error(sub) for sub in f.errors.to_tuple())
        ),
    )


def to_torch_exception(err: ZeroTorchDomainError) -> Exception:
    """Project a pure `ZeroTorchDomainError` value onto an upstream-compatible PyTorch exception.

    Args:
        err: Closed algebraic domain error value.

    Returns:
        Standard Python exception matching upstream PyTorch error conventions.
    """
    return fold_zero_torch_error(
        err,
        on_ir=lambda f: RuntimeError(format_zero_torch_error(f)),
        on_compiler=lambda f: RuntimeError(format_zero_torch_error(f)),
        on_shape=lambda f: RuntimeError(format_zero_torch_error(f)),
        on_dtype=lambda f: TypeError(format_zero_torch_error(f)),
        on_dim=lambda f: IndexError(format_zero_torch_error(f)),
        on_device=lambda f: RuntimeError(format_zero_torch_error(f)),
        on_state_dict=lambda f: RuntimeError(format_zero_torch_error(f)),
        on_autograd=lambda f: RuntimeError(format_zero_torch_error(f)),
        on_generator=lambda f: ValueError(format_zero_torch_error(f)),
        on_distributed=lambda f: ValueError(format_zero_torch_error(f)),
        on_batch=lambda f: to_torch_exception(f.errors.head),
    )


def raise_torch_boundary(res: Result[ZeroTorchDomainError, _T]) -> _T:
    """Unwrap an `Ok` result or raise the projected PyTorch boundary exception for `Err`.

    Args:
        res: Pure `Result[ZeroTorchDomainError, _T]` computation outcome.

    Returns:
        Unwrapped `Ok` payload.
    """
    if isinstance(res, Err):
        raise to_torch_exception(res.error)
    return res.value


ZERO_TORCH_ERROR_EQ: Eq[ZeroTorchDomainError] = Eq(eq=lambda lhs, rhs: lhs == rhs)
ZERO_TORCH_ERROR_PRETTY: Pretty[ZeroTorchDomainError] = Pretty(
    render=format_zero_torch_error
)

__all__ = [
    "ZERO_TORCH_ERROR_EQ",
    "ZERO_TORCH_ERROR_PRETTY",
    "AutogradGraphFault",
    "BatchZeroTorchFault",
    "CompilerUpstreamDomainFault",
    "DTypePromotionFault",
    "DeviceSpecFault",
    "DimensionBoundsFault",
    "DistributedCollectiveFault",
    "GeneratorSeedFault",
    "IrUpstreamDomainFault",
    "ShapeBroadcastFault",
    "StateDictKeyFault",
    "ZeroTorchDomainError",
    "fold_zero_torch_error",
    "format_zero_torch_error",
    "raise_torch_boundary",
    "to_torch_exception",
]
