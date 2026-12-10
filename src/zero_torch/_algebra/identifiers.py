"""Validated NewType domain identifiers and total smart constructors for zero-pytorch."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import NewType

from ml_switcheroo_ir import (
    Err,
    IdentifierKind,
    IdentifierParseError,
    Invalid,
    MeshAxisName,
    NodeId,
    NonEmpty,
    Ok,
    OpName,
    Result,
    SsaValueName,
    Valid,
    Validation,
    is_non_bool_int,
)

from zero_torch._algebra.errors import (
    DeviceSpecFault,
    DimensionBoundsFault,
    IrUpstreamDomainFault,
    ShapeBroadcastFault,
    ZeroTorchDomainError,
)

CanonicalDimIndex = NewType("CanonicalDimIndex", int)
ValidatedTensorShape = NewType("ValidatedTensorShape", tuple[int, ...])
ParameterPath = NewType("ParameterPath", str)
CanonicalDeviceSpec = NewType("CanonicalDeviceSpec", tuple[str, int])

_PARAM_SEGMENT_PATTERN = re.compile(r"^[A-Za-z0-9_]+$")
_SUPPORTED_TORCH_DEVICES: frozenset[str] = frozenset(
    {"cpu", "cuda", "mps", "meta", "xpu", "ipu", "hpu"}
)


def validate_dim_index(
    dim: int,
    ndim: int,
    operation: str = "dim",
) -> Result[ZeroTorchDomainError, CanonicalDimIndex]:
    """Validate and canonicalize a signed dimension index into `[0, ndim)` rejecting booleans.

    Args:
        dim: Candidate signed integer dimension index.
        ndim: Positive tensor rank.
        operation: Operation name for diagnostic reporting.

    Returns:
        `Ok(CanonicalDimIndex)` when valid, otherwise `Err(DimensionBoundsFault)`.
    """
    if not is_non_bool_int(dim) or not is_non_bool_int(ndim) or ndim <= 0:
        return Err(
            DimensionBoundsFault(dim=int(dim), ndim=int(ndim), operation=operation)
        )
    normalized = dim if dim >= 0 else ndim + dim
    if normalized < 0 or normalized >= ndim:
        return Err(DimensionBoundsFault(dim=dim, ndim=ndim, operation=operation))
    return Ok(CanonicalDimIndex(normalized))


def validate_tensor_shape(
    dims: Sequence[int],
    operation: str = "shape",
) -> Validation[NonEmpty[ZeroTorchDomainError], ValidatedTensorShape]:
    """Applicatively validate every dimension in `dims`, accumulating all errors in `NonEmpty`.

    Args:
        dims: Candidate sequence of integer tensor dimensions.
        operation: Operation name for diagnostic reporting.

    Returns:
        `Valid(ValidatedTensorShape)` when every dimension is a non-boolean `int >= 0`,
        else `Invalid(NonEmpty[ZeroTorchDomainError])`.
    """
    faults: list[ZeroTorchDomainError] = []
    cleaned: list[int] = []
    raw_tuple = tuple(int(d) for d in dims)
    for idx, dim in enumerate(dims):
        if not is_non_bool_int(dim):
            faults.append(
                ShapeBroadcastFault(
                    lhs_shape=raw_tuple,
                    rhs_shape=(),
                    operation=operation,
                    detail=f"Dimension[{idx}] must be a non-boolean int, got boolean {dim!r}",
                )
            )
        elif dim < 0:
            faults.append(
                ShapeBroadcastFault(
                    lhs_shape=raw_tuple,
                    rhs_shape=(),
                    operation=operation,
                    detail=f"Dimension[{idx}] must be non-negative, got {dim}",
                )
            )
        else:
            cleaned.append(dim)
    if faults:
        return Invalid(NonEmpty(head=faults[0], tail=tuple(faults[1:])))
    return Valid(ValidatedTensorShape(tuple(cleaned)))


def parse_parameter_path(raw: str) -> Result[ZeroTorchDomainError, ParameterPath]:
    """Validate a dotted `nn.Module` parameter or buffer key into a `ParameterPath` `NewType`.

    Args:
        raw: Candidate dotted parameter/buffer key (e.g. `"encoder.layers.0.weight"`).

    Returns:
        `Ok(ParameterPath)` when every dotted segment is a non-empty alphanumeric/underscore token,
        else `Err(IrUpstreamDomainFault)`.
    """
    stripped = raw.strip()
    segments = stripped.split(".") if stripped else []
    if not segments or any(
        _PARAM_SEGMENT_PATTERN.match(seg) is None for seg in segments
    ):
        return Err(
            IrUpstreamDomainFault(
                IdentifierParseError(
                    kind=IdentifierKind.SSA_VALUE_NAME,
                    raw_value=raw,
                    reason="Parameter path must consist of non-empty dotted alphanumeric/underscore segments.",
                )
            )
        )
    return Ok(ParameterPath(stripped))


def parse_device_spec(raw: str) -> Result[ZeroTorchDomainError, CanonicalDeviceSpec]:
    """Parse and validate a PyTorch device string (`"cpu"`, `"cuda:0"`, `"mps:1"`) totally.

    Args:
        raw: Candidate PyTorch device string.

    Returns:
        `Ok(CanonicalDeviceSpec((device_type, ordinal)))` or `Err(DeviceSpecFault)`.
    """
    stripped = raw.strip().lower()
    if not stripped:
        return Err(
            DeviceSpecFault(raw_device=raw, detail="Device string cannot be empty.")
        )
    parts = stripped.split(":")
    if len(parts) > 2:
        return Err(
            DeviceSpecFault(
                raw_device=raw,
                detail="Device specification must have at most one ':' separator.",
            )
        )
    dev_type = parts[0]
    if dev_type not in _SUPPORTED_TORCH_DEVICES:
        return Err(
            DeviceSpecFault(
                raw_device=raw,
                detail=f"Unsupported device type {dev_type!r}; expected one of {sorted(_SUPPORTED_TORCH_DEVICES)}.",
            )
        )
    if len(parts) == 1:
        return Ok(CanonicalDeviceSpec((dev_type, 0)))
    idx_txt = parts[1]
    if not idx_txt.isdigit():
        return Err(
            DeviceSpecFault(
                raw_device=raw,
                detail=f"Device index {idx_txt!r} must be a non-negative integer.",
            )
        )
    return Ok(CanonicalDeviceSpec((dev_type, int(idx_txt))))


__all__ = [
    "CanonicalDeviceSpec",
    "CanonicalDimIndex",
    "MeshAxisName",
    "NodeId",
    "OpName",
    "ParameterPath",
    "SsaValueName",
    "ValidatedTensorShape",
    "parse_device_spec",
    "parse_parameter_path",
    "validate_dim_index",
    "validate_tensor_shape",
]
