"""Validated Tier-0 NewType domain identifiers, witnesses, and total smart constructors for zero-pytorch."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, NewType

from ml_switcheroo_types import (
    Err,
    Invalid,
    NonEmpty,
    Ok,
    Result,
    Valid,
    Validation,
)
from ml_switcheroo_types.device import (
    Device,
    DeviceType,
)
from ml_switcheroo_types.device import (
    parse_device_spec as parse_tier0_device_spec,
)
from ml_switcheroo_types.identifiers import (
    CANONICAL_AXIS_INDEX_EQ,
    CANONICAL_AXIS_INDEX_HASH,
    CANONICAL_AXIS_INDEX_ORD,
    MESH_AXIS_NAME_EQ,
    MESH_AXIS_NAME_HASH,
    MESH_AXIS_NAME_ORD,
    NODE_ID_EQ,
    NODE_ID_HASH,
    NODE_ID_ORD,
    NON_BOOL_INT_EQ,
    NON_BOOL_INT_HASH,
    NON_BOOL_INT_ORD,
    NON_NEGATIVE_FLOAT_EQ,
    NON_NEGATIVE_FLOAT_HASH,
    NON_NEGATIVE_FLOAT_ORD,
    NON_NEGATIVE_INT_EQ,
    NON_NEGATIVE_INT_HASH,
    NON_NEGATIVE_INT_ORD,
    OP_NAME_EQ,
    OP_NAME_HASH,
    OP_NAME_ORD,
    POSITIVE_INT_EQ,
    POSITIVE_INT_HASH,
    POSITIVE_INT_ORD,
    SEED_U32_EQ,
    SEED_U32_HASH,
    SEED_U32_ORD,
    SSA_VALUE_NAME_EQ,
    SSA_VALUE_NAME_HASH,
    SSA_VALUE_NAME_ORD,
    UNIT_INTERVAL_FLOAT_EQ,
    UNIT_INTERVAL_FLOAT_HASH,
    UNIT_INTERVAL_FLOAT_ORD,
    VALIDATED_SHAPE_EQ,
    VALIDATED_SHAPE_HASH,
    VALIDATED_SHAPE_MONOID,
    VALIDATED_SHAPE_ORD,
    CanonicalAxisIndex,
    IdentifierKind,
    IdentifierParseError,
    MeshAxisName,
    NodeId,
    NonBoolInt,
    NonNegativeFloat,
    NonNegativeInt,
    OpName,
    PositiveInt,
    SeedU32,
    SsaValueName,
    UnitIntervalFloat,
    ValidatedShape,
    is_non_bool_int,
    parse_canonical_axis,
    parse_non_negative_float,
    parse_non_negative_int,
    parse_positive_int,
    parse_seed_u32,
    parse_unit_interval_float,
    validate_concrete_shape,
)

from zero_torch._algebra.errors import (
    DeviceSpecFault,
    DimensionBoundsFault,
    IrUpstreamDomainFault,
    ShapeBroadcastFault,
    ZeroTorchDomainError,
)

if TYPE_CHECKING:
    from typing import TypeAlias

CanonicalDimIndex: TypeAlias = CanonicalAxisIndex
ValidatedTensorShape: TypeAlias = ValidatedShape
ParameterPath = NewType("ParameterPath", str)
CanonicalDeviceSpec = NewType("CanonicalDeviceSpec", tuple[str, int])

_PARAM_SEGMENT_PATTERN = re.compile(r"^[A-Za-z0-9_]+$")


def validate_dim_index(
    dim: int,
    ndim: int,
    operation: str = "dim",
) -> Result[ZeroTorchDomainError, CanonicalAxisIndex]:
    """Validate and canonicalize a signed dimension index into `[0, ndim)` via Tier-0 `parse_canonical_axis`.

    Args:
        dim: Candidate signed integer dimension index.
        ndim: Positive tensor rank.
        operation: Operation name for diagnostic reporting.

    Returns:
        `Ok(CanonicalAxisIndex)` when valid, otherwise `Err(DimensionBoundsFault)`.
    """
    parsed = parse_canonical_axis(dim, ndim)
    if isinstance(parsed, Err):
        return Err(
            DimensionBoundsFault(dim=int(dim), ndim=int(ndim), operation=operation)
        )
    return Ok(parsed.value)


def validate_tensor_shape(
    dims: Sequence[int],
    operation: str = "shape",
) -> Validation[NonEmpty[ZeroTorchDomainError], ValidatedShape]:
    """Applicatively validate every dimension in `dims` via Tier-0 `validate_concrete_shape`.

    Args:
        dims: Candidate sequence of integer tensor dimensions.
        operation: Operation name for diagnostic reporting.

    Returns:
        `Valid(ValidatedShape)` when every dimension is a non-boolean `int >= 0`,
        else `Invalid(NonEmpty[ZeroTorchDomainError])`.
    """
    validated = validate_concrete_shape(dims)
    if isinstance(validated, Valid):
        return Valid(validated.value)
    raw_tuple = tuple(int(d) for d in dims)
    mapped = tuple(
        ShapeBroadcastFault(
            lhs_shape=raw_tuple,
            rhs_shape=(),
            operation=operation,
            detail=err.reason,
        )
        for err in validated.errors.to_tuple()
    )
    return Invalid(NonEmpty(head=mapped[0], tail=mapped[1:]))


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
    """Parse and validate a PyTorch device string (`"cpu"`, `"cuda:0"`, `"mps"`, `"meta"`, `"xpu"`, `"rocm"`) via Tier-0 `ml_switcheroo_types.device`.

    Args:
        raw: Candidate PyTorch device string.

    Returns:
        `Ok(CanonicalDeviceSpec((device_type, ordinal)))` or `Err(DeviceSpecFault)`.
    """
    stripped = raw.strip()
    if ":" in stripped and not stripped.rsplit(":", 1)[1].strip():
        return Err(
            DeviceSpecFault(
                raw_device=raw,
                detail="Device index after ':' cannot be empty.",
            )
        )
    parsed = parse_tier0_device_spec(stripped)
    if isinstance(parsed, Err):
        return Err(DeviceSpecFault(raw_device=raw, detail=parsed.error.reason))
    return Ok(CanonicalDeviceSpec((parsed.value.type, parsed.value.index)))


__all__ = [
    "CANONICAL_AXIS_INDEX_EQ",
    "CANONICAL_AXIS_INDEX_HASH",
    "CANONICAL_AXIS_INDEX_ORD",
    "MESH_AXIS_NAME_EQ",
    "MESH_AXIS_NAME_HASH",
    "MESH_AXIS_NAME_ORD",
    "NODE_ID_EQ",
    "NODE_ID_HASH",
    "NODE_ID_ORD",
    "NON_BOOL_INT_EQ",
    "NON_BOOL_INT_HASH",
    "NON_BOOL_INT_ORD",
    "NON_NEGATIVE_FLOAT_EQ",
    "NON_NEGATIVE_FLOAT_HASH",
    "NON_NEGATIVE_FLOAT_ORD",
    "NON_NEGATIVE_INT_EQ",
    "NON_NEGATIVE_INT_HASH",
    "NON_NEGATIVE_INT_ORD",
    "OP_NAME_EQ",
    "OP_NAME_HASH",
    "OP_NAME_ORD",
    "POSITIVE_INT_EQ",
    "POSITIVE_INT_HASH",
    "POSITIVE_INT_ORD",
    "SEED_U32_EQ",
    "SEED_U32_HASH",
    "SEED_U32_ORD",
    "SSA_VALUE_NAME_EQ",
    "SSA_VALUE_NAME_HASH",
    "SSA_VALUE_NAME_ORD",
    "UNIT_INTERVAL_FLOAT_EQ",
    "UNIT_INTERVAL_FLOAT_HASH",
    "UNIT_INTERVAL_FLOAT_ORD",
    "VALIDATED_SHAPE_EQ",
    "VALIDATED_SHAPE_HASH",
    "VALIDATED_SHAPE_MONOID",
    "VALIDATED_SHAPE_ORD",
    "CanonicalAxisIndex",
    "CanonicalDeviceSpec",
    "CanonicalDimIndex",
    "Device",
    "DeviceType",
    "IdentifierKind",
    "IdentifierParseError",
    "MeshAxisName",
    "NodeId",
    "NonBoolInt",
    "NonNegativeFloat",
    "NonNegativeInt",
    "OpName",
    "ParameterPath",
    "PositiveInt",
    "SeedU32",
    "SsaValueName",
    "UnitIntervalFloat",
    "ValidatedShape",
    "ValidatedTensorShape",
    "is_non_bool_int",
    "parse_canonical_axis",
    "parse_device_spec",
    "parse_non_negative_float",
    "parse_non_negative_int",
    "parse_parameter_path",
    "parse_positive_int",
    "parse_seed_u32",
    "parse_tier0_device_spec",
    "parse_unit_interval_float",
    "validate_concrete_shape",
    "validate_dim_index",
    "validate_tensor_shape",
]
