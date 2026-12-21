"""Centralized strict type aliases and Tier-0 `torch.device`/`torch.dtype` bindings for zero_torch (zero Any, zero object)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Literal, TypedDict, TypeVar, Union, overload

from ml_switcheroo_compiler.core.device import Device as CompilerDevice
from ml_switcheroo_compiler.core.tensor import Tensor as _SwitcherooTensor
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor
from ml_switcheroo_types import (
    DTYPE_COMPLEX_FLOATING,
    DTYPE_EQ,
    DTYPE_FLOATING,
    DTYPE_HASH,
    DTYPE_ORD,
    DTYPE_SIGNED_INTEGER,
    DTYPE_STR_CODEC,
    DTYPE_UNSIGNED_INTEGER,
    DType,
    Err,
    Ok,
    is_non_bool_int,
    parse_dtype_result,
)
from ml_switcheroo_types.device import (
    DEVICE_EQ,
    DEVICE_HASH,
    DEVICE_ORD,
    DEVICE_PRETTY,
    DEVICE_STR_CODEC,
    Device,
    DeviceType,
)
from ml_switcheroo_types.device import (
    parse_device_spec as parse_tier0_device_spec,
)

if TYPE_CHECKING:
    from types import EllipsisType
    from typing import TypeAlias

    from zero_torch.nn.module import Module, Parameter
    from zero_torch.tensor import Tensor

_CmpDevT = TypeVar("_CmpDevT")


class TorchDevice:
    """PyTorch-compatible `torch.device` surface descriptor backed by Tier-0 `ml_switcheroo_types.device.Device`.

    Supports `"cpu"`, `"cuda"`, `"cuda:0"`, `"mps"`, `"meta"`, `"xpu"`, `"rocm"`, `(type, index)` pairs,
    and lossless wire serialization via `DEVICE_STR_CODEC`.
    """

    def __init__(
        self,
        spec: str | Device | DeviceType | TorchDevice = "cpu",
        index: int | None = None,
    ) -> None:
        """Initialize a `torch.device` descriptor.

        Args:
            spec: Device specification string (`"cpu"`, `"cuda:0"`, `"mps"`, `"meta"`, `"xpu"`, `"rocm"`),
                Tier-0 `Device`, `DeviceType`, or existing `TorchDevice`.
            index: Optional explicit non-negative device ordinal index.

        Raises:
            RuntimeError: If `spec` or `index` is malformed or specifies an unknown device backend.
        """
        if index is not None and (not is_non_bool_int(index) or index < 0):
            raise RuntimeError(
                f"Device index must be a non-negative non-boolean integer, got {index!r}."
            )
        if isinstance(spec, TorchDevice):
            eff_idx = spec._tier0.index if index is None else index
            self._tier0: Device = Device(
                device_type=spec._tier0.device_type, index=eff_idx
            )
            self._has_explicit_index: bool = (
                spec._has_explicit_index if index is None else True
            )
            return
        if isinstance(spec, DeviceType):
            self._tier0 = Device(device_type=spec, index=0 if index is None else index)
            self._has_explicit_index = index is not None
            return
        if isinstance(spec, Device):
            parsed_dev = parse_tier0_device_spec(spec.format_spec())
            if isinstance(parsed_dev, Err):
                raise RuntimeError(parsed_dev.error.reason)
            eff_idx = parsed_dev.value.index if index is None else index
            self._tier0 = Device(
                device_type=parsed_dev.value.device_type, index=eff_idx
            )
            self._has_explicit_index = True
            return
        cleaned = spec.strip()
        if ":" in cleaned:
            if index is not None:
                raise RuntimeError(
                    f"type (string) {spec!r} must not include an index because index={index} was passed explicitly."
                )
            if not cleaned.rsplit(":", 1)[1].strip():
                raise RuntimeError(
                    f"Invalid device string: {spec!r} (missing ordinal after ':')."
                )
        parsed = parse_tier0_device_spec(cleaned)
        if isinstance(parsed, Err):
            raise RuntimeError(parsed.error.reason)
        eff_idx = parsed.value.index if index is None else index
        self._tier0 = Device(device_type=parsed.value.device_type, index=eff_idx)
        self._has_explicit_index = index is not None or (":" in cleaned)

    @property
    def type(self) -> str:
        """Return canonical lowercase PyTorch device backend name.

        Returns:
            Device backend identifier string (e.g. `'cpu'`, `'cuda'`, `'mps'`, `'meta'`, `'xpu'`, `'rocm'`).
        """
        return self._tier0.type

    @property
    def index(self) -> int | None:
        """Return explicit zero-based device ordinal or `None` when omitted.

        Returns:
            Device ordinal integer if explicitly provided, else `None`.
        """
        return self._tier0.index if self._has_explicit_index else None

    def to_tier0_device(self) -> Device:
        """Return the underlying Tier-0 `ml_switcheroo_types.device.Device` witness.

        Returns:
            Canonical frozen Tier-0 `Device`.
        """
        return self._tier0

    def to_wire_str(self) -> str:
        """Encode this device into canonical `'<type>:<index>'` wire format via `DEVICE_STR_CODEC`.

        Returns:
            Canonical wire specification string.
        """
        return DEVICE_STR_CODEC.encode(self._tier0)

    @classmethod
    def from_wire_str(cls, wire: str) -> TorchDevice:
        """Decode a canonical wire string into a `TorchDevice` via `DEVICE_STR_CODEC`.

        Args:
            wire: Wire specification string (e.g. `'cuda:0'`, `'meta:0'`).

        Returns:
            Decoded `TorchDevice`.

        Raises:
            RuntimeError: If `wire` cannot be decoded by `DEVICE_STR_CODEC`.
        """
        decoded = DEVICE_STR_CODEC.decode(wire)
        if isinstance(decoded, Err):
            raise RuntimeError(decoded.error.message)
        return cls(decoded.value)

    def __str__(self) -> str:
        """Render PyTorch surface string (`'cpu'` or `'cuda:0'`).

        Returns:
            Formatted PyTorch device string.
        """
        if self._has_explicit_index:
            return DEVICE_PRETTY.render(self._tier0)
        return self._tier0.type

    def __repr__(self) -> str:
        """Render PyTorch `device(type=..., index=...)` representation.

        Returns:
            Canonical `repr` string.
        """
        if self._has_explicit_index:
            return f"device(type={self.type!r}, index={self._tier0.index})"
        return f"device(type={self.type!r})"

    def __eq__(self, other: _CmpDevT) -> bool:
        """Compare equality against another `TorchDevice`, Tier-0 `Device`, `DeviceType`, or string.

        Args:
            other: Candidate comparison operand.

        Returns:
            `True` when `other` denotes the same PyTorch device specification.
        """
        if isinstance(other, TorchDevice):
            return (
                DEVICE_EQ.eq(self._tier0, other._tier0)
                and self._has_explicit_index == other._has_explicit_index
            )
        if isinstance(other, Device):
            return DEVICE_EQ.eq(self._tier0, other)
        if isinstance(other, DeviceType):
            return self._tier0.device_type is other and self._tier0.index == 0
        if isinstance(other, str):
            return str(self) == other.strip().lower()
        return False

    def __hash__(self) -> int:
        """Compute hash consistent with `__eq__` via Tier-0 `DEVICE_HASH`.

        Returns:
            Integer hash value.
        """
        return DEVICE_HASH.hash_value(self._tier0) ^ hash(self._has_explicit_index)


_TORCH_DTYPE_ALIASES: dict[str, DType] = {
    "half": DType.float16,
    "float": DType.float32,
    "single": DType.float32,
    "double": DType.float64,
    "short": DType.int16,
    "int": DType.int32,
    "long": DType.int64,
    "byte": DType.uint8,
    "cfloat": DType.complex64,
    "csingle": DType.complex64,
    "cdouble": DType.complex128,
}

_FLOAT_PROMOTION_RANK: dict[DType, int] = {
    DType.float8_e4m3b11fnuz: 0,
    DType.float8_e4m3fn: 1,
    DType.float8_e4m3fnuz: 1,
    DType.float8_e5m2: 1,
    DType.float8_e5m2fnuz: 1,
    DType.float16: 2,
    DType.bfloat16: 2,
    DType.float32: 3,
    DType.float64: 4,
}

_INT_BITWIDTH: dict[DType, tuple[int, bool]] = {
    DType.uint4: (4, False),
    DType.uint8: (8, False),
    DType.uint16: (16, False),
    DType.uint32: (32, False),
    DType.uint64: (64, False),
    DType.int2: (2, True),
    DType.int4: (4, True),
    DType.int8: (8, True),
    DType.int16: (16, True),
    DType.int32: (32, True),
    DType.int64: (64, True),
}

_SIGNED_BY_BITS: dict[int, DType] = {
    8: DType.int8,
    16: DType.int16,
    32: DType.int32,
    64: DType.int64,
}


@overload
def parse_torch_dtype(dtype: None) -> None:
    """Overload returning `None` when `dtype` is `None`.

    Args:
        dtype: `None` sentinel.

    Returns:
        `None`.
    """
    ...


@overload
def parse_torch_dtype(dtype: DType | str) -> DType:
    """Overload resolving a non-`None` `DType` or alias string into a Tier-0 `DType`.

    Args:
        dtype: `DType` enum or PyTorch dtype alias string.

    Returns:
        Canonical Tier-0 `DType`.
    """
    ...


def parse_torch_dtype(dtype: DType | str | None) -> DType | None:
    """Resolve an optional PyTorch dtype or string alias into Tier-0 `ml_switcheroo_types.DType`.

    Args:
        dtype: Optional `DType` enum or PyTorch dtype alias string.

    Returns:
        Canonical `DType`, or `None` when `dtype is None`.

    Raises:
        TypeError: If `dtype` cannot be parsed into a valid `DType`.
    """
    if dtype is None:
        return None
    if isinstance(dtype, DType):
        return dtype
    cleaned = dtype.strip().lower().removeprefix("torch.").removeprefix("dtype.")
    if cleaned in _TORCH_DTYPE_ALIASES:
        return _TORCH_DTYPE_ALIASES[cleaned]
    parsed = parse_dtype_result(cleaned)
    if isinstance(parsed, Ok):
        return parsed.value
    raise TypeError(f"Unsupported torch.dtype specification: {dtype!r}")


def _promote_integer_pair(lhs: DType, rhs: DType) -> DType:
    """Compute PyTorch integer promotion across signed and unsigned Tier-0 `DType`s.

    Args:
        lhs: Left integer `DType`.
        rhs: Right integer `DType`.

    Returns:
        Promoted integer `DType`.
    """
    l_bits, l_signed = _INT_BITWIDTH.get(lhs, (64, True))
    r_bits, r_signed = _INT_BITWIDTH.get(rhs, (64, True))
    if l_signed == r_signed:
        return lhs if l_bits >= r_bits else rhs
    u_bits = r_bits if l_signed else l_bits
    s_bits = l_bits if l_signed else r_bits
    if s_bits > u_bits:
        return _SIGNED_BY_BITS.get(max(8, s_bits), DType.int64)
    promoted_bits = min(64, max(16, u_bits * 2))
    return _SIGNED_BY_BITS[promoted_bits]


def promote_torch_dtypes(lhs: DType | str, rhs: DType | str) -> DType:
    """Compute PyTorch type promotion over two Tier-0 `DType`s (backed by `DTYPE_EQ` / `parse_dtype_result`).

    Args:
        lhs: First `DType` or dtype string.
        rhs: Second `DType` or dtype string.

    Returns:
        Promoted Tier-0 `DType`.
    """
    dt1 = parse_torch_dtype(lhs)
    dt2 = parse_torch_dtype(rhs)
    if DTYPE_EQ.eq(dt1, dt2):
        return dt1
    if dt1 is DType.bool:
        return dt2
    if dt2 is DType.bool:
        return dt1
    if dt1 in DTYPE_COMPLEX_FLOATING or dt2 in DTYPE_COMPLEX_FLOATING:
        if (
            dt1 is DType.complex128
            or dt2 is DType.complex128
            or dt1 is DType.float64
            or dt2 is DType.float64
        ):
            return DType.complex128
        return DType.complex64
    is_f1 = dt1 in _FLOAT_PROMOTION_RANK
    is_f2 = dt2 in _FLOAT_PROMOTION_RANK
    if is_f1 and is_f2:
        if {dt1, dt2} == {DType.float16, DType.bfloat16}:
            return DType.float32
        r1 = _FLOAT_PROMOTION_RANK[dt1]
        r2 = _FLOAT_PROMOTION_RANK[dt2]
        if r1 == r2:
            return DType.float32
        return dt1 if r1 > r2 else dt2
    if is_f1:
        return dt1
    if is_f2:
        return dt2
    if (dt1 in DTYPE_SIGNED_INTEGER or dt1 in DTYPE_UNSIGNED_INTEGER) and (
        dt2 in DTYPE_SIGNED_INTEGER or dt2 in DTYPE_UNSIGNED_INTEGER
    ):
        return _promote_integer_pair(dt1, dt2)
    return dt1 if DTYPE_ORD.lt(dt1, dt2) else dt2


SliceIndexType: TypeAlias = "slice[int | None, int | None, int | None]"
Scalar: TypeAlias = Union[int, float, bool, complex]
NestedSequence: TypeAlias = Sequence["Scalar | NestedSequence"]
NestedList: TypeAlias = list["Scalar | NestedList"]
TensorOrScalar: TypeAlias = "Tensor | _SwitcherooTensor | ProxyTensor | Scalar"
TensorLike: TypeAlias = "Tensor | _SwitcherooTensor | ProxyTensor | Scalar | Sequence[Tensor] | NestedSequence"
ShapeLike: TypeAlias = Union[int, tuple[int, ...], list[int]]
ShapeArg: TypeAlias = Union[int, tuple[int, ...], list[int], Sequence[int]]
DimArg: TypeAlias = Union[int, tuple[int, ...], list[int], Sequence[int], None]
PadArg: TypeAlias = Union[int, tuple[int, ...], list[int], Sequence[int], str]
DTypeLiteral: TypeAlias = Literal[
    "float32",
    "float64",
    "float16",
    "bfloat16",
    "float8_e4m3fn",
    "float8_e5m2",
    "int64",
    "int32",
    "int16",
    "int8",
    "uint8",
    "bool",
    "complex64",
    "complex128",
]
ReductionType: TypeAlias = Literal["none", "mean", "sum", "batchmean"]
PaddingMode: TypeAlias = Literal[
    "constant", "reflect", "replicate", "circular", "zeros"
]
ReductionMode: TypeAlias = str
NormOrd: TypeAlias = Union[int, float, str, None]
DTypeLike: TypeAlias = Union[DType, str, None]
DeviceLike: TypeAlias = Union[
    TorchDevice, CompilerDevice, Device, DeviceType, str, None
]

Size1d: TypeAlias = Union[int, tuple[int]]
Size2d: TypeAlias = Union[int, tuple[int, int]]
Size3d: TypeAlias = Union[int, tuple[int, int, int]]
SizeNd: TypeAlias = Union[int, tuple[int, ...], list[int]]

OptSize1d: TypeAlias = Union[int, tuple[Union[int, None]], None]
OptSize2d: TypeAlias = Union[int, tuple[Union[int, None], Union[int, None]], None]
OptSize3d: TypeAlias = Union[
    int, tuple[Union[int, None], Union[int, None], Union[int, None]], None
]
OptSizeNd: TypeAlias = Union[
    int, tuple[Union[int, None], ...], list[Union[int, None]], None
]

PaddingArg1d: TypeAlias = Union[int, tuple[int], str]
PaddingArg2d: TypeAlias = Union[int, tuple[int, int], str]
PaddingArg3d: TypeAlias = Union[int, tuple[int, int, int], str]
PaddingArgNd: TypeAlias = Union[int, tuple[int, ...], list[int], str]

OpArg: TypeAlias = "Tensor | _SwitcherooTensor | ProxyTensor | Scalar | Sequence[Tensor] | NestedSequence | DType | TorchDevice | CompilerDevice | Device | DeviceType | str | SliceIndexType | EllipsisType | None"
OpReturn: TypeAlias = "Tensor | tuple[Tensor, ...] | list[Tensor]"


class OptimizerStateEntry(TypedDict, total=False):
    """Strongly typed per-parameter optimizer state dictionary."""

    step: Tensor
    exp_avg: Tensor
    exp_avg_sq: Tensor
    max_exp_avg_sq: Tensor
    exp_inf: Tensor
    momentum_buffer: Tensor
    sum: Tensor
    square_avg: Tensor
    acc_delta: Tensor
    grad_avg: Tensor
    mu_product: Tensor
    eta: Tensor
    ax: Tensor
    prev: Tensor
    step_size: Tensor
    exp_avg_sq_row: Tensor
    exp_avg_sq_col: Tensor
    prev_param: Tensor
    prev_grad: Tensor


class ParamGroupDict(TypedDict, total=False):
    """Strongly typed optimizer parameter group configuration dictionary."""

    params: list[Parameter] | list[Tensor] | Iterable[Parameter] | Iterable[Tensor]
    lr: float
    initial_lr: float
    betas: tuple[float, float]
    eps: float
    weight_decay: float
    amsgrad: bool
    momentum: float
    dampening: float
    nesterov: bool
    rho: float
    lr_decay: float
    initial_accumulator_value: float
    lambd: float
    alpha: float
    t0: float
    max_iter: int | None
    max_eval: int | None
    tolerance_grad: float | None
    tolerance_change: float | None
    history_size: int | None
    line_search_fn: str | None
    momentum_decay: float
    decoupled_weight_decay: bool
    centered: bool
    etas: tuple[float, float]
    step_sizes: tuple[float, float]
    ns_coefficients: tuple[float, float, float]
    ns_steps: int
    adjust_lr_fn: str | None
    maximize: bool
    foreach: bool | None
    differentiable: bool
    capturable: bool
    fused: bool | None
    beta2_decay: float
    d: float


ParamGroupValue: TypeAlias = "list[Parameter] | list[Tensor] | Tensor | float | int | bool | str | tuple[float, float] | tuple[float, float, float] | tuple[int, int] | None"
ParamsArg: TypeAlias = "Iterable[Parameter] | Iterable[Tensor] | Iterable[ParamGroupDict] | Iterable[Parameter | Tensor | ParamGroupDict]"
LossClosure: TypeAlias = "Callable[[], Tensor | float] | None"

CollateValue: TypeAlias = "Tensor | Scalar | str | bytes | Mapping[str, CollateValue] | Sequence[CollateValue]"
HookCallable: TypeAlias = "Callable[[Tensor], Tensor | None]"
ModuleDictArg: TypeAlias = "Mapping[str, Module] | Iterable[tuple[str, Module]] | None"
ParamDictArg: TypeAlias = (
    "Mapping[str, Parameter] | Iterable[tuple[str, Parameter]] | None"
)

_ReqT = TypeVar("_ReqT")


def _require_not_none(
    val: _ReqT | None, detail: str = "Expected initialized value, got None"
) -> _ReqT:
    """Narrow an optional value to `_ReqT`, raising `RuntimeError` if `val is None`.

    Args:
        val: Optional candidate value.
        detail: Error message raised when `val is None`.

    Returns:
        Non-None value of type `_ReqT`.
    """
    if val is None:
        raise RuntimeError(detail)
    return val


__all__ = [
    "DEVICE_EQ",
    "DEVICE_HASH",
    "DEVICE_ORD",
    "DEVICE_PRETTY",
    "DEVICE_STR_CODEC",
    "DTYPE_EQ",
    "DTYPE_FLOATING",
    "DTYPE_HASH",
    "DTYPE_ORD",
    "DTYPE_STR_CODEC",
    "CollateValue",
    "DType",
    "DTypeLike",
    "DTypeLiteral",
    "Device",
    "DeviceLike",
    "DeviceType",
    "DimArg",
    "HookCallable",
    "LossClosure",
    "ModuleDictArg",
    "NestedList",
    "NestedSequence",
    "NormOrd",
    "OpArg",
    "OpReturn",
    "OptSize1d",
    "OptSize2d",
    "OptSize3d",
    "OptSizeNd",
    "OptimizerStateEntry",
    "PadArg",
    "PaddingArg1d",
    "PaddingArg2d",
    "PaddingArg3d",
    "PaddingArgNd",
    "PaddingMode",
    "ParamDictArg",
    "ParamGroupDict",
    "ParamGroupValue",
    "ParamsArg",
    "ReductionMode",
    "ReductionType",
    "Scalar",
    "ShapeArg",
    "ShapeLike",
    "Size1d",
    "Size2d",
    "Size3d",
    "SizeNd",
    "SliceIndexType",
    "TensorLike",
    "TensorOrScalar",
    "TorchDevice",
    "parse_tier0_device_spec",
    "parse_torch_dtype",
    "promote_torch_dtypes",
]
