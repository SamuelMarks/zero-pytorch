"""Zero-dependency PyTorch API frontend backed by ml-switcheroo-compiler."""

from __future__ import annotations

import builtins
import math
import random
from builtins import any as _builtin_any
from builtins import max as _builtin_max
from builtins import range as _builtin_range
from collections.abc import Sequence

import ml_switcheroo_compiler.ops as _ops
import ml_switcheroo_compiler.ops.creation as _creation
import ml_switcheroo_compiler.ops.linalg.decompositions as _linalg_decompositions
import ml_switcheroo_compiler.ops.linalg.einsum_api as _linalg_einsum
import ml_switcheroo_compiler.ops.reductions as _reductions
import ml_switcheroo_compiler.ops.shape.indexing as _shape_indexing
import ml_switcheroo_compiler.ops.shape.pad_and_tile as _shape_pad_and_tile
from ml_switcheroo_compiler.core.config import EagerMode as _EagerMode
from ml_switcheroo_compiler.core.config import config as _compiler_config
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.tensor import (
    Tensor as _SwitcherooTensor,
)
from ml_switcheroo_compiler.core.tensor import (
    TensorConfig as _TensorConfig,
)
from ml_switcheroo_compiler.ops.base import get_op
from ml_switcheroo_compiler.ops.dispatcher import dispatch_multi_op
from ml_switcheroo_compiler.ops.shape.dynamic_slicing import (
    dynamic_slice as _dynamic_slice,
)
from ml_switcheroo_compiler.ops.shape.utils import (
    _emit_shape_node as _emit_shape_node,
)

from zero_torch._tensor_views import (
    SymbolicDim as _SymbolicDim,
)
from zero_torch._tensor_views import (
    _broadcast_symbolic_shapes as _broadcast_symbolic_shapes,
)
from zero_torch._tensor_views import (
    _resolve_reshape_dims as _resolve_reshape_dims,
)
from zero_torch._tensor_views import (
    _to_compiler_shape as _to_compiler_shape,
)
from zero_torch._types import (
    DTypeLike,
    NestedSequence,
    OpArg,
    Scalar,
    TensorLike,
    TorchDevice,
    parse_torch_dtype,
)
from zero_torch.tensor import (
    Tensor as Tensor,
)
from zero_torch.tensor import (
    _ArrayDataProtocol,
    _ensure_compiler_mode,
    _to_tensor,
    _traced_mode_if_active,
    _wrap,
    _wrap_list,
    _wrap_tuple,
)
from zero_torch.tracing import ProxyTensor, _tracer

from . import distributed as distributed
from . import distributions as distributions
from . import fft as fft
from . import linalg as linalg
from . import nn as nn
from . import ops as ops
from . import optim as optim
from . import sparse as sparse
from . import special as special
from . import utils as utils
from .autograd import no_grad as no_grad
from .autograd import set_grad_enabled as set_grad_enabled
from .sparse import sparse_coo_tensor as sparse_coo_tensor

_ = (_TensorConfig, _linalg_decompositions)

__version__: str = "2.16.0"


def _resolve_dtype(dtype: DTypeLike) -> DType | None:
    """Resolve optional `DTypeLike` to a concrete Tier-0 `DType`.

    Args:
        dtype: Optional `DType` enum or string name.

    Returns:
        Resolved `DType` or `None`.
    """
    return parse_torch_dtype(dtype)


def _coerce_dim(value: OpArg) -> int:
    """Coerce a dimension size token to a Python `int`.

    Args:
        value: Dimension argument (`int`, `float`, `bool`, or `Tensor`).

    Returns:
        Integer dimension length.
    """
    return (
        int(value.item().real)
        if isinstance(value, Tensor)
        else (int(value) if isinstance(value, (int, float, bool)) else 0)
    )


def _coerce_number(value: OpArg) -> int | float:
    """Coerce a scalar or 0-D tensor argument to `int | float` preserving integers.

    Args:
        value: Numeric argument (`int`, `float`, `bool`, or `Tensor`).

    Returns:
        Numeric `int` or `float` scalar value.
    """
    return (
        int(value)
        if isinstance(value, int) and not isinstance(value, bool)
        else (
            float(value.item().real)
            if isinstance(value, Tensor)
            else (float(value) if isinstance(value, (float, bool)) else 0.0)
        )
    )


def _resolve_shape(size: tuple[OpArg, ...]) -> tuple[int, ...]:
    """Normalize variadic `*size` or nested shape sequence into `tuple[int, ...]`.

    Args:
        size: Variadic shape arguments passed to a creation operator.

    Returns:
        Normalized integer shape tuple.
    """
    raw: Sequence[OpArg] = (
        size[0] if len(size) == 1 and isinstance(size[0], (tuple, list)) else size
    )
    return tuple(_coerce_dim(d) for d in raw)


def _resolve_tensordot_axes(
    raw: OpArg,
) -> int | tuple[Sequence[int], Sequence[int]]:
    """Normalize `dims`/`axes` argument for `tensordot`.

    Args:
        raw: Integer axis count or 2-tuple of axis index sequences.

    Returns:
        Normalized `int` or `(axes_a, axes_b)` pair.
    """
    return (
        (
            _resolve_shape((raw[0],)),
            _resolve_shape((raw[1],)),
        )
        if isinstance(raw, (tuple, list)) and len(raw) == 2
        else _coerce_dim(raw)
    )


def abs(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the abs operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the abs operation applied.
    """
    _ = out
    res = _ops.abs(_to_tensor(input))
    return _wrap(res)


def acos(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the acos operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the acos operation applied.
    """
    _ = out
    res = _ops.acos(_to_tensor(input))
    return _wrap(res)


def acosh(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the acosh operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the acosh operation applied.
    """
    _ = out
    res = _ops.acosh(_to_tensor(input))
    return _wrap(res)


def add(
    input: TensorLike,
    other: TensorLike,
    *,
    alpha: Scalar = 1,
    out: Tensor | None = None,
) -> Tensor:
    """Applies the add operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        alpha: Multiplier for `other`.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the add operation applied.
    """
    _ = (alpha, out)
    res = _ops.add(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def all(
    input: TensorLike,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
    *,
    axis: int | Sequence[int] | None = None,
    keepdims: bool = False,
    dtype: DTypeLike = None,
    out: Tensor | None = None,
) -> Tensor:
    """Applies the all reduction operation.

    Args:
        input: Input tensor or scalar.
        dim: Optional dimension or sequence of dimensions to reduce.
        keepdim: Whether the output tensor has `dim` retained or not.
        axis: Optional alias for `dim`.
        keepdims: Optional alias for `keepdim`.
        dtype: Optional desired data type of returned tensor.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the all operation applied.
    """
    _ = (dtype, out)
    eff_axis = dim if dim is not None else axis
    eff_keepdims = keepdim or keepdims
    res = _reductions.all(_to_tensor(input), axis=eff_axis, keepdims=eff_keepdims)
    return _wrap(res)


def allclose(
    input: TensorLike | None = None,
    other: TensorLike | None = None,
    rtol: float = 1e-05,
    atol: float = 1e-08,
    equal_nan: bool = False,
    *args: OpArg,
    **kwargs: OpArg,
) -> bool:
    """Applies the allclose operation.

    Args:
        input: First tensor to compare.
        other: Second tensor to compare.
        rtol: Relative tolerance.
        atol: Absolute tolerance.
        equal_nan: Whether to compare NaN as equal.
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Boolean indicating whether the two tensors are element-wise equal within a tolerance.
    """
    _ = args
    res = _ops.allclose(
        _to_tensor(input),
        _to_tensor(other),
        rtol=rtol,
        atol=atol,
        equal_nan=equal_nan,
        **kwargs,
    )
    return bool(res)


def any(
    input: TensorLike,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
    *,
    axis: int | Sequence[int] | None = None,
    keepdims: bool = False,
    dtype: DTypeLike = None,
    out: Tensor | None = None,
) -> Tensor:
    """Applies the any reduction operation.

    Args:
        input: Input tensor or scalar.
        dim: Optional dimension or sequence of dimensions to reduce.
        keepdim: Whether the output tensor has `dim` retained or not.
        axis: Optional alias for `dim`.
        keepdims: Optional alias for `keepdim`.
        dtype: Optional desired data type of returned tensor.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the any operation applied.
    """
    _ = (dtype, out)
    eff_axis = dim if dim is not None else axis
    eff_keepdims = keepdim or keepdims
    res = _reductions.any(_to_tensor(input), axis=eff_axis, keepdims=eff_keepdims)
    return _wrap(res)


def arange(
    *args: OpArg,
    end: OpArg = None,
    dtype: DTypeLike = None,
    layout: OpArg = None,
    device: OpArg = None,
    pin_memory: bool | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the arange operation.

    Args:
        *args: Variable length argument list `(start, end, step)`.
        end: End value for the range.
        dtype: Desired data type of returned tensor.
        layout: Desired layout of returned Tensor.
        device: Desired device of returned tensor.
        pin_memory: If set, returned tensor would be allocated in pinned memory.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the arange operation applied.
    """
    _ = (layout, device, pin_memory, kwargs)
    start_val: float = _coerce_number(args[0]) if len(args) >= 1 else 0
    stop_val: float | None = (
        _coerce_number(args[1])
        if len(args) >= 2
        else (_coerce_number(end) if end is not None else None)
    )
    step_val: float = _coerce_number(args[2]) if len(args) >= 3 else 1
    eff_dt = _resolve_dtype(dtype)
    if _tracer.is_tracing:
        if stop_val is None:
            r_start: int | float = 0
            r_stop: int | float = start_val
        else:
            r_start = start_val
            r_stop = stop_val
        r_step: int | float = step_val if step_val != 0 else 1
        use_int = eff_dt in (
            DType.int8,
            DType.int16,
            DType.int32,
            DType.int64,
            DType.uint8,
            DType.uint16,
            DType.uint32,
        ) or (
            eff_dt is None
            and isinstance(r_start, int)
            and isinstance(r_stop, int)
            and isinstance(r_step, int)
        )
        vals_list: list[int | float] = []
        cur = float(r_start)
        while (r_step > 0 and cur < float(r_stop)) or (
            r_step < 0 and cur > float(r_stop)
        ):
            vals_list.append(int(cur) if use_int else float(cur))
            cur += float(r_step)
        return _wrap(
            _emit_shape_node(
                "Constant",
                [],
                {"value": vals_list},
                (len(vals_list),),
                eff_dt
                if eff_dt is not None
                else (DType.int64 if use_int else DType.float32),
            )
        )
    res = _ops.arange(start_val, stop_val, step_val, dtype=eff_dt)
    return _wrap(res)


def argmax(
    input: TensorLike,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
    *,
    axis: int | Sequence[int] | None = None,
    keepdims: bool = False,
    dtype: DTypeLike = None,
    out: Tensor | None = None,
) -> Tensor:
    """Applies the argmax reduction operation.

    Args:
        input: Input tensor or scalar.
        dim: Optional dimension or sequence of dimensions to reduce.
        keepdim: Whether the output tensor has `dim` retained or not.
        axis: Optional alias for `dim`.
        keepdims: Optional alias for `keepdim`.
        dtype: Optional desired data type of returned tensor.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the argmax operation applied.
    """
    _ = (dtype, out)
    eff_axis = dim if dim is not None else axis
    eff_keepdims = keepdim or keepdims
    res = _reductions.argmax(_to_tensor(input), axis=eff_axis, keepdims=eff_keepdims)
    return _wrap(res)


def argmin(
    input: TensorLike,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
    *,
    axis: int | Sequence[int] | None = None,
    keepdims: bool = False,
    dtype: DTypeLike = None,
    out: Tensor | None = None,
) -> Tensor:
    """Applies the argmin reduction operation.

    Args:
        input: Input tensor or scalar.
        dim: Optional dimension or sequence of dimensions to reduce.
        keepdim: Whether the output tensor has `dim` retained or not.
        axis: Optional alias for `dim`.
        keepdims: Optional alias for `keepdim`.
        dtype: Optional desired data type of returned tensor.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the argmin operation applied.
    """
    _ = (dtype, out)
    eff_axis = dim if dim is not None else axis
    eff_keepdims = keepdim or keepdims
    res = _reductions.argmin(_to_tensor(input), axis=eff_axis, keepdims=eff_keepdims)
    return _wrap(res)


def asin(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the asin operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the asin operation applied.
    """
    _ = out
    res = _ops.asin(_to_tensor(input))
    return _wrap(res)


def asinh(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the asinh operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the asinh operation applied.
    """
    _ = out
    res = _ops.asinh(_to_tensor(input))
    return _wrap(res)


def atan(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the atan operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the atan operation applied.
    """
    _ = out
    res = _ops.atan(_to_tensor(input))
    return _wrap(res)


def atan2(input: TensorLike, other: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the atan2 operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the atan2 operation applied.
    """
    _ = out
    res = _ops.atan2(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def atanh(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the atanh operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the atanh operation applied.
    """
    _ = out
    res = _ops.atanh(_to_tensor(input))
    return _wrap(res)


def bitcast(*args: OpArg, **kwargs: OpArg) -> Tensor:
    """Applies the bitcast operation.

    Args:
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the bitcast operation applied.
    """
    _args = [a._tensor if isinstance(a, Tensor) else a for a in args]
    if len(_args) == 2:
        kwargs["dtype"] = _args[1]
        _args = [_args[0]]
    res = _ops.bitcast(*_args, **kwargs)
    return _wrap(res)


def bitwise_and(
    input: TensorLike | None = None,
    other: TensorLike | None = None,
    *args: OpArg,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the bitwise_and operation.

    Args:
        input: First input tensor.
        other: Second input tensor.
        *args: Additional positional arguments.
        out: Optional output tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the bitwise_and operation applied.
    """
    _ = (args, out)
    res = _ops.bitwise_and(_to_tensor(input), _to_tensor(other), **kwargs)
    return _wrap(res)


def bitwise_not(
    input: TensorLike | None = None,
    *,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the bitwise_not operation.

    Args:
        input: Input tensor.
        out: Optional output tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the bitwise_not operation applied.
    """
    _ = out
    res = _ops.bitwise_not(_to_tensor(input), **kwargs)
    return _wrap(res)


def bitwise_or(
    input: TensorLike | None = None,
    other: TensorLike | None = None,
    *args: OpArg,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the bitwise_or operation.

    Args:
        input: First input tensor.
        other: Second input tensor.
        *args: Additional positional arguments.
        out: Optional output tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the bitwise_or operation applied.
    """
    _ = (args, out)
    res = _ops.bitwise_or(_to_tensor(input), _to_tensor(other), **kwargs)
    return _wrap(res)


def bitwise_xor(
    input: TensorLike | None = None,
    other: TensorLike | None = None,
    *args: OpArg,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the bitwise_xor operation.

    Args:
        input: First input tensor.
        other: Second input tensor.
        *args: Additional positional arguments.
        out: Optional output tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the bitwise_xor operation applied.
    """
    _ = (args, out)
    res = _ops.bitwise_xor(_to_tensor(input), _to_tensor(other), **kwargs)
    return _wrap(res)


def broadcast_to(
    input: TensorLike | None = None,
    size: OpArg = None,
    *args: OpArg,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the broadcast_to operation.

    Args:
        input: Input tensor.
        size: Target broadcast shape.
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the broadcast_to operation applied.
    """
    _ = args
    res = get_op("BroadcastTo")()(_to_tensor(input), size, **kwargs)
    return _wrap(res)


def _apply_cast(*args: OpArg, **kwargs: OpArg) -> Tensor:
    """Applies the cast operation.

    Args:
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the cast operation applied.
    """
    _args = [a._tensor if isinstance(a, Tensor) else a for a in args]
    if len(_args) == 2:
        kwargs["dtype"] = _args[1]
        _args = [_args[0]]
    res = _ops.cast(*_args, **kwargs)
    return _wrap(res)


cast = _apply_cast


def cbrt(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the cbrt operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the cbrt operation applied.
    """
    _ = out
    res = _ops.cbrt(_to_tensor(input))
    return _wrap(res)


def ceil(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the ceil operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the ceil operation applied.
    """
    _ = out
    res = _ops.ceil(_to_tensor(input))
    return _wrap(res)


def cholesky(
    input: TensorLike | None = None,
    upper: bool = False,
    *,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the cholesky operation.

    Args:
        input: Input symmetric positive-definite matrix tensor.
        upper: Whether to return upper triangular factor.
        out: Optional output tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the cholesky operation applied.
    """
    _ = (upper, out)
    res = get_op("Cholesky")()(_to_tensor(input), **kwargs)
    return _wrap(res)


def concatenate(
    tensors: OpArg | Sequence[Tensor] = None,
    dim: OpArg = 0,
    *,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the concatenate operation.

    Args:
        tensors: Sequence of tensors to concatenate.
        dim: Dimension along which to concatenate.
        out: Optional output tensor.
        **kwargs: Arbitrary keyword arguments (`axis`).

    Returns:
        Tensor: Concatenated tensor.
    """
    _ = out
    eff_dim = kwargs.get("axis", dim)
    seq = tensors if isinstance(tensors, (list, tuple)) else []
    if not _tracer.is_tracing and _builtin_any(
        isinstance(t, Tensor) and t.requires_grad for t in seq
    ):
        from .autograd.math_ops import ConcatenateBackward

        return ConcatenateBackward.apply(eff_dim, *seq)
    if _tracer.is_tracing and seq:
        wrapped_seq = [
            t if isinstance(t, Tensor) else _wrap(_to_tensor(t)) for t in seq
        ]
        rank = len(wrapped_seq[0].shape)
        axis_int = int(eff_dim) if isinstance(eff_dim, int) else 0
        norm_axis = axis_int if axis_int >= 0 else rank + axis_int
        out_dims: list[int] = []
        for idx_d in _builtin_range(rank):
            if idx_d == norm_axis:
                acc_d: int = 0
                for item_t in wrapped_seq:
                    d_sz = item_t.shape[norm_axis]
                    acc_d = (
                        d_sz + acc_d if isinstance(d_sz, _SymbolicDim) else acc_d + d_sz
                    )
                out_dims.append(acc_d)
            else:
                out_dims.append(wrapped_seq[0].shape[idx_d])
        return _wrap(
            _emit_shape_node(
                "Concat",
                [item_t._tensor for item_t in wrapped_seq],
                {"axis": norm_axis},
                _to_compiler_shape(tuple(out_dims)),
                wrapped_seq[0].dtype,
            )
        )
    tensors_t = [t._tensor if isinstance(t, Tensor) else t for t in seq]
    res = get_op("Concatenate")()(tensors_t, axis=eff_dim)
    return _wrap(res)


def conj(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the conj operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the conj operation applied.
    """
    _ = out
    res = _ops.conj(_to_tensor(input))
    return _wrap(res)


def copysign(
    input: TensorLike, other: TensorLike, *, out: Tensor | None = None
) -> Tensor:
    """Applies the copysign operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the copysign operation applied.
    """
    _ = out
    res = _ops.copysign(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def cos(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the cos operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the cos operation applied.
    """
    _ = out
    if isinstance(input, Tensor) and input.requires_grad:
        from .autograd.math_ops import CosBackward

        return CosBackward.apply(input)
    res = _ops.cos(_to_tensor(input))
    return _wrap(res)


def cosh(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the cosh operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the cosh operation applied.
    """
    _ = out
    res = _ops.cosh(_to_tensor(input))
    return _wrap(res)


def count_nonzero(
    input: TensorLike,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
    *,
    axis: int | Sequence[int] | None = None,
    keepdims: bool = False,
    dtype: DTypeLike = None,
    out: Tensor | None = None,
) -> Tensor:
    """Applies the count_nonzero reduction operation.

    Args:
        input: Input tensor or scalar.
        dim: Optional dimension or sequence of dimensions to reduce.
        keepdim: Whether the output tensor has `dim` retained or not.
        axis: Optional alias for `dim`.
        keepdims: Optional alias for `keepdim`.
        dtype: Optional desired data type of returned tensor.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the count_nonzero operation applied.
    """
    _ = (dtype, out)
    eff_axis = dim if dim is not None else axis
    eff_keepdims = keepdim or keepdims
    res = _reductions.count_nonzero(
        _to_tensor(input), axis=eff_axis, keepdims=eff_keepdims
    )
    return _wrap(res)


def deg2rad(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the deg2rad operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the deg2rad operation applied.
    """
    _ = out
    res = _ops.deg2rad(_to_tensor(input))
    return _wrap(res)


def det(input: TensorLike | None = None, *args: OpArg, **kwargs: OpArg) -> Tensor:
    """Applies the det operation.

    Args:
        input: Input square matrix tensor.
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the det operation applied.
    """
    _ = args
    res = get_op("Det")()(_to_tensor(input), **kwargs)
    return _wrap(res)


def diag(
    input: TensorLike | None = None,
    diagonal: int = 0,
    *,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the diag operation.

    Args:
        input: Input tensor.
        diagonal: Diagonal offset.
        out: Optional output tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the diag operation applied.
    """
    _ = (out, kwargs)
    res = _ops.diag(_to_tensor(input), diagonal=diagonal)
    return _wrap(res)


def digamma(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the digamma operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the digamma operation applied.
    """
    _ = out
    return special.digamma(_wrap(_to_tensor(input)))


def divide(
    input: TensorLike,
    other: TensorLike,
    *,
    rounding_mode: str | None = None,
    out: Tensor | None = None,
) -> Tensor:
    """Applies the divide operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        rounding_mode: Type of rounding applied to the result.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the divide operation applied.
    """
    _ = (rounding_mode, out)
    if _tracer.is_tracing:
        from .autograd.math_ops import _emit_traced_binary_onnx

        return _emit_traced_binary_onnx("Div", _to_tensor(input), _to_tensor(other))
    res = _ops.divide(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def dot(
    input: TensorLike | None = None,
    tensor: TensorLike | None = None,
    *,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the dot operation.

    Args:
        input: First 1D tensor.
        tensor: Second 1D tensor.
        out: Optional output tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the dot operation applied.
    """
    _ = out
    res = _ops.dot(_to_tensor(input), _to_tensor(tensor), **kwargs)
    return _wrap(res)


def dynamic_slice(*args: OpArg, **kwargs: OpArg) -> Tensor:
    """Applies the dynamic_slice operation.

    Args:
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the dynamic_slice operation applied.
    """
    _ = kwargs
    operand = _to_tensor(args[0] if len(args) >= 1 else None)
    raw_starts = args[1] if len(args) >= 2 else ()
    starts_seq: Sequence[OpArg] = (
        raw_starts if isinstance(raw_starts, (tuple, list)) else (raw_starts,)
    )
    raw_sizes = args[2] if len(args) >= 3 else ()
    sizes_seq: Sequence[OpArg] = (
        raw_sizes if isinstance(raw_sizes, (tuple, list)) else (raw_sizes,)
    )
    res = _dynamic_slice(
        operand,
        [_to_tensor(s) for s in starts_seq],
        [_coerce_dim(s) for s in sizes_seq],
    )
    return _wrap(res)


def eigh(*args: OpArg, **kwargs: OpArg) -> tuple[Tensor, ...]:
    """Applies the eigh operation.

    Args:
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tuple of `(eigenvalues, eigenvectors)` tensors.
    """
    res = dispatch_multi_op(
        "Eigh", *[a._tensor if isinstance(a, Tensor) else a for a in args], **kwargs
    )
    return _wrap_tuple(res)


def eigvalsh(*args: OpArg, **kwargs: OpArg) -> Tensor:
    """Applies the eigvalsh operation.

    Args:
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the eigvalsh operation applied.
    """
    res = get_op("Eigvalsh")()(
        *[a._tensor if isinstance(a, Tensor) else a for a in args], **kwargs
    )
    return _wrap(res)


def einsum(
    equation: str = "",
    *operands: OpArg,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the einsum operation.

    Args:
        equation: Einstein summation equation string.
        *operands: Tensors to contract.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the einsum operation applied.
    """
    _ = kwargs
    res = _linalg_einsum.einsum(
        equation,
        *[_to_tensor(a) for a in operands],
    )
    return _wrap(res)


def empty(
    *size: OpArg,
    dtype: DTypeLike = None,
    layout: OpArg = None,
    device: OpArg = None,
    pin_memory: bool | None = None,
    memory_format: OpArg = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the empty operation.

    Args:
        *size: Variable length shape argument list.
        dtype: Desired data type of returned tensor.
        layout: Desired layout of returned Tensor.
        device: Desired device of returned tensor.
        pin_memory: If set, returned tensor would be allocated in pinned memory.
        memory_format: Desired memory format of returned Tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the empty operation applied.
    """
    _ = (layout, device, pin_memory, memory_format, kwargs)
    res = _ops.empty(_resolve_shape(size), dtype=_resolve_dtype(dtype))
    return _wrap(res)


def equal(input: TensorLike, other: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the equal operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the equal operation applied.
    """
    _ = out
    res = _ops.equal(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def erf(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the erf operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the erf operation applied.
    """
    _ = out
    res = _ops.erf(_to_tensor(input))
    return _wrap(res)


def erfc(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the erfc operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the erfc operation applied.
    """
    _ = out
    res = _ops.erfc(_to_tensor(input))
    return _wrap(res)


def erfinv(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the erfinv operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the erfinv operation applied.
    """
    _ = out
    return special.erfinv(_wrap(_to_tensor(input)))


def exp(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the exp operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the exp operation applied.
    """
    _ = out
    if isinstance(input, Tensor) and input.requires_grad:
        from .autograd.math_ops import ExpBackward

        return ExpBackward.apply(input)
    res = _ops.exp(_to_tensor(input))
    return _wrap(res)


def exp2(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the exp2 operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the exp2 operation applied.
    """
    _ = out
    res = _ops.exp2(_to_tensor(input))
    return _wrap(res)


def expand(*args: OpArg, **kwargs: OpArg) -> Tensor:
    """Applies the expand operation.

    Args:
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the expand operation applied.
    """
    res = get_op("BroadcastTo")()(
        *[a._tensor if isinstance(a, Tensor) else a for a in args], **kwargs
    )
    return _wrap(res)


def expm1(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the expm1 operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the expm1 operation applied.
    """
    _ = out
    res = _ops.expm1(_to_tensor(input))
    return _wrap(res)


def eye(
    n: int = 0,
    m: int | None = None,
    *,
    out: Tensor | None = None,
    dtype: DTypeLike = None,
    layout: OpArg = None,
    device: OpArg = None,
    requires_grad: bool = False,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the eye operation.

    Args:
        n: Number of rows.
        m: Number of columns (defaults to `n`).
        out: Optional output tensor.
        dtype: Desired data type of returned tensor.
        layout: Desired layout of returned Tensor.
        device: Desired device of returned tensor.
        requires_grad: If autograd should record operations on the returned tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the eye operation applied.
    """
    _ = (out, layout, device, requires_grad, kwargs)
    res = _ops.eye(n, m=m, dtype=_resolve_dtype(dtype))
    return _wrap(res)


def fix(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the fix operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the fix operation applied.
    """
    _ = out
    res = _ops.fix(_to_tensor(input))
    return _wrap(res)


def flatten(input: Tensor, start_dim: int = 0, end_dim: int = -1) -> Tensor:
    """Flattens a contiguous range of dims into a tensor.

    Args:
        input: Input tensor.
        start_dim: First dim to flatten.
        end_dim: Last dim to flatten.

    Returns:
        Flattened tensor.
    """
    _ = (start_dim, end_dim)
    return reshape(input, (-1,))


def float_power(
    input: TensorLike,
    exponent: TensorLike | None = None,
    *,
    other: TensorLike | None = None,
    out: Tensor | None = None,
) -> Tensor:
    """Applies the float_power operation element-wise.

    Args:
        input: First input tensor or scalar.
        exponent: Exponent tensor or scalar.
        other: Optional alias for `exponent`.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the float_power operation applied.
    """
    _ = out
    rhs = exponent if exponent is not None else other
    res = _ops.float_power(_to_tensor(input), _to_tensor(rhs))
    return _wrap(res)


def floor(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the floor operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the floor operation applied.
    """
    _ = out
    res = _ops.floor(_to_tensor(input))
    return _wrap(res)


def floor_divide(
    input: TensorLike, other: TensorLike, *, out: Tensor | None = None
) -> Tensor:
    """Applies the floor_divide operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the floor_divide operation applied.
    """
    _ = out
    res = _ops.floor_divide(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def fmax(input: TensorLike, other: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the fmax operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the fmax operation applied.
    """
    _ = out
    res = _ops.fmax(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def fmin(input: TensorLike, other: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the fmin operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the fmin operation applied.
    """
    _ = out
    res = _ops.fmin(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def fmod(input: TensorLike, other: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the fmod operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the fmod operation applied.
    """
    _ = out
    res = _ops.fmod(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def frexp(
    input: TensorLike | None = None,
    *,
    out: tuple[Tensor, ...] | None = None,
    **kwargs: OpArg,
) -> tuple[Tensor, ...]:
    """Applies the frexp operation.

    Args:
        input: Input tensor.
        out: Optional output tensor tuple.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Decomposed `(mantissa, exponent)` tensors.
    """
    _ = out
    res = dispatch_multi_op("Frexp", _to_tensor(input), **kwargs)
    return _wrap_tuple(res)


def full(
    size: OpArg = (),
    fill_value: OpArg = 0.0,
    *,
    out: Tensor | None = None,
    dtype: DTypeLike = None,
    layout: OpArg = None,
    device: OpArg = None,
    requires_grad: bool = False,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the full operation.

    Args:
        size: Output tensor shape.
        fill_value: Value to fill the output tensor with.
        out: Optional output tensor.
        dtype: Desired data type of returned tensor.
        layout: Desired layout of returned Tensor.
        device: Desired device of returned tensor.
        requires_grad: If autograd should record operations on the returned tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the full operation applied.
    """
    _ = (out, layout, device, requires_grad, kwargs)
    res = _ops.full(
        _resolve_shape((size,)),
        _coerce_number(fill_value),
        dtype=_resolve_dtype(dtype),
    )
    return _wrap(res)


def full_like(
    input: TensorLike | None = None,
    fill_value: OpArg = 0.0,
    *,
    memory_format: OpArg = None,
    dtype: DTypeLike = None,
    layout: OpArg = None,
    device: OpArg = None,
    pin_memory: bool | None = None,
    requires_grad: bool = False,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the full_like operation.

    Args:
        input: Reference tensor whose size determines output shape.
        fill_value: Value to fill the output tensor with.
        memory_format: Desired memory format of returned Tensor.
        dtype: Desired data type of returned tensor.
        layout: Desired layout of returned Tensor.
        device: Desired device of returned tensor.
        pin_memory: If set, returned tensor would be allocated in pinned memory.
        requires_grad: If autograd should record operations on the returned tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the full_like operation applied.
    """
    _ = (memory_format, layout, device, pin_memory, requires_grad, kwargs)
    if _tracer.is_tracing:
        in_t = input if isinstance(input, Tensor) else _wrap(_to_tensor(input))
        return in_t * 0.0 + _coerce_number(fill_value)
    res = _ops.full_like(
        _to_tensor(input),
        _coerce_number(fill_value),
        dtype=_resolve_dtype(dtype),
    )
    return _wrap(res)


def gather(
    input: OpArg = None,
    dim: OpArg = None,
    index: OpArg = None,
    *,
    sparse_grad: bool = False,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Gathers values along an axis specified by dim.

    Args:
        input: Source tensor.
        dim: Axis along which to index.
        index: Indices of elements to gather.
        sparse_grad: If True, gradient w.r.t. input will be a sparse tensor.
        out: Optional destination tensor.
        **kwargs: Keyword arguments (`axis`).

    Returns:
        Gathered tensor.
    """
    _ = (sparse_grad, out)
    if not _tracer.is_tracing:
        _ensure_compiler_mode()
    in_t = input if isinstance(input, Tensor) else _wrap(_to_tensor(input))
    axis_arg = kwargs.pop("axis", None)
    raw_dim = dim if dim is not None else axis_arg
    eff_dim = int(raw_dim) if isinstance(raw_dim, int) else 0
    rank = len(in_t.shape)
    norm_dim = eff_dim if eff_dim >= 0 else rank + eff_dim
    if index is None:
        return in_t
    idx_t = index if isinstance(index, Tensor) else Tensor(index, dtype=DType.int64)
    if not _tracer.is_tracing and in_t.requires_grad:
        from .autograd.math_ops import GatherBackward

        return GatherBackward.apply(in_t, norm_dim, idx_t)
    work_in = in_t
    if (
        not _tracer.is_tracing
        and rank > 0
        and len(idx_t.shape) == rank
        and _builtin_any(
            k != norm_dim and idx_t.shape[k] < in_t.shape[k]
            for k in _builtin_range(rank)
        )
    ):
        slices = tuple(
            builtins.slice(0, int(idx_t.shape[k]))
            if k != norm_dim
            else builtins.slice(None)
            for k in _builtin_range(rank)
        )
        work_in = in_t[slices]
    return _wrap(
        _shape_indexing.gather(
            _to_tensor(work_in), norm_dim, _to_tensor(idx_t, dtype=DType.int64)
        )
    )


def gather_nd(*args: OpArg, **kwargs: OpArg) -> Tensor:
    """Applies the gather_nd operation.

    Args:
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the gather_nd operation applied.
    """
    res = get_op("GatherNd")()(
        *[a._tensor if isinstance(a, Tensor) else a for a in args], **kwargs
    )
    return _wrap(res)


def gcd(
    input: TensorLike | None = None,
    other: TensorLike | None = None,
    *args: OpArg,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the gcd operation.

    Args:
        input: First input tensor.
        other: Second input tensor.
        *args: Additional positional arguments.
        out: Optional output tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the gcd operation applied.
    """
    _ = (args, out)
    res = _ops.gcd(_to_tensor(input), _to_tensor(other), **kwargs)
    return _wrap(res)


def greater(
    input: TensorLike, other: TensorLike, *, out: Tensor | None = None
) -> Tensor:
    """Applies the greater operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the greater operation applied.
    """
    _ = out
    res = _ops.greater(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def greater_equal(
    input: TensorLike, other: TensorLike, *, out: Tensor | None = None
) -> Tensor:
    """Applies the greater_equal operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the greater_equal operation applied.
    """
    _ = out
    res = _ops.greater_equal(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def heaviside(
    input: TensorLike,
    values: TensorLike | None = None,
    *,
    other: TensorLike | None = None,
    out: Tensor | None = None,
) -> Tensor:
    """Applies the heaviside operation element-wise.

    Args:
        input: First input tensor or scalar.
        values: Values to use where `input == 0`.
        other: Optional alias for `values`.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the heaviside operation applied.
    """
    _ = out
    rhs = values if values is not None else other
    res = _ops.heaviside(_to_tensor(input), _to_tensor(rhs))
    return _wrap(res)


def hypot(input: TensorLike, other: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the hypot operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the hypot operation applied.
    """
    _ = out
    res = _ops.hypot(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def identity(*args: OpArg, **kwargs: OpArg) -> Tensor:
    """Applies the identity operation.

    Args:
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the identity operation applied.
    """
    _ = kwargs
    res = _ops.identity(_coerce_dim(args[0] if len(args) >= 1 else 0))
    return _wrap(res)


def imag(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the imag operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the imag operation applied.
    """
    _ = out
    res = _ops.imag(_to_tensor(input))
    return _wrap(res)


def inner(input: TensorLike, other: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the inner operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the inner operation applied.
    """
    _ = out
    res = _ops.inner(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def inv(*args: OpArg, **kwargs: OpArg) -> Tensor:
    """Applies the inv operation.

    Args:
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the inv operation applied.
    """
    res = get_op("Inv")()(
        *[a._tensor if isinstance(a, Tensor) else a for a in args], **kwargs
    )
    return _wrap(res)


def isclose(
    input: TensorLike,
    other: TensorLike,
    rtol: float = 1e-05,
    atol: float = 1e-08,
    equal_nan: bool = False,
) -> Tensor:
    """Applies the isclose element-wise comparison.

    Args:
        input: First tensor or scalar to compare.
        other: Second tensor or scalar to compare.
        rtol: Relative tolerance.
        atol: Absolute tolerance.
        equal_nan: If True, two NaNs will be considered equal.

    Returns:
        Tensor: Boolean tensor indicating where `input` and `other` are close.
    """
    res = _ops.isclose(
        _to_tensor(input),
        _to_tensor(other),
        rtol=rtol,
        atol=atol,
        equal_nan=equal_nan,
    )
    return _wrap(res)


def isfinite(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the isfinite operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the isfinite operation applied.
    """
    _ = out
    res = _ops.isfinite(_to_tensor(input))
    return _wrap(res)


def isinf(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the isinf operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the isinf operation applied.
    """
    _ = out
    res = _ops.isinf(_to_tensor(input))
    return _wrap(res)


def isnan(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the isnan operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the isnan operation applied.
    """
    _ = out
    res = _ops.isnan(_to_tensor(input))
    return _wrap(res)


def lcm(
    input: TensorLike | None = None,
    other: TensorLike | None = None,
    *args: OpArg,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the lcm operation.

    Args:
        input: First input tensor.
        other: Second input tensor.
        *args: Additional positional arguments.
        out: Optional output tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the lcm operation applied.
    """
    _ = (args, out)
    res = _ops.lcm(_to_tensor(input), _to_tensor(other), **kwargs)
    return _wrap(res)


def ldexp(input: TensorLike, other: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the ldexp operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the ldexp operation applied.
    """
    _ = out
    res = _ops.ldexp(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def left_shift(*args: OpArg, **kwargs: OpArg) -> Tensor:
    """Applies the left_shift operation.

    Args:
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the left_shift operation applied.
    """
    res = _ops.left_shift(
        *[a._tensor if isinstance(a, Tensor) else a for a in args], **kwargs
    )
    return _wrap(res)


def less(input: TensorLike, other: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the less operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the less operation applied.
    """
    _ = out
    res = _ops.less(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def less_equal(
    input: TensorLike, other: TensorLike, *, out: Tensor | None = None
) -> Tensor:
    """Applies the less_equal operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the less_equal operation applied.
    """
    _ = out
    res = _ops.less_equal(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def lgamma(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the lgamma operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the lgamma operation applied.
    """
    _ = out
    t = input if isinstance(input, Tensor) else Tensor(input)
    return special.gammaln(t)


def linspace(
    start: OpArg = 0.0,
    end: OpArg = 1.0,
    steps: int = 100,
    *,
    out: Tensor | None = None,
    dtype: DTypeLike = None,
    layout: OpArg = None,
    device: OpArg = None,
    requires_grad: bool = False,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the linspace operation.

    Args:
        start: Starting value for the set of points.
        end: Ending value for the set of points.
        steps: Size of the constructed tensor.
        out: Optional output tensor.
        dtype: Desired data type of returned tensor.
        layout: Desired layout of returned Tensor.
        device: Desired device of returned tensor.
        requires_grad: If autograd should record operations on the returned tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the linspace operation applied.
    """
    _ = (out, layout, device, requires_grad, kwargs)
    res = _ops.linspace(
        _coerce_number(start),
        _coerce_number(end),
        steps,
        dtype=_resolve_dtype(dtype),
    )
    return _wrap(res)


def log(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the log operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the log operation applied.
    """
    _ = out
    if isinstance(input, Tensor) and input.requires_grad:
        from .autograd.math_ops import LogBackward

        return LogBackward.apply(input)
    res = _ops.log(_to_tensor(input))
    return _wrap(res)


def log10(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the log10 operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the log10 operation applied.
    """
    _ = out
    res = _ops.log10(_to_tensor(input))
    return _wrap(res)


def log1p(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the log1p operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the log1p operation applied.
    """
    _ = out
    res = _ops.log1p(_to_tensor(input))
    return _wrap(res)


def log2(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the log2 operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the log2 operation applied.
    """
    _ = out
    res = _ops.log2(_to_tensor(input))
    return _wrap(res)


def logaddexp(
    input: TensorLike, other: TensorLike, *, out: Tensor | None = None
) -> Tensor:
    """Applies the logaddexp operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the logaddexp operation applied.
    """
    _ = out
    res = _ops.logaddexp(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def logaddexp2(
    input: TensorLike, other: TensorLike, *, out: Tensor | None = None
) -> Tensor:
    """Applies the logaddexp2 operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the logaddexp2 operation applied.
    """
    _ = out
    res = _ops.logaddexp2(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def logical_and(
    input: TensorLike | None = None,
    other: TensorLike | None = None,
    *args: OpArg,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the logical_and operation.

    Args:
        input: First input tensor.
        other: Second input tensor.
        *args: Additional positional arguments.
        out: Optional output tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the logical_and operation applied.
    """
    _ = (args, out)
    res = _ops.logical_and(_to_tensor(input), _to_tensor(other), **kwargs)
    return _wrap(res)


def logical_not(
    input: TensorLike | None = None,
    *,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the logical_not operation.

    Args:
        input: Input tensor.
        out: Optional output tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the logical_not operation applied.
    """
    _ = out
    res = _ops.logical_not(_to_tensor(input), **kwargs)
    return _wrap(res)


def logical_or(
    input: TensorLike | None = None,
    other: TensorLike | None = None,
    *args: OpArg,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the logical_or operation.

    Args:
        input: First input tensor.
        other: Second input tensor.
        *args: Additional positional arguments.
        out: Optional output tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the logical_or operation applied.
    """
    _ = (args, out)
    res = _ops.logical_or(_to_tensor(input), _to_tensor(other), **kwargs)
    return _wrap(res)


def logical_xor(
    input: TensorLike | None = None,
    other: TensorLike | None = None,
    *args: OpArg,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the logical_xor operation.

    Args:
        input: First input tensor.
        other: Second input tensor.
        *args: Additional positional arguments.
        out: Optional output tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the logical_xor operation applied.
    """
    _ = (args, out)
    res = _ops.logical_xor(_to_tensor(input), _to_tensor(other), **kwargs)
    return _wrap(res)


def logsumexp(
    input: TensorLike,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
    *,
    axis: int | Sequence[int] | None = None,
    keepdims: bool = False,
    dtype: DTypeLike = None,
    out: Tensor | None = None,
) -> Tensor:
    """Applies the logsumexp reduction operation.

    Args:
        input: Input tensor or scalar.
        dim: Optional dimension or sequence of dimensions to reduce.
        keepdim: Whether the output tensor has `dim` retained or not.
        axis: Optional alias for `dim`.
        keepdims: Optional alias for `keepdim`.
        dtype: Optional desired data type of returned tensor.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the logsumexp operation applied.
    """
    _ = (dtype, out)
    eff_axis = dim if dim is not None else axis
    eff_keepdims = keepdim or keepdims
    res = _reductions.logsumexp(_to_tensor(input), axis=eff_axis, keepdims=eff_keepdims)
    return _wrap(res)


def matmul(
    input: TensorLike | None = None,
    other: TensorLike | None = None,
    *,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the matmul operation.

    Args:
        input: First tensor to be multiplied.
        other: Second tensor to be multiplied.
        out: Optional output tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the matmul operation applied.
    """
    _ = out
    if (
        not _tracer.is_tracing
        and not kwargs
        and input is not None
        and other is not None
        and (
            (isinstance(input, Tensor) and input.requires_grad)
            or (isinstance(other, Tensor) and other.requires_grad)
        )
    ):
        from .autograd.math_ops import MatmulBackward

        return MatmulBackward.apply(input, other)
    a_t = _to_tensor(input)
    b_t = _to_tensor(other)
    if (
        _tracer.is_tracing
        and isinstance(a_t.data, ProxyTensor)
        and isinstance(b_t.data, ProxyTensor)
    ):
        proxy_out = a_t.data @ b_t.data
        return _wrap(
            _SwitcherooTensor(
                data=proxy_out,
                config=_TensorConfig(
                    shape=proxy_out.shape, dtype=a_t.dtype, device=a_t.device
                ),
            )
        )
    res = _ops.matmul(a_t, b_t)
    return _wrap(res)


def matrix_power(
    input: TensorLike | None = None,
    n: int = 1,
    *,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the matrix_power operation.

    Args:
        input: Square matrix tensor.
        n: Integer exponent.
        out: Optional output tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the matrix_power operation applied.
    """
    _ = out
    res = get_op("MatrixPower")()(_to_tensor(input), n, **kwargs)
    return _wrap(res)


def _emit_traced_onnx_reduction(
    onnx_op: str,
    input: TensorLike,
    eff_axis: int | Sequence[int] | None,
    eff_keepdims: bool,
) -> Tensor:
    """Emits a canonical `ai.onnx` `Reduce*` node with `axes` and `keepdims` attributes during AoT tracing.

    Args:
        onnx_op: Canonical ONNX reduction mnemonic (`'ReduceMean'`, `'ReduceSum'`, `'ReduceMax'`, `'ReduceMin'`, `'ReduceProd'`).
        input: Input tensor or scalar.
        eff_axis: Reduction dimension(s) or `None` for full reduction.
        eff_keepdims: Whether reduced dimensions are retained with size `1`.

    Returns:
        Traced reduced `Tensor`.
    """
    in_t = input if isinstance(input, Tensor) else _wrap(_to_tensor(input))
    in_shape = in_t.shape
    rank = len(in_shape)
    if eff_axis is None:
        norm_axes = list(_builtin_range(rank))
    elif isinstance(eff_axis, int):
        norm_axes = [eff_axis if eff_axis >= 0 else rank + eff_axis]
    else:
        norm_axes = [int(a) if int(a) >= 0 else rank + int(a) for a in eff_axis]
    axes_set = set(norm_axes)
    if eff_keepdims:
        out_dims = [1 if i in axes_set else in_shape[i] for i in _builtin_range(rank)]
    else:
        out_dims = [in_shape[i] for i in _builtin_range(rank) if i not in axes_set]
    return _wrap(
        _emit_shape_node(
            onnx_op,
            [_to_tensor(in_t)],
            {"axes": norm_axes, "keepdims": 1 if eff_keepdims else 0},
            _to_compiler_shape(tuple(out_dims)),
            in_t.dtype,
        )
    )


def max(
    input: TensorLike,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
    *,
    axis: int | Sequence[int] | None = None,
    keepdims: bool = False,
    dtype: DTypeLike = None,
    out: Tensor | None = None,
) -> Tensor:
    """Applies the max reduction operation.

    Args:
        input: Input tensor or scalar.
        dim: Optional dimension or sequence of dimensions to reduce.
        keepdim: Whether the output tensor has `dim` retained or not.
        axis: Optional alias for `dim`.
        keepdims: Optional alias for `keepdim`.
        dtype: Optional desired data type of returned tensor.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the max operation applied.
    """
    _ = (dtype, out)
    eff_axis = dim if dim is not None else axis
    eff_keepdims = keepdim or keepdims
    if _tracer.is_tracing:
        return _emit_traced_onnx_reduction("ReduceMax", input, eff_axis, eff_keepdims)
    if isinstance(input, Tensor) and input.requires_grad:
        from .autograd.math_ops import MaxBackward

        return MaxBackward.apply(input, eff_axis, eff_keepdims)
    res = _reductions.max(_to_tensor(input), axis=eff_axis, keepdims=eff_keepdims)
    return _wrap(res)


def maximum(
    input: TensorLike, other: TensorLike, *, out: Tensor | None = None
) -> Tensor:
    """Applies the maximum operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the maximum operation applied.
    """
    _ = out
    res = _ops.maximum(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def mean(
    input: TensorLike,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
    *,
    axis: int | Sequence[int] | None = None,
    keepdims: bool = False,
    dtype: DTypeLike = None,
    out: Tensor | None = None,
) -> Tensor:
    """Applies the mean reduction operation.

    Args:
        input: Input tensor or scalar.
        dim: Optional dimension or sequence of dimensions to reduce.
        keepdim: Whether the output tensor has `dim` retained or not.
        axis: Optional alias for `dim`.
        keepdims: Optional alias for `keepdim`.
        dtype: Optional desired data type of returned tensor.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the mean operation applied.
    """
    _ = (dtype, out)
    eff_axis = dim if dim is not None else axis
    eff_keepdims = keepdim or keepdims
    if _tracer.is_tracing:
        return _emit_traced_onnx_reduction("ReduceMean", input, eff_axis, eff_keepdims)
    if isinstance(input, Tensor) and input.requires_grad:
        from .autograd.math_ops import MeanBackward

        return MeanBackward.apply(input, eff_axis, eff_keepdims)
    res = _reductions.mean(_to_tensor(input), axis=eff_axis, keepdims=eff_keepdims)
    return _wrap(res)


def meshgrid(
    *tensors: OpArg,
    indexing: str | None = None,
    **kwargs: OpArg,
) -> tuple[Tensor, ...]:
    """Applies the meshgrid operation.

    Args:
        *tensors: 1D input tensors defining grid coordinates.
        indexing: Grid indexing mode (`ij` or `xy`).
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Grid coordinate tensors.
    """
    _ = kwargs
    idx_mode = indexing if indexing is not None else "ij"
    res = _shape_pad_and_tile.meshgrid(
        *[_to_tensor(a) for a in tensors],
        indexing=idx_mode,
    )
    return _wrap_tuple(res)


def min(
    input: TensorLike,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
    *,
    axis: int | Sequence[int] | None = None,
    keepdims: bool = False,
    dtype: DTypeLike = None,
    out: Tensor | None = None,
) -> Tensor:
    """Applies the min reduction operation.

    Args:
        input: Input tensor or scalar.
        dim: Optional dimension or sequence of dimensions to reduce.
        keepdim: Whether the output tensor has `dim` retained or not.
        axis: Optional alias for `dim`.
        keepdims: Optional alias for `keepdim`.
        dtype: Optional desired data type of returned tensor.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the min operation applied.
    """
    _ = (dtype, out)
    eff_axis = dim if dim is not None else axis
    eff_keepdims = keepdim or keepdims
    if _tracer.is_tracing:
        return _emit_traced_onnx_reduction("ReduceMin", input, eff_axis, eff_keepdims)
    if isinstance(input, Tensor) and input.requires_grad:
        from .autograd.math_ops import MinBackward

        return MinBackward.apply(input, eff_axis, eff_keepdims)
    res = _reductions.min(_to_tensor(input), axis=eff_axis, keepdims=eff_keepdims)
    return _wrap(res)


def minimum(
    input: TensorLike, other: TensorLike, *, out: Tensor | None = None
) -> Tensor:
    """Applies the minimum operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the minimum operation applied.
    """
    _ = out
    res = _ops.minimum(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def mod(input: TensorLike, other: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the mod operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the mod operation applied.
    """
    _ = out
    res = _ops.mod(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def moveaxis(
    input: TensorLike | None = None,
    source: OpArg = 0,
    destination: OpArg = 0,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the moveaxis operation.

    Args:
        input: Input tensor.
        source: Original positions of the dims to move.
        destination: Destination positions for each of the original dims.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the moveaxis operation applied.
    """
    res = _ops.moveaxis(_to_tensor(input), source, destination, **kwargs)
    return _wrap(res)


def multiply(
    input: TensorLike, other: TensorLike, *, out: Tensor | None = None
) -> Tensor:
    """Applies the multiply operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the multiply operation applied.
    """
    _ = out
    if _tracer.is_tracing:
        from .autograd.math_ops import _emit_traced_binary_onnx

        return _emit_traced_binary_onnx("Mul", _to_tensor(input), _to_tensor(other))
    res = _ops.multiply(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def negative(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the negative operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the negative operation applied.
    """
    _ = out
    if _tracer.is_tracing:
        from .autograd.math_ops import _emit_traced_unary_onnx

        return _emit_traced_unary_onnx("Neg", _to_tensor(input))
    res = _ops.negative(_to_tensor(input))
    return _wrap(res)


def nextafter(
    input: TensorLike, other: TensorLike, *, out: Tensor | None = None
) -> Tensor:
    """Applies the nextafter operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the nextafter operation applied.
    """
    _ = out
    res = _ops.nextafter(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def norm(
    input: OpArg = None,
    p: OpArg = 2,
    dim: OpArg = None,
    keepdim: bool = False,
    out: Tensor | None = None,
    dtype: DTypeLike = None,
    **kwargs: OpArg,
) -> Tensor:
    """Computes the matrix or vector norm of a given tensor.

    Args:
        input: Input tensor.
        p: Order of norm.
        dim: Dimension(s) over which to compute the norm.
        keepdim: Whether the output tensors have `dim` retained or not.
        out: Optional output tensor.
        dtype: Optional desired data type of returned tensor.
        **kwargs: Additional keyword arguments.

    Returns:
        Computed norm tensor.
    """
    _ = (out, dtype, kwargs)
    tensor_in = input._tensor if isinstance(input, Tensor) else input
    p_val = p
    p = float(p_val) if isinstance(p_val, (int, float)) else 2.0

    sum_kwargs: dict[str, OpArg] = {}
    if dim is not None:
        sum_kwargs["axis"] = dim
    if keepdim:
        sum_kwargs["keepdims"] = keepdim

    p_tensor = Tensor(p)._tensor
    pow_tensor = _ops.power(tensor_in, p_tensor)
    summed = _reductions.sum(pow_tensor, **sum_kwargs)

    if p == 2.0:
        res = _ops.sqrt(summed)
    else:
        inv_p_tensor = Tensor(1.0 / p)._tensor
        res = _ops.power(summed, inv_p_tensor)

    return _wrap(res)


def not_equal(
    input: TensorLike, other: TensorLike, *, out: Tensor | None = None
) -> Tensor:
    """Applies the not_equal operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the not_equal operation applied.
    """
    _ = out
    res = _ops.not_equal(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def ones(
    *size: OpArg,
    dtype: DTypeLike = None,
    layout: OpArg = None,
    device: OpArg = None,
    pin_memory: bool | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the ones operation.

    Args:
        *size: Variable length shape argument list.
        dtype: Desired data type of returned tensor.
        layout: Desired layout of returned Tensor.
        device: Desired device of returned tensor.
        pin_memory: If set, returned tensor would be allocated in pinned memory.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the ones operation applied.
    """
    _ = (layout, device, pin_memory)
    out = _wrap(_ops.ones(_resolve_shape(size), dtype=_resolve_dtype(dtype)))
    out.requires_grad = bool(kwargs.get("requires_grad", False))
    return out


def ones_like(
    input: TensorLike | None = None,
    *,
    memory_format: OpArg = None,
    dtype: DTypeLike = None,
    layout: OpArg = None,
    device: OpArg = None,
    pin_memory: bool | None = None,
    requires_grad: bool = False,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the ones_like operation.

    Args:
        input: Reference tensor whose size determines output shape.
        memory_format: Desired memory format of returned Tensor.
        dtype: Desired data type of returned tensor.
        layout: Desired layout of returned Tensor.
        device: Desired device of returned tensor.
        pin_memory: If set, returned tensor would be allocated in pinned memory.
        requires_grad: If autograd should record operations on the returned tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the ones_like operation applied.
    """
    _ = (memory_format, layout, device, pin_memory, requires_grad, kwargs)
    if _tracer.is_tracing:
        in_t = input if isinstance(input, Tensor) else _wrap(_to_tensor(input))
        return in_t * 0.0 + 1.0
    res = _ops.ones_like(_to_tensor(input), dtype=_resolve_dtype(dtype))
    return _wrap(res)


def outer(
    input: TensorLike,
    vec2: TensorLike | None = None,
    *,
    other: TensorLike | None = None,
    out: Tensor | None = None,
) -> Tensor:
    """Applies the outer operation element-wise.

    Args:
        input: First 1D input vector.
        vec2: Second 1D input vector.
        other: Optional alias for `vec2`.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the outer operation applied.
    """
    _ = out
    rhs = vec2 if vec2 is not None else other
    res = _ops.outer(_to_tensor(input), _to_tensor(rhs))
    return _wrap(res)


def permute(
    input: OpArg = None,
    dims: OpArg = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the permute operation.

    Args:
        input: Input tensor.
        dims: Desired ordering of dimensions.
        **kwargs: Arbitrary keyword arguments (`axes`).

    Returns:
        Tensor: A new tensor with the permute operation applied.
    """
    if (
        not _tracer.is_tracing
        and dims is not None
        and not kwargs
        and isinstance(input, Tensor)
        and input.requires_grad
    ):
        from .autograd.math_ops import PermuteBackward

        return PermuteBackward.apply(input, dims)
    if _tracer.is_tracing:
        in_t = input if isinstance(input, Tensor) else _wrap(_to_tensor(input))
        in_shape = in_t.shape
        rank = len(in_shape)
        raw_perm = dims if dims is not None else kwargs.get("axes", kwargs.get("perm"))
        if isinstance(raw_perm, (list, tuple)):
            perm_list = [
                int(d) if int(d) >= 0 else rank + int(d)
                for d in raw_perm
                if isinstance(d, int)
            ]
        else:
            perm_list = list(_builtin_range(rank - 1, -1, -1))
        out_shape = tuple(in_shape[p] for p in perm_list)
        return _wrap(
            _emit_shape_node(
                "Transpose",
                [_to_tensor(in_t)],
                {"perm": perm_list},
                _to_compiler_shape(out_shape),
                in_t.dtype,
            )
        )
    t = input._tensor if isinstance(input, Tensor) else input
    if dims is not None:
        res = get_op("Transpose")()(t, dims, **kwargs)
    else:
        res = get_op("Transpose")()(t, **kwargs)
    return _wrap(res)


def pinv(*args: OpArg, **kwargs: OpArg) -> Tensor:
    """Applies the pinv operation.

    Args:
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the pinv operation applied.
    """
    res = get_op("Pinv")()(
        *[a._tensor if isinstance(a, Tensor) else a for a in args], **kwargs
    )
    return _wrap(res)


def positive(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the positive operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the positive operation applied.
    """
    _ = out
    res = _ops.positive(_to_tensor(input))
    return _wrap(res)


def power(input: TensorLike, other: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the power operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the power operation applied.
    """
    _ = out
    if _tracer.is_tracing:
        from .autograd.math_ops import _emit_traced_binary_onnx

        return _emit_traced_binary_onnx("Pow", _to_tensor(input), _to_tensor(other))
    res = _ops.power(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def prod(
    input: TensorLike,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
    *,
    axis: int | Sequence[int] | None = None,
    keepdims: bool = False,
    dtype: DTypeLike = None,
    out: Tensor | None = None,
) -> Tensor:
    """Applies the prod reduction operation.

    Args:
        input: Input tensor or scalar.
        dim: Optional dimension or sequence of dimensions to reduce.
        keepdim: Whether the output tensor has `dim` retained or not.
        axis: Optional alias for `dim`.
        keepdims: Optional alias for `keepdim`.
        dtype: Optional desired data type of returned tensor.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the prod operation applied.
    """
    _ = (dtype, out)
    eff_axis = dim if dim is not None else axis
    eff_keepdims = keepdim or keepdims
    if _tracer.is_tracing:
        return _emit_traced_onnx_reduction("ReduceProd", input, eff_axis, eff_keepdims)
    res = _reductions.prod(_to_tensor(input), axis=eff_axis, keepdims=eff_keepdims)
    return _wrap(res)


def qr(
    input: TensorLike | None = None,
    some: bool = True,
    *,
    out: tuple[Tensor, ...] | None = None,
    **kwargs: OpArg,
) -> tuple[Tensor, ...]:
    """Applies the qr operation.

    Args:
        input: Input matrix tensor.
        some: Whether to compute reduced QR decomposition.
        out: Optional output tuple.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tuple of `(Q, R)` tensors.
    """
    _ = (some, out)
    res = dispatch_multi_op("Qr", _to_tensor(input), **kwargs)
    return _wrap_tuple(res)


def rad2deg(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the rad2deg operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the rad2deg operation applied.
    """
    _ = out
    res = _ops.rad2deg(_to_tensor(input))
    return _wrap(res)


def real(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the real operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the real operation applied.
    """
    _ = out
    res = _ops.real(_to_tensor(input))
    return _wrap(res)


def reciprocal(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the reciprocal operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the reciprocal operation applied.
    """
    _ = out
    res = _ops.reciprocal(_to_tensor(input))
    return _wrap(res)


def remainder(
    input: TensorLike, other: TensorLike, *, out: Tensor | None = None
) -> Tensor:
    """Applies the remainder operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the remainder operation applied.
    """
    _ = out
    res = _ops.remainder(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def repeat(*args: OpArg, **kwargs: OpArg) -> Tensor:
    """Applies the repeat operation.

    Args:
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the repeat operation applied.
    """
    res = get_op("Repeat")()(
        *[a._tensor if isinstance(a, Tensor) else a for a in args], **kwargs
    )
    return _wrap(res)


def reshape(
    input: OpArg = None,
    shape: OpArg = None,
    **kwargs: OpArg,
) -> Tensor:
    """Returns a tensor with the same data and number of elements as input, with the specified shape.

    Args:
        input: Input tensor.
        shape: Target shape tuple.
        **kwargs: Keyword arguments (`newshape`).

    Returns:
        Reshaped tensor.
    """
    raw_target = shape if shape is not None else kwargs.get("newshape")
    in_t = input if isinstance(input, Tensor) else _wrap(_to_tensor(input))
    resolved_shape: tuple[int, ...]
    if isinstance(raw_target, int):
        resolved_shape = _resolve_reshape_dims(in_t.shape, (raw_target,))
    elif isinstance(raw_target, (tuple, list)):
        dim_list = [
            int(s) if not isinstance(s, _SymbolicDim) else s
            for s in raw_target
            if isinstance(s, int)
        ]
        resolved_shape = _resolve_reshape_dims(in_t.shape, (dim_list,))
    else:
        resolved_shape = in_t.shape
    comp_shape = _to_compiler_shape(resolved_shape)
    if _tracer.is_tracing:
        t_traced = _to_tensor(in_t)
        shape_attr = [
            int(d) if isinstance(d, int) and not isinstance(d, bool) else -1
            for d in comp_shape
        ]
        return _wrap(
            _emit_shape_node(
                "Reshape",
                [t_traced],
                {"shape": shape_attr},
                comp_shape,
                t_traced.dtype,
            )
        )
    if isinstance(input, Tensor) and input.requires_grad:
        from .autograd.math_ops import ReshapeBackward

        return ReshapeBackward.apply(input, resolved_shape)
    res = get_op("Reshape")()(in_t._tensor, newshape=comp_shape)
    return _wrap(res)


def right_shift(*args: OpArg, **kwargs: OpArg) -> Tensor:
    """Applies the right_shift operation.

    Args:
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the right_shift operation applied.
    """
    res = _ops.right_shift(
        *[a._tensor if isinstance(a, Tensor) else a for a in args], **kwargs
    )
    return _wrap(res)


def roll(
    input: TensorLike | None = None,
    shifts: OpArg = None,
    dims: OpArg = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the roll operation.

    Args:
        input: Input tensor.
        shifts: Number of places by which elements are shifted.
        dims: Axis or axes along which to roll.
        **kwargs: Arbitrary keyword arguments (`shift`, `axis`).

    Returns:
        Tensor: A new tensor with the roll operation applied.
    """
    eff_shift = shifts if shifts is not None else kwargs.pop("shift", 0)
    eff_axis = dims if dims is not None else kwargs.pop("axis", None)
    if eff_axis is not None:
        kwargs["axis"] = eff_axis
    res = get_op("Roll")()(_to_tensor(input), eff_shift, **kwargs)
    return _wrap(res)


def round(
    input: TensorLike,
    *,
    decimals: int = 0,
    out: Tensor | None = None,
) -> Tensor:
    """Applies the round operation element-wise.

    Args:
        input: Input tensor or scalar.
        decimals: Number of decimal places to round to.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the round operation applied.
    """
    _ = (decimals, out)
    res = _ops.round(_to_tensor(input))
    return _wrap(res)


def rsqrt(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the rsqrt operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the rsqrt operation applied.
    """
    _ = out
    if _tracer.is_tracing:
        return 1.0 / sqrt(input)
    if not _tracer.is_tracing and isinstance(input, Tensor) and input.requires_grad:
        from .autograd.math_ops import RsqrtBackward

        return RsqrtBackward.apply(input)
    res = _ops.rsqrt(_to_tensor(input))
    return _wrap(res)


def scatter_add(
    input: OpArg = None,
    dim: OpArg = None,
    index: OpArg = None,
    src: OpArg = None,
    *,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the scatter_add operation.

    Args:
        input: Input tensor.
        dim: Axis along which to index (or indices tensor in 3-arg call).
        index: Indices tensor (or updates tensor in 3-arg call).
        src: Source tensor to scatter and add.
        out: Optional output tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the scatter_add operation applied.
    """
    _ = out
    raw_args = [a for a in (input, dim, index, src) if a is not None]
    res = get_op("ScatterAdd")()(
        *[a._tensor if isinstance(a, Tensor) else a for a in raw_args], **kwargs
    )
    return _wrap(res)


def scatter_nd(*args: OpArg, **kwargs: OpArg) -> Tensor:
    """Applies the scatter_nd operation.

    Args:
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the scatter_nd operation applied.
    """
    res = get_op("ScatterNd")()(
        *[a._tensor if isinstance(a, Tensor) else a for a in args], **kwargs
    )
    return _wrap(res)


def sign(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the sign operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the sign operation applied.
    """
    _ = out
    res = _ops.sign(_to_tensor(input))
    return _wrap(res)


def sin(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the sin operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the sin operation applied.
    """
    _ = out
    if isinstance(input, Tensor) and input.requires_grad:
        from .autograd.math_ops import SinBackward

        return SinBackward.apply(input)
    res = _ops.sin(_to_tensor(input))
    return _wrap(res)


def sinc(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the sinc operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the sinc operation applied.
    """
    _ = out
    res = _ops.sinc(_to_tensor(input))
    return _wrap(res)


def sinh(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the sinh operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the sinh operation applied.
    """
    _ = out
    res = _ops.sinh(_to_tensor(input))
    return _wrap(res)


def slice(*args: OpArg, **kwargs: OpArg) -> Tensor:
    """Applies the slice operation.

    Args:
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the slice operation applied.
    """
    res = get_op("Slice")()(
        *[a._tensor if isinstance(a, Tensor) else a for a in args], **kwargs
    )
    return _wrap(res)


def slogdet(
    input: OpArg = None,
    *,
    out: tuple[Tensor, ...] | None = None,
    **kwargs: OpArg,
) -> tuple[Tensor, ...]:
    """Computes the sign and natural logarithm of the absolute value of the determinant of a square matrix.

    Args:
        input: Input square matrix tensor.
        out: Optional output tensor tuple.
        **kwargs: Optional keyword arguments.

    Returns:
        Tuple of `(sign, logabsdet)` tensors.
    """
    _ = (out, kwargs)
    if isinstance(input, Tensor):
        return linalg.slogdet(input)
    return tensor(1.0), tensor(0.0)


def _compute_pytorch_split_bounds(
    dim_size: int,
    split_size_or_sections: OpArg,
) -> list[int]:
    """Converts PyTorch `split_size_or_sections` into cumulative boundary indices for `ops.split`.

    Args:
        dim_size: Concrete or symbolic size of the split axis.
        split_size_or_sections: Integer chunk size or sequence of explicit chunk sizes.

    Returns:
        List of cumulative split boundary indices.
    """
    if isinstance(split_size_or_sections, (tuple, list)):
        sec_ints = [int(s) for s in split_size_or_sections if isinstance(s, int)]
        if len(sec_ints) <= 1:
            return []
        bounds: list[int] = []
        acc = 0
        for sz in sec_ints[:-1]:
            acc += sz
            bounds.append(acc)
        return bounds
    step = (
        int(split_size_or_sections)
        if isinstance(split_size_or_sections, int) and split_size_or_sections > 0
        else 1
    )
    if isinstance(dim_size, _SymbolicDim):
        return []
    raw_dim = int(dim_size)
    if raw_dim <= step:
        return []
    return list(_builtin_range(step, raw_dim, step))


def split(
    tensor: OpArg = None,
    split_size_or_sections: OpArg = None,
    dim: int = 0,
    **kwargs: OpArg,
) -> tuple[Tensor, ...]:
    """Splits the tensor into chunks along `dim`.

    Args:
        tensor: Tensor to split.
        split_size_or_sections: Size of a single chunk or list of sizes for each chunk.
        dim: Dimension along which to split the tensor.
        **kwargs: Arbitrary keyword arguments (`axis`).

    Returns:
        Tuple of split tensors.
    """
    _ensure_compiler_mode()
    raw_axis = kwargs.pop("axis", dim)
    eff_dim = int(raw_axis) if isinstance(raw_axis, int) else 0
    in_t = tensor if isinstance(tensor, Tensor) else _wrap(_to_tensor(tensor))
    rank = len(in_t.shape)
    if rank == 0:
        return (in_t,)
    norm_dim = eff_dim if eff_dim >= 0 else rank + eff_dim
    bounds = _compute_pytorch_split_bounds(in_t.shape[norm_dim], split_size_or_sections)
    if not _tracer.is_tracing and not kwargs and in_t.requires_grad:
        from .autograd.math_ops import SplitBackward

        return SplitBackward.apply(in_t, bounds, norm_dim)
    if not bounds:
        return (in_t,)
    res = _ops.split(in_t._tensor, bounds, axis=norm_dim)
    return _wrap_tuple(res)


def sqrt(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the sqrt operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the sqrt operation applied.
    """
    _ = out
    if isinstance(input, Tensor) and input.requires_grad:
        from .autograd.math_ops import SqrtBackward

        return SqrtBackward.apply(input)
    res = _ops.sqrt(_to_tensor(input))
    return _wrap(res)


def square(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the square operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the square operation applied.
    """
    _ = out
    res = _ops.square(_to_tensor(input))
    return _wrap(res)


def squeeze(
    input: OpArg = None,
    dim: OpArg = None,
    **kwargs: OpArg,
) -> Tensor:
    """Returns a tensor with all specified dimensions of input of size 1 removed.

    Args:
        input: Input tensor.
        dim: Optional dimension index to squeeze.
        **kwargs: Optional `axis` keyword argument.

    Returns:
        Squeezed tensor.
    """
    eff_dim = dim if dim is not None else kwargs.get("axis")
    if _tracer.is_tracing:
        in_t = input if isinstance(input, Tensor) else _wrap(_to_tensor(input))
        in_shape = in_t.shape
        rank = len(in_shape)
        if eff_dim is None:
            sq_shape = tuple(
                d
                for d in in_shape
                if not (not isinstance(d, _SymbolicDim) and int(d) == 1)
            )
        elif isinstance(eff_dim, int):
            nd = eff_dim if eff_dim >= 0 else rank + eff_dim
            sq_shape = tuple(
                in_shape[i]
                for i in _builtin_range(rank)
                if not (
                    i == nd
                    and not isinstance(in_shape[i], _SymbolicDim)
                    and int(in_shape[i]) == 1
                )
            )
        else:
            sq_shape = in_shape
        return reshape(in_t, sq_shape)
    if isinstance(input, Tensor) and input.requires_grad:
        from .autograd.math_ops import SqueezeBackward

        return SqueezeBackward.apply(input, eff_dim)
    t = input._tensor if isinstance(input, Tensor) else input
    res = get_op("Squeeze")()(t, axis=eff_dim)
    return _wrap(res)


def stack(
    tensors: OpArg | Sequence[Tensor] = None,
    dim: OpArg = 0,
    *,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Concatenates a sequence of tensors along a new dimension.

    Args:
        tensors: Sequence of tensors to stack.
        dim: Dimension to insert.
        out: Optional output tensor.
        **kwargs: Optional `axis` keyword argument.

    Returns:
        Stacked tensor.
    """
    _ = out
    seq = tensors if isinstance(tensors, (list, tuple)) else []
    axis = kwargs.pop("axis", dim)
    if _tracer.is_tracing and seq:
        ax_int = int(axis) if isinstance(axis, int) else 0
        expanded = [
            unsqueeze(
                item if isinstance(item, Tensor) else _wrap(_to_tensor(item)), ax_int
            )
            for item in seq
        ]
        return concatenate(expanded, dim=ax_int)
    if _builtin_any(isinstance(t, Tensor) and t.requires_grad for t in seq):
        from .autograd.math_ops import StackBackward

        return StackBackward.apply(axis, *seq)
    unwrapped = [a._tensor if isinstance(a, Tensor) else a for a in seq]
    kwargs["axis"] = axis
    return _wrap(get_op("Stack")()(unwrapped, **kwargs))


def std(
    input: TensorLike,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
    *,
    correction: int = 1,
    axis: int | Sequence[int] | None = None,
    keepdims: bool = False,
    dtype: DTypeLike = None,
    out: Tensor | None = None,
) -> Tensor:
    """Applies the std reduction operation.

    Args:
        input: Input tensor or scalar.
        dim: Optional dimension or sequence of dimensions to reduce.
        keepdim: Whether the output tensor has `dim` retained or not.
        correction: Difference between sample size and sample degrees of freedom.
        axis: Optional alias for `dim`.
        keepdims: Optional alias for `keepdim`.
        dtype: Optional desired data type of returned tensor.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the std operation applied.
    """
    _ = (correction, dtype, out)
    eff_axis = dim if dim is not None else axis
    eff_keepdims = keepdim or keepdims
    res = _reductions.std(_to_tensor(input), axis=eff_axis, keepdims=eff_keepdims)
    return _wrap(res)


def strided_slice(*args: OpArg, **kwargs: OpArg) -> Tensor:
    """Applies the strided_slice operation.

    Args:
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the strided_slice operation applied.
    """
    res = get_op("StridedSlice")()(
        *[a._tensor if isinstance(a, Tensor) else a for a in args], **kwargs
    )
    return _wrap(res)


def subtract(
    input: TensorLike,
    other: TensorLike,
    *,
    alpha: Scalar = 1,
    out: Tensor | None = None,
) -> Tensor:
    """Applies the subtract operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        alpha: Multiplier for `other`.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the subtract operation applied.
    """
    _ = (alpha, out)
    if _tracer.is_tracing:
        from .autograd.math_ops import _emit_traced_binary_onnx

        return _emit_traced_binary_onnx("Sub", _to_tensor(input), _to_tensor(other))
    res = _ops.subtract(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def sum(
    input: TensorLike,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
    *,
    axis: int | Sequence[int] | None = None,
    keepdims: bool = False,
    dtype: DTypeLike = None,
    out: Tensor | None = None,
) -> Tensor:
    """Applies the sum reduction operation.

    Args:
        input: Input tensor or scalar.
        dim: Optional dimension or sequence of dimensions to reduce.
        keepdim: Whether the output tensor has `dim` retained or not.
        axis: Optional alias for `dim`.
        keepdims: Optional alias for `keepdim`.
        dtype: Optional desired data type of returned tensor.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the sum operation applied.
    """
    _ = (dtype, out)
    eff_axis = dim if dim is not None else axis
    eff_keepdims = keepdim or keepdims
    if _tracer.is_tracing:
        return _emit_traced_onnx_reduction("ReduceSum", input, eff_axis, eff_keepdims)
    if isinstance(input, Tensor) and input.requires_grad:
        from .autograd.math_ops import SumBackward

        return SumBackward.apply(input, eff_axis, eff_keepdims)
    res = _reductions.sum(_to_tensor(input), axis=eff_axis, keepdims=eff_keepdims)
    return _wrap(res)


def svd(
    input: TensorLike | None = None,
    some: bool = True,
    compute_uv: bool = True,
    *,
    out: tuple[Tensor, ...] | None = None,
    **kwargs: OpArg,
) -> tuple[Tensor, ...]:
    """Applies the svd operation.

    Args:
        input: Input matrix tensor.
        some: Whether to compute reduced SVD.
        compute_uv: Whether to compute U and V matrices.
        out: Optional output tuple.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tuple of `(U, S, Vh)` tensors.
    """
    _ = (some, compute_uv, out)
    res = dispatch_multi_op("Svd", _to_tensor(input), **kwargs)
    return _wrap_tuple(res)


def swapaxes(
    input: TensorLike | None = None,
    axis0: int = 0,
    axis1: int = 1,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the swapaxes operation.

    Args:
        input: Input tensor.
        axis0: First dimension to swap.
        axis1: Second dimension to swap.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the swapaxes operation applied.
    """
    if not kwargs and isinstance(input, Tensor):
        return transpose(input, axis0, axis1)
    res = _ops.swapaxes(_to_tensor(input), axis0, axis1, **kwargs)
    return _wrap(res)


def take(
    input: TensorLike | None = None,
    index: TensorLike | None = None,
    *,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the take operation.

    Args:
        input: Input tensor.
        index: Indices tensor.
        out: Optional output tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the take operation applied.
    """
    _ = out
    res = get_op("Take")()(_to_tensor(input), _to_tensor(index), **kwargs)
    return _wrap(res)


def tan(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the tan operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the tan operation applied.
    """
    _ = out
    res = _ops.tan(_to_tensor(input))
    return _wrap(res)


def tanh(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the tanh operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the tanh operation applied.
    """
    _ = out
    if isinstance(input, Tensor) and input.requires_grad:
        from .autograd.math_ops import TanhBackward

        return TanhBackward.apply(input)
    res = _ops.tanh(_to_tensor(input))
    return _wrap(res)


def tensordot(
    a: TensorLike | None = None,
    b: TensorLike | None = None,
    dims: OpArg = 2,
    *,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the tensordot operation.

    Args:
        a: First tensor to contract.
        b: Second tensor to contract.
        dims: Number of dimensions to contract or tuple of dimension lists.
        out: Optional output tensor.
        **kwargs: Arbitrary keyword arguments (`axes`).

    Returns:
        Tensor: A new tensor with the tensordot operation applied.
    """
    _ = out
    raw_axes = kwargs.get("axes", dims)
    res = _linalg_einsum.tensordot(
        _to_tensor(a),
        _to_tensor(b),
        axes=_resolve_tensordot_axes(raw_axes),
    )
    return _wrap(res)


def tile(
    input: TensorLike | None = None,
    dims: OpArg = (),
    **kwargs: OpArg,
) -> Tensor:
    """Applies the tile operation.

    Args:
        input: Input tensor.
        dims: Number of repetitions per dimension.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the tile operation applied.
    """
    res = get_op("Tile")()(_to_tensor(input), dims, **kwargs)
    return _wrap(res)


def transpose(
    input: OpArg = None,
    dim0: OpArg = None,
    dim1: OpArg = None,
    **kwargs: OpArg,
) -> Tensor:
    """Returns a tensor that is a transposed version of input.

    Args:
        input: Input tensor.
        dim0: First dimension to be transposed.
        dim1: Second dimension to be transposed.
        **kwargs: Optional `axes` keyword argument.

    Returns:
        Transposed tensor.
    """
    if (
        not _tracer.is_tracing
        and not kwargs
        and isinstance(input, Tensor)
        and input.requires_grad
        and isinstance(dim0, int)
        and isinstance(dim1, int)
    ):
        from .autograd.math_ops import TransposeBackward

        return TransposeBackward.apply(input, dim0, dim1)
    if _tracer.is_tracing:
        in_t = input if isinstance(input, Tensor) else _wrap(_to_tensor(input))
        in_shape = in_t.shape
        rank = len(in_shape)
        if isinstance(dim0, int) and isinstance(dim1, int) and rank >= 2:
            d0 = dim0 if dim0 >= 0 else rank + dim0
            d1 = dim1 if dim1 >= 0 else rank + dim1
            perm_axes = list(_builtin_range(rank))
            perm_axes[d0], perm_axes[d1] = perm_axes[d1], perm_axes[d0]
        else:
            raw_axes = kwargs.get("axes", kwargs.get("perm"))
            if isinstance(raw_axes, (list, tuple)):
                perm_axes = [int(a) for a in raw_axes if isinstance(a, int)]
            else:
                perm_axes = list(_builtin_range(rank - 1, -1, -1))
        out_shape = tuple(in_shape[p] for p in perm_axes)
        return _wrap(
            _emit_shape_node(
                "Transpose",
                [_to_tensor(in_t)],
                {"perm": perm_axes},
                _to_compiler_shape(out_shape),
                in_t.dtype,
            )
        )
    t = input._tensor if isinstance(input, Tensor) else input
    shape_len = len(t.shape) if isinstance(t, (_SwitcherooTensor, ProxyTensor)) else 2
    rank = _builtin_max(shape_len, 2)
    if isinstance(dim0, int) and isinstance(dim1, int):
        axes = list(_builtin_range(rank))
        axes[dim0], axes[dim1] = axes[dim1], axes[dim0]
        kwargs["axes"] = axes

    res = get_op("Transpose")()(t, **kwargs)
    return _wrap(res)


def tril(
    input: TensorLike | None = None,
    diagonal: int = 0,
    *,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the tril operation.

    Args:
        input: Input 2D tensor.
        diagonal: Diagonal offset.
        out: Optional output tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the tril operation applied.
    """
    _ = (out, kwargs)
    res = _shape_pad_and_tile.tril(_to_tensor(input), diagonal=diagonal)
    return _wrap(res)


def triu(
    input: TensorLike | None = None,
    diagonal: int = 0,
    *,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the triu operation.

    Args:
        input: Input 2D tensor.
        diagonal: Diagonal offset.
        out: Optional output tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the triu operation applied.
    """
    _ = (out, kwargs)
    res = _shape_pad_and_tile.triu(_to_tensor(input), diagonal=diagonal)
    return _wrap(res)


def trunc(input: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the trunc operation element-wise.

    Args:
        input: Input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the trunc operation applied.
    """
    _ = out
    res = _ops.trunc(_to_tensor(input))
    return _wrap(res)


def unsqueeze(
    input: OpArg = None,
    dim: int = 0,
    **kwargs: OpArg,
) -> Tensor:
    """Returns a new tensor with a dimension of size one inserted at the specified position.

    Args:
        input: Input tensor.
        dim: Index at which to insert the singleton dimension.
        **kwargs: Optional keyword arguments.

    Returns:
        Unsqueezed tensor.
    """
    _ = kwargs
    in_t = input if isinstance(input, Tensor) else _wrap(_to_tensor(input))
    eff_dim = int(dim)
    shape_list = list(in_t.shape)
    if eff_dim < 0:
        eff_dim += len(shape_list) + 1
    shape_list.insert(eff_dim, 1)
    return reshape(in_t, tuple(shape_list))


def unstack(*args: OpArg, **kwargs: OpArg) -> list[Tensor]:
    """Applies the unstack operation.

    Args:
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        List of unstacked tensors.
    """
    operand = _to_tensor(args[0] if len(args) >= 1 else None)
    axis_raw = (
        kwargs["axis"]
        if "axis" in kwargs
        else (kwargs["dim"] if "dim" in kwargs else (args[1] if len(args) >= 2 else 0))
    )
    res = _ops.unstack(operand, axis=_coerce_dim(axis_raw))
    return _wrap_list(res)


def update_slice(*args: OpArg, **kwargs: OpArg) -> Tensor:
    """Applies the update_slice operation.

    Args:
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the update_slice operation applied.
    """
    res = get_op("UpdateSlice")()(
        *[a._tensor if isinstance(a, Tensor) else a for a in args], **kwargs
    )
    return _wrap(res)


def variance(
    input: TensorLike,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
    *,
    axis: int | Sequence[int] | None = None,
    keepdims: bool = False,
    dtype: DTypeLike = None,
    out: Tensor | None = None,
) -> Tensor:
    """Applies the variance reduction operation.

    Args:
        input: Input tensor or scalar.
        dim: Optional dimension or sequence of dimensions to reduce.
        keepdim: Whether the output tensor has `dim` retained or not.
        axis: Optional alias for `dim`.
        keepdims: Optional alias for `keepdim`.
        dtype: Optional desired data type of returned tensor.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the variance operation applied.
    """
    _ = (dtype, out)
    eff_axis = dim if dim is not None else axis
    eff_keepdims = keepdim or keepdims
    res = _reductions.variance(_to_tensor(input), axis=eff_axis, keepdims=eff_keepdims)
    return _wrap(res)


def vdot(input: TensorLike, other: TensorLike, *, out: Tensor | None = None) -> Tensor:
    """Applies the vdot operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the vdot operation applied.
    """
    _ = out
    res = _ops.vdot(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def where(
    condition: OpArg = None,
    input: OpArg = None,
    other: OpArg = None,
    *,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the where operation.

    Args:
        condition: Boolean condition tensor.
        input: Values selected at indices where `condition` is True.
        other: Values selected at indices where `condition` is False.
        out: Optional output tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the where operation applied.
    """
    _ = out
    if (
        not _tracer.is_tracing
        and not kwargs
        and condition is not None
        and input is not None
        and other is not None
        and (
            (isinstance(input, Tensor) and input.requires_grad)
            or (isinstance(other, Tensor) and other.requires_grad)
        )
    ):
        from .autograd.math_ops import WhereBackward

        return WhereBackward.apply(
            condition,
            input if isinstance(input, (Tensor, int, float, bool)) else Tensor(input),
            other if isinstance(other, (Tensor, int, float, bool)) else Tensor(other),
        )
    _ = kwargs
    c_t = _to_tensor(condition)
    x_t = _to_tensor(input)
    y_t = _to_tensor(other)
    if _tracer.is_tracing:
        out_sh = _broadcast_symbolic_shapes(c_t.shape, x_t.shape, y_t.shape)
        out_dt = x_t.dtype if isinstance(input, Tensor) else y_t.dtype
        return _wrap(_emit_shape_node("Where", [c_t, x_t, y_t], {}, out_sh, out_dt))
    res = _shape_indexing.where(c_t, x_t, y_t)
    return _wrap(res)


def zeros(
    *size: OpArg,
    dtype: DTypeLike = None,
    layout: OpArg = None,
    device: OpArg = None,
    pin_memory: bool | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the zeros operation.

    Args:
        *size: Variable length shape argument list.
        dtype: Desired data type of returned tensor.
        layout: Desired layout of returned Tensor.
        device: Desired device of returned tensor.
        pin_memory: If set, returned tensor would be allocated in pinned memory.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the zeros operation applied.
    """
    _ = (layout, device, pin_memory)
    out = _wrap(_ops.zeros(_resolve_shape(size), dtype=_resolve_dtype(dtype)))
    out.requires_grad = bool(kwargs.get("requires_grad", False))
    return out


def zeros_like(
    input: TensorLike | None = None,
    *,
    memory_format: OpArg = None,
    dtype: DTypeLike = None,
    layout: OpArg = None,
    device: OpArg = None,
    pin_memory: bool | None = None,
    requires_grad: bool = False,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the zeros_like operation.

    Args:
        input: Reference tensor whose size determines output shape.
        memory_format: Desired memory format of returned Tensor.
        dtype: Desired data type of returned tensor.
        layout: Desired layout of returned Tensor.
        device: Desired device of returned tensor.
        pin_memory: If set, returned tensor would be allocated in pinned memory.
        requires_grad: If autograd should record operations on the returned tensor.
        **kwargs: Arbitrary keyword arguments.

    Returns:
        Tensor: A new tensor with the zeros_like operation applied.
    """
    _ = (memory_format, layout, device, pin_memory, requires_grad, kwargs)
    if _tracer.is_tracing:
        in_t = input if isinstance(input, Tensor) else _wrap(_to_tensor(input))
        return in_t * 0.0
    res = _ops.zeros_like(_to_tensor(input), dtype=_resolve_dtype(dtype))
    return _wrap(res)


def tensor(
    data: OpArg | _ArrayDataProtocol = None,
    requires_grad: bool = False,
    dtype: DTypeLike = None,
    device: OpArg = None,
    pin_memory: bool = False,
) -> Tensor:
    """Constructs a tensor with no autograd history by copying data.

    Args:
        data: Initial data for the tensor.
        requires_grad: If autograd should record operations on the returned tensor.
        dtype: Desired data type of returned tensor.
        device: Desired device of returned tensor.
        pin_memory: If set, returned tensor would be allocated in pinned memory.

    Returns:
        Constructed `Tensor`.
    """
    _ = (device, pin_memory)
    return Tensor(data, requires_grad=requires_grad, dtype=dtype)


device = TorchDevice
dtype = DType
float16 = DType.float16
half = DType.float16
float32 = DType.float32
float64 = DType.float64
double = DType.float64
bfloat16 = DType.bfloat16
float8_e4m3fn = DType.float8_e4m3fn
float8_e4m3fnuz = DType.float8_e4m3fnuz
float8_e5m2 = DType.float8_e5m2
float8_e5m2fnuz = DType.float8_e5m2fnuz
int8 = DType.int8
int16 = DType.int16
short = DType.int16
int32 = DType.int32
int64 = DType.int64
long = DType.int64
uint8 = DType.uint8
uint16 = DType.uint16
uint32 = DType.uint32
uint64 = DType.uint64
complex64 = DType.complex64
cfloat = DType.complex64
complex128 = DType.complex128
cdouble = DType.complex128
qint8 = DType.qint8
quint8 = DType.quint8


def logit(
    input: TensorLike,
    eps: float | None = None,
    *,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Returns a new tensor with the logit of the elements of `input`.

    Args:
        input: Input tensor.
        eps: Epsilon for clamping input to `[eps, 1 - eps]`.
        out: Optional output tensor.
        **kwargs: Optional keyword arguments.

    Returns:
        Logit tensor `log(x / (1 - x))`.
    """
    _ = (out, kwargs)
    input_t = _to_tensor(input)
    if eps is not None:
        input_t = _ops.clip(input_t, eps, 1.0 - eps)
    return _wrap(_ops.log(input_t / (1.0 - input_t)))


def signbit(
    input: Tensor,
    *,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Tests if each element of `input` has its sign bit set (is less than zero).

    Args:
        input: Input tensor.
        out: Optional output tensor.
        **kwargs: Optional keyword arguments.

    Returns:
        Boolean tensor indicating negative elements.
    """
    _ = (out, kwargs)
    return input < 0


def true_divide(
    input: TensorLike, other: TensorLike, *, out: Tensor | None = None
) -> Tensor:
    """Applies the true_divide operation element-wise.

    Args:
        input: First input tensor or scalar.
        other: Second input tensor or scalar.
        out: Optional output tensor.

    Returns:
        Tensor: A new tensor with the true_divide operation applied.
    """
    _ = out
    if _tracer.is_tracing:
        from .autograd.math_ops import _emit_traced_binary_onnx

        return _emit_traced_binary_onnx("Div", _to_tensor(input), _to_tensor(other))
    res = _ops.divide(_to_tensor(input), _to_tensor(other))
    return _wrap(res)


def xlogy(
    input: TensorLike | None = None,
    other: TensorLike | None = None,
    *,
    x: TensorLike | None = None,
    y: TensorLike | None = None,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Computes `input * log(other)` with `0` where `input == 0`.

    Args:
        input: Multiplier tensor or scalar.
        other: Argument to logarithm tensor or scalar.
        x: Optional alias for `input`.
        y: Optional alias for `other`.
        out: Optional output tensor.
        **kwargs: Optional keyword arguments.

    Returns:
        Computed `input * log(other)` tensor.
    """
    _ = (out, kwargs)
    x_t = _to_tensor(input if input is not None else x)
    y_t = _to_tensor(other if other is not None else y)
    res = _shape_indexing.where(x_t == 0, _to_tensor(0.0), x_t * _ops.log(y_t))
    return _wrap(res)


def mvlgamma(
    input: Tensor,
    p: int,
    *,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Computes the multivariate log-gamma function with dimension `p` element-wise.

    Args:
        input: Input tensor.
        p: Number of dimensions.
        out: Optional output tensor.
        **kwargs: Optional keyword arguments.

    Returns:
        Multivariate log-gamma tensor.
    """
    _ = (out, kwargs)
    res = input * 0.0
    for i in _builtin_range(1, p + 1):
        shifted = input + (1 - i) / 2.0
        res = res + special.gammaln(shifted)
    res = res + (p * (p - 1) / 4.0) * math.log(math.pi)
    return res


def nan_to_num(
    input: TensorLike,
    nan: float | None = 0.0,
    posinf: float | None = None,
    neginf: float | None = None,
    *,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Replaces `NaN`, positive infinity, and negative infinity values in `input`.

    Args:
        input: Input tensor.
        nan: Value with which to replace `NaN`s.
        posinf: Value with which to replace positive infinity values.
        neginf: Value with which to replace negative infinity values.
        out: Optional output tensor.
        **kwargs: Optional keyword arguments.

    Returns:
        Sanitized tensor with finite values.
    """
    _ = (out, kwargs)
    res: _SwitcherooTensor = _to_tensor(input)
    if nan is not None:
        res = _wrap(
            _shape_indexing.where(_ops.isnan(res), _to_tensor(nan), res)
        )._tensor

    pos_replacement = 3.402823466e38 if posinf is None else posinf
    res = _wrap(
        _shape_indexing.where(
            _ops.logical_and(_ops.isinf(res), res > 0),
            _to_tensor(pos_replacement),
            res,
        )
    )._tensor

    neg_replacement = -3.402823466e38 if neginf is None else neginf
    res = _wrap(
        _shape_indexing.where(
            _ops.logical_and(_ops.isinf(res), res < 0),
            _to_tensor(neg_replacement),
            res,
        )
    )._tensor

    return _wrap(res)


_RANDOM_SEED: int | None = None


def manual_seed(seed: int) -> int:
    """Sets the seed for generating random numbers across `zero_torch` and `ml_switcheroo_compiler`.

    Args:
        seed: The desired seed integer.

    Returns:
        The applied seed integer.
    """
    global _RANDOM_SEED
    _ensure_compiler_mode()
    _RANDOM_SEED = seed
    _compiler_config.seed = seed
    _creation.manual_seed(seed)
    random.seed(seed)
    return seed


def rand(
    *size: int | Sequence[int],
    dtype: DTypeLike = None,
    layout: OpArg = None,
    device: OpArg = None,
    pin_memory: bool | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Returns a tensor filled with random numbers from a uniform distribution on `[0, 1)`.

    Args:
        *size: Sequence of integers defining the shape of the output tensor.
        dtype: Desired data type of returned tensor.
        layout: Desired layout of returned Tensor.
        device: Desired device of returned tensor.
        pin_memory: If set, returned tensor would be allocated in pinned memory.
        **kwargs: Optional keyword arguments.

    Returns:
        Uniform random tensor.
    """
    _ = (layout, device, pin_memory)
    _ensure_compiler_mode()
    out = _wrap(_creation.rand(*_resolve_shape(size), dtype=_resolve_dtype(dtype)))
    out.requires_grad = bool(kwargs.get("requires_grad", False))
    return out


def randn(
    *size: int | Sequence[int],
    dtype: DTypeLike = None,
    layout: OpArg = None,
    device: OpArg = None,
    pin_memory: bool | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Returns a tensor filled with random numbers from a standard normal distribution.

    Args:
        *size: Sequence of integers defining the shape of the output tensor.
        dtype: Desired data type of returned tensor.
        layout: Desired layout of returned Tensor.
        device: Desired device of returned tensor.
        pin_memory: If set, returned tensor would be allocated in pinned memory.
        **kwargs: Optional keyword arguments.

    Returns:
        Standard normal random tensor.
    """
    _ = (layout, device, pin_memory)
    _ensure_compiler_mode()
    out = _wrap(_creation.randn(*_resolve_shape(size), dtype=_resolve_dtype(dtype)))
    out.requires_grad = bool(kwargs.get("requires_grad", False))
    return out


def randint(
    low: int,
    high: int | Sequence[int] | None = None,
    size: int | Sequence[int] | None = None,
    *,
    dtype: DTypeLike = None,
    layout: OpArg = None,
    device: OpArg = None,
    pin_memory: bool | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Returns a tensor filled with random integers generated uniformly between `low` and `high`.

    Args:
        low: Lowest integer to be drawn from the distribution (or `high` when `high` is a shape).
        high: One above the highest integer to be drawn, or shape tuple when `size` is omitted.
        size: Tuple defining the shape of the output tensor.
        dtype: Desired data type of returned tensor.
        layout: Desired layout of returned Tensor.
        device: Desired device of returned tensor.
        pin_memory: If set, returned tensor would be allocated in pinned memory.
        **kwargs: Optional keyword arguments.

    Returns:
        Random integer tensor.
    """
    _ = (layout, device, pin_memory, kwargs)
    resolved_size: Sequence[int]
    resolved_low: int = low
    resolved_high: int
    if size is None:
        if isinstance(high, (tuple, list)):
            resolved_size = high
            resolved_high = low
            resolved_low = 0
        else:
            resolved_size = ()
            resolved_high = int(high) if isinstance(high, int) else low
            if high is None:
                resolved_low = 0
    else:
        resolved_size = (size,) if isinstance(size, int) else size
        if isinstance(high, int):
            resolved_high = high
        else:
            resolved_high = low
            resolved_low = 0
    _ensure_compiler_mode()
    return _wrap(
        _creation.randint(
            resolved_low,
            resolved_high,
            resolved_size,
            dtype=_resolve_dtype(dtype),
        )
    )


def clip(
    input: Tensor,
    min: float | Tensor | None = None,
    max: float | Tensor | None = None,
    *,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Clamps all elements in `input` into the range `[min, max]`.

    Args:
        input: Input tensor.
        min: Lower-bound of the range to be clamped to.
        max: Upper-bound of the range to be clamped to.
        out: Optional output tensor.
        **kwargs: Optional keyword arguments.

    Returns:
        Clamped tensor.
    """
    _ = (out, kwargs)
    if isinstance(input, Tensor) and input.requires_grad:
        from .autograd.math_ops import ClampBackward

        return ClampBackward.apply(input, min, max)
    res = input
    if min is not None:
        res = maximum(res, min)
    if max is not None:
        res = minimum(res, max)
    return res


def clamp(
    input: Tensor,
    min: float | Tensor | None = None,
    max: float | Tensor | None = None,
    *,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Clamps all elements in `input` into the range `[min, max]`.

    Args:
        input: Input tensor.
        min: Lower-bound of the range to be clamped to.
        max: Upper-bound of the range to be clamped to.
        out: Optional output tensor.
        **kwargs: Optional keyword arguments.

    Returns:
        Clamped tensor.
    """
    return clip(input, min=min, max=max, out=out, **kwargs)


def sigmoid(
    input: Tensor,
    *,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies the element-wise function `Sigmoid(x) = 1 / (1 + exp(-x))`.

    Args:
        input: Input tensor.
        out: Optional output tensor.
        **kwargs: Optional keyword arguments.

    Returns:
        Sigmoid output tensor.
    """
    _ = out
    return nn.functional.sigmoid(input, **kwargs)


def softmax(
    input: Tensor,
    dim: int | None = None,
    dtype: DTypeLike = None,
    *,
    out: Tensor | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Applies a softmax function along `dim`.

    Args:
        input: Input tensor.
        dim: Dimension along which softmax will be computed.
        dtype: Desired data type of returned tensor.
        out: Optional output tensor.
        **kwargs: Optional keyword arguments.

    Returns:
        Softmax output tensor.
    """
    _ = (out, kwargs)
    return nn.functional.softmax(input, dim=dim, dtype=dtype)


from zero_torch._top_level_ops import *
