"""Autograd math functions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import ml_switcheroo_compiler.ops.reductions as reductions
import ml_switcheroo_compiler.ops.shape.indexing as _shape_indexing
from ml_switcheroo_compiler import grad as _compiler_grad
from ml_switcheroo_compiler import ops
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.tensor import (
    Tensor as SwitcherooTensor,
)
from ml_switcheroo_compiler.ops.base import get_op
from ml_switcheroo_compiler.ops.configs import ConvConfig
from ml_switcheroo_compiler.ops.shape.utils import _emit_shape_node

import zero_torch
from zero_torch._tensor_views import _broadcast_symbolic_shapes, _to_compiler_shape
from zero_torch._types import (
    DimArg,
    OpArg,
    SliceIndexType,
    TensorLike,
    _require_not_none,
)
from zero_torch.tensor import Tensor, _to_tensor, _wrap, _wrap_tuple
from zero_torch.tracing import ProxyTensor, _tracer

from .function import Context, Function

if TYPE_CHECKING:
    from types import EllipsisType


def _emit_traced_binary_onnx(
    op_type: str, a_tensor: SwitcherooTensor, b_tensor: SwitcherooTensor
) -> Tensor:
    """Emits a canonical `ai.onnx` binary operator (`'Add'`, `'Sub'`, `'Mul'`, `'Div'`, `'Pow'`).

    Args:
        op_type: Canonical ONNX binary operator name.
        a_tensor: Left-hand compiler tensor.
        b_tensor: Right-hand compiler tensor.

    Returns:
        Wrapped `zero_torch.Tensor` backed by the emitted `ProxyTensor`.
    """
    out_shape = _broadcast_symbolic_shapes(a_tensor.shape, b_tensor.shape)
    out_dt = (
        a_tensor.dtype if isinstance(a_tensor.data, ProxyTensor) else b_tensor.dtype
    )
    return _wrap(_emit_shape_node(op_type, [a_tensor, b_tensor], {}, out_shape, out_dt))


def _emit_traced_comparison_onnx(
    op_type: str, a_tensor: SwitcherooTensor, b_tensor: SwitcherooTensor
) -> Tensor:
    """Emits a canonical `ai.onnx` element-wise comparison (`'Equal'`, `'Less'`, `'Greater'`, `'LessOrEqual'`, `'GreaterOrEqual'`).

    Args:
        op_type: Canonical ONNX comparison operator name.
        a_tensor: Left-hand compiler tensor.
        b_tensor: Right-hand compiler tensor.

    Returns:
        Boolean `zero_torch.Tensor` with exact symbolic broadcasted shape.
    """
    out_shape = _broadcast_symbolic_shapes(a_tensor.shape, b_tensor.shape)
    return _wrap(
        _emit_shape_node(op_type, [a_tensor, b_tensor], {}, out_shape, DType.bool)
    )


def _emit_traced_unary_onnx(op_type: str, a_tensor: SwitcherooTensor) -> Tensor:
    """Emits a canonical `ai.onnx` unary operator (`'Neg'`, `'Not'`).

    Args:
        op_type: Canonical ONNX unary operator name.
        a_tensor: Input compiler tensor.

    Returns:
        Wrapped `zero_torch.Tensor` backed by the emitted `ProxyTensor`.
    """
    out_shape = _to_compiler_shape(a_tensor.shape)
    out_dt = DType.bool if op_type == "Not" else a_tensor.dtype
    return _wrap(_emit_shape_node(op_type, [a_tensor], {}, out_shape, out_dt))


def _require_saved_tensor(val: TensorLike | None) -> Tensor:
    """Extracts a non-null saved `Tensor` from an autograd `Context` slot.

    Args:
        val: Saved tensor or scalar slot value.

    Returns:
        Saved `Tensor` instance.
    """
    non_null = _require_not_none(val)
    return non_null if isinstance(non_null, Tensor) else Tensor(non_null)


def _gather_eager_forward(in_t: Tensor, norm_dim: int, idx_t: Tensor) -> Tensor:
    """Executes N-D PyTorch `gather` via compiler `ops.shape.indexing.gather`.

    Args:
        in_t: Source input tensor.
        norm_dim: Normalized non-negative gather axis.
        idx_t: Integer index tensor.

    Returns:
        Gathered tensor with shape `idx_t.shape`.
    """
    rank = len(in_t.shape)
    work_in = in_t
    if (
        rank > 0
        and len(idx_t.shape) == rank
        and any(k != norm_dim and idx_t.shape[k] < in_t.shape[k] for k in range(rank))
    ):
        slices = tuple(
            slice(0, int(idx_t.shape[k])) if k != norm_dim else slice(None)
            for k in range(rank)
        )
        work_in = in_t[slices]
    return _wrap(_shape_indexing.gather(work_in._tensor, norm_dim, idx_t._tensor))


def _conv_transpose_eager_nd(
    x: Tensor,
    w: Tensor,
    bias: Tensor | None,
    out_spatial: tuple[int, ...],
    s: tuple[int, ...],
    p_left: tuple[int, ...],
    d: tuple[int, ...],
    groups: int,
) -> Tensor:
    """Executes N-D transposed convolution via compiler `ops.conv_general_dilated`.

    Args:
        x: Input activation tensor of shape `(N, C_in, *in_spatial)`.
        w: Transposed-conv kernel of shape `(C_in, C_out_per_group, *k)`.
        bias: Optional bias tensor of shape `(C_out,)`.
        out_spatial: Exact target output spatial dimensions.
        s: Spatial stride tuple.
        p_left: Left spatial padding tuple from forward/transposed spec.
        d: Spatial kernel dilation tuple.
        groups: Channel group count.

    Returns:
        Transposed-convolved tensor of shape `(N, C_out, *out_spatial)`.
    """
    ndims = len(out_spatial)
    in_spatial = x.shape[2:]
    c_in_g = x.shape[1] // groups
    c_out_g = w.shape[1]
    k = w.shape[2:]

    w_4p = get_op("Reshape")()(w._tensor, newshape=(groups, c_in_g, c_out_g, *k))
    perm = (0, 2, 1) + tuple(range(3, 3 + ndims))
    w_perm = get_op("Transpose")()(w_4p, axes=perm)
    w_flipped = _wrap(
        get_op("Reshape")()(w_perm, newshape=(groups * c_out_g, c_in_g, *k))
    )
    for m in range(ndims):
        if k[m] > 1:
            rev_idx = Tensor(list(range(k[m] - 1, -1, -1)), dtype=DType.int64)
            prefix = tuple(slice(None) for _ in range(2 + m))
            w_flipped = _wrap(w_flipped._tensor[prefix + (rev_idx._tensor,)])

    raw_pad_l: list[int] = []
    eff_pads: list[tuple[int, int]] = []
    for m in range(ndims):
        eff_in = (in_spatial[m] - 1) * s[m] + 1
        eff_k = d[m] * (k[m] - 1) + 1
        pl = d[m] * (k[m] - 1) - p_left[m]
        pr = out_spatial[m] + eff_k - 1 - eff_in - pl
        raw_pad_l.append(pl)
        eff_pads.append((max(0, pl), max(0, pr)))

    conv_res = _wrap(
        ops.conv_general_dilated(
            x._tensor,
            w_flipped._tensor,
            ConvConfig(
                window_strides=(1,) * ndims,
                padding=tuple(eff_pads),
                lhs_dilation=s,
                rhs_dilation=d,
                dimension_numbers=None,
                feature_group_count=groups,
            ),
        )
    )
    need_crop = any(
        raw_pad_l[m] < 0 or conv_res.shape[2 + m] != out_spatial[m]
        for m in range(ndims)
    )
    if need_crop:
        crop_slices = (slice(None), slice(None)) + tuple(
            slice(max(0, -raw_pad_l[m]), max(0, -raw_pad_l[m]) + out_spatial[m])
            for m in range(ndims)
        )
        conv_res = conv_res[crop_slices]
    if bias is not None:
        b_shape = (1, groups * c_out_g) + (1,) * ndims
        conv_res = conv_res + zero_torch.reshape(bias, b_shape)
    return conv_res


def _unbroadcast(grad: Tensor, target_shape: tuple[int, ...]) -> Tensor:
    """Reduces `grad` along broadcasted dimensions so its shape matches `target_shape`.

    Args:
        grad: Upstream gradient tensor.
        target_shape: Desired shape of the input tensor.

    Returns:
        Unbroadcasted gradient tensor with shape `target_shape`.
    """
    if grad.shape == target_shape:
        return grad
    res = grad
    while len(res.shape) > len(target_shape):
        res = zero_torch.sum(res, axis=0)
    for i, (g_dim, t_dim) in enumerate(zip(res.shape, target_shape)):
        if t_dim == 1 and g_dim != 1:
            res = zero_torch.sum(res, axis=i, keepdims=True)
    return res


def _expand_reduced_grad(
    grad: Tensor,
    input_shape: tuple[int, ...],
    axis: OpArg,
    keepdims: bool,
) -> tuple[Tensor, int]:
    """Expands a reduced gradient tensor to broadcast with `input_shape` and returns the reduction count.

    Args:
        grad: Upstream gradient tensor.
        input_shape: Shape of the forward input tensor.
        axis: Reduced axis or sequence of axes, or None.
        keepdims: Whether reduced axes were kept as size-1 dimensions.

    Returns:
        Tuple `(expanded_grad, reduced_count)`.
    """
    ndim = len(input_shape)
    if axis is None:
        count = 1
        for d in input_shape:
            count *= d
        return grad, max(1, count)

    raw_axes = (
        (axis,)
        if isinstance(axis, int)
        else tuple(axis)
        if isinstance(axis, (tuple, list))
        else ()
    )
    norm_axes = sorted(
        {
            int(ax) if int(ax) >= 0 else ndim + int(ax)
            for ax in raw_axes
            if isinstance(ax, int)
        }
    )
    count = 1
    for ax in norm_axes:
        count *= input_shape[ax]
    if keepdims:
        return grad, max(1, count)
    bcast_shape = tuple(1 if i in norm_axes else input_shape[i] for i in range(ndim))
    return zero_torch.reshape(grad, bcast_shape), max(1, count)


class AddBackward(Function):
    """Addition with autograd."""

    @staticmethod
    def forward(ctx: Context, a: TensorLike, b: TensorLike) -> Tensor:
        """Performs element-wise addition forward pass.

        Args:
            ctx: Autograd context object.
            a: First input tensor or scalar.
            b: Second input tensor or scalar.

        Returns:
            Element-wise sum tensor.
        """
        a_tensor = _to_tensor(a)
        b_tensor = _to_tensor(b)
        ctx.save_for_backward(a, b)
        if _tracer.is_tracing:
            return _emit_traced_binary_onnx("Add", a_tensor, b_tensor)
        return _wrap(ops.add(a_tensor, b_tensor))

    @staticmethod
    def backward(
        ctx: Context, *grad_outputs: Tensor
    ) -> tuple[Tensor | None, Tensor | None]:
        """Computes gradients for element-wise addition.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Tuple of gradients `(grad_a, grad_b)`.
        """
        grad_output = grad_outputs[0]
        raw_a, raw_b = ctx.saved_tensors
        a = _require_not_none(raw_a)
        b = _require_not_none(raw_b)
        grad_a = (
            _unbroadcast(grad_output, a.shape)
            if isinstance(a, Tensor) and a.requires_grad
            else None
        )
        grad_b = (
            _unbroadcast(grad_output, b.shape)
            if isinstance(b, Tensor) and b.requires_grad
            else None
        )
        return grad_a, grad_b


class SubBackward(Function):
    """Subtraction with autograd."""

    @staticmethod
    def forward(ctx: Context, a: TensorLike, b: TensorLike) -> Tensor:
        """Performs element-wise subtraction forward pass.

        Args:
            ctx: Autograd context object.
            a: Minuend tensor or scalar.
            b: Subtrahend tensor or scalar.

        Returns:
            Element-wise difference tensor.
        """
        a_tensor = _to_tensor(a)
        b_tensor = _to_tensor(b)
        ctx.save_for_backward(a, b)
        if _tracer.is_tracing:
            return _emit_traced_binary_onnx("Sub", a_tensor, b_tensor)
        return _wrap(ops.subtract(a_tensor, b_tensor))

    @staticmethod
    def backward(
        ctx: Context, *grad_outputs: Tensor
    ) -> tuple[Tensor | None, Tensor | None]:
        """Computes gradients for element-wise subtraction.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Tuple of gradients `(grad_a, grad_b)`.
        """
        grad_output = grad_outputs[0]
        raw_a, raw_b = ctx.saved_tensors
        a = _require_not_none(raw_a)
        b = _require_not_none(raw_b)
        grad_a = (
            _unbroadcast(grad_output, a.shape)
            if isinstance(a, Tensor) and a.requires_grad
            else None
        )
        grad_b = (
            _unbroadcast(-grad_output, b.shape)
            if isinstance(b, Tensor) and b.requires_grad
            else None
        )
        return grad_a, grad_b


class MulBackward(Function):
    """Multiplication with autograd."""

    @staticmethod
    def forward(ctx: Context, a: TensorLike, b: TensorLike) -> Tensor:
        """Performs element-wise multiplication forward pass.

        Args:
            ctx: Autograd context object.
            a: First factor tensor or scalar.
            b: Second factor tensor or scalar.

        Returns:
            Element-wise product tensor.
        """
        a_tensor = _to_tensor(a)
        b_tensor = _to_tensor(b)
        ctx.save_for_backward(a, b)
        if _tracer.is_tracing:
            return _emit_traced_binary_onnx("Mul", a_tensor, b_tensor)
        return _wrap(ops.multiply(a_tensor, b_tensor))

    @staticmethod
    def backward(
        ctx: Context, *grad_outputs: Tensor
    ) -> tuple[Tensor | None, Tensor | None]:
        """Computes gradients for element-wise multiplication.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Tuple of gradients `(grad_a, grad_b)`.
        """
        grad_output = grad_outputs[0]
        raw_a, raw_b = ctx.saved_tensors
        a = _require_not_none(raw_a)
        b = _require_not_none(raw_b)
        a_t = a if isinstance(a, Tensor) else _wrap(_to_tensor(a))
        b_t = b if isinstance(b, Tensor) else _wrap(_to_tensor(b))
        grad_a = (
            _unbroadcast(grad_output * b_t, a.shape)
            if isinstance(a, Tensor) and a.requires_grad
            else None
        )
        grad_b = (
            _unbroadcast(grad_output * a_t, b.shape)
            if isinstance(b, Tensor) and b.requires_grad
            else None
        )
        return grad_a, grad_b


class DivBackward(Function):
    """Division with autograd."""

    @staticmethod
    def forward(ctx: Context, a: TensorLike, b: TensorLike) -> Tensor:
        """Performs element-wise division forward pass.

        Args:
            ctx: Autograd context object.
            a: Dividend tensor or scalar.
            b: Divisor tensor or scalar.

        Returns:
            Element-wise quotient tensor.
        """
        a_tensor = _to_tensor(a)
        b_tensor = _to_tensor(b)
        ctx.save_for_backward(a, b)
        if _tracer.is_tracing:
            return _emit_traced_binary_onnx("Div", a_tensor, b_tensor)
        return _wrap(ops.divide(a_tensor, b_tensor))

    @staticmethod
    def backward(
        ctx: Context, *grad_outputs: Tensor
    ) -> tuple[Tensor | None, Tensor | None]:
        """Computes gradients for element-wise division.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Tuple of gradients `(grad_a, grad_b)`.
        """
        grad_output = grad_outputs[0]
        raw_a, raw_b = ctx.saved_tensors
        a = _require_not_none(raw_a)
        b = _require_not_none(raw_b)
        a_t = a if isinstance(a, Tensor) else _wrap(_to_tensor(a))
        b_t = b if isinstance(b, Tensor) else _wrap(_to_tensor(b))
        grad_a = (
            _unbroadcast(grad_output / b_t, a.shape)
            if isinstance(a, Tensor) and a.requires_grad
            else None
        )
        grad_b = (
            _unbroadcast(-grad_output * a_t / (b_t * b_t), b.shape)
            if isinstance(b, Tensor) and b.requires_grad
            else None
        )
        return grad_a, grad_b


class MatmulBackward(Function):
    """Matrix multiplication with autograd."""

    @staticmethod
    def forward(ctx: Context, a: TensorLike, b: TensorLike) -> Tensor:
        """Performs matrix multiplication forward pass.

        Args:
            ctx: Autograd context object.
            a: Left-hand matrix tensor.
            b: Right-hand matrix tensor.

        Returns:
            Matrix product tensor.
        """
        a_tensor = _to_tensor(a)
        b_tensor = _to_tensor(b)
        ctx.save_for_backward(a, b)
        return _wrap(ops.matmul(a_tensor, b_tensor))

    @staticmethod
    def backward(
        ctx: Context, *grad_outputs: Tensor
    ) -> tuple[Tensor | None, Tensor | None]:
        """Computes gradients for matrix multiplication across 1D, 2D, 3D, and 4D tensors.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Tuple of gradients `(grad_a, grad_b)`.
        """
        grad_output = grad_outputs[0]
        raw_a, raw_b = ctx.saved_tensors
        a = _require_not_none(raw_a)
        b = _require_not_none(raw_b)
        a_t = a if isinstance(a, Tensor) else Tensor(a)
        b_t = b if isinstance(b, Tensor) else Tensor(b)
        req_a = isinstance(a, Tensor) and a.requires_grad
        req_b = isinstance(b, Tensor) and b.requires_grad
        na = len(a_t.shape)
        nb = len(b_t.shape)

        if na == 1 and nb == 1:
            return (
                grad_output * b_t.detach() if req_a else None,
                grad_output * a_t.detach() if req_b else None,
            )
        if na == 1:
            g_exp = zero_torch.unsqueeze(grad_output, -2)
            grad_a = (
                zero_torch.reshape(
                    _unbroadcast(
                        zero_torch.matmul(
                            g_exp, zero_torch.transpose(b_t.detach(), -2, -1)
                        ),
                        (1, a_t.shape[0]),
                    ),
                    a_t.shape,
                )
                if req_a
                else None
            )
            grad_b = (
                _unbroadcast(
                    zero_torch.matmul(
                        zero_torch.transpose(
                            zero_torch.unsqueeze(a_t.detach(), 0), -2, -1
                        ),
                        g_exp,
                    ),
                    b_t.shape,
                )
                if req_b
                else None
            )
            return grad_a, grad_b
        if nb == 1:
            g_exp = zero_torch.unsqueeze(grad_output, -1)
            grad_a = (
                _unbroadcast(
                    zero_torch.matmul(
                        g_exp,
                        zero_torch.transpose(
                            zero_torch.unsqueeze(b_t.detach(), -1), -2, -1
                        ),
                    ),
                    a_t.shape,
                )
                if req_a
                else None
            )
            grad_b = (
                zero_torch.reshape(
                    _unbroadcast(
                        zero_torch.matmul(
                            zero_torch.transpose(a_t.detach(), -2, -1), g_exp
                        ),
                        (b_t.shape[0], 1),
                    ),
                    b_t.shape,
                )
                if req_b
                else None
            )
            return grad_a, grad_b

        grad_a = (
            _unbroadcast(
                zero_torch.matmul(
                    grad_output, zero_torch.transpose(b_t.detach(), -2, -1)
                ),
                a_t.shape,
            )
            if req_a
            else None
        )
        grad_b = (
            _unbroadcast(
                zero_torch.matmul(
                    zero_torch.transpose(a_t.detach(), -2, -1), grad_output
                ),
                b_t.shape,
            )
            if req_b
            else None
        )
        return grad_a, grad_b


class PowBackward(Function):
    """Power with autograd."""

    @staticmethod
    def forward(ctx: Context, a: TensorLike, b: TensorLike) -> Tensor:
        """Performs element-wise power forward pass.

        Args:
            ctx: Autograd context object.
            a: Base tensor or scalar.
            b: Exponent tensor or scalar.

        Returns:
            Exponentiated tensor.
        """
        a_tensor = _to_tensor(a)
        b_tensor = _to_tensor(b)
        ctx.save_for_backward(a, b)
        if _tracer.is_tracing:
            return _emit_traced_binary_onnx("Pow", a_tensor, b_tensor)
        return _wrap(ops.power(a_tensor, b_tensor))

    @staticmethod
    def backward(
        ctx: Context, *grad_outputs: Tensor
    ) -> tuple[Tensor | None, Tensor | None]:
        """Computes gradients for element-wise power.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Tuple of gradients `(grad_a, grad_b)`.
        """
        grad_output = grad_outputs[0]
        raw_a, raw_b = ctx.saved_tensors
        a = _require_not_none(raw_a)
        b = _require_not_none(raw_b)
        b_t = b if isinstance(b, Tensor) else _wrap(_to_tensor(b))
        grad_a: Tensor | None = None
        if isinstance(a, Tensor) and a.requires_grad:
            b_minus_1 = _wrap(ops.subtract(_to_tensor(b), _to_tensor(1)))
            a_pow = _wrap(ops.power(_to_tensor(a), _to_tensor(b_minus_1)))
            grad_a = _unbroadcast(grad_output * b_t * a_pow, a.shape)

        grad_b: Tensor | None = None
        if isinstance(b, Tensor) and b.requires_grad:
            ln_a = _wrap(ops.log(_to_tensor(a)))
            a_pow_b = _wrap(ops.power(_to_tensor(a), _to_tensor(b)))
            grad_b = _unbroadcast(grad_output * a_pow_b * ln_a, b.shape)

        return grad_a, grad_b


class NegBackward(Function):
    """Negation with autograd."""

    @staticmethod
    def forward(ctx: Context, a: TensorLike) -> Tensor:
        """Performs element-wise negation forward pass.

        Args:
            ctx: Autograd context object.
            a: Input tensor or scalar.

        Returns:
            Negated tensor.
        """
        a_tensor = _to_tensor(a)
        ctx.save_for_backward(a)
        if _tracer.is_tracing:
            return _emit_traced_unary_onnx("Neg", a_tensor)
        return _wrap(ops.negative(a_tensor))

    @staticmethod
    def backward(ctx: Context, *grad_outputs: Tensor) -> Tensor | None:
        """Computes gradient for element-wise negation.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Negated upstream gradient if input requires grad, else None.
        """
        grad_output = grad_outputs[0]
        (a,) = ctx.saved_tensors
        return -grad_output if isinstance(a, Tensor) and a.requires_grad else None


class ExpBackward(Function):
    """Exponential function with autograd."""

    @staticmethod
    def forward(ctx: Context, a: TensorLike) -> Tensor:
        """Computes `exp(a)` and saves output for backward.

        Args:
            ctx: Autograd context object.
            a: Input tensor or scalar.

        Returns:
            Exponentiated tensor.
        """
        res = _wrap(ops.exp(_to_tensor(a)))
        ctx.save_for_backward(a, res)
        return res

    @staticmethod
    def backward(ctx: Context, *grad_outputs: Tensor) -> Tensor | None:
        """Computes `grad_output * exp(a)`.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Input gradient tensor or None.
        """
        a, res = ctx.saved_tensors
        if isinstance(a, Tensor) and a.requires_grad and isinstance(res, Tensor):
            return grad_outputs[0] * res
        return None


class LogBackward(Function):
    """Natural logarithm with autograd."""

    @staticmethod
    def forward(ctx: Context, a: TensorLike) -> Tensor:
        """Computes `log(a)`.

        Args:
            ctx: Autograd context object.
            a: Positive input tensor or scalar.

        Returns:
            Logarithm tensor.
        """
        ctx.save_for_backward(a)
        return _wrap(ops.log(_to_tensor(a)))

    @staticmethod
    def backward(ctx: Context, *grad_outputs: Tensor) -> Tensor | None:
        """Computes `grad_output / a`.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Input gradient tensor or None.
        """
        (a,) = ctx.saved_tensors
        if isinstance(a, Tensor) and a.requires_grad:
            return grad_outputs[0] / a
        return None


class SinBackward(Function):
    """Sine function with autograd."""

    @staticmethod
    def forward(ctx: Context, a: TensorLike) -> Tensor:
        """Computes `sin(a)`.

        Args:
            ctx: Autograd context object.
            a: Input tensor or scalar.

        Returns:
            Sine tensor.
        """
        ctx.save_for_backward(a)
        return _wrap(ops.sin(_to_tensor(a)))

    @staticmethod
    def backward(ctx: Context, *grad_outputs: Tensor) -> Tensor | None:
        """Computes `grad_output * cos(a)`.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Input gradient tensor or None.
        """
        (a,) = ctx.saved_tensors
        if isinstance(a, Tensor) and a.requires_grad:
            return grad_outputs[0] * _wrap(ops.cos(_to_tensor(a)))
        return None


class CosBackward(Function):
    """Cosine function with autograd."""

    @staticmethod
    def forward(ctx: Context, a: TensorLike) -> Tensor:
        """Computes `cos(a)`.

        Args:
            ctx: Autograd context object.
            a: Input tensor or scalar.

        Returns:
            Cosine tensor.
        """
        ctx.save_for_backward(a)
        return _wrap(ops.cos(_to_tensor(a)))

    @staticmethod
    def backward(ctx: Context, *grad_outputs: Tensor) -> Tensor | None:
        """Computes `-grad_output * sin(a)`.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Input gradient tensor or None.
        """
        (a,) = ctx.saved_tensors
        if isinstance(a, Tensor) and a.requires_grad:
            return -grad_outputs[0] * _wrap(ops.sin(_to_tensor(a)))
        return None


class TanhBackward(Function):
    """Hyperbolic tangent with autograd."""

    @staticmethod
    def forward(ctx: Context, a: TensorLike) -> Tensor:
        """Computes `tanh(a)`.

        Args:
            ctx: Autograd context object.
            a: Input tensor or scalar.

        Returns:
            Hyperbolic tangent tensor.
        """
        res = _wrap(ops.tanh(_to_tensor(a)))
        ctx.save_for_backward(a, res)
        return res

    @staticmethod
    def backward(ctx: Context, *grad_outputs: Tensor) -> Tensor | None:
        """Computes `grad_output * (1 - tanh(a)^2)`.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Input gradient tensor or None.
        """
        a, res = ctx.saved_tensors
        if isinstance(a, Tensor) and a.requires_grad and isinstance(res, Tensor):
            return grad_outputs[0] * (1.0 - res * res)
        return None


class SigmoidBackward(Function):
    """Logistic sigmoid with autograd."""

    @staticmethod
    def forward(ctx: Context, a: TensorLike) -> Tensor:
        """Computes `1 / (1 + exp(-a))`.

        Args:
            ctx: Autograd context object.
            a: Input tensor or scalar.

        Returns:
            Sigmoid tensor.
        """
        neg_a = _wrap(ops.negative(_to_tensor(a)))
        exp_neg = _wrap(ops.exp(_to_tensor(neg_a)))
        denom = _wrap(ops.add(_to_tensor(1.0), _to_tensor(exp_neg)))
        res = _wrap(ops.divide(_to_tensor(1.0), _to_tensor(denom)))
        ctx.save_for_backward(a, res)
        return res

    @staticmethod
    def backward(ctx: Context, *grad_outputs: Tensor) -> Tensor | None:
        """Computes `grad_output * sigmoid(a) * (1 - sigmoid(a))`.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Input gradient tensor or None.
        """
        a, res = ctx.saved_tensors
        if isinstance(a, Tensor) and a.requires_grad and isinstance(res, Tensor):
            return grad_outputs[0] * res * (1.0 - res)
        return None


class ReluBackward(Function):
    """Rectified linear unit (`max(0, a)`) with autograd."""

    @staticmethod
    def forward(ctx: Context, a: TensorLike) -> Tensor:
        """Computes `max(a, 0)`.

        Args:
            ctx: Autograd context object.
            a: Input tensor or scalar.

        Returns:
            ReLU-activated tensor.
        """
        a_t = a if isinstance(a, Tensor) else Tensor(a)
        ctx.save_for_backward(a_t)
        return _wrap(ops.maximum(_to_tensor(a_t), _to_tensor(0.0)))

    @staticmethod
    def backward(ctx: Context, *grad_outputs: Tensor) -> Tensor | None:
        """Computes `grad_output * (a > 0)`.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Input gradient tensor or None.
        """
        (a,) = ctx.saved_tensors
        if isinstance(a, Tensor) and a.requires_grad:
            mask = zero_torch.where(
                a > 0.0, zero_torch.ones_like(a), zero_torch.zeros_like(a)
            )
            return grad_outputs[0] * mask
        return None


class SqrtBackward(Function):
    """Square root with autograd."""

    @staticmethod
    def forward(ctx: Context, a: TensorLike) -> Tensor:
        """Computes `sqrt(a)`.

        Args:
            ctx: Autograd context object.
            a: Non-negative input tensor or scalar.

        Returns:
            Square-root tensor.
        """
        res = _wrap(ops.sqrt(_to_tensor(a)))
        ctx.save_for_backward(a, res)
        return res

    @staticmethod
    def backward(ctx: Context, *grad_outputs: Tensor) -> Tensor | None:
        """Computes `grad_output / (2 * sqrt(a))`.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Input gradient tensor or None.
        """
        a, res = ctx.saved_tensors
        if isinstance(a, Tensor) and a.requires_grad and isinstance(res, Tensor):
            return grad_outputs[0] / (2.0 * res)
        return None


class RsqrtBackward(Function):
    """Reciprocal square root (`rsqrt(a)`) with autograd."""

    @staticmethod
    def forward(ctx: Context, a: TensorLike) -> Tensor:
        """Computes `rsqrt(a)`.

        Args:
            ctx: Autograd context object.
            a: Positive input tensor or scalar.

        Returns:
            Reciprocal square-root tensor.
        """
        res = _wrap(ops.rsqrt(_to_tensor(a)))
        ctx.save_for_backward(a, res)
        return res

    @staticmethod
    def backward(ctx: Context, *grad_outputs: Tensor) -> Tensor | None:
        """Computes `-0.5 * grad_output * rsqrt(a)^3`.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Input gradient tensor or None.
        """
        a, res = ctx.saved_tensors
        if isinstance(a, Tensor) and a.requires_grad and isinstance(res, Tensor):
            return -0.5 * grad_outputs[0] * res * res * res
        return None


class SumBackward(Function):
    """Sum reduction with autograd."""

    @staticmethod
    def forward(
        ctx: Context,
        a: TensorLike,
        axis: DimArg = None,
        keepdims: OpArg = False,
    ) -> Tensor:
        """Performs sum reduction forward pass.

        Args:
            ctx: Autograd context object.
            a: Input tensor.
            axis: Dimension(s) to reduce.
            keepdims: Whether reduced dimensions are retained with size 1.

        Returns:
            Reduced sum tensor.
        """
        a_t = a if isinstance(a, Tensor) else Tensor(a)
        ctx.save_for_backward(a_t, axis, bool(keepdims))
        if axis is None:
            return _wrap(ops.reductions.sum(_to_tensor(a_t)))
        return _wrap(
            ops.reductions.sum(_to_tensor(a_t), axis=axis, keepdims=bool(keepdims))
        )

    @staticmethod
    def backward(ctx: Context, *grad_outputs: Tensor) -> Tensor | None:
        """Computes gradient for sum reduction by broadcasting upstream gradient to input shape.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Broadcasted gradient tensor matching input shape, or None.
        """
        grad_output = grad_outputs[0]
        saved = ctx.saved_tensors
        a = saved[0]
        axis = saved[1] if len(saved) > 1 else None
        keepdims = bool(saved[2]) if len(saved) > 2 else False
        if isinstance(a, Tensor) and a.requires_grad:
            expanded_grad, _ = _expand_reduced_grad(
                grad_output, a.shape, axis, keepdims
            )
            return zero_torch.ones_like(a) * expanded_grad
        return None


class MeanBackward(Function):
    """Mean reduction with autograd."""

    @staticmethod
    def forward(
        ctx: Context,
        a: TensorLike,
        axis: DimArg = None,
        keepdims: OpArg = False,
    ) -> Tensor:
        """Performs mean reduction forward pass.

        Args:
            ctx: Autograd context object.
            a: Input tensor.
            axis: Dimension(s) to reduce.
            keepdims: Whether reduced dimensions are retained with size 1.

        Returns:
            Reduced mean tensor.
        """
        a_t = a if isinstance(a, Tensor) else Tensor(a)
        ctx.save_for_backward(a_t, axis, bool(keepdims))
        if axis is None:
            return _wrap(ops.reductions.mean(_to_tensor(a_t)))
        return _wrap(
            ops.reductions.mean(_to_tensor(a_t), axis=axis, keepdims=bool(keepdims))
        )

    @staticmethod
    def backward(
        ctx: Context, *grad_outputs: Tensor
    ) -> tuple[Tensor | None, None, None]:
        """Computes gradient for mean reduction by scaling and broadcasting upstream gradient.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Tuple `(grad_a, None, None)`.
        """
        grad_output = grad_outputs[0]
        a, axis, keepdims = ctx.saved_tensors
        if isinstance(a, Tensor) and a.requires_grad:
            expanded_grad, count = _expand_reduced_grad(
                grad_output, a.shape, axis, bool(keepdims)
            )
            return (zero_torch.ones_like(a) * expanded_grad) / float(count), None, None
        return None, None, None


class ReshapeBackward(Function):
    """Reshape / view operation with autograd."""

    @staticmethod
    def forward(ctx: Context, a: TensorLike, shape: OpArg) -> Tensor:
        """Reshapes `a` to `shape` and saves input shape for backward.

        Args:
            ctx: Autograd context object.
            a: Input tensor.
            shape: Target shape tuple or sequence.

        Returns:
            Reshaped tensor.
        """
        a_t = a if isinstance(a, Tensor) else Tensor(a)
        ctx.save_for_backward(a_t)
        target_shape = (
            (shape,)
            if isinstance(shape, int)
            else tuple(int(s) for s in shape if isinstance(s, int))
            if isinstance(shape, (tuple, list))
            else a_t.shape
        )
        return _wrap(
            get_op("Reshape")()(
                _to_tensor(a_t), newshape=_to_compiler_shape(target_shape)
            )
        )

    @staticmethod
    def backward(ctx: Context, *grad_outputs: Tensor) -> tuple[Tensor | None, None]:
        """Reshapes upstream gradient back to original input shape.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Tuple `(grad_a, None)`.
        """
        (a,) = ctx.saved_tensors
        if isinstance(a, Tensor) and a.requires_grad:
            return (
                _wrap(
                    get_op("Reshape")()(
                        _to_tensor(grad_outputs[0]),
                        newshape=_to_compiler_shape(a.shape),
                    )
                ),
                None,
            )
        return None, None


class TransposeBackward(Function):
    """2D dimension swap (`transpose(dim0, dim1)`) with autograd."""

    @staticmethod
    def forward(
        ctx: Context,
        a: TensorLike,
        dim0: OpArg = 0,
        dim1: OpArg = 1,
    ) -> Tensor:
        """Swaps dimensions `dim0` and `dim1` of `a`.

        Args:
            ctx: Autograd context object.
            a: Input tensor.
            dim0: First dimension index.
            dim1: Second dimension index.

        Returns:
            Transposed tensor.
        """
        a_t = a if isinstance(a, Tensor) else Tensor(a)
        ndim = len(a_t.shape)
        d0 = int(dim0) if isinstance(dim0, int) else 0
        d1 = int(dim1) if isinstance(dim1, int) else 1
        d0 = d0 if d0 >= 0 else ndim + d0
        d1 = d1 if d1 >= 0 else ndim + d1
        perm = list(range(ndim))
        perm[d0], perm[d1] = perm[d1], perm[d0]
        ctx.save_for_backward(a_t, d0, d1)
        return _wrap(get_op("Transpose")()(_to_tensor(a_t), axes=tuple(perm)))

    @staticmethod
    def backward(
        ctx: Context, *grad_outputs: Tensor
    ) -> tuple[Tensor | None, None, None]:
        """Swaps dimensions `dim0` and `dim1` of upstream gradient.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Tuple `(grad_a, None, None)`.
        """
        a, d0, d1 = ctx.saved_tensors
        if (
            isinstance(a, Tensor)
            and a.requires_grad
            and isinstance(d0, int)
            and isinstance(d1, int)
        ):
            ndim = len(grad_outputs[0].shape)
            perm = list(range(ndim))
            perm[d0], perm[d1] = perm[d1], perm[d0]
            return (
                _wrap(
                    get_op("Transpose")()(_to_tensor(grad_outputs[0]), axes=tuple(perm))
                ),
                None,
                None,
            )
        return None, None, None


class PermuteBackward(Function):
    """Arbitrary axis permutation (`permute`) with autograd."""

    @staticmethod
    def forward(ctx: Context, a: TensorLike, dims: OpArg) -> Tensor:
        """Permutes dimensions of `a` according to `dims`.

        Args:
            ctx: Autograd context object.
            a: Input tensor.
            dims: Sequence of dimension indices.

        Returns:
            Permuted tensor.
        """
        a_t = a if isinstance(a, Tensor) else Tensor(a)
        ndim = len(a_t.shape)
        perm = (
            tuple(
                int(d) if int(d) >= 0 else ndim + int(d)
                for d in dims
                if isinstance(d, int)
            )
            if isinstance(dims, (tuple, list))
            else tuple(range(ndim))
        )
        ctx.save_for_backward(a_t, perm)
        return _wrap(get_op("Transpose")()(_to_tensor(a_t), axes=perm))

    @staticmethod
    def backward(ctx: Context, *grad_outputs: Tensor) -> tuple[Tensor | None, None]:
        """Applies inverse permutation to upstream gradient.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Tuple `(grad_a, None)`.
        """
        a, perm = ctx.saved_tensors
        if isinstance(a, Tensor) and a.requires_grad and isinstance(perm, tuple):
            inv_perm = [0] * len(perm)
            for i, p in enumerate(perm):
                inv_perm[int(p) if isinstance(p, int) else 0] = i
            return (
                _wrap(
                    get_op("Transpose")()(
                        _to_tensor(grad_outputs[0]), axes=tuple(inv_perm)
                    )
                ),
                None,
            )
        return None, None


class UnsqueezeBackward(Function):
    """Dimension insertion (`unsqueeze`) with autograd."""

    @staticmethod
    def forward(ctx: Context, a: TensorLike, dim: OpArg = 0) -> Tensor:
        """Inserts a singleton dimension at `dim`.

        Args:
            ctx: Autograd context object.
            a: Input tensor.
            dim: Dimension index to insert.

        Returns:
            Unsqueezed tensor.
        """
        a_t = a if isinstance(a, Tensor) else Tensor(a)
        d = int(dim) if isinstance(dim, int) else 0
        shape_list = list(a_t.shape)
        norm_d = d + len(shape_list) + 1 if d < 0 else d
        shape_list.insert(norm_d, 1)
        ctx.save_for_backward(a_t)
        return _wrap(get_op("Reshape")()(_to_tensor(a_t), newshape=tuple(shape_list)))

    @staticmethod
    def backward(ctx: Context, *grad_outputs: Tensor) -> tuple[Tensor | None, None]:
        """Reshapes upstream gradient back to original input shape.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Tuple `(grad_a, None)`.
        """
        (a,) = ctx.saved_tensors
        if isinstance(a, Tensor) and a.requires_grad:
            return (
                _wrap(
                    get_op("Reshape")()(_to_tensor(grad_outputs[0]), newshape=a.shape)
                ),
                None,
            )
        return None, None


class SqueezeBackward(Function):
    """Singleton dimension removal (`squeeze`) with autograd."""

    @staticmethod
    def forward(ctx: Context, a: TensorLike, axis: OpArg = None) -> Tensor:
        """Removes singleton dimension(s) from `a`.

        Args:
            ctx: Autograd context object.
            a: Input tensor.
            axis: Optional dimension index or tuple to squeeze.

        Returns:
            Squeezed tensor.
        """
        a_t = a if isinstance(a, Tensor) else Tensor(a)
        ctx.save_for_backward(a_t)
        return _wrap(get_op("Squeeze")()(_to_tensor(a_t), axis=axis))

    @staticmethod
    def backward(ctx: Context, *grad_outputs: Tensor) -> tuple[Tensor | None, None]:
        """Reshapes upstream gradient back to original input shape.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Tuple `(grad_a, None)`.
        """
        (a,) = ctx.saved_tensors
        if isinstance(a, Tensor) and a.requires_grad:
            return (
                _wrap(
                    get_op("Reshape")()(_to_tensor(grad_outputs[0]), newshape=a.shape)
                ),
                None,
            )
        return None, None


class ConcatenateBackward(Function):
    """Tensor concatenation (`concatenate` / `cat`) with autograd."""

    @staticmethod
    def forward(ctx: Context, axis: OpArg, *tensors: TensorLike) -> Tensor:
        """Concatenates `tensors` along `axis`.

        Args:
            ctx: Autograd context object.
            axis: Dimension along which to concatenate.
            *tensors: Input tensors to concatenate.

        Returns:
            Concatenated tensor.
        """
        ax = int(axis) if isinstance(axis, int) else 0
        t_list = [t if isinstance(t, Tensor) else Tensor(t) for t in tensors]
        ctx.save_for_backward(ax, *t_list)
        return _wrap(get_op("Concatenate")()([_to_tensor(t) for t in t_list], axis=ax))

    @staticmethod
    def backward(ctx: Context, *grad_outputs: Tensor) -> tuple[Tensor | None, ...]:
        """Splits upstream gradient along `axis` back to each concatenated input.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Tuple `(None, grad_t0, grad_t1, ...)`.
        """
        grad_output = grad_outputs[0]
        saved = ctx.saved_tensors
        ax_raw = saved[0]
        tensors = saved[1:]
        ndim = len(grad_output.shape)
        ax = int(ax_raw) if isinstance(ax_raw, int) else 0
        norm_ax = ax if ax >= 0 else ndim + ax
        sections = [int(t.shape[norm_ax]) for t in tensors if isinstance(t, Tensor)]
        parts = list(zero_torch.split(grad_output, sections, dim=norm_ax))
        grads: list[Tensor | None] = [None]
        for t, part in zip(tensors, parts):
            grads.append(part if isinstance(t, Tensor) and t.requires_grad else None)
        return tuple(grads)


class StackBackward(Function):
    """Tensor stacking (`stack`) with autograd."""

    @staticmethod
    def forward(ctx: Context, axis: OpArg, *tensors: TensorLike) -> Tensor:
        """Stacks `tensors` along a new dimension `axis`.

        Args:
            ctx: Autograd context object.
            axis: Dimension index to insert.
            *tensors: Input tensors to stack.

        Returns:
            Stacked tensor.
        """
        ax = int(axis) if isinstance(axis, int) else 0
        t_list = [t if isinstance(t, Tensor) else Tensor(t) for t in tensors]
        ctx.save_for_backward(ax, *t_list)
        return _wrap(get_op("Stack")()([_to_tensor(t) for t in t_list], axis=ax))

    @staticmethod
    def backward(ctx: Context, *grad_outputs: Tensor) -> tuple[Tensor | None, ...]:
        """Splits upstream gradient along stacked dimension and reshapes to each input.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Tuple `(None, grad_t0, grad_t1, ...)`.
        """
        grad_output = grad_outputs[0]
        saved = ctx.saved_tensors
        ax_raw = saved[0]
        tensors = saved[1:]
        ax = int(ax_raw) if isinstance(ax_raw, int) else 0
        parts = list(zero_torch.split(grad_output, 1, dim=ax))
        grads: list[Tensor | None] = [None]
        for t, part in zip(tensors, parts):
            if isinstance(t, Tensor) and t.requires_grad:
                grads.append(
                    _wrap(get_op("Reshape")()(_to_tensor(part), newshape=t.shape))
                )
            else:
                grads.append(None)
        return tuple(grads)


class WhereBackward(Function):
    """Differentiable `where(condition, x, y)` operation."""

    @staticmethod
    def forward(
        ctx: Context,
        condition: OpArg,
        x: TensorLike,
        y: TensorLike,
    ) -> Tensor:
        """Selects elements from `x` or `y` based on `condition`.

        Args:
            ctx: Autograd context object.
            condition: Boolean condition tensor.
            x: Values selected where `condition` is True.
            y: Values selected where `condition` is False.

        Returns:
            Selected tensor.
        """
        from ml_switcheroo_compiler.ops.shape.indexing import where as _where

        cond_t = condition if isinstance(condition, Tensor) else Tensor(condition)
        x_t = x if isinstance(x, Tensor) else Tensor(x)
        y_t = y if isinstance(y, Tensor) else Tensor(y)
        ctx.save_for_backward(cond_t, x_t, y_t)
        return _wrap(_where(_to_tensor(cond_t), _to_tensor(x_t), _to_tensor(y_t)))

    @staticmethod
    def backward(
        ctx: Context, *grad_outputs: Tensor | None
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        """Routes upstream gradients to `x` and `y` according to `condition`.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Tuple `(None, grad_x, grad_y)`.
        """
        grad_output = _require_not_none(grad_outputs[0] if grad_outputs else None)
        raw_cond, raw_x, raw_y = ctx.saved_tensors
        cond_t = _require_saved_tensor(raw_cond)
        x_t = _require_saved_tensor(raw_x)
        y_t = _require_saved_tensor(raw_y)
        zeros_g = zero_torch.zeros_like(grad_output)
        grad_x = (
            _unbroadcast(zero_torch.where(cond_t, grad_output, zeros_g), x_t.shape)
            if x_t.requires_grad
            else None
        )
        grad_y = (
            _unbroadcast(zero_torch.where(cond_t, zeros_g, grad_output), y_t.shape)
            if y_t.requires_grad
            else None
        )
        return None, grad_x, grad_y


class ClampBackward(Function):
    """Differentiable `clamp(input, min, max)` operation."""

    @staticmethod
    def forward(
        ctx: Context,
        a: TensorLike,
        min_val: float | Tensor | None = None,
        max_val: float | Tensor | None = None,
    ) -> Tensor:
        """Clamps `a` into `[min_val, max_val]`.

        Args:
            ctx: Autograd context object.
            a: Input tensor.
            min_val: Optional lower bound.
            max_val: Optional upper bound.

        Returns:
            Clamped tensor.
        """
        a_t = a if isinstance(a, Tensor) else Tensor(a)
        ctx.save_for_backward(a_t, min_val, max_val)
        res = a_t
        if min_val is not None:
            res = _wrap(ops.maximum(_to_tensor(res), _to_tensor(min_val)))
        if max_val is not None:
            res = _wrap(ops.minimum(_to_tensor(res), _to_tensor(max_val)))
        return res

    @staticmethod
    def backward(
        ctx: Context, *grad_outputs: Tensor | None
    ) -> tuple[Tensor | None, None, None]:
        """Zeroes upstream gradients where `a` fell outside `[min_val, max_val]`.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Tuple `(grad_a, None, None)`.
        """
        grad_output = _require_not_none(grad_outputs[0] if grad_outputs else None)
        raw_a, min_val, max_val = ctx.saved_tensors
        a_t = _require_saved_tensor(raw_a)
        if not a_t.requires_grad:
            return None, None, None
        g = grad_output
        zeros_g = zero_torch.zeros_like(g)
        if isinstance(min_val, (int, float, Tensor)):
            g = zero_torch.where(a_t >= min_val, g, zeros_g)
        if isinstance(max_val, (int, float, Tensor)):
            g = zero_torch.where(a_t <= max_val, g, zeros_g)
        return g, None, None


class MaxBackward(Function):
    """Differentiable `max` reduction operation."""

    @staticmethod
    def forward(
        ctx: Context,
        a: TensorLike,
        axis: int | Sequence[int] | None = None,
        keepdims: bool = False,
    ) -> Tensor:
        """Computes `max(a)` along `axis`.

        Args:
            ctx: Autograd context object.
            a: Input tensor.
            axis: Optional reduction axis or sequence of axes.
            keepdims: Whether reduced dimensions are kept.

        Returns:
            Reduced max tensor.
        """
        a_t = a if isinstance(a, Tensor) else Tensor(a)
        res = _wrap(reductions.max(_to_tensor(a_t), axis=axis, keepdims=keepdims))
        ctx.save_for_backward(a_t, res, axis, keepdims)
        return res

    @staticmethod
    def backward(
        ctx: Context, *grad_outputs: Tensor | None
    ) -> tuple[Tensor | None, None, None]:
        """Routes upstream gradient to maximal elements of `a`.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Tuple `(grad_a, None, None)`.
        """
        grad_output = _require_not_none(grad_outputs[0] if grad_outputs else None)
        raw_a, raw_res, axis, keepdims = ctx.saved_tensors
        a_t = _require_saved_tensor(raw_a)
        res = _require_saved_tensor(raw_res)
        if not a_t.requires_grad:
            return None, None, None
        g_exp, _ = _expand_reduced_grad(grad_output, a_t.shape, axis, bool(keepdims))
        res_exp, _ = _expand_reduced_grad(res, a_t.shape, axis, bool(keepdims))
        eff_axis: int | tuple[int, ...] | None = (
            axis
            if isinstance(axis, int)
            else (
                tuple(int(x) for x in axis if isinstance(x, int))
                if isinstance(axis, (tuple, list))
                else None
            )
        )
        mask = zero_torch.where(
            a_t == res_exp,
            zero_torch.ones_like(a_t),
            zero_torch.zeros_like(a_t),
        )
        count = zero_torch.maximum(
            zero_torch.sum(mask, axis=eff_axis, keepdims=True), 1.0
        )
        return (mask / count) * g_exp, None, None


class MinBackward(Function):
    """Differentiable `min` reduction operation."""

    @staticmethod
    def forward(
        ctx: Context,
        a: TensorLike,
        axis: int | Sequence[int] | None = None,
        keepdims: bool = False,
    ) -> Tensor:
        """Computes `min(a)` along `axis`.

        Args:
            ctx: Autograd context object.
            a: Input tensor.
            axis: Optional reduction axis or sequence of axes.
            keepdims: Whether reduced dimensions are kept.

        Returns:
            Reduced min tensor.
        """
        a_t = a if isinstance(a, Tensor) else Tensor(a)
        res = _wrap(reductions.min(_to_tensor(a_t), axis=axis, keepdims=keepdims))
        ctx.save_for_backward(a_t, res, axis, keepdims)
        return res

    @staticmethod
    def backward(
        ctx: Context, *grad_outputs: Tensor | None
    ) -> tuple[Tensor | None, None, None]:
        """Routes upstream gradient to minimal elements of `a`.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Tuple `(grad_a, None, None)`.
        """
        grad_output = _require_not_none(grad_outputs[0] if grad_outputs else None)
        raw_a, raw_res, axis, keepdims = ctx.saved_tensors
        a_t = _require_saved_tensor(raw_a)
        res = _require_saved_tensor(raw_res)
        if not a_t.requires_grad:
            return None, None, None
        g_exp, _ = _expand_reduced_grad(grad_output, a_t.shape, axis, bool(keepdims))
        res_exp, _ = _expand_reduced_grad(res, a_t.shape, axis, bool(keepdims))
        eff_axis: int | tuple[int, ...] | None = (
            axis
            if isinstance(axis, int)
            else (
                tuple(int(x) for x in axis if isinstance(x, int))
                if isinstance(axis, (tuple, list))
                else None
            )
        )
        mask = zero_torch.where(
            a_t == res_exp,
            zero_torch.ones_like(a_t),
            zero_torch.zeros_like(a_t),
        )
        count = zero_torch.maximum(
            zero_torch.sum(mask, axis=eff_axis, keepdims=True), 1.0
        )
        return (mask / count) * g_exp, None, None


class SoftmaxBackward(Function):
    """Differentiable `softmax(x, dim)` operation."""

    @staticmethod
    def forward(ctx: Context, x: Tensor, dim: int = -1) -> Tensor:
        """Computes `softmax(x, dim)` and saves probabilities for backward.

        Args:
            ctx: Autograd context object.
            x: Input tensor.
            dim: Dimension along which softmax is computed.

        Returns:
            Softmax probability tensor.
        """
        max_x = _wrap(reductions.max(_to_tensor(x), axis=dim, keepdims=True))
        exp_x = _wrap(ops.exp(_to_tensor(x) - _to_tensor(max_x)))
        sum_exp = _wrap(reductions.sum(_to_tensor(exp_x), axis=dim, keepdims=True))
        probs = _wrap(ops.divide(_to_tensor(exp_x), _to_tensor(sum_exp)))
        ctx.save_for_backward(x, probs, dim)
        return probs

    @staticmethod
    def backward(
        ctx: Context, *grad_outputs: Tensor | None
    ) -> tuple[Tensor | None, None]:
        """Computes `s * (g - sum(g * s, dim, keepdim=True))`.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Tuple `(grad_x, None)`.
        """
        grad_output = _require_not_none(grad_outputs[0] if grad_outputs else None)
        raw_x, raw_probs, raw_dim = ctx.saved_tensors
        x = _require_saved_tensor(raw_x)
        probs = _require_saved_tensor(raw_probs)
        dim = int(raw_dim) if isinstance(raw_dim, int) else -1
        if not x.requires_grad:
            return None, None
        dot = zero_torch.sum(grad_output * probs, axis=dim, keepdims=True)
        return probs * (grad_output - dot), None


class LogSoftmaxBackward(Function):
    """Differentiable `log_softmax(x, dim)` operation."""

    @staticmethod
    def forward(ctx: Context, x: Tensor, dim: int = -1) -> Tensor:
        """Computes `log_softmax(x, dim)` and saves log-probabilities for backward.

        Args:
            ctx: Autograd context object.
            x: Input tensor.
            dim: Dimension along which log_softmax is computed.

        Returns:
            Log-softmax tensor.
        """
        max_x = _wrap(reductions.max(_to_tensor(x), axis=dim, keepdims=True))
        shifted = _wrap(_to_tensor(x) - _to_tensor(max_x))
        exp_s = _wrap(ops.exp(_to_tensor(shifted)))
        sum_exp = _wrap(reductions.sum(_to_tensor(exp_s), axis=dim, keepdims=True))
        log_probs = _wrap(_to_tensor(shifted) - ops.log(_to_tensor(sum_exp)))
        ctx.save_for_backward(x, log_probs, dim)
        return log_probs

    @staticmethod
    def backward(
        ctx: Context, *grad_outputs: Tensor | None
    ) -> tuple[Tensor | None, None]:
        """Computes `g - exp(log_probs) * sum(g, dim, keepdim=True)`.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Tuple `(grad_x, None)`.
        """
        grad_output = _require_not_none(grad_outputs[0] if grad_outputs else None)
        raw_x, raw_log_probs, raw_dim = ctx.saved_tensors
        x = _require_saved_tensor(raw_x)
        log_probs = _require_saved_tensor(raw_log_probs)
        dim = int(raw_dim) if isinstance(raw_dim, int) else -1
        if not x.requires_grad:
            return None, None
        probs = zero_torch.exp(log_probs)
        sum_g = zero_torch.sum(grad_output, axis=dim, keepdims=True)
        return grad_output - probs * sum_g, None


class SplitBackward(Function):
    """Differentiable `split(tensor, split_size_or_sections, dim)` operation."""

    @staticmethod
    def forward(
        ctx: Context,
        a: Tensor,
        bounds: list[int],
        dim: int = 0,
    ) -> tuple[Tensor, ...]:
        """Splits `a` along `dim` using cumulative `bounds` and saves parts for backward.

        Args:
            ctx: Autograd context object.
            a: Input tensor.
            bounds: Cumulative boundary indices along `dim`.
            dim: Dimension along which to split.

        Returns:
            Tuple of split `Tensor` parts.
        """
        parts = (
            _wrap_tuple(ops.split(a._tensor, bounds, axis=dim))
            if bounds
            else (_wrap(a._tensor),)
        )
        ctx.save_for_backward(a, dim, *parts)
        return parts

    @staticmethod
    def backward(
        ctx: Context, *grad_outputs: Tensor | None
    ) -> tuple[Tensor | None, None, None]:
        """Places upstream gradient for the active split output at `ctx.output_nr` into a zero tensor of `a.shape`.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradients for the split output.

        Returns:
            Tuple `(grad_a, None, None)`.
        """
        a = _require_saved_tensor(ctx.saved_tensors[0])
        raw_dim = ctx.saved_tensors[1]
        dim = int(raw_dim) if isinstance(raw_dim, int) else 0
        parts = ctx.saved_tensors[2:]
        if not a.requires_grad:
            return None, None, None
        g = _require_not_none(grad_outputs[0] if grad_outputs else None)
        out_nr = ctx.output_nr
        padded_parts: list[Tensor] = []
        for idx, raw_part in enumerate(parts):
            part = _require_saved_tensor(raw_part)
            if idx == out_nr and g.shape == part.shape:
                padded_parts.append(g)
            else:
                padded_parts.append(zero_torch.zeros_like(part))
        return zero_torch.concatenate(padded_parts, dim=dim), None, None


class SliceBackward(Function):
    """Differentiable N-D integer/slice/ellipsis/tensor indexing operation for `Tensor.__getitem__`."""

    @staticmethod
    def forward(
        ctx: Context,
        a: Tensor,
        index: int
        | SliceIndexType
        | EllipsisType
        | Tensor
        | tuple[int | SliceIndexType | EllipsisType | Tensor | None, ...]
        | None,
    ) -> Tensor:
        """Indexes `a` with `index` and saves `a` and `index` for backward scatter.

        Args:
            ctx: Autograd context object.
            a: Input tensor.
            index: Index specification.

        Returns:
            Sliced tensor.
        """
        ctx.save_for_backward(a)
        ctx._slice_index = index
        if isinstance(index, Tensor):
            return _wrap(a._tensor[index._tensor])
        if isinstance(index, tuple):
            norm_tuple = tuple(k._tensor if isinstance(k, Tensor) else k for k in index)
            return _wrap(a._tensor[norm_tuple])
        return _wrap(a._tensor[index])

    @staticmethod
    def backward(
        ctx: Context, *grad_outputs: Tensor | None
    ) -> tuple[Tensor | None, None]:
        """Pulls upstream gradient back into `a.shape` via compiler VJP.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Tuple `(grad_a, None)`.
        """
        grad_output = _require_not_none(grad_outputs[0] if grad_outputs else None)
        (raw_a,) = ctx.saved_tensors
        a = _require_saved_tensor(raw_a)
        if not a.requires_grad:
            return None, None
        index = ctx._slice_index
        if isinstance(index, Tensor):
            k_len = int(index.numel())
            d0 = int(a.shape[0])
            after = 1
            for d_sz in a.shape[1:]:
                after *= int(d_sz)
            idx_flat = zero_torch.reshape(index.to(DType.int64), (k_len,))
            norm_idx = zero_torch.where(idx_flat < 0, idx_flat + d0, idx_flat)
            arange_col = zero_torch.unsqueeze(
                zero_torch.arange(0, d0, dtype=DType.int64), 1
            )
            idx_row = zero_torch.unsqueeze(norm_idx, 0)
            indicator = zero_torch.where(
                arange_col == idx_row,
                zero_torch.ones((d0, k_len), dtype=grad_output.dtype),
                zero_torch.zeros((d0, k_len), dtype=grad_output.dtype),
            )
            g_2d = zero_torch.reshape(grad_output, (k_len, after))
            return (
                zero_torch.reshape(zero_torch.matmul(indicator, g_2d), a.shape),
                None,
            )
        comp_idx = (
            tuple(k._tensor if isinstance(k, Tensor) else k for k in index)
            if isinstance(index, tuple)
            else index
        )
        _, vjp_fn = _compiler_grad.vjp(lambda x_c: x_c[comp_idx], a.detach()._tensor)
        (grad_c,) = vjp_fn(grad_output.detach()._tensor)
        return _wrap(_to_tensor(grad_c, dtype=a.dtype)), None


class GatherBackward(Function):
    """Differentiable N-D `gather(input, dim, index)` operation."""

    @staticmethod
    def forward(
        ctx: Context,
        in_t: Tensor,
        norm_dim: int,
        idx_t: Tensor,
    ) -> Tensor:
        """Executes forward `gather` along `norm_dim` and saves `(in_t, norm_dim, idx_t)`.

        Args:
            ctx: Autograd context object.
            in_t: Input source tensor.
            norm_dim: Normalized non-negative gather axis.
            idx_t: Integer index tensor.

        Returns:
            Gathered tensor.
        """
        ctx.save_for_backward(in_t, norm_dim, idx_t)
        return _gather_eager_forward(in_t, norm_dim, idx_t)

    @staticmethod
    def backward(
        ctx: Context, *grad_outputs: Tensor | None
    ) -> tuple[Tensor | None, None, None]:
        """Scatters and accumulates `grad_output` back into `in_t.shape` along `norm_dim`.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Tuple `(grad_in, None, None)`.
        """
        grad_output = _require_not_none(grad_outputs[0] if grad_outputs else None)
        raw_in, raw_dim, raw_idx = ctx.saved_tensors
        in_t = _require_saved_tensor(raw_in)
        norm_dim = int(raw_dim) if isinstance(raw_dim, int) else 0
        idx_t = _require_saved_tensor(raw_idx)
        if not in_t.requires_grad:
            return None, None, None

        rank = len(in_t.shape)
        dim_len = int(in_t.shape[norm_dim])
        classes = zero_torch.reshape(
            zero_torch.arange(0, dim_len, dtype=idx_t.dtype),
            (1,) * rank + (dim_len,),
        )
        idx_exp = zero_torch.unsqueeze(idx_t, -1)
        one_hot = zero_torch.where(
            idx_exp == classes,
            zero_torch.ones((*idx_t.shape, dim_len), dtype=grad_output.dtype),
            zero_torch.zeros((*idx_t.shape, dim_len), dtype=grad_output.dtype),
        )
        weighted = zero_torch.unsqueeze(grad_output, -1) * one_hot
        summed = zero_torch.sum(weighted, dim=norm_dim)
        perm = tuple(
            k if k < norm_dim else (rank - 1 if k == norm_dim else k - 1)
            for k in range(rank)
        )
        grad_core = zero_torch.permute(summed, perm)
        for k in range(rank):
            if k != norm_dim and grad_core.shape[k] < in_t.shape[k]:
                pad_shape = tuple(
                    in_t.shape[m] - grad_core.shape[m] if m == k else grad_core.shape[m]
                    for m in range(rank)
                )
                grad_core = zero_torch.concatenate(
                    [grad_core, zero_torch.zeros(pad_shape, dtype=grad_output.dtype)],
                    dim=k,
                )
        return grad_core, None, None


class IndexSelectBackward(Function):
    """Differentiable `index_select(input, dim, index)` operation."""

    @staticmethod
    def forward(
        ctx: Context,
        in_t: Tensor,
        norm_dim: int,
        idx_1d: Tensor,
    ) -> Tensor:
        """Selects slices of `in_t` along `norm_dim` at 1-D indices `idx_1d`.

        Args:
            ctx: Autograd context object.
            in_t: Input tensor.
            norm_dim: Normalized non-negative selection axis.
            idx_1d: 1-D integer index tensor.

        Returns:
            Selected tensor.
        """
        ctx.save_for_backward(in_t, norm_dim, idx_1d)
        prefix = tuple(slice(None) for _ in range(norm_dim))
        return _wrap(in_t._tensor[prefix + (idx_1d._tensor,)])

    @staticmethod
    def backward(
        ctx: Context, *grad_outputs: Tensor | None
    ) -> tuple[Tensor | None, None, None]:
        """Accumulates `grad_output` slices back into `in_t.shape` along `norm_dim`.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Tuple `(grad_in, None, None)`.
        """
        grad_output = _require_not_none(grad_outputs[0] if grad_outputs else None)
        raw_in, raw_dim, raw_idx = ctx.saved_tensors
        in_t = _require_saved_tensor(raw_in)
        norm_dim = int(raw_dim) if isinstance(raw_dim, int) else 0
        idx_1d = _require_saved_tensor(raw_idx)
        if not in_t.requires_grad:
            return None, None, None

        k_len = int(idx_1d.shape[0])
        if k_len == 0:
            return zero_torch.zeros_like(in_t), None, None

        before = 1
        for d_sz in in_t.shape[:norm_dim]:
            before *= int(d_sz)
        dim_len = int(in_t.shape[norm_dim])
        after = 1
        for d_sz in in_t.shape[norm_dim + 1 :]:
            after *= int(d_sz)

        arange_col = zero_torch.unsqueeze(
            zero_torch.arange(0, dim_len, dtype=idx_1d.dtype), 1
        )
        idx_row = zero_torch.unsqueeze(idx_1d, 0)
        indicator = zero_torch.where(
            arange_col == idx_row,
            zero_torch.ones((dim_len, k_len), dtype=grad_output.dtype),
            zero_torch.zeros((dim_len, k_len), dtype=grad_output.dtype),
        )
        g_3d = zero_torch.reshape(grad_output, (before, k_len, after))
        scattered = zero_torch.matmul(zero_torch.unsqueeze(indicator, 0), g_3d)
        return zero_torch.reshape(scattered, in_t.shape), None, None


class EmbeddingBackward(Function):
    """Differentiable `F.embedding(input, weight, padding_idx=...)` lookup."""

    @staticmethod
    def forward(
        ctx: Context,
        idx_t: Tensor,
        weight: Tensor,
        norm_pad: int | None = None,
    ) -> Tensor:
        """Gathers rows of `weight` at `idx_t` with optional `padding_idx` zeroing.

        Args:
            ctx: Autograd context object.
            idx_t: Integer token index tensor of shape `(*B,)`.
            weight: Embedding table of shape `(V, E)`.
            norm_pad: Optional normalized non-negative padding index.

        Returns:
            Embedded tensor of shape `(*B, E)`.
        """
        ctx.save_for_backward(idx_t, weight, norm_pad)
        gathered = _wrap(weight._tensor[idx_t._tensor])
        if norm_pad is not None:
            mask = zero_torch.unsqueeze(idx_t == norm_pad, -1)
            gathered = zero_torch.where(mask, zero_torch.zeros_like(gathered), gathered)
        return gathered

    @staticmethod
    def backward(
        ctx: Context, *grad_outputs: Tensor | None
    ) -> tuple[None, Tensor | None, None]:
        """Accumulates upstream embedding gradients into `(V, E)`, zeroing `norm_pad` if set.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            Tuple `(None, grad_weight, None)`.
        """
        grad_output = _require_not_none(grad_outputs[0] if grad_outputs else None)
        raw_idx, raw_weight, raw_pad = ctx.saved_tensors
        idx_t = _require_saved_tensor(raw_idx)
        weight = _require_saved_tensor(raw_weight)
        norm_pad = int(raw_pad) if isinstance(raw_pad, int) else None
        if not weight.requires_grad:
            return None, None, None

        k_len = int(idx_t.numel())
        if k_len == 0:
            return None, zero_torch.zeros_like(weight), None

        vocab_sz = int(weight.shape[0])
        emb_dim = int(weight.shape[1])
        idx_flat = zero_torch.reshape(idx_t, (k_len,))
        arange_col = zero_torch.unsqueeze(
            zero_torch.arange(0, vocab_sz, dtype=idx_t.dtype), 1
        )
        idx_row = zero_torch.unsqueeze(idx_flat, 0)
        match_cond = arange_col == idx_row
        if norm_pad is not None:
            match_cond = match_cond & (arange_col != norm_pad)
        indicator = zero_torch.where(
            match_cond,
            zero_torch.ones((vocab_sz, k_len), dtype=grad_output.dtype),
            zero_torch.zeros((vocab_sz, k_len), dtype=grad_output.dtype),
        )
        g_2d = zero_torch.reshape(grad_output, (k_len, emb_dim))
        return None, zero_torch.matmul(indicator, g_2d), None


class ConvBackward(Function):
    """Differentiable 1D, 2D, and 3D dilated/strided/grouped `NCHW` convolution."""

    @staticmethod
    def forward(
        ctx: Context,
        in_t: Tensor,
        weight: Tensor,
        bias: Tensor | None,
        s: tuple[int, ...],
        pad_pairs: tuple[tuple[int, int], ...],
        d: tuple[int, ...],
        groups: int,
    ) -> Tensor:
        """Executes N-D `NCHW` dilated convolution and saves tensors/hyperparameters for backward.

        Args:
            ctx: Autograd context object.
            in_t: Input tensor of shape `(N, C_in, *spatial)`.
            weight: Filter tensor of shape `(C_out, C_in / groups, *kernel)`.
            bias: Optional bias tensor of shape `(C_out,)`.
            s: Spatial stride tuple.
            pad_pairs: Explicit `(pad_left, pad_right)` pairs per spatial axis.
            d: Spatial kernel dilation tuple.
            groups: Channel group count.

        Returns:
            Convolved tensor of shape `(N, C_out, *out_spatial)`.
        """
        ctx.save_for_backward(in_t, weight, bias)
        ctx.saved_shapes["stride"] = s
        ctx.saved_shapes["pad_left"] = tuple(p[0] for p in pad_pairs)
        ctx.saved_shapes["dilation"] = d
        ctx.saved_scalars["groups"] = groups
        res = _wrap(
            ops.conv_general_dilated(
                in_t._tensor,
                weight._tensor,
                ConvConfig(
                    window_strides=s,
                    padding=pad_pairs,
                    lhs_dilation=None,
                    rhs_dilation=d,
                    dimension_numbers=None,
                    feature_group_count=groups,
                ),
            )
        )
        if bias is not None:
            ndims = len(s)
            res = res + zero_torch.reshape(bias, (1, int(bias.shape[0])) + (1,) * ndims)
        return res

    @staticmethod
    def backward(
        ctx: Context, *grad_outputs: Tensor | None
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None, None, None, None, None]:
        """Computes exact `(grad_input, grad_weight, grad_bias)` via compiler `conv_general_dilated`.

        Args:
            ctx: Autograd context object.
            *grad_outputs: Upstream gradient tensor(s).

        Returns:
            7-tuple `(grad_input, grad_weight, grad_bias, None, None, None, None)`.
        """
        grad_out = _require_not_none(grad_outputs[0] if grad_outputs else None)
        raw_in, raw_w, raw_b = ctx.saved_tensors
        in_t = _require_saved_tensor(raw_in)
        weight = _require_saved_tensor(raw_w)
        bias = raw_b if isinstance(raw_b, Tensor) else None

        s = ctx.saved_shapes["stride"]
        p_left = ctx.saved_shapes["pad_left"]
        d = ctx.saved_shapes["dilation"]
        raw_groups = ctx.saved_scalars["groups"]
        groups = int(raw_groups) if isinstance(raw_groups, int) else 1
        ndims = len(s)

        grad_input: Tensor | None = None
        if in_t.requires_grad:
            grad_input = _conv_transpose_eager_nd(
                grad_out.detach(),
                weight.detach(),
                None,
                tuple(int(sz) for sz in in_t.shape[2:]),
                s,
                p_left,
                d,
                groups,
            )

        grad_weight: Tensor | None = None
        if weight.requires_grad:
            in_spatial = tuple(int(sz) for sz in in_t.shape[2:])
            out_spatial = tuple(int(sz) for sz in grad_out.shape[2:])
            k_spatial = tuple(int(sz) for sz in weight.shape[2:])
            c_in_g = int(in_t.shape[1]) // groups
            c_out_g = int(weight.shape[0]) // groups

            w_pads = tuple(
                (
                    p_left[m],
                    max(
                        0,
                        (k_spatial[m] - 1) * d[m]
                        + (out_spatial[m] - 1) * s[m]
                        + 1
                        - (in_spatial[m] + p_left[m]),
                    ),
                )
                for m in range(ndims)
            )
            swap_axes = (1, 0) + tuple(range(2, 2 + ndims))
            group_grads: list[Tensor] = []
            for g_idx in range(groups):
                x_g = in_t.detach()[:, g_idx * c_in_g : (g_idx + 1) * c_in_g]
                go_g = grad_out.detach()[:, g_idx * c_out_g : (g_idx + 1) * c_out_g]
                x_perm = get_op("Transpose")()(x_g._tensor, axes=swap_axes)
                go_perm = get_op("Transpose")()(go_g._tensor, axes=swap_axes)
                gw_raw = _wrap(
                    ops.conv_general_dilated(
                        x_perm,
                        go_perm,
                        ConvConfig(
                            window_strides=d,
                            padding=w_pads,
                            lhs_dilation=None,
                            rhs_dilation=s,
                            dimension_numbers=None,
                            feature_group_count=1,
                        ),
                    )
                )
                if any(gw_raw.shape[2 + m] != k_spatial[m] for m in range(ndims)):
                    crop = (slice(None), slice(None)) + tuple(
                        slice(0, k_spatial[m]) for m in range(ndims)
                    )
                    gw_raw = gw_raw[crop]
                gw_g = _wrap(get_op("Transpose")()(gw_raw._tensor, axes=swap_axes))
                group_grads.append(gw_g)
            grad_weight = (
                group_grads[0]
                if len(group_grads) == 1
                else zero_torch.concatenate(group_grads, dim=0)
            )

        grad_bias: Tensor | None = None
        if bias is not None and bias.requires_grad:
            reduce_axes = (0,) + tuple(range(2, 2 + ndims))
            grad_bias = zero_torch.sum(grad_out, dim=reduce_axes)

        return grad_input, grad_weight, grad_bias, None, None, None, None
