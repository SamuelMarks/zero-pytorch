"""Functional normalization operations."""

from __future__ import annotations

from contextvars import ContextVar

from ml_switcheroo_compiler.ops.nn.normalization import l2_normalize

import zero_torch
from zero_torch._tensor_views import SymbolicDim as _SymbolicDim
from zero_torch._types import OpArg, ShapeLike
from zero_torch.tensor import Tensor, _to_tensor, _wrap
from zero_torch.tracing import _tracer

_FUNCTIONAL_BUFFER_UPDATES: ContextVar[dict[int, Tensor] | None] = ContextVar(
    "_functional_buffer_updates", default=None
)


def _record_or_apply_buffer_update(buf: Tensor, next_val: Tensor) -> None:
    """Records a functional buffer update when active, skips in-place mutation while tracing, or updates `buf` eagerly.

    Args:
        buf: Target normalization buffer tensor.
        next_val: Computed updated buffer tensor.
    """
    active_updates = _FUNCTIONAL_BUFFER_UPDATES.get()
    if active_updates is not None:
        active_updates[id(buf)] = next_val
        return
    if _tracer.is_tracing:
        return
    buf.copy_(next_val.detach())


def _norm_shape_tuple(shape: ShapeLike | OpArg) -> tuple[int, ...]:
    """Normalizes a `normalized_shape` argument into a tuple of ints.

    Args:
        shape: Integer, tuple, or list of normalized dimensions.

    Returns:
        Tuple of integer dimension sizes.
    """
    if isinstance(shape, int):
        return (shape,)
    if isinstance(shape, (tuple, list)):
        return tuple(int(s) for s in shape if isinstance(s, int))
    return (1,)


def _extract_opt_tensor(
    args: tuple[OpArg, ...],
    kwargs: dict[str, OpArg],
    index: int,
    name: str,
) -> Tensor | None:
    """Extracts an optional `Tensor` argument by positional index or keyword name.

    Args:
        args: Positional argument tuple.
        kwargs: Keyword argument dictionary.
        index: Positional index to check.
        name: Keyword argument name.

    Returns:
        Extracted `Tensor` or `None`.
    """
    raw = args[index] if len(args) > index else kwargs.get(name)
    return raw if isinstance(raw, Tensor) else None


def batch_norm(*args: OpArg, **kwargs: OpArg) -> Tensor:
    """Applies batch normalization across a mini-batch of inputs.

    Args:
        *args: `input`, optional `running_mean`, `running_var`, `weight`, `bias`, `training`, `momentum`, `eps`.
        **kwargs: Keyword arguments (`input`, `running_mean`, `running_var`, `weight`, `bias`, `training`, `momentum`, `eps`).

    Returns:
        Batch-normalized tensor.
    """
    raw_in = args[0] if len(args) > 0 else kwargs.get("input", 0.0)
    x = raw_in if isinstance(raw_in, Tensor) else _wrap(_to_tensor(raw_in))
    running_mean = _extract_opt_tensor(args, kwargs, 1, "running_mean")
    running_var = _extract_opt_tensor(args, kwargs, 2, "running_var")
    weight = _extract_opt_tensor(args, kwargs, 3, "weight")
    bias = _extract_opt_tensor(args, kwargs, 4, "bias")
    training_raw = args[5] if len(args) > 5 else kwargs.get("training", False)
    training = bool(training_raw)
    mom_raw = args[6] if len(args) > 6 else kwargs.get("momentum", 0.1)
    momentum = float(mom_raw) if isinstance(mom_raw, (int, float)) else 0.1
    eps_raw = args[7] if len(args) > 7 else kwargs.get("eps", 1e-5)
    eps = float(eps_raw) if isinstance(eps_raw, (int, float)) else 1e-5

    ndim = len(x.shape)
    if ndim < 2:
        m = zero_torch.mean(x)
        diff = x - m
        v = zero_torch.mean(diff * diff)
        return diff * zero_torch.rsqrt(v + eps)

    c = int(x.shape[1])
    reduce_axes = (0,) + tuple(range(2, ndim))
    bcast_shape = (1, c) + (1,) * (ndim - 2)

    if training or running_mean is None or running_var is None:
        batch_mean = zero_torch.mean(x, axis=reduce_axes, keepdims=True)
        diff = x - batch_mean
        batch_var = zero_torch.mean(diff * diff, axis=reduce_axes, keepdims=True)
        if training and running_mean is not None and running_var is not None:
            mean_1d = zero_torch.reshape(batch_mean, (c,))
            var_1d = zero_torch.reshape(batch_var, (c,))
            has_sym = any(isinstance(d, _SymbolicDim) for d in x.shape)
            if has_sym:
                corr = 1.0
            else:
                n = int(x.numel()) // c if c > 0 else 1
                corr = float(n) / float(n - 1) if n > 1 else 1.0
            _record_or_apply_buffer_update(
                running_mean, (1.0 - momentum) * running_mean + momentum * mean_1d
            )
            _record_or_apply_buffer_update(
                running_var,
                (1.0 - momentum) * running_var + momentum * (var_1d * corr),
            )
        out = diff * zero_torch.rsqrt(batch_var + eps)
    else:
        m_b = zero_torch.reshape(running_mean, bcast_shape)
        v_b = zero_torch.reshape(running_var, bcast_shape)
        out = (x - m_b) * zero_torch.rsqrt(v_b + eps)

    if weight is not None:
        out = out * zero_torch.reshape(weight, bcast_shape)
    if bias is not None:
        out = out + zero_torch.reshape(bias, bcast_shape)
    return out


def layer_norm(*args: OpArg, **kwargs: OpArg) -> Tensor:
    """Applies layer normalization over the last `len(normalized_shape)` dimensions.

    Args:
        *args: `input`, `normalized_shape`, optional `weight`, `bias`, `eps`.
        **kwargs: Keyword arguments (`input`, `normalized_shape`, `weight`, `bias`, `eps`).

    Returns:
        Layer-normalized tensor.
    """
    raw_in = args[0] if len(args) > 0 else kwargs.get("input", 0.0)
    x = raw_in if isinstance(raw_in, Tensor) else _wrap(_to_tensor(raw_in))
    raw_shape = (
        args[1] if len(args) > 1 else kwargs.get("normalized_shape", x.shape[-1:])
    )
    norm_shape = _norm_shape_tuple(raw_shape)
    weight = _extract_opt_tensor(args, kwargs, 2, "weight")
    bias = _extract_opt_tensor(args, kwargs, 3, "bias")
    eps_raw = args[4] if len(args) > 4 else kwargs.get("eps", 1e-5)
    eps = float(eps_raw) if isinstance(eps_raw, (int, float)) else 1e-5

    ndim = len(norm_shape)
    axes = tuple(range(len(x.shape) - ndim, len(x.shape)))
    m = zero_torch.mean(x, axis=axes, keepdims=True)
    diff = x - m
    v = zero_torch.mean(diff * diff, axis=axes, keepdims=True)
    out = diff * zero_torch.rsqrt(v + eps)
    if weight is not None:
        out = out * weight
    if bias is not None:
        out = out + bias
    return out


def instance_norm(*args: OpArg, **kwargs: OpArg) -> Tensor:
    """Applies instance normalization across spatial dimensions for each channel and sample.

    Args:
        *args: `input`, optional `running_mean`, `running_var`, `weight`, `bias`, `use_input_stats`, `momentum`, `eps`.
        **kwargs: Keyword arguments (`input`, `running_mean`, `running_var`, `weight`, `bias`, `use_input_stats`, `momentum`, `eps`).

    Returns:
        Instance-normalized tensor.
    """
    raw_in = args[0] if len(args) > 0 else kwargs.get("input", 0.0)
    x = raw_in if isinstance(raw_in, Tensor) else _wrap(_to_tensor(raw_in))
    running_mean = _extract_opt_tensor(args, kwargs, 1, "running_mean")
    running_var = _extract_opt_tensor(args, kwargs, 2, "running_var")
    weight = _extract_opt_tensor(args, kwargs, 3, "weight")
    bias = _extract_opt_tensor(args, kwargs, 4, "bias")
    use_stats_raw = args[5] if len(args) > 5 else kwargs.get("use_input_stats", True)
    use_input_stats = bool(use_stats_raw)
    mom_raw = args[6] if len(args) > 6 else kwargs.get("momentum", 0.1)
    momentum = float(mom_raw) if isinstance(mom_raw, (int, float)) else 0.1
    eps_raw = args[7] if len(args) > 7 else kwargs.get("eps", 1e-5)
    eps = float(eps_raw) if isinstance(eps_raw, (int, float)) else 1e-5

    ndim = len(x.shape)
    if ndim < 2:
        return x
    if ndim == 2:
        c = x.shape[0]
        m = zero_torch.mean(x, axis=1, keepdims=True)
        diff = x - m
        v = zero_torch.mean(diff * diff, axis=1, keepdims=True)
        out = diff * zero_torch.rsqrt(v + eps)
        if weight is not None:
            out = out * zero_torch.reshape(weight, (c, 1))
        if bias is not None:
            out = out + zero_torch.reshape(bias, (c, 1))
        return out

    c = int(x.shape[1])
    spatial_axes = tuple(range(2, ndim))
    bcast_shape = (1, c) + (1,) * (ndim - 2)

    if use_input_stats or running_mean is None or running_var is None:
        m = zero_torch.mean(x, axis=spatial_axes, keepdims=True)
        diff = x - m
        v = zero_torch.mean(diff * diff, axis=spatial_axes, keepdims=True)
        if use_input_stats and running_mean is not None and running_var is not None:
            mean_1d = zero_torch.reshape(zero_torch.mean(m, axis=0), (c,))
            var_1d = zero_torch.reshape(zero_torch.mean(v, axis=0), (c,))
            has_sym = any(isinstance(d, _SymbolicDim) for d in x.shape)
            if has_sym:
                corr = 1.0
            else:
                denom = int(x.shape[0]) * c
                spatial_n = int(x.numel()) // denom if denom > 0 else 1
                corr = float(spatial_n) / float(spatial_n - 1) if spatial_n > 1 else 1.0
            _record_or_apply_buffer_update(
                running_mean, (1.0 - momentum) * running_mean + momentum * mean_1d
            )
            _record_or_apply_buffer_update(
                running_var,
                (1.0 - momentum) * running_var + momentum * (var_1d * corr),
            )
        out = diff * zero_torch.rsqrt(v + eps)
    else:
        m_b = zero_torch.reshape(running_mean, bcast_shape)
        v_b = zero_torch.reshape(running_var, bcast_shape)
        out = (x - m_b) * zero_torch.rsqrt(v_b + eps)

    if weight is not None:
        out = out * zero_torch.reshape(weight, bcast_shape)
    if bias is not None:
        out = out + zero_torch.reshape(bias, bcast_shape)
    return out


def normalize(*args: OpArg, **kwargs: OpArg) -> Tensor:
    """Performs `L_p` normalization of inputs over specified dimension.

    Args:
        *args: Input tensor and optional parameters.
        **kwargs: Keyword arguments (`input`, `dim`, `eps`).

    Returns:
        Normalized tensor.
    """
    input_t = _to_tensor(args[0] if len(args) > 0 else kwargs.get("input"))
    dim_raw = kwargs.get("dim", 1)
    dim = int(dim_raw) if isinstance(dim_raw, int) else 1
    eps_raw = kwargs.get("eps", 1e-12)
    eps = float(eps_raw) if isinstance(eps_raw, (int, float)) else 1e-12
    return _wrap(l2_normalize(input_t, axis=dim, epsilon=eps))


def _traced_last_axis_mean_squares(sq: Tensor, last_dim: int) -> Tensor:
    """Computes `mean(sq, axis=-1, keepdims=True)` via balanced `Slice` + `Add` halving for WASM-SIMD multi-norm safety.

    Args:
        sq: Squared activation tensor whose trailing dimension has size `last_dim >= 1`.
        last_dim: Concrete integer size of the trailing dimension.

    Returns:
        Mean-square tensor with trailing dimension reduced to `1`.
    """
    cur = sq
    width = last_dim
    acc_odd: Tensor | None = None
    while width > 1:
        half_w = width // 2
        if width % 2 == 1:
            tail = cur[..., width - 1 : width]
            acc_odd = tail if acc_odd is None else (acc_odd + tail)
        cur = cur[..., :half_w] + cur[..., half_w : 2 * half_w]
        width = half_w
    total = cur if acc_odd is None else (cur + acc_odd)
    return total * (1.0 / float(last_dim))


def rms_norm(*args: OpArg, **kwargs: OpArg) -> Tensor:
    """Applies Root Mean Square Layer Normalization over `normalized_shape`.

    Args:
        *args: `input`, optional `normalized_shape`, `weight`, `eps`.
        **kwargs: Keyword arguments (`input`, `normalized_shape`, `weight`, `eps`).

    Returns:
        RMS-normalized tensor.
    """
    raw_in = args[0] if len(args) > 0 else kwargs.get("input", 0.0)
    x = raw_in if isinstance(raw_in, Tensor) else _wrap(_to_tensor(raw_in))
    raw_shape = (
        args[1] if len(args) > 1 else kwargs.get("normalized_shape", x.shape[-1:])
    )
    norm_shape = _norm_shape_tuple(raw_shape)
    weight = _extract_opt_tensor(args, kwargs, 2, "weight")
    eps_raw = args[3] if len(args) > 3 else kwargs.get("eps", 1e-5)
    eps = float(eps_raw) if isinstance(eps_raw, (int, float)) else 1e-5

    ndim = len(norm_shape)
    axes = tuple(range(len(x.shape) - ndim, len(x.shape)))
    sq = x * x
    if (
        _tracer.is_tracing
        and len(axes) > 0
        and not any(isinstance(x.shape[ax], _SymbolicDim) for ax in axes)
    ):
        lead_dims = x.shape[: len(x.shape) - ndim]
        flat_norm = 1
        for ax in axes:
            flat_norm *= max(1, int(x.shape[ax]))
        sq_flat = sq if ndim == 1 else zero_torch.reshape(sq, (*lead_dims, flat_norm))
        ms_flat = _traced_last_axis_mean_squares(sq_flat, flat_norm)
        ms = (
            ms_flat
            if ndim == 1
            else zero_torch.reshape(ms_flat, (*lead_dims, *(1,) * ndim))
        )
    else:
        ms = zero_torch.mean(sq, axis=axes, keepdims=True)
    out = x * zero_torch.rsqrt(ms + eps)
    if weight is not None:
        out = out * weight
    return out


def apply_rotary_emb(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    interleaved: bool = False,
    seq_dim: int = -2,
) -> Tensor:
    """Applies rotary positional embeddings (`RoPE`) to query or key tensor `x`.

    Supports 2D `(T, D)`, 3D `(B, T, D)`, and 4D `(B, H, T, D)` or `(B, T, H, D)` query/key
    tensors used in Gemma 4 and Qwen 3, in both half-rotated (`interleaved=False`) and
    adjacent-pair (`interleaved=True`) layouts.

    Args:
        x: Input query or key tensor whose last dimension `D` is even.
        cos: Cosine frequency table broadcastable to `x`'s half-dimension `D // 2` (or `D`).
        sin: Sine frequency table broadcastable to `x`'s half-dimension `D // 2` (or `D`).
        interleaved: If `True`, rotates `(x[..., ::2], x[..., 1::2])`; otherwise `(x[..., :D//2], x[..., D//2:])`.
        seq_dim: Sequence axis of `x` (`-2` or `2` for `(B, H, T, D)`, `1` for `(B, T, H, D)`).

    Returns:
        Rotary-embedded tensor with the same shape as `x`.
    """
    head_dim = int(x.shape[-1])
    half = head_dim // 2
    cos_h = cos[..., :half] if int(cos.shape[-1]) > half else cos
    sin_h = sin[..., :half] if int(sin.shape[-1]) > half else sin

    if len(x.shape) == 4 and len(cos_h.shape) == 2:
        seq_t = int(cos_h.shape[0])
        norm_sd = seq_dim if seq_dim >= 0 else 4 + seq_dim
        if norm_sd == 1 or (
            seq_dim == -2 and int(x.shape[1]) == seq_t and int(x.shape[2]) != seq_t
        ):
            bshape = (1, seq_t, 1, half)
        else:
            bshape = (1, 1, seq_t, half)
        cos_h = zero_torch.reshape(cos_h, bshape)
        sin_h = zero_torch.reshape(sin_h, bshape)
    elif len(x.shape) == 3 and len(cos_h.shape) == 2:
        seq_t = int(cos_h.shape[0])
        cos_h = zero_torch.reshape(cos_h, (1, seq_t, half))
        sin_h = zero_torch.reshape(sin_h, (1, seq_t, half))

    if interleaved:
        lead_shape = x.shape[:-1]
        paired = zero_torch.reshape(x, (*lead_shape, half, 2))
        x_even = zero_torch.reshape(paired[..., :1], (*lead_shape, half))
        x_odd = zero_torch.reshape(paired[..., 1:2], (*lead_shape, half))
        out_even = x_even * cos_h - x_odd * sin_h
        out_odd = x_odd * cos_h + x_even * sin_h
        return zero_torch.reshape(
            zero_torch.stack([out_even, out_odd], dim=-1), x.shape
        )

    x1 = x[..., :half]
    x2 = x[..., half:]
    out1 = x1 * cos_h - x2 * sin_h
    out2 = x2 * cos_h + x1 * sin_h
    return zero_torch.concatenate([out1, out2], dim=-1)
