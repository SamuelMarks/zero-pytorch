"""Functional pooling, unpooling, fold, and unfold operations."""

from __future__ import annotations

import functools
import itertools
import math
import operator
from collections.abc import Sequence

import ml_switcheroo_compiler.ops as _ops
from ml_switcheroo_compiler.core import config
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.tensor import Tensor as _SwitcherooTensor
from ml_switcheroo_compiler.ops.nn.pooling import _prepare_pool_config
from ml_switcheroo_compiler.ops.reductions.api_utils import _emit_reduction_node

import zero_torch
from zero_torch._types import (
    OptSize1d,
    OptSize2d,
    OptSize3d,
    Size1d,
    Size2d,
    Size3d,
)
from zero_torch.tensor import (
    Tensor,
    _flatten_nested,
    _to_tensor,
    _traced_mode_if_active,
    _wrap,
)
from zero_torch.tracing import _tracer


def _format_padding(
    padding: int | tuple[int, ...], ndims: int
) -> tuple[tuple[int, int], ...]:
    """Formats an integer or tuple padding into `((pad_before, pad_after), ...)` pairs.

    Args:
        padding: Integer or tuple of per-dimension padding values.
        ndims: Number of spatial dimensions.

    Returns:
        Tuple of `(pad_before, pad_after)` pairs of length `ndims`.
    """
    if isinstance(padding, int):
        return tuple((padding, padding) for _ in range(ndims))
    return tuple((int(p), int(p)) for p in padding)


def _normalize_tuple(val: int | Sequence[int], ndims: int) -> tuple[int, ...]:
    """Normalizes an integer or sequence of integers into an `ndims`-tuple.

    Args:
        val: Integer or sequence of integers.
        ndims: Target tuple length.

    Returns:
        Tuple of `ndims` integers.
    """
    if isinstance(val, int):
        return (val,) * ndims
    return tuple(int(v) for v in val)


def _resolve_opt_size(
    output_size: int | Sequence[int | None] | None,
    ndims: int,
    in_spatial: tuple[int, ...],
) -> tuple[int, ...]:
    """Resolves an optional adaptive output size into a concrete `ndims`-tuple of ints.

    Args:
        output_size: Target output size (int, tuple with optional Nones, or None).
        ndims: Number of spatial dimensions.
        in_spatial: Input spatial dimensions tuple.

    Returns:
        Resolved output spatial shape of length `ndims`.
    """
    if output_size is None:
        return in_spatial
    if isinstance(output_size, int):
        return (output_size,) * ndims
    return tuple(
        in_spatial[i] if s is None else int(s) for i, s in enumerate(output_size)
    )


def _pool_out_dim(in_size: int, k: int, s: int, p: int, d: int, ceil_mode: bool) -> int:
    """Computes the output spatial size along a single pooled dimension.

    Args:
        in_size: Input dimension size.
        k: Kernel size.
        s: Stride size.
        p: Symmetric padding size.
        d: Dilation factor.
        ceil_mode: Whether to use ceiling division for output size.

    Returns:
        Output dimension size.
    """
    k_eff = d * (k - 1) + 1
    if ceil_mode:
        out = (in_size + 2 * p - k_eff + s - 1) // s + 1
        out -= int((out - 1) * s >= in_size + p)
        return max(1, out)
    return max(1, (in_size + 2 * p - k_eff) // s + 1)


def _build_sliding_windows(
    in_spatial: tuple[int, ...],
    k: tuple[int, ...],
    s: tuple[int, ...],
    p: tuple[int, ...],
    d: tuple[int, ...],
    ceil_mode: bool,
) -> tuple[list[list[list[int]]], list[list[int]], tuple[int, ...]]:
    """Constructs valid input coordinate lists and window spans for each spatial dimension.

    Args:
        in_spatial: Input spatial dimensions.
        k: Kernel sizes per spatial dimension.
        s: Strides per spatial dimension.
        p: Paddings per spatial dimension.
        d: Dilations per spatial dimension.
        ceil_mode: Whether to use ceiling division for output shape.

    Returns:
        Tuple of `(valid_coords_per_dim, window_spans_per_dim, out_spatial_shape)`.
    """
    ndims = len(in_spatial)
    valid_coords: list[list[list[int]]] = []
    window_spans: list[list[int]] = []
    out_spatial: list[int] = []

    for m in range(ndims):
        in_len = in_spatial[m]
        km, sm, pm, dm = k[m], s[m], p[m], d[m]
        out_len = _pool_out_dim(in_len, km, sm, pm, dm, ceil_mode)
        out_spatial.append(out_len)
        dim_coords: list[list[int]] = []
        dim_spans: list[int] = []
        for o_idx in range(out_len):
            start = o_idx * sm - pm
            coords = [start + r * dm for r in range(km) if 0 <= start + r * dm < in_len]
            dim_coords.append(coords)
            end_padded = min(start + km, in_len + pm)
            start_padded = max(start, -pm)
            dim_spans.append(max(1, end_padded - start_padded))
        valid_coords.append(dim_coords)
        window_spans.append(dim_spans)

    return valid_coords, window_spans, tuple(out_spatial)


def _build_adaptive_windows(
    in_spatial: tuple[int, ...], out_spatial: tuple[int, ...]
) -> list[list[list[int]]]:
    """Constructs dynamic start/end window coordinate lists for adaptive pooling.

    Args:
        in_spatial: Input spatial dimensions.
        out_spatial: Target output spatial dimensions.

    Returns:
        Per-dimension list of window coordinate lists.
    """
    valid_coords: list[list[list[int]]] = []
    for in_len, out_len in zip(in_spatial, out_spatial):
        dim_coords: list[list[int]] = []
        for i in range(out_len):
            start = (i * in_len) // out_len
            end = ((i + 1) * in_len + out_len - 1) // out_len
            dim_coords.append(list(range(start, max(start + 1, end))))
        valid_coords.append(dim_coords)
    return valid_coords


def _spatial_strides(in_spatial: tuple[int, ...]) -> list[int]:
    """Computes row-major flattened spatial strides for `in_spatial`.

    Args:
        in_spatial: Spatial shape tuple.

    Returns:
        List of row-major strides of length `len(in_spatial)`.
    """
    ndims = len(in_spatial)
    strides = [1] * ndims
    for m in range(ndims - 2, -1, -1):
        strides[m] = strides[m + 1] * in_spatial[m + 1]
    return strides


def _to_float_list(t: Tensor) -> list[float]:
    """Flattens tensor `t` into a 1D Python list of `float` values.

    Args:
        t: Input tensor.

    Returns:
        Flattened list of floats.
    """
    return [
        float(v.real) if isinstance(v, complex) else float(v)
        for v in _flatten_nested(t.tolist())
    ]


def _adaptive_avg_pool_axis(x: Tensor, out_len: int, axis: int) -> Tensor:
    """Applies 1D adaptive average pooling along a single `axis` using tensor primitives.

    Args:
        x: Input tensor.
        out_len: Target length along `axis`.
        axis: Negative or non-negative dimension index.

    Returns:
        Pooled tensor along `axis`.
    """
    ndim = len(x.shape)
    norm_axis = axis if axis >= 0 else ndim + axis
    in_len = int(x.shape[norm_axis])
    if out_len == in_len:
        return x
    prefix = tuple(slice(None) for _ in range(norm_axis))
    pieces: list[Tensor] = []
    for i in range(out_len):
        start = (i * in_len) // out_len
        end = ((i + 1) * in_len + out_len - 1) // out_len
        slc = x[prefix + (slice(start, max(start + 1, end)),)]
        pieces.append(zero_torch.mean(slc, axis=norm_axis, keepdims=True))
    return zero_torch.concatenate(pieces, dim=norm_axis)


def _adaptive_avg_pool_nd(
    input: Tensor, output_size: int | Sequence[int | None] | None, ndims: int
) -> Tensor:
    """Applies `ndims`-D adaptive average pooling over the last `ndims` dimensions.

    Args:
        input: Input tensor.
        output_size: Target output spatial size.
        ndims: Number of spatial dimensions (1, 2, or 3).

    Returns:
        Pooled tensor.
    """
    if len(input.shape) < ndims:
        return input
    in_spatial = tuple(int(sz) for sz in input.shape[-ndims:])
    target = _resolve_opt_size(output_size, ndims, in_spatial)
    out = input
    for i, out_len in enumerate(target):
        out = _adaptive_avg_pool_axis(out, out_len, axis=-ndims + i)
    return out


def _max_pool_from_coord_windows(
    input: Tensor,
    valid_coords: Sequence[Sequence[Sequence[int]]],
    out_spatial: tuple[int, ...],
    return_indices: bool,
    op_name: str,
) -> Tensor | tuple[Tensor, Tensor]:
    """Executes max pooling (with optional argmax indices) over per-dimension coordinate windows via compiler ops.

    Args:
        input: Input tensor.
        valid_coords: Per-dimension list of window coordinate lists.
        out_spatial: Output spatial dimensions tuple.
        return_indices: Whether to return flattened spatial argmax indices.
        op_name: Operator name for tracing mode when `return_indices=True`.

    Returns:
        Pooled tensor, or `(output, indices)` when `return_indices=True`.
    """
    ndims = len(out_spatial)
    lead_shape = input.shape[:-ndims]
    in_spatial = tuple(int(sz) for sz in input.shape[-ndims:])
    out_shape = lead_shape + out_spatial

    if _tracer.is_tracing or not config.eager_mode:
        pooled_node = _wrap(
            _emit_reduction_node(
                op_name,
                [_to_tensor(input)],
                {"output_size": out_spatial},
                out_shape,
                input.dtype,
            )
        )
        if return_indices:
            idx_node = _wrap(
                _emit_reduction_node(
                    f"{op_name}_Indices",
                    [_to_tensor(input)],
                    {"output_size": out_spatial},
                    out_shape,
                    DType.int64,
                )
            )
            return pooled_node, idx_node
        return pooled_node

    batch_channels = functools.reduce(operator.mul, (int(d) for d in lead_shape), 1)
    spatial_numel = functools.reduce(operator.mul, in_spatial, 1)
    strides_in = _spatial_strides(in_spatial)

    flat_windows: list[list[int]] = []
    for win_coords in itertools.product(*valid_coords):
        flat_idxs = [
            sum(c_m * strides_in[m] for m, c_m in enumerate(pt))
            for pt in itertools.product(*win_coords)
        ]
        flat_windows.append(flat_idxs)

    out_numel = len(flat_windows)
    max_win = max(len(w) for w in flat_windows)
    padded_windows = [w + [w[0]] * (max_win - len(w)) for w in flat_windows]
    idx_vec = Tensor([fi for w in padded_windows for fi in w], dtype=DType.int64)

    flat_in = zero_torch.reshape(input, (batch_channels, spatial_numel))
    gathered_2d = zero_torch.index_select(flat_in, 1, idx_vec)
    gathered_3d = zero_torch.reshape(gathered_2d, (batch_channels, out_numel, max_win))
    out_tensor = zero_torch.reshape(zero_torch.max(gathered_3d, dim=-1), out_shape)
    if return_indices:
        local_pos = zero_torch.argmax(gathered_3d, dim=-1, keepdim=True)
        idx_mat_3d = zero_torch.broadcast_to(
            Tensor([padded_windows], dtype=DType.int64),
            (batch_channels, out_numel, max_win),
        )
        chosen_idx = zero_torch.gather(idx_mat_3d, 2, local_pos)
        return out_tensor, zero_torch.reshape(chosen_idx, out_shape)
    return out_tensor


def _compiler_max_pool_nd(
    input: Tensor,
    k: tuple[int, ...],
    s: tuple[int, ...],
    p: tuple[int, ...],
    d: tuple[int, ...],
    ceil_mode: bool,
    return_indices: bool,
    op_name: str,
) -> Tensor | tuple[Tensor, Tensor]:
    """Dispatches N-D `NCHW` max pooling through `ml_switcheroo_compiler.ops.max_pool` or window gather.

    Args:
        input: Input tensor of shape `(*lead, *spatial)`.
        k: Spatial kernel sizes.
        s: Spatial strides.
        p: Spatial symmetric paddings.
        d: Spatial dilations.
        ceil_mode: Whether ceiling division is used for output spatial shape.
        return_indices: Whether to return argmax indices alongside pooled values.
        op_name: Fallback traced op name when `return_indices=True` or `dilation > 1`.

    Returns:
        Pooled tensor, or `(output, indices)` when `return_indices=True`.
    """
    ndims = len(k)
    in_spatial = tuple(int(sz) for sz in input.shape[-ndims:])
    if (
        d == (1,) * ndims
        and not return_indices
        and (_tracer.is_tracing or not input.requires_grad)
    ):
        out_spatial = tuple(
            _pool_out_dim(in_spatial[m], k[m], s[m], p[m], 1, ceil_mode)
            for m in range(ndims)
        )
        pad_pairs = tuple(
            (
                p[m],
                max(
                    p[m],
                    (out_spatial[m] - 1) * s[m] + k[m] - in_spatial[m] - p[m],
                ),
            )
            for m in range(ndims)
        )
        x_ch = zero_torch.unsqueeze(input, -1)
        with _traced_mode_if_active():
            pooled = _ops.max_pool(
                x_ch._tensor, window_shape=k, strides=s, padding=pad_pairs
            )
        pooled_t = (
            pooled if isinstance(pooled, _SwitcherooTensor) else _to_tensor(pooled)
        )
        return zero_torch.reshape(_wrap(pooled_t), input.shape[:-ndims] + out_spatial)

    valid_coords, _, out_spatial = _build_sliding_windows(
        in_spatial, k, s, p, d, ceil_mode
    )
    return _max_pool_from_coord_windows(
        input, valid_coords, out_spatial, return_indices, op_name
    )


def _avg_pool_nd(
    input: Tensor,
    kernel_size: int | Sequence[int],
    stride: int | Sequence[int] | None,
    padding: int | Sequence[int],
    ceil_mode: bool,
    count_include_pad: bool,
    divisor_override: int | None,
    ndims: int,
) -> Tensor:
    """Applies `ndims`-D average pooling over the last `ndims` spatial dimensions via compiler ops.

    Args:
        input: Input tensor.
        kernel_size: Pooling window size.
        stride: Pooling window stride (defaults to `kernel_size`).
        padding: Implicit zero padding on both sides.
        ceil_mode: Whether to use ceiling division for output shape.
        count_include_pad: Whether to include zero-padding in the averaging divisor.
        divisor_override: Optional explicit divisor overriding window size.
        ndims: Number of spatial dimensions (1, 2, or 3).

    Returns:
        Pooled tensor.
    """
    k = _normalize_tuple(kernel_size, ndims)
    s = k if stride is None else _normalize_tuple(stride, ndims)
    p = _normalize_tuple(padding, ndims)
    d = (1,) * ndims
    lead_shape = input.shape[:-ndims]
    in_spatial = tuple(int(sz) for sz in input.shape[-ndims:])
    valid_coords, window_spans, out_spatial = _build_sliding_windows(
        in_spatial, k, s, p, d, ceil_mode
    )
    out_shape = lead_shape + out_spatial

    if (
        count_include_pad
        and divisor_override is None
        and (
            _tracer.is_tracing
            or (
                config.eager_mode
                and not input.requires_grad
                and not ceil_mode
                and all(pm == 0 for pm in p)
            )
        )
    ):
        pad_pairs = tuple(
            (
                p[m],
                max(
                    p[m],
                    (out_spatial[m] - 1) * s[m] + k[m] - in_spatial[m] - p[m],
                ),
            )
            for m in range(ndims)
        )
        x_ch = zero_torch.unsqueeze(input, -1)
        if _tracer.is_tracing:
            with _traced_mode_if_active():
                w_cfg = _prepare_pool_config(len(x_ch.shape), len(k), k, s, pad_pairs)
                sum_win = _ops.reduce_window(x_ch._tensor, 0.0, "sum", w_cfg)
            win_vol = float(functools.reduce(operator.mul, k, 1))
            pooled_tr = (
                _wrap(
                    sum_win
                    if isinstance(sum_win, _SwitcherooTensor)
                    else _to_tensor(sum_win)
                )
                / win_vol
            )
            return zero_torch.reshape(pooled_tr, out_shape)
        pooled = _ops.avg_pool(
            x_ch._tensor, window_shape=k, strides=s, padding=pad_pairs
        )
        pooled_t = (
            pooled if isinstance(pooled, _SwitcherooTensor) else _to_tensor(pooled)
        )
        return zero_torch.reshape(_wrap(pooled_t), out_shape)

    if not config.eager_mode:
        return _wrap(
            _emit_reduction_node(
                f"AvgPool{ndims}D",
                [_to_tensor(input)],
                {"kernel_size": k, "stride": s, "padding": p},
                out_shape,
                input.dtype,
            )
        )

    batch_channels = functools.reduce(
        operator.mul, (int(d_sz) for d_sz in lead_shape), 1
    )
    spatial_numel = functools.reduce(operator.mul, in_spatial, 1)
    strides_in = _spatial_strides(in_spatial)

    raw_windows: list[list[int]] = []
    denoms: list[float] = []
    out_ranges: list[list[int]] = [list(range(o)) for o in out_spatial]
    for o_tuple in itertools.product(*out_ranges):
        win_coords = [valid_coords[m][o_tuple[m]] for m in range(ndims)]
        flat_idxs = [
            sum(c_m * strides_in[m] for m, c_m in enumerate(pt))
            for pt in itertools.product(*win_coords)
        ]
        if divisor_override is not None:
            denom = float(divisor_override)
        elif count_include_pad:
            span_prod = 1
            for m in range(ndims):
                span_prod *= window_spans[m][o_tuple[m]]
            denom = float(span_prod)
        else:
            denom = float(max(1, len(flat_idxs)))
        raw_windows.append(flat_idxs)
        denoms.append(denom)

    out_numel = len(raw_windows)
    max_win = max(len(w) for w in raw_windows)
    padded_idxs: list[int] = []
    weights_rows: list[list[float]] = []
    for w_idxs, denom in zip(raw_windows, denoms):
        pad_len = max_win - len(w_idxs)
        padded_idxs.extend(w_idxs + [0] * pad_len)
        weights_rows.append([1.0 / denom] * len(w_idxs) + [0.0] * pad_len)

    flat_in = zero_torch.reshape(input, (batch_channels, spatial_numel))
    gathered_2d = zero_torch.index_select(
        flat_in, 1, Tensor(padded_idxs, dtype=DType.int64)
    )
    gathered_3d = zero_torch.reshape(gathered_2d, (batch_channels, out_numel, max_win))
    weight_t = Tensor([weights_rows], dtype=input.dtype)
    pooled_vals = zero_torch.sum(gathered_3d * weight_t, dim=-1)
    return zero_torch.reshape(pooled_vals, out_shape)


def _lp_pool_nd(
    input: Tensor,
    norm_type: float,
    kernel_size: int | Sequence[int],
    stride: int | Sequence[int] | None,
    ceil_mode: bool,
    ndims: int,
) -> Tensor:
    """Applies `ndims`-D power-average (`LP`) pooling over the last `ndims` spatial dimensions.

    Args:
        input: Input tensor.
        norm_type: Exponent `p` for LP-pooling.
        kernel_size: Size of the pooling window.
        stride: Stride of the pooling window (defaults to `kernel_size`).
        ceil_mode: Whether to use ceiling division for output shape.
        ndims: Number of spatial dimensions (1, 2, or 3).

    Returns:
        Pooled tensor.
    """
    p_val = float(norm_type)
    powered = zero_torch.abs(input) if p_val == 1.0 else zero_torch.abs(input) ** p_val
    summed = _avg_pool_nd(
        powered,
        kernel_size=kernel_size,
        stride=stride,
        padding=0,
        ceil_mode=ceil_mode,
        count_include_pad=True,
        divisor_override=1,
        ndims=ndims,
    )
    if p_val == 1.0:
        return summed
    return summed ** (1.0 / p_val)


def _fractional_max_pool_nd(
    input: Tensor,
    kernel_size: int | Sequence[int],
    output_size: int | Sequence[int] | None,
    output_ratio: float | Sequence[float] | None,
    return_indices: bool,
    _random_samples: Tensor | None,
    ndims: int,
) -> Tensor | tuple[Tensor, Tensor]:
    """Applies `ndims`-D fractional max pooling over the last `ndims` spatial dimensions.

    Args:
        input: Input tensor of shape `(*lead, *spatial)`.
        kernel_size: Pooling window size.
        output_size: Target output spatial size.
        output_ratio: Target output spatial ratio in `(0, 1)`.
        return_indices: Whether to return argmax indices alongside pooled outputs.
        _random_samples: Optional pre-generated random samples in `[0, 1)`.
        ndims: Number of spatial dimensions (2 or 3).

    Returns:
        Pooled tensor, or `(output, indices)` if `return_indices=True`.
    """
    if len(input.shape) < ndims:
        return input
    k = _normalize_tuple(kernel_size, ndims)
    lead_shape = input.shape[:-ndims]
    in_spatial = input.shape[-ndims:]

    if output_size is not None:
        out_spatial = _normalize_tuple(output_size, ndims)
    elif output_ratio is not None:
        ratios = (
            (float(output_ratio),) * ndims
            if isinstance(output_ratio, (int, float))
            else tuple(float(r) for r in output_ratio)
        )
        out_spatial = tuple(
            max(1, math.floor(in_spatial[m] * ratios[m])) for m in range(ndims)
        )
    else:
        raise ValueError("Either output_size or output_ratio must be specified")

    out_shape = lead_shape + out_spatial
    if not config.eager_mode:
        pooled_node = _wrap(
            _emit_reduction_node(
                f"FractionalMaxPool{ndims}D",
                [_to_tensor(input)],
                {"kernel_size": k, "output_size": out_spatial},
                out_shape,
                input.dtype,
            )
        )
        if return_indices:
            idx_node = _wrap(
                _emit_reduction_node(
                    f"FractionalMaxPool{ndims}D_Indices",
                    [_to_tensor(input)],
                    {"kernel_size": k, "output_size": out_spatial},
                    out_shape,
                    DType.int64,
                )
            )
            return pooled_node, idx_node
        return pooled_node

    batch_channels = functools.reduce(operator.mul, (int(d) for d in lead_shape), 1)
    spatial_numel = functools.reduce(operator.mul, (int(d) for d in in_spatial), 1)
    strides_in = _spatial_strides(tuple(int(d) for d in in_spatial))
    flat_in = zero_torch.reshape(input, (batch_channels, spatial_numel))

    samples_t = (
        _random_samples
        if _random_samples is not None
        else zero_torch.rand((batch_channels, ndims))
    )
    samples_numel = max(1, int(samples_t.numel()))
    samples_flat = zero_torch.reshape(samples_t, (samples_numel,))

    per_channel_vals: list[Tensor] = []
    per_channel_idxs: list[Tensor] = []
    for b in range(batch_channels):
        b_coords: list[list[list[int]]] = []
        for m in range(ndims):
            u_idx = (b * ndims + m) % samples_numel
            raw_u = samples_flat[u_idx].item()
            u = float(raw_u) if isinstance(raw_u, (int, float)) else 0.5
            in_len = int(in_spatial[m])
            out_len = int(out_spatial[m])
            km = min(k[m], in_len)
            alpha = (in_len - km) / float(out_len - 1) if out_len > 1 else 0.0
            dim_wins: list[list[int]] = []
            for i in range(out_len):
                start = (
                    int((i + u) * alpha) - int(u * alpha)
                    if i < out_len - 1
                    else in_len - km
                )
                start = max(0, min(start, in_len - km))
                dim_wins.append(list(range(start, start + km)))
            b_coords.append(dim_wins)

        win_list = [
            [
                sum(c_m * strides_in[m] for m, c_m in enumerate(pt))
                for pt in itertools.product(*win_coords)
            ]
            for win_coords in itertools.product(*b_coords)
        ]
        out_numel_b = len(win_list)
        win_sz = len(win_list[0])
        idx_vec = Tensor([fi for w in win_list for fi in w], dtype=DType.int64)
        row_t = flat_in[b]
        gathered = zero_torch.reshape(
            zero_torch.index_select(row_t, 0, idx_vec), (out_numel_b, win_sz)
        )
        per_channel_vals.append(zero_torch.max(gathered, dim=-1))
        if return_indices:
            local_pos = zero_torch.argmax(gathered, dim=-1, keepdim=True)
            win_mat = Tensor(win_list, dtype=DType.int64)
            per_channel_idxs.append(
                zero_torch.reshape(
                    zero_torch.gather(win_mat, 1, local_pos), (out_numel_b,)
                )
            )

    out_tensor = zero_torch.reshape(
        zero_torch.stack(per_channel_vals, dim=0), out_shape
    )
    if return_indices:
        idx_tensor = zero_torch.reshape(
            zero_torch.stack(per_channel_idxs, dim=0), out_shape
        )
        return out_tensor, idx_tensor
    return out_tensor


def _max_unpool_nd(
    input: Tensor,
    indices: Tensor,
    kernel_size: int | Sequence[int],
    stride: int | Sequence[int] | None,
    padding: int | Sequence[int],
    output_size: Sequence[int] | None,
    ndims: int,
) -> Tensor:
    """Computes the partial inverse of `MaxPool{ndims}d` by scattering values at `indices`.

    Args:
        input: Pooled input tensor.
        indices: Flattened spatial indices produced by `MaxPool{ndims}d`.
        kernel_size: Size of the max pooling window.
        stride: Stride of the max pooling window (defaults to `kernel_size`).
        padding: Padding that was added to the input.
        output_size: Optional target output size (`(*lead, *spatial)` or `(*spatial,)`).
        ndims: Number of spatial dimensions (1, 2, or 3).

    Returns:
        Unpooled tensor.
    """
    k = _normalize_tuple(kernel_size, ndims)
    s = k if stride is None else _normalize_tuple(stride, ndims)
    p = _normalize_tuple(padding, ndims)
    lead_shape = input.shape[:-ndims]
    in_spatial = input.shape[-ndims:]

    if output_size is not None:
        if len(output_size) == ndims:
            out_spatial = tuple(int(x) for x in output_size)
        elif len(output_size) == len(input.shape):
            out_spatial = tuple(int(x) for x in output_size[-ndims:])
        else:
            raise ValueError(
                f"output_size must have {ndims} or {len(input.shape)} elements, got {len(output_size)}"
            )
    else:
        out_spatial = tuple(
            (in_spatial[m] - 1) * s[m] - 2 * p[m] + k[m] for m in range(ndims)
        )

    out_shape = lead_shape + out_spatial
    if not config.eager_mode:
        return _wrap(
            _emit_reduction_node(
                f"MaxUnpool{ndims}D",
                [_to_tensor(input), _to_tensor(indices)],
                {
                    "kernel_size": k,
                    "stride": s,
                    "padding": p,
                    "output_size": out_spatial,
                },
                out_shape,
                input.dtype,
            )
        )

    batch_channels = functools.reduce(operator.mul, (int(d) for d in lead_shape), 1)
    in_numel = functools.reduce(operator.mul, (int(d) for d in in_spatial), 1)
    out_numel = functools.reduce(operator.mul, out_spatial, 1)

    flat_vals = zero_torch.reshape(input, (batch_channels, in_numel, 1))
    flat_idx = zero_torch.reshape(
        zero_torch.cast(indices, DType.int64), (batch_channels, in_numel, 1)
    )
    classes = zero_torch.reshape(
        zero_torch.arange(0, out_numel, dtype=DType.int64), (1, 1, out_numel)
    )
    matches = flat_idx == classes
    step_ids = zero_torch.reshape(
        zero_torch.arange(1, in_numel + 1, dtype=DType.int64), (1, in_numel, 1)
    )
    zeros_steps = zero_torch.zeros(
        (batch_channels, in_numel, out_numel), dtype=DType.int64
    )
    last_step = zero_torch.max(
        zero_torch.where(matches, step_ids, zeros_steps), dim=1, keepdim=True
    )
    chosen = (last_step > 0) & (step_ids == last_step)
    zeros_vals = zero_torch.zeros(
        (batch_channels, in_numel, out_numel), dtype=input.dtype
    )
    scattered = zero_torch.sum(zero_torch.where(chosen, flat_vals, zeros_vals), dim=1)
    return zero_torch.reshape(scattered, out_shape)


def adaptive_avg_pool1d(input: Tensor, output_size: OptSize1d) -> Tensor:
    """Applies a 1D adaptive average pooling over an input signal.

    Args:
        input: Input tensor of shape `(N, C, L)` or `(C, L)`.
        output_size: Target output length `L_out`.

    Returns:
        Pooled tensor.
    """
    return _adaptive_avg_pool_nd(input, output_size, 1)


def adaptive_avg_pool2d(input: Tensor, output_size: OptSize2d) -> Tensor:
    """Applies a 2D adaptive average pooling over an input signal.

    Args:
        input: Input tensor of shape `(N, C, H, W)` or `(C, H, W)`.
        output_size: Target output spatial size `(H_out, W_out)` or `H_out`.

    Returns:
        Pooled tensor.
    """
    return _adaptive_avg_pool_nd(input, output_size, 2)


def adaptive_avg_pool3d(input: Tensor, output_size: OptSize3d) -> Tensor:
    """Applies a 3D adaptive average pooling over an input signal.

    Args:
        input: Input tensor of shape `(N, C, D, H, W)` or `(C, D, H, W)`.
        output_size: Target output volumetric size `(D_out, H_out, W_out)` or `D_out`.

    Returns:
        Pooled tensor.
    """
    return _adaptive_avg_pool_nd(input, output_size, 3)


def adaptive_max_pool1d(
    input: Tensor, output_size: OptSize1d, return_indices: bool = False
) -> Tensor | tuple[Tensor, Tensor]:
    """Applies a 1D adaptive max pooling over an input signal.

    Args:
        input: Input tensor of shape `(N, C, L)` or `(C, L)`.
        output_size: Target output length `L_out`.
        return_indices: Whether to return argmax indices alongside pooled outputs.

    Returns:
        Pooled tensor, or `(output, indices)` if `return_indices=True`.
    """
    in_spatial = input.shape[-1:]
    out_spatial = _resolve_opt_size(output_size, 1, in_spatial)
    valid_coords = _build_adaptive_windows(in_spatial, out_spatial)
    return _max_pool_from_coord_windows(
        input, valid_coords, out_spatial, return_indices, "AdaptiveMaxPool1D"
    )


def adaptive_max_pool2d(
    input: Tensor, output_size: OptSize2d, return_indices: bool = False
) -> Tensor | tuple[Tensor, Tensor]:
    """Applies a 2D adaptive max pooling over an input signal.

    Args:
        input: Input tensor of shape `(N, C, H, W)` or `(C, H, W)`.
        output_size: Target output spatial size `(H_out, W_out)` or `H_out`.
        return_indices: Whether to return argmax indices alongside pooled outputs.

    Returns:
        Pooled tensor, or `(output, indices)` if `return_indices=True`.
    """
    in_spatial = input.shape[-2:]
    out_spatial = _resolve_opt_size(output_size, 2, in_spatial)
    valid_coords = _build_adaptive_windows(in_spatial, out_spatial)
    return _max_pool_from_coord_windows(
        input, valid_coords, out_spatial, return_indices, "AdaptiveMaxPool2D"
    )


def adaptive_max_pool3d(
    input: Tensor, output_size: OptSize3d, return_indices: bool = False
) -> Tensor | tuple[Tensor, Tensor]:
    """Applies a 3D adaptive max pooling over an input signal.

    Args:
        input: Input tensor of shape `(N, C, D, H, W)` or `(C, D, H, W)`.
        output_size: Target output volumetric size `(D_out, H_out, W_out)` or `D_out`.
        return_indices: Whether to return argmax indices alongside pooled outputs.

    Returns:
        Pooled tensor, or `(output, indices)` if `return_indices=True`.
    """
    in_spatial = input.shape[-3:]
    out_spatial = _resolve_opt_size(output_size, 3, in_spatial)
    valid_coords = _build_adaptive_windows(in_spatial, out_spatial)
    return _max_pool_from_coord_windows(
        input, valid_coords, out_spatial, return_indices, "AdaptiveMaxPool3D"
    )


def fractional_max_pool2d(
    input: Tensor,
    kernel_size: Size2d,
    output_size: Size2d | None = None,
    output_ratio: float | tuple[float, float] | None = None,
    return_indices: bool = False,
    _random_samples: Tensor | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    """Applies a 2D fractional max pooling over an input signal.

    Args:
        input: Input tensor of shape `(N, C, H, W)` or `(C, H, W)`.
        kernel_size: Size of the pooling window.
        output_size: Target output spatial size `(H_out, W_out)`.
        output_ratio: Target output spatial ratio in `(0, 1)`.
        return_indices: Whether to return argmax indices alongside pooled outputs.
        _random_samples: Optional pre-generated random step samples of shape `(N, C, 2)`.

    Returns:
        Pooled tensor, or `(output, indices)` if `return_indices=True`.
    """
    return _fractional_max_pool_nd(
        input,
        kernel_size,
        output_size,
        output_ratio,
        return_indices,
        _random_samples,
        2,
    )


def fractional_max_pool3d(
    input: Tensor,
    kernel_size: Size3d,
    output_size: Size3d | None = None,
    output_ratio: float | tuple[float, float, float] | None = None,
    return_indices: bool = False,
    _random_samples: Tensor | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    """Applies a 3D fractional max pooling over an input signal.

    Args:
        input: Input tensor of shape `(N, C, D, H, W)` or `(C, D, H, W)`.
        kernel_size: Size of the pooling window.
        output_size: Target output volumetric size `(D_out, H_out, W_out)`.
        output_ratio: Target output volumetric ratio in `(0, 1)`.
        return_indices: Whether to return argmax indices alongside pooled outputs.
        _random_samples: Optional pre-generated random step samples of shape `(N, C, 3)`.

    Returns:
        Pooled tensor, or `(output, indices)` if `return_indices=True`.
    """
    return _fractional_max_pool_nd(
        input,
        kernel_size,
        output_size,
        output_ratio,
        return_indices,
        _random_samples,
        3,
    )


def avg_pool1d(
    input: Tensor,
    kernel_size: Size1d,
    stride: Size1d | None = None,
    padding: Size1d = 0,
    ceil_mode: bool = False,
    count_include_pad: bool = True,
    divisor_override: int | None = None,
) -> Tensor:
    """Applies a 1D average pooling over an input signal.

    Args:
        input: Input tensor of shape `(N, C, L)` or `(C, L)`.
        kernel_size: Size of the pooling window.
        stride: Stride of the pooling window.
        padding: Implicit zero padding added on both sides.
        ceil_mode: When True, uses ceil instead of floor to compute output shape.
        count_include_pad: When True, includes zero-padding in the averaging calculation.
        divisor_override: If specified, used as divisor instead of `kernel_size`.

    Returns:
        Pooled tensor.
    """
    return _avg_pool_nd(
        input,
        kernel_size,
        stride,
        padding,
        ceil_mode,
        count_include_pad,
        divisor_override,
        1,
    )


def avg_pool2d(
    input: Tensor,
    kernel_size: Size2d,
    stride: Size2d | None = None,
    padding: Size2d = 0,
    ceil_mode: bool = False,
    count_include_pad: bool = True,
    divisor_override: int | None = None,
) -> Tensor:
    """Applies a 2D average pooling over an input signal.

    Args:
        input: Input tensor of shape `(N, C, H, W)` or `(C, H, W)`.
        kernel_size: Size of the pooling window.
        stride: Stride of the pooling window.
        padding: Implicit zero padding added on both sides.
        ceil_mode: When True, uses ceil instead of floor to compute output shape.
        count_include_pad: When True, includes zero-padding in the averaging calculation.
        divisor_override: If specified, used as divisor instead of `kernel_size`.

    Returns:
        Pooled tensor.
    """
    return _avg_pool_nd(
        input,
        kernel_size,
        stride,
        padding,
        ceil_mode,
        count_include_pad,
        divisor_override,
        2,
    )


def avg_pool3d(
    input: Tensor,
    kernel_size: Size3d,
    stride: Size3d | None = None,
    padding: Size3d = 0,
    ceil_mode: bool = False,
    count_include_pad: bool = True,
    divisor_override: int | None = None,
) -> Tensor:
    """Applies a 3D average pooling over an input signal.

    Args:
        input: Input tensor of shape `(N, C, D, H, W)` or `(C, D, H, W)`.
        kernel_size: Size of the pooling window.
        stride: Stride of the pooling window.
        padding: Implicit zero padding added on both sides.
        ceil_mode: When True, uses ceil instead of floor to compute output shape.
        count_include_pad: When True, includes zero-padding in the averaging calculation.
        divisor_override: If specified, used as divisor instead of `kernel_size`.

    Returns:
        Pooled tensor.
    """
    return _avg_pool_nd(
        input,
        kernel_size,
        stride,
        padding,
        ceil_mode,
        count_include_pad,
        divisor_override,
        3,
    )


def max_pool1d(
    input: Tensor,
    kernel_size: Size1d,
    stride: Size1d | None = None,
    padding: Size1d = 0,
    dilation: Size1d = 1,
    ceil_mode: bool = False,
    return_indices: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Applies a 1D max pooling over an input signal.

    Args:
        input: Input tensor of shape `(N, C, L)` or `(C, L)`.
        kernel_size: Size of the pooling window.
        stride: Stride of the pooling window.
        padding: Implicit negative infinity padding added on both sides.
        dilation: Parameter controlling stride of elements in the window.
        ceil_mode: When True, uses ceil instead of floor to compute output shape.
        return_indices: If True, returns argmax indices alongside pooled outputs.

    Returns:
        Pooled tensor, or `(output, indices)` if `return_indices=True`.
    """
    k = _normalize_tuple(kernel_size, 1)
    s = k if stride is None else _normalize_tuple(stride, 1)
    p = _normalize_tuple(padding, 1)
    d = _normalize_tuple(dilation, 1)
    return _compiler_max_pool_nd(
        input, k, s, p, d, ceil_mode, return_indices, "MaxPool1D"
    )


def max_pool2d(
    input: Tensor,
    kernel_size: Size2d,
    stride: Size2d | None = None,
    padding: Size2d = 0,
    dilation: Size2d = 1,
    ceil_mode: bool = False,
    return_indices: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Applies a 2D max pooling over an input signal.

    Args:
        input: Input tensor of shape `(N, C, H, W)` or `(C, H, W)`.
        kernel_size: Size of the pooling window.
        stride: Stride of the pooling window.
        padding: Implicit negative infinity padding added on both sides.
        dilation: Parameter controlling stride of elements in the window.
        ceil_mode: When True, uses ceil instead of floor to compute output shape.
        return_indices: If True, returns argmax indices alongside pooled outputs.

    Returns:
        Pooled tensor, or `(output, indices)` if `return_indices=True`.
    """
    k = _normalize_tuple(kernel_size, 2)
    s = k if stride is None else _normalize_tuple(stride, 2)
    p = _normalize_tuple(padding, 2)
    d = _normalize_tuple(dilation, 2)
    return _compiler_max_pool_nd(
        input, k, s, p, d, ceil_mode, return_indices, "MaxPool2D"
    )


def max_pool3d(
    input: Tensor,
    kernel_size: Size3d,
    stride: Size3d | None = None,
    padding: Size3d = 0,
    dilation: Size3d = 1,
    ceil_mode: bool = False,
    return_indices: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Applies a 3D max pooling over an input signal.

    Args:
        input: Input tensor of shape `(N, C, D, H, W)` or `(C, D, H, W)`.
        kernel_size: Size of the pooling window.
        stride: Stride of the pooling window.
        padding: Implicit negative infinity padding added on both sides.
        dilation: Parameter controlling stride of elements in the window.
        ceil_mode: When True, uses ceil instead of floor to compute output shape.
        return_indices: If True, returns argmax indices alongside pooled outputs.

    Returns:
        Pooled tensor, or `(output, indices)` if `return_indices=True`.
    """
    k = _normalize_tuple(kernel_size, 3)
    s = k if stride is None else _normalize_tuple(stride, 3)
    p = _normalize_tuple(padding, 3)
    d = _normalize_tuple(dilation, 3)
    return _compiler_max_pool_nd(
        input, k, s, p, d, ceil_mode, return_indices, "MaxPool3D"
    )


def max_unpool1d(
    input: Tensor,
    indices: Tensor,
    kernel_size: Size1d,
    stride: Size1d | None = None,
    padding: Size1d = 0,
    output_size: Sequence[int] | None = None,
) -> Tensor:
    """Computes a partial inverse of `MaxPool1d`.

    Args:
        input: Pooled input tensor to invert.
        indices: Indices given out by `MaxPool1d`.
        kernel_size: Size of the max pooling window.
        stride: Stride of the max pooling window.
        padding: Padding that was added to the input.
        output_size: Optional targeted output size.

    Returns:
        Unpooled tensor.
    """
    return _max_unpool_nd(input, indices, kernel_size, stride, padding, output_size, 1)


def max_unpool2d(
    input: Tensor,
    indices: Tensor,
    kernel_size: Size2d,
    stride: Size2d | None = None,
    padding: Size2d = 0,
    output_size: Sequence[int] | None = None,
) -> Tensor:
    """Computes a partial inverse of `MaxPool2d`.

    Args:
        input: Pooled input tensor to invert.
        indices: Indices given out by `MaxPool2d`.
        kernel_size: Size of the max pooling window.
        stride: Stride of the max pooling window.
        padding: Padding that was added to the input.
        output_size: Optional targeted output size.

    Returns:
        Unpooled tensor.
    """
    return _max_unpool_nd(input, indices, kernel_size, stride, padding, output_size, 2)


def max_unpool3d(
    input: Tensor,
    indices: Tensor,
    kernel_size: Size3d,
    stride: Size3d | None = None,
    padding: Size3d = 0,
    output_size: Sequence[int] | None = None,
) -> Tensor:
    """Computes a partial inverse of `MaxPool3d`.

    Args:
        input: Pooled input tensor to invert.
        indices: Indices given out by `MaxPool3d`.
        kernel_size: Size of the max pooling window.
        stride: Stride of the max pooling window.
        padding: Padding that was added to the input.
        output_size: Optional targeted output size.

    Returns:
        Unpooled tensor.
    """
    return _max_unpool_nd(input, indices, kernel_size, stride, padding, output_size, 3)


def lp_pool1d(
    input: Tensor,
    norm_type: float,
    kernel_size: Size1d,
    stride: Size1d | None = None,
    ceil_mode: bool = False,
) -> Tensor:
    """Applies a 1D power-average pooling over an input signal.

    Args:
        input: Input tensor.
        norm_type: Exponent `p` for LP-pooling.
        kernel_size: Size of the pooling window.
        stride: Stride of the pooling window.
        ceil_mode: When True, uses ceil instead of floor to compute output shape.

    Returns:
        Pooled tensor.
    """
    return _lp_pool_nd(input, norm_type, kernel_size, stride, ceil_mode, 1)


def lp_pool2d(
    input: Tensor,
    norm_type: float,
    kernel_size: Size2d,
    stride: Size2d | None = None,
    ceil_mode: bool = False,
) -> Tensor:
    """Applies a 2D power-average pooling over an input signal.

    Args:
        input: Input tensor.
        norm_type: Exponent `p` for LP-pooling.
        kernel_size: Size of the pooling window.
        stride: Stride of the pooling window.
        ceil_mode: When True, uses ceil instead of floor to compute output shape.

    Returns:
        Pooled tensor.
    """
    return _lp_pool_nd(input, norm_type, kernel_size, stride, ceil_mode, 2)


def lp_pool3d(
    input: Tensor,
    norm_type: float,
    kernel_size: Size3d,
    stride: Size3d | None = None,
    ceil_mode: bool = False,
) -> Tensor:
    """Applies a 3D power-average pooling over an input signal.

    Args:
        input: Input tensor.
        norm_type: Exponent `p` for LP-pooling.
        kernel_size: Size of the pooling window.
        stride: Stride of the pooling window.
        ceil_mode: When True, uses ceil instead of floor to compute output shape.

    Returns:
        Pooled tensor.
    """
    return _lp_pool_nd(input, norm_type, kernel_size, stride, ceil_mode, 3)


def unfold(
    input: Tensor,
    kernel_size: Size2d,
    dilation: Size2d = 1,
    padding: Size2d = 0,
    stride: Size2d = 1,
) -> Tensor:
    """Extracts sliding local blocks (`im2col`) from a batched 4D or unbatched 3D input tensor.

    Args:
        input: Input tensor of shape `(N, C, H, W)` or `(C, H, W)`.
        kernel_size: Size of the sliding blocks.
        dilation: Parameter controlling stride of elements within the neighborhood.
        padding: Implicit zero padding added on both sides of input.
        stride: Stride of the sliding blocks in the input spatial dimensions.

    Returns:
        Unfolded tensor of shape `(N, C * k_h * k_w, L)` or `(C * k_h * k_w, L)`.
    """
    kh, kw = _normalize_tuple(kernel_size, 2)
    dh, dw = _normalize_tuple(dilation, 2)
    ph, pw = _normalize_tuple(padding, 2)
    sh, sw = _normalize_tuple(stride, 2)

    h_in, w_in = input.shape[-2], input.shape[-1]
    c_in = input.shape[-3]
    batch_shape = input.shape[:-3]
    h_out = _pool_out_dim(h_in, kh, sh, ph, dh, False)
    w_out = _pool_out_dim(w_in, kw, sw, pw, dw, False)
    num_blocks = h_out * w_out
    out_shape = batch_shape + (c_in * kh * kw, num_blocks)

    if not config.eager_mode:
        return _wrap(
            _emit_reduction_node(
                "Unfold",
                [_to_tensor(input)],
                {
                    "kernel_size": (kh, kw),
                    "dilation": (dh, dw),
                    "padding": (ph, pw),
                    "stride": (sh, sw),
                },
                out_shape,
                input.dtype,
            )
        )

    batch_size = functools.reduce(operator.mul, (int(d) for d in batch_shape), 1)
    padded = zero_torch.reshape(input, (batch_size, int(c_in), int(h_in), int(w_in)))
    if ph > 0:
        z_h = zero_torch.zeros(
            (batch_size, int(c_in), ph, int(w_in)), dtype=input.dtype
        )
        padded = zero_torch.concatenate([z_h, padded, z_h], dim=2)
    if pw > 0:
        cur_h = int(padded.shape[2])
        z_w = zero_torch.zeros((batch_size, int(c_in), cur_h, pw), dtype=input.dtype)
        padded = zero_torch.concatenate([z_w, padded, z_w], dim=3)

    patches: list[Tensor] = []
    for i in range(kh):
        h_start = i * dh
        h_stop = h_start + h_out * sh
        for j in range(kw):
            w_start = j * dw
            w_stop = w_start + w_out * sw
            patch = padded[:, :, h_start:h_stop:sh, w_start:w_stop:sw]
            patches.append(
                zero_torch.reshape(patch, (batch_size, int(c_in), 1, num_blocks))
            )
    stacked = zero_torch.concatenate(patches, dim=2)
    return zero_torch.reshape(stacked, out_shape)


def fold(
    input: Tensor,
    output_size: Size2d,
    kernel_size: Size2d,
    dilation: Size2d = 1,
    padding: Size2d = 0,
    stride: Size2d = 1,
) -> Tensor:
    """Combines an array of sliding local blocks (`col2im`) into a large containing tensor.

    Args:
        input: Input tensor of shape `(N, C * k_h * k_w, L)` or `(C * k_h * k_w, L)`.
        output_size: Spatial shape `(H, W)` of the output tensor.
        kernel_size: Size of the sliding blocks.
        dilation: Parameter controlling stride of elements within the neighborhood.
        padding: Implicit zero padding added on both sides of input.
        stride: Stride of the sliding blocks in the input spatial dimensions.

    Returns:
        Folded tensor of shape `(N, C, H, W)` or `(C, H, W)`.
    """
    h_out_img, w_out_img = _normalize_tuple(output_size, 2)
    kh, kw = _normalize_tuple(kernel_size, 2)
    dh, dw = _normalize_tuple(dilation, 2)
    ph, pw = _normalize_tuple(padding, 2)
    sh, sw = _normalize_tuple(stride, 2)

    batch_shape = input.shape[:-2]
    c_kh_kw = input.shape[-2]
    num_blocks = input.shape[-1]
    c_out = c_kh_kw // (kh * kw)
    out_shape = batch_shape + (c_out, h_out_img, w_out_img)

    if not config.eager_mode:
        return _wrap(
            _emit_reduction_node(
                "Fold",
                [_to_tensor(input)],
                {
                    "output_size": (h_out_img, w_out_img),
                    "kernel_size": (kh, kw),
                    "dilation": (dh, dw),
                    "padding": (ph, pw),
                    "stride": (sh, sw),
                },
                out_shape,
                input.dtype,
            )
        )

    h_blocks = _pool_out_dim(h_out_img, kh, sh, ph, dh, False)
    w_blocks = _pool_out_dim(w_out_img, kw, sw, pw, dw, False)
    batch_size = functools.reduce(operator.mul, (int(d) for d in batch_shape), 1)
    img_numel = h_out_img * w_out_img
    patch_cols = kh * kw * int(num_blocks)

    src_indices: list[int] = []
    dst_indices: list[int] = []
    for i in range(kh):
        for j in range(kw):
            k_off = (i * kw + j) * int(num_blocks)
            for ho in range(h_blocks):
                h_coord = ho * sh - ph + i * dh
                if 0 <= h_coord < h_out_img:
                    for wo in range(w_blocks):
                        w_coord = wo * sw - pw + j * dw
                        if 0 <= w_coord < w_out_img:
                            src_indices.append(k_off + ho * w_blocks + wo)
                            dst_indices.append(h_coord * w_out_img + w_coord)

    flat_blocks = zero_torch.reshape(input, (batch_size * int(c_out), patch_cols))
    if not src_indices:
        return zero_torch.zeros(out_shape, dtype=input.dtype)

    selected = zero_torch.index_select(
        flat_blocks, 1, Tensor(src_indices, dtype=DType.int64)
    )
    dst_col = zero_torch.unsqueeze(Tensor(dst_indices, dtype=DType.int64), 1)
    pix_row = zero_torch.unsqueeze(
        zero_torch.arange(0, img_numel, dtype=DType.int64), 0
    )
    scatter_mat = zero_torch.where(
        dst_col == pix_row,
        zero_torch.ones((len(dst_indices), img_numel), dtype=input.dtype),
        zero_torch.zeros((len(dst_indices), img_numel), dtype=input.dtype),
    )
    folded = zero_torch.matmul(selected, scatter_mat)
    return zero_torch.reshape(folded, out_shape)
