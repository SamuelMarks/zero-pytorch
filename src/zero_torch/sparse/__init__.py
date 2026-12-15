"""Sparse Tensors frontend module."""

from __future__ import annotations

import builtins
from collections.abc import Sequence

import ml_switcheroo_compiler as ml_switcheroo
import ml_switcheroo_compiler.ops.sparse as _ops
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from ml_switcheroo_compiler.core.tensor import TensorConfig
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor

import zero_torch as torch
from zero_torch._types import DTypeLike, OpArg, Scalar, TensorLike
from zero_torch.tensor import Tensor, _flatten_nested, _wrap


class SparseProxyData(ProxyTensor):
    """Proxy payload representing sparse COO tensor components during graph tracing."""

    def __init__(
        self,
        indices: CompilerTensor | None,
        values: CompilerTensor | None,
        shape: tuple[int, ...],
        dtype: str,
        kwargs: dict[str, OpArg],
    ) -> None:
        """Initializes SparseProxyData.

        Args:
            indices: Compiler tensor of sparse coordinate indices.
            values: Compiler tensor of non-zero values.
            shape: Dense shape tuple of the sparse tensor.
            dtype: String name of the sparse tensor data type.
            kwargs: Additional keyword attributes.
        """
        super().__init__(id="sparse_proxy", shape=shape, dtype=dtype)
        self.indices: CompilerTensor | None = indices
        self.values: CompilerTensor | None = values
        self.kwargs: dict[str, OpArg] = kwargs


def sparse_coo_tensor(
    indices: TensorLike,
    values: TensorLike,
    size: Sequence[int] | None = None,
    *,
    dtype: DTypeLike = None,
    device: OpArg = None,
    requires_grad: bool = False,
    check_invariants: bool | None = None,
    is_coalesced: bool | None = None,
    **kwargs: OpArg,
) -> Tensor:
    """Constructs a sparse tensor in Coordinate (COO) format.

    Args:
        indices: 2D array/tensor of coordinate indices of shape `(ndim, nnz)`.
        values: 1D array/tensor of values of length `nnz`.
        size: Optional dense shape tuple of the sparse tensor.
        dtype: Desired data type of returned tensor.
        device: Desired device of returned tensor.
        requires_grad: If autograd should record operations on the returned tensor.
        check_invariants: If Python/C++ invariants should be checked.
        is_coalesced: Whether the input indices are already coalesced.
        **kwargs: Additional tensor creation arguments.

    Returns:
        Constructed sparse COO tensor.
    """
    _ = (device, check_invariants, is_coalesced)
    indices_t = torch.tensor(indices)
    values_t = torch.tensor(values, dtype=dtype)

    resolved_size: tuple[int, ...]
    if size is None:
        if len(indices_t.shape) >= 2 and indices_t.shape[1] > 0:
            max_t = torch.max(indices_t, axis=1) + 1
            resolved_size = tuple(
                int(float(x))
                for x in _flatten_nested(max_t.tolist())
                if isinstance(x, (int, float))
            )
        else:
            resolved_size = ()
    else:
        resolved_size = tuple(int(s) for s in size)

    if ml_switcheroo.core.config.eager_mode:
        ndim_sp = len(resolved_size)
        total_elems = 1
        for dim_sz in resolved_size:
            total_elems *= max(0, int(dim_sz))
        flat_buf: list[Scalar] = [0.0] * max(1, total_elems)
        nnz = int(values_t.numel())
        if (
            ndim_sp > 0
            and total_elems > 0
            and len(indices_t.shape) >= 2
            and int(indices_t.shape[0]) >= ndim_sp
            and int(indices_t.shape[1]) == nnz
            and nnz > 0
        ):
            strides_sp = [1] * ndim_sp
            for m in range(ndim_sp - 2, -1, -1):
                strides_sp[m] = strides_sp[m + 1] * int(resolved_size[m + 1])
            coord_rows = [
                [
                    int(float(c))
                    for c in _flatten_nested(indices_t[d].tolist())
                    if isinstance(c, (int, float))
                ]
                for d in range(ndim_sp)
            ]
            val_flat = _flatten_nested(values_t.tolist())
            for k in range(nnz):
                flat_off = builtins.sum(
                    coord_rows[d][k] * strides_sp[d] for d in range(ndim_sp)
                )
                flat_buf[flat_off] = val_flat[k]
        base_dense = (
            torch.reshape(
                torch.tensor(flat_buf[:total_elems], dtype=values_t.dtype),
                resolved_size,
            )
            if ndim_sp > 0 and total_elems > 0
            else torch.zeros(resolved_size, dtype=values_t.dtype)
        )
        res = Tensor(
            base_dense._tensor, dtype=values_t.dtype, requires_grad=requires_grad
        )
        res._is_sparse = True
        res._sparse_indices = indices_t
        res._sparse_values = values_t
        res.layout = "torch.sparse_coo"
        return res

    v_tensor = values_t._tensor
    cfg = TensorConfig(
        shape=resolved_size,
        dtype=v_tensor.config.dtype,
        device=v_tensor.config.device,
    )
    proxy = SparseProxyData(
        indices_t._tensor,
        v_tensor,
        resolved_size,
        v_tensor.dtype.value,
        dict(kwargs),
    )
    out_t = _wrap(CompilerTensor(data=proxy, config=cfg))
    out_t._is_sparse = True
    out_t._sparse_indices = indices_t
    out_t._sparse_values = values_t
    out_t.layout = "torch.sparse_coo"
    return out_t


def add(input: Tensor, other: Tensor, alpha: Scalar = 1, **kwargs: OpArg) -> Tensor:
    """Adds `other`, scaled by `alpha`, to `input`.

    Args:
        input: First sparse/dense input tensor.
        other: Second tensor to scale and add.
        alpha: Scaling factor for `other`.
        **kwargs: Optional keyword arguments.

    Returns:
        Sum tensor `input + alpha * other`.
    """
    if ml_switcheroo.core.config.eager_mode:
        res = torch.add(input, other * alpha)
        if input._is_sparse and other._is_sparse:
            res._is_sparse = True
            res.layout = input.layout
        return res
    return _wrap(_ops.sparse_add(input._tensor, other._tensor, **kwargs))


def mm(mat1: Tensor, mat2: Tensor, **kwargs: OpArg) -> Tensor:
    """Performs a matrix multiplication of the sparse matrix `mat1` and dense matrix `mat2`.

    Args:
        mat1: Sparse matrix tensor.
        mat2: Dense matrix tensor.
        **kwargs: Optional keyword arguments.

    Returns:
        Matrix product tensor.
    """
    if ml_switcheroo.core.config.eager_mode:
        return torch.matmul(mat1, mat2)
    return _wrap(_ops.smm(mat1._tensor, mat2._tensor, **kwargs))


def addmm(
    mat: Tensor,
    mat1: Tensor,
    mat2: Tensor,
    *,
    beta: float = 1.0,
    alpha: float = 1.0,
) -> Tensor:
    """Performs `beta * mat + alpha * (mat1 @ mat2)` where `mat1` is sparse.

    Args:
        mat: Dense matrix to be added.
        mat1: Sparse matrix to be multiplied.
        mat2: Dense matrix to be multiplied.
        beta: Scaling factor for `mat`.
        alpha: Scaling factor for `mat1 @ mat2`.

    Returns:
        Resulting dense matrix tensor.
    """
    return mat * beta + mm(mat1, mat2) * alpha


def sum(
    input: Tensor,
    dim: int | tuple[int, ...] | None = None,
    *,
    dtype: DTypeLike = None,
) -> Tensor:
    """Computes the sum of elements of a sparse tensor along `dim`.

    Args:
        input: Input sparse tensor.
        dim: Dimension or tuple of dimensions to reduce.
        dtype: Optional desired output data type.

    Returns:
        Reduced sum tensor.
    """
    return torch.sum(input, dim=dim, dtype=dtype)


def softmax(
    input: Tensor,
    dim: int,
    *,
    dtype: DTypeLike = None,
) -> Tensor:
    """Applies a softmax function over the specified `dim` of a sparse tensor.

    Args:
        input: Input sparse tensor.
        dim: Dimension along which softmax will be computed.
        dtype: Optional desired output data type.

    Returns:
        Sparse tensor with softmax probabilities.
    """
    res = torch.nn.functional.softmax(input, dim=dim, dtype=dtype)
    res._is_sparse = input._is_sparse
    res.layout = input.layout
    return res


def log_softmax(
    input: Tensor,
    dim: int,
    *,
    dtype: DTypeLike = None,
) -> Tensor:
    """Applies a log-softmax function over the specified `dim` of a sparse tensor.

    Args:
        input: Input sparse tensor.
        dim: Dimension along which log_softmax will be computed.
        dtype: Optional desired output data type.

    Returns:
        Sparse tensor with log-softmax values.
    """
    res = torch.nn.functional.log_softmax(input, dim=dim, dtype=dtype)
    res._is_sparse = input._is_sparse
    res.layout = input.layout
    return res
