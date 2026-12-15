"""Internal view, stride, and shape manipulation helpers for `zero_torch.Tensor`."""

from __future__ import annotations

import functools
import operator
from collections.abc import Sequence

from ml_switcheroo_ir.shapes import SymbolicSolver, SymInt, SymNode

from zero_torch._types import ShapeLike


class SymbolicDim(int):
    """Symbolic integer dimension subclass preserving symbolic token expressions while compatible with `int`."""

    expr: str
    node: SymNode

    def __new__(cls, expr: str | SymInt | SymNode) -> SymbolicDim:
        """Allocates a `SymbolicDim` representing `expr`.

        Args:
            expr: Symbolic dimension expression string, `SymInt`, or `SymNode`.

        Returns:
            Initialized `SymbolicDim` instance.
        """
        node = (
            expr.node
            if isinstance(expr, SymInt)
            else (expr if isinstance(expr, SymNode) else SymNode.to_node(str(expr)))
        )
        base_int = node.eval({}) if node.is_constant else 1
        inst = super().__new__(cls, base_int)
        inst.node = node
        inst.expr = str(node)
        return inst

    def __str__(self) -> str:
        """Returns the symbolic expression string.

        Returns:
            Symbolic expression string.
        """
        return self.expr

    def __repr__(self) -> str:
        """Returns the debug representation of the symbolic dimension.

        Returns:
            Formatted `SymbolicDim(...)` representation.
        """
        return f"SymbolicDim({self.expr!r})"

    def __hash__(self) -> int:
        """Computes hash consistent with symbolic polynomial equivalence.

        Returns:
            Integer hash value.
        """
        return hash(SymInt(self.node))

    def __eq__(self, other: int | str | SymInt | SymNode | bool | None) -> bool:
        """Checks mathematical equivalence with another symbolic or concrete dimension.

        Args:
            other: Comparison dimension or token.

        Returns:
            `True` when `self` and `other` represent the same dimension.
        """
        if isinstance(other, bool) or other is None:
            return False
        if isinstance(other, SymbolicDim):
            return SymbolicSolver.is_consistent(self.node, other.node)
        if isinstance(other, (SymInt, SymNode)):
            return SymbolicSolver.is_consistent(self.node, other)
        if isinstance(other, str):
            return self.expr == other or SymbolicSolver.is_consistent(
                self.node, SymInt(other)
            )
        return bool(self.node.is_constant and self.node.eval({}) == int(other))

    def __ne__(self, other: int | str | SymInt | SymNode | bool | None) -> bool:
        """Checks inequality with another symbolic or concrete dimension.

        Args:
            other: Comparison dimension or token.

        Returns:
            `True` when `self` and `other` differ.
        """
        return not self.__eq__(other)

    def __add__(self, other: int) -> int:
        """Adds an integer or `SymbolicDim` to `self`.

        Args:
            other: Right-hand integer or symbolic operand.

        Returns:
            Concrete `int` if constant, else `SymbolicDim`.
        """
        other_node = (
            other.node if isinstance(other, SymbolicDim) else SymNode.to_node(other)
        )
        res = (self.node + other_node).simplify()
        return res.eval({}) if res.is_constant else SymbolicDim(res)

    def __radd__(self, other: int) -> int:
        """Computes right-hand addition `other + self`.

        Args:
            other: Left-hand integer or symbolic operand.

        Returns:
            Concrete `int` if constant, else `SymbolicDim`.
        """
        return self.__add__(other)

    def __sub__(self, other: int) -> int:
        """Subtracts `other` from `self`.

        Args:
            other: Right-hand integer or symbolic operand.

        Returns:
            Concrete `int` if constant, else `SymbolicDim`.
        """
        other_node = (
            other.node if isinstance(other, SymbolicDim) else SymNode.to_node(other)
        )
        res = (self.node - other_node).simplify()
        return res.eval({}) if res.is_constant else SymbolicDim(res)

    def __mul__(self, other: int) -> int:
        """Multiplies `self` by `other`.

        Args:
            other: Right-hand integer or symbolic factor.

        Returns:
            Concrete `int` if constant, else `SymbolicDim`.
        """
        other_node = (
            other.node if isinstance(other, SymbolicDim) else SymNode.to_node(other)
        )
        res = (self.node * other_node).simplify()
        return res.eval({}) if res.is_constant else SymbolicDim(res)

    def __rmul__(self, other: int) -> int:
        """Computes right-hand multiplication `other * self`.

        Args:
            other: Left-hand integer or symbolic factor.

        Returns:
            Concrete `int` if constant, else `SymbolicDim`.
        """
        return self.__mul__(other)

    def __floordiv__(self, other: int) -> int:
        """Computes floor division `self // other`.

        Args:
            other: Right-hand integer or symbolic divisor.

        Returns:
            Concrete `int` if constant, else `SymbolicDim`.
        """
        other_node = (
            other.node if isinstance(other, SymbolicDim) else SymNode.to_node(other)
        )
        res = (self.node // other_node).simplify()
        return res.eval({}) if res.is_constant else SymbolicDim(res)


def _to_compiler_shape(
    shape: Sequence[int | str | SymInt | SymNode],
) -> tuple[int | str, ...]:
    """Converts a `zero_torch` shape sequence (potentially containing `SymbolicDim`) to compiler `int | str` dims.

    Args:
        shape: Sequence of concrete `int` or symbolic dimension values.

    Returns:
        Tuple of pure `int` or symbolic `str` dimensions expected by `ml_switcheroo_compiler`.
    """
    out: list[int | str] = []
    for dim in shape:
        if isinstance(dim, SymbolicDim):
            out.append(dim.expr)
        elif isinstance(dim, (SymInt, SymNode)):
            out.append(dim.eval({}) if dim.is_constant else str(dim))
        elif isinstance(dim, str):
            out.append(int(dim) if dim.lstrip("-").isdigit() else dim)
        else:
            out.append(int(dim))
    return tuple(out)


def _coerce_view_dim(val: int | str | SymInt | SymNode) -> int:
    """Coerces a single dimension token into a concrete `int` or `SymbolicDim`.

    Args:
        val: Raw dimension token.

    Returns:
        Concrete `int` or `SymbolicDim`.
    """
    if isinstance(val, SymbolicDim):
        return val
    if isinstance(val, (SymInt, SymNode)):
        return val.eval({}) if val.is_constant else SymbolicDim(val)
    if isinstance(val, str):
        return int(val) if val.lstrip("-").isdigit() else SymbolicDim(val)
    return int(val)


def _resolve_reshape_dims(
    orig_shape: tuple[int, ...],
    shape_args: tuple[ShapeLike, ...],
) -> tuple[int, ...]:
    """Normalizes target shape arguments and resolves at most one `-1` inferred dimension.

    Supports symbolic dimensions (`SymbolicDim`) by cancelling shared symbolic factors.

    Args:
        orig_shape: Current shape tuple of the tensor.
        shape_args: Positional shape arguments passed to `view` or `reshape`.

    Returns:
        Resolved shape tuple (preserving `SymbolicDim` entries).
    """
    if len(shape_args) == 1 and isinstance(shape_args[0], (list, tuple)):
        raw_dims: list[int] = [_coerce_view_dim(s) for s in shape_args[0]]
    else:
        raw_dims = [_coerce_view_dim(s) for s in shape_args if isinstance(s, int)]

    clean_shape = list(raw_dims)
    neg_positions = [
        idx
        for idx, dim in enumerate(clean_shape)
        if not isinstance(dim, SymbolicDim) and int(dim) == -1
    ]
    if neg_positions:
        neg_idx = neg_positions[0]
        orig_sym: list[str] = [d.expr for d in orig_shape if isinstance(d, SymbolicDim)]
        orig_concrete = functools.reduce(
            operator.mul,
            [int(d) for d in orig_shape if not isinstance(d, SymbolicDim)],
            1,
        )
        known_sym: list[str] = []
        known_concrete = 1
        for i, s in enumerate(clean_shape):
            if i == neg_idx:
                continue
            if isinstance(s, SymbolicDim):
                known_sym.append(s.expr)
            else:
                known_concrete *= int(s)
        rem_sym = list(orig_sym)
        for ks in known_sym:
            if ks in rem_sym:
                rem_sym.remove(ks)
        inferred_concrete = orig_concrete // max(1, known_concrete)
        if not rem_sym:
            clean_shape[neg_idx] = inferred_concrete
        else:
            acc: int = SymbolicDim(rem_sym[0])
            for extra_sym in rem_sym[1:]:
                acc = acc * SymbolicDim(extra_sym)
            clean_shape[neg_idx] = (
                acc if inferred_concrete == 1 else acc * inferred_concrete
            )
    return tuple(clean_shape)


def _broadcast_symbolic_shapes(
    *shapes: Sequence[int | str | SymInt | SymNode],
) -> tuple[int | str, ...]:
    """Computes NumPy/ONNX broadcasted shape preserving symbolic dimensions (`SymbolicDim` / `str`).

    Args:
        *shapes: Zero or more shape sequences to broadcast right-to-left.

    Returns:
        Broadcasted shape tuple of concrete `int` and symbolic `str` dimensions.
    """
    norm_shapes = [_to_compiler_shape(s) for s in shapes]
    if not norm_shapes:
        return ()
    max_rank = max(len(s) for s in norm_shapes)
    result: list[int | str] = []
    for offset in range(1, max_rank + 1):
        chosen: int | str = 1
        for sh in norm_shapes:
            if offset <= len(sh):
                dim = sh[-offset]
                if isinstance(dim, str) or (isinstance(chosen, int) and dim != 1):
                    chosen = dim
        result.append(chosen)
    result.reverse()
    return tuple(result)


def _movedim_perm(
    ndim: int,
    source: int | Sequence[int],
    destination: int | Sequence[int],
) -> tuple[int, ...]:
    """Computes the axis permutation tuple for `movedim(input, source, destination)`.

    Args:
        ndim: Number of dimensions of the input tensor.
        source: Original positions of the dimensions to move.
        destination: Destination positions for each of the original dimensions.

    Returns:
        Permutation tuple of length `ndim`.
    """
    src_list = [source] if isinstance(source, int) else list(source)
    dst_list = [destination] if isinstance(destination, int) else list(destination)
    norm_src = [s if s >= 0 else ndim + s for s in src_list]
    norm_dst = [d if d >= 0 else ndim + d for d in dst_list]
    order = [i for i in range(ndim) if i not in norm_src]
    for dst_ax, src_ax in sorted(zip(norm_dst, norm_src)):
        order.insert(dst_ax, src_ax)
    return tuple(order)
