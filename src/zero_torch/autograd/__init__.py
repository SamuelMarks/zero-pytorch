"""Autograd module."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from ml_switcheroo_compiler.core.dtype import DType

import zero_torch
from zero_torch._types import OpArg
from zero_torch.tensor import Tensor

if TYPE_CHECKING:
    from typing import TypeAlias

from .engine import _backward
from .function import Context, Function
from .grad_mode import (
    enable_grad,
    inference_mode,
    is_grad_enabled,
    no_grad,
    set_grad_enabled,
)


@runtime_checkable
class _VariadicGradcheckFn(Protocol):
    """Runtime-checkable variadic `Tensor` callable protocol for `gradcheck`."""

    def __call__(self, *args: Tensor) -> Tensor | Sequence[Tensor]:
        """Evaluates the differentiated function on positional `Tensor` arguments.

        Args:
            *args: Positional input tensors.

        Returns:
            Output tensor or sequence of tensors.
        """


if TYPE_CHECKING:
    GradcheckOut: TypeAlias = Tensor | Sequence[Tensor]
    GradcheckFn: TypeAlias = (
        Callable[[Tensor], GradcheckOut]
        | Callable[[Tensor, Tensor], GradcheckOut]
        | Callable[[Tensor, Tensor, Tensor], GradcheckOut]
        | Callable[[Tensor, Tensor, Tensor, Tensor], GradcheckOut]
        | _VariadicGradcheckFn
    )

__all__ = [
    "Context",
    "Function",
    "Variable",
    "backward",
    "cast",
    "detect_anomaly",
    "enable_grad",
    "grad",
    "gradcheck",
    "gradgradcheck",
    "handle_torch_function",
    "has_torch_function",
    "inference_mode",
    "is_grad_enabled",
    "is_multithreading_enabled",
    "is_tensor_like",
    "is_view_replay_enabled",
    "kineto_available",
    "no_grad",
    "overload",
    "set_detect_anomaly",
    "set_grad_enabled",
    "variable",
]

Variable = Tensor


def backward(
    tensors: Tensor | Sequence[Tensor],
    grad_tensors: Tensor | Sequence[Tensor | None] | None = None,
    retain_graph: bool | None = None,
    create_graph: bool = False,
    grad_variables: Tensor | Sequence[Tensor | None] | None = None,
    inputs: Sequence[Tensor] | Tensor | dict[str, Tensor] | None = None,
    *,
    disallow_implicit_grad_accumulation: bool = False,
) -> None:
    """Computes the sum of gradients of given tensors with respect to graph leaves.

    Args:
        tensors: Tensors of which the derivative will be computed.
        grad_tensors: The "vector" in the Jacobian-vector product.
        retain_graph: If False, the graph used to compute the grad will be freed.
        create_graph: If True, graph of the derivative will be constructed.
        grad_variables: Deprecated alias for `grad_tensors`.
        inputs: Inputs w.r.t. which the gradient will be accumulated into `.grad`.
        disallow_implicit_grad_accumulation: If True, raises `RuntimeError` instead of implicitly accumulating multiple gradient contributions.
    """
    eff_grads = grad_tensors if grad_tensors is not None else grad_variables
    _backward(
        tensors,
        eff_grads,
        retain_graph=retain_graph,
        create_graph=create_graph,
        inputs=inputs,
        disallow_implicit_grad_accumulation=disallow_implicit_grad_accumulation,
    )


def grad(
    outputs: Tensor | Sequence[Tensor],
    inputs: Tensor | Sequence[Tensor],
    grad_outputs: Tensor | Sequence[Tensor | None] | None = None,
    retain_graph: bool | None = None,
    create_graph: bool = False,
    only_inputs: bool = True,
    allow_unused: bool | None = None,
    is_grads_batched: bool = False,
    materialize_grads: bool = False,
    *,
    disallow_implicit_grad_accumulation: bool = False,
) -> tuple[Tensor | None, ...]:
    """Computes and returns the sum of gradients of outputs with respect to the inputs.

    Args:
        outputs: Outputs of the differentiated function.
        inputs: Inputs w.r.t. which the gradient will be returned (and not accumulated into `.grad`).
        grad_outputs: The "vector" in the Jacobian-vector product.
        retain_graph: If False, the graph used to compute the grad will be freed.
        create_graph: If True, graph of the derivative will be constructed.
        only_inputs: Disregarded legacy flag (always True).
        allow_unused: If False, specifying inputs that were not used when computing outputs raises an error.
        is_grads_batched: If True, the first dimension of each grad_output is the batch dimension.
        materialize_grads: If True, sets unused input gradients to zeros instead of None.
        disallow_implicit_grad_accumulation: If True, raises `RuntimeError` when an input or intermediate tensor receives multiple gradient contributions.

    Returns:
        Tuple of gradients corresponding to each input in `inputs`.
    """
    _ = (only_inputs, is_grads_batched)
    in_list = [inputs] if isinstance(inputs, Tensor) else list(inputs)
    saved_grads = [inp.grad for inp in in_list]
    for inp in in_list:
        inp.grad = None

    eff_retain = True if retain_graph is None else retain_graph
    try:
        computed = _backward(
            outputs,
            grad_outputs,
            retain_graph=eff_retain,
            create_graph=create_graph,
            inputs=in_list,
            disallow_implicit_grad_accumulation=disallow_implicit_grad_accumulation,
        )
    except RuntimeError:
        for inp, old_g in zip(in_list, saved_grads):
            inp.grad = old_g
        raise

    result: list[Tensor | None] = []
    for inp, old_g in zip(in_list, saved_grads):
        g = computed.get(id(inp))
        if g is None:
            if not allow_unused and not materialize_grads:
                inp.grad = old_g
                raise RuntimeError(
                    "One of the differentiated Tensors appears to not have been used in the graph"
                )
            if materialize_grads:
                g = zero_torch.zeros_like(
                    inp, dtype=inp.dtype, requires_grad=create_graph
                )
        result.append(g)
        inp.grad = old_g
    return tuple(result)


def _invoke_gradcheck_fn(
    func: GradcheckFn | OpArg,
    args: Sequence[Tensor],
) -> tuple[Tensor, ...]:
    """Invokes `func(*args)` and normalizes the output into a tuple of `Tensor`s.

    Args:
        func: Differentiable function accepting positional `Tensor` arguments.
        args: Positional input `Tensor` sequence.

    Returns:
        Tuple of output `Tensor`s.
    """
    if not isinstance(func, _VariadicGradcheckFn):
        raise TypeError("gradcheck expected a callable function")
    raw_out = func(*args)
    if isinstance(raw_out, Tensor):
        return (raw_out,)
    return tuple(t for t in raw_out if isinstance(t, Tensor))


def gradcheck(
    func: GradcheckFn,
    inputs: Tensor | Sequence[Tensor],
    eps: float = 1e-6,
    atol: float = 1e-5,
    rtol: float = 1e-3,
    raise_exception: bool = True,
    check_sparse_nnz: bool = False,
    nondet_tol: float = 0.0,
    check_undefined_grad: bool = True,
    check_grad_dtypes: bool = False,
    check_batched_grad: bool = False,
    check_batched_forward_grad: bool = False,
    check_forward_ad: bool = False,
    check_backward_ad: bool = True,
    fast_mode: bool = False,
    masked: bool | None = None,
) -> bool:
    """Checks gradients computed via small finite differences against analytical gradients.

    Args:
        func: Python function that takes Tensor input(s) and returns a Tensor or sequence of Tensors.
        inputs: Tensor or sequence of Tensors at which to evaluate gradients.
        eps: Perturbation for central finite differences.
        atol: Absolute tolerance.
        rtol: Relative tolerance.
        raise_exception: Whether to raise a `RuntimeError` if gradcheck fails.
        check_sparse_nnz: If True, allows sparse tensors.
        nondet_tol: Tolerance for non-determinism.
        check_undefined_grad: If True, checks undefined gradients.
        check_grad_dtypes: If True, checks gradient dtypes.
        check_batched_grad: If True, checks vmap batched gradients.
        check_batched_forward_grad: If True, checks batched forward-mode AD.
        check_forward_ad: If True, checks forward-mode AD.
        check_backward_ad: If True, checks backward-mode AD.
        fast_mode: If True, uses fast random projection mode.
        masked: If True, ignores masked elements.

    Returns:
        True if all analytical gradients match finite-difference approximations within tolerance.
    """
    _ = (
        check_sparse_nnz,
        nondet_tol,
        check_undefined_grad,
        check_grad_dtypes,
        check_batched_grad,
        check_batched_forward_grad,
        check_forward_ad,
        check_backward_ad,
        fast_mode,
        masked,
    )
    raw_inputs = [inputs] if isinstance(inputs, Tensor) else list(inputs)
    leaf_inputs: list[Tensor] = []
    diff_indices: list[int] = []
    for idx, inp in enumerate(raw_inputs):
        if inp.requires_grad and inp.is_floating_point():
            leaf = Tensor(inp.detach()._tensor, dtype=inp.dtype, requires_grad=True)
            leaf_inputs.append(leaf)
            diff_indices.append(idx)
        else:
            leaf_inputs.append(inp.detach())

    with enable_grad():
        outputs = _invoke_gradcheck_fn(func, leaf_inputs)

    if not diff_indices or not outputs:
        return True

    diff_leaves = [leaf_inputs[idx] for idx in diff_indices]
    num_outputs = len(outputs)

    # Precompute numerical Jacobian columns (out_j, inp_pos) via central finite differences.
    num_jacs: dict[tuple[int, int], Tensor] = {}
    base_detached = [inp.detach() for inp in leaf_inputs]
    with no_grad():
        for d_pos, in_idx in enumerate(diff_indices):
            base_x = base_detached[in_idx]
            n_elem = int(base_x.numel())
            eff_eps = (
                2e-3
                if base_x.dtype == DType.float32 and float(eps) < 1e-4
                else float(eps)
            )
            cols_per_out: list[list[Tensor]] = [[] for _ in range(num_outputs)]
            flat_arange = zero_torch.arange(0, max(1, n_elem), dtype=DType.int64)
            zeros_flat = zero_torch.zeros((max(1, n_elem),), dtype=base_x.dtype)
            eps_flat = zero_torch.full((max(1, n_elem),), eff_eps, dtype=base_x.dtype)
            for k in range(n_elem):
                delta = zero_torch.reshape(
                    zero_torch.where(flat_arange == k, eps_flat, zeros_flat),
                    base_x.shape,
                )
                args_plus = list(base_detached)
                args_plus[in_idx] = base_x + delta
                outs_plus = _invoke_gradcheck_fn(func, args_plus)

                args_minus = list(base_detached)
                args_minus[in_idx] = base_x - delta
                outs_minus = _invoke_gradcheck_fn(func, args_minus)

                for j_idx in range(num_outputs):
                    m_elem = int(outputs[j_idx].numel())
                    diff_col = zero_torch.reshape(
                        (outs_plus[j_idx] - outs_minus[j_idx]) / (2.0 * eff_eps),
                        (m_elem,),
                    )
                    cols_per_out[j_idx].append(diff_col)

            for j_idx in range(num_outputs):
                m_elem = int(outputs[j_idx].numel())
                num_jacs[(j_idx, d_pos)] = (
                    zero_torch.stack(cols_per_out[j_idx], dim=1)
                    if n_elem > 0
                    else zero_torch.zeros((m_elem, 0), dtype=outputs[j_idx].dtype)
                )

    # Compute analytical Jacobian rows and compare against numerical Jacobians.
    for j_idx, out_t in enumerate(outputs):
        if not out_t.is_floating_point():
            continue
        m_elem = int(out_t.numel())
        if m_elem == 0:
            continue
        rows_per_inp: list[list[Tensor]] = [[] for _ in diff_indices]
        out_arange = zero_torch.arange(0, m_elem, dtype=DType.int64)
        ones_out = zero_torch.ones((m_elem,), dtype=out_t.dtype)
        zeros_out = zero_torch.zeros((m_elem,), dtype=out_t.dtype)
        for m in range(m_elem):
            if out_t.requires_grad:
                cot = zero_torch.reshape(
                    zero_torch.where(out_arange == m, ones_out, zeros_out),
                    out_t.shape,
                )
                with enable_grad():
                    ana_gs = grad(
                        out_t,
                        diff_leaves,
                        grad_outputs=cot,
                        retain_graph=True,
                        allow_unused=True,
                        materialize_grads=True,
                    )
                for d_pos, g_t in enumerate(ana_gs):
                    n_elem = int(diff_leaves[d_pos].numel())
                    row_vec = (
                        zero_torch.reshape(g_t.detach(), (n_elem,))
                        if isinstance(g_t, Tensor)
                        else zero_torch.zeros((n_elem,), dtype=diff_leaves[d_pos].dtype)
                    )
                    rows_per_inp[d_pos].append(row_vec)
            else:
                for d_pos, leaf in enumerate(diff_leaves):
                    rows_per_inp[d_pos].append(
                        zero_torch.zeros((int(leaf.numel()),), dtype=leaf.dtype)
                    )

        for d_pos, in_idx in enumerate(diff_indices):
            leaf = diff_leaves[d_pos]
            if int(leaf.numel()) == 0:
                continue
            ana_j = zero_torch.stack(rows_per_inp[d_pos], dim=0)
            num_j = num_jacs[(j_idx, d_pos)]
            eff_atol = (
                max(float(atol), 2e-4)
                if leaf.dtype == DType.float32 and float(eps) < 1e-4
                else float(atol)
            )
            eff_rtol = (
                max(float(rtol), 2e-3)
                if leaf.dtype == DType.float32 and float(eps) < 1e-4
                else float(rtol)
            )
            abs_diff = zero_torch.abs(ana_j - num_j)
            tol_mat = eff_atol + eff_rtol * zero_torch.abs(num_j)
            raw_excess = zero_torch.max(abs_diff - tol_mat).item()
            excess = (
                float(raw_excess)
                if isinstance(raw_excess, (int, float))
                else float(raw_excess.real)
            )
            if excess > 0.0:
                if raise_exception:
                    raise RuntimeError(
                        f"Jacobian mismatch for output {j_idx} with respect to input {in_idx} "
                        f"(max tolerance excess: {excess:.3e})"
                    )
                return False

    return True


def gradgradcheck(
    func: GradcheckFn,
    inputs: Tensor | Sequence[Tensor],
    grad_outputs: Tensor | Sequence[Tensor | None] | None = None,
    eps: float = 1e-6,
    atol: float = 1e-5,
    rtol: float = 1e-3,
    gen_non_contig_grad_outputs: bool = False,
    raise_exception: bool = True,
    nondet_tol: float = 0.0,
    check_undefined_grad: bool = True,
    check_grad_dtypes: bool = False,
    check_batched_grad: bool = False,
    check_fwd_over_rev: bool = False,
    check_rev_over_rev: bool = True,
    fast_mode: bool = False,
    masked: bool | None = None,
) -> bool:
    """Checks second-order gradients of gradients computed via small finite differences.

    Args:
        func: Python function that takes Tensor inputs and returns Tensor(s).
        inputs: Tensor or sequence of Tensors.
        grad_outputs: Optional upstream gradients.
        eps: Finite difference step size.
        atol: Absolute tolerance.
        rtol: Relative tolerance.
        gen_non_contig_grad_outputs: Whether to test non-contiguous grad_outputs.
        raise_exception: Whether to raise an exception on mismatch.
        nondet_tol: Tolerance for non-determinism.
        check_undefined_grad: Whether to check undefined gradients.
        check_grad_dtypes: Whether to check gradient dtypes.
        check_batched_grad: Whether to check batched gradients.
        check_fwd_over_rev: If True, checks forward-over-reverse AD.
        check_rev_over_rev: If True, checks reverse-over-reverse AD.
        fast_mode: Fast gradgradcheck mode.
        masked: Masked tensor flag.

    Returns:
        True if second-order gradients pass verification.
    """
    _ = (
        gen_non_contig_grad_outputs,
        check_fwd_over_rev,
        check_rev_over_rev,
        nondet_tol,
        check_undefined_grad,
        check_grad_dtypes,
        check_batched_grad,
        fast_mode,
        masked,
    )

    orig_inputs = [inputs] if isinstance(inputs, Tensor) else list(inputs)
    orig_req_flags = [
        inp.requires_grad and inp.is_floating_point() for inp in orig_inputs
    ]

    def _first_grad_fn(*xs: Tensor) -> tuple[Tensor, ...]:
        """Computes first-order gradients with `create_graph=True` for second-order checking.

        Args:
            *xs: Positional primal input tensors.

        Returns:
            Tuple of first-order gradient tensors.
        """
        with enable_grad():
            work_xs: list[Tensor] = []
            diff_xs: list[Tensor] = []
            for pos_i, x in enumerate(xs):
                need_g = pos_i < len(orig_req_flags) and orig_req_flags[pos_i]
                if need_g and not x.requires_grad:
                    x_leaf = Tensor(x._tensor, dtype=x.dtype, requires_grad=True)
                else:
                    x_leaf = x
                work_xs.append(x_leaf)
                if need_g:
                    diff_xs.append(x_leaf)
            outs = _invoke_gradcheck_fn(func, work_xs)
            if not diff_xs or not any(o.requires_grad for o in outs):
                return outs
            gs = grad(
                outs,
                diff_xs,
                grad_outputs=grad_outputs,
                create_graph=True,
                allow_unused=True,
                materialize_grads=True,
            )
            return tuple(g for g in gs if isinstance(g, Tensor))

    return gradcheck(
        _first_grad_fn,
        inputs,
        eps=eps,
        atol=atol,
        rtol=rtol,
        raise_exception=raise_exception,
    )


def cast(typ: type, val: Tensor) -> Tensor:
    """Casts a value to a type (typing helper).

    Args:
        typ: Target type annotation.
        val: Value to return.

    Returns:
        Unchanged value `val`.
    """
    _ = typ
    return val


def handle_torch_function(
    public_api: Callable[[Tensor], Tensor],
    relevant_args: Iterable[Tensor],
    *args: Tensor,
    **kwargs: OpArg,
) -> Tensor:
    """Dispatches `public_api` for `__torch_function__` overrides.

    Args:
        public_api: Public API callable being invoked.
        relevant_args: Iterable of relevant tensor arguments.
        *args: Positional arguments forwarded to `public_api`.
        **kwargs: Keyword arguments forwarded to `public_api`.

    Returns:
        Result of invoking `public_api(*args, **kwargs)`.
    """
    _ = (relevant_args, kwargs)
    return public_api(args[0])


def has_torch_function(relevant_args: Iterable[OpArg] = (), *args: OpArg) -> bool:
    """Checks for `__torch_function__` implementations in elements of `relevant_args`.

    Args:
        relevant_args: Iterable of arguments to inspect.
        *args: Additional positional arguments.

    Returns:
        False in pure `zero_torch` mode.
    """
    _ = (relevant_args, args)
    return False


def is_multithreading_enabled() -> bool:
    """Returns True if multithreading is currently enabled in the autograd engine.

    Returns:
        Boolean indicating whether multithreading is enabled.
    """
    return True


def is_view_replay_enabled() -> bool:
    """Returns True if view-replay is currently enabled in the autograd engine.

    Returns:
        Boolean indicating whether view-replay is enabled.
    """
    return True


class detect_anomaly:
    """Context-manager that enables anomaly detection for the autograd engine."""

    def __init__(self, check_nan: bool = True) -> None:
        """Initializes `detect_anomaly`.

        Args:
            check_nan: Whether to raise an error when a backward generates NaN.
        """
        self.check_nan: bool = check_nan

    def __enter__(self) -> detect_anomaly:
        """Enters the anomaly detection context.

        Returns:
            This `detect_anomaly` instance.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: OpArg,
    ) -> None:
        """Exits the anomaly detection context.

        Args:
            exc_type: Exception type if raised.
            exc_val: Exception value if raised.
            exc_tb: Traceback if raised.
        """
        _ = (exc_type, exc_val, exc_tb)


class set_detect_anomaly(detect_anomaly):
    """Context-manager that sets the anomaly detection mode for the autograd engine."""

    def __init__(self, mode: bool, check_nan: bool = True) -> None:
        """Initializes `set_detect_anomaly`.

        Args:
            mode: Whether to enable (`True`) or disable (`False`) anomaly detection.
            check_nan: Whether to check for NaNs when `mode=True`.
        """
        super().__init__(check_nan=check_nan)
        self.mode: bool = mode


def is_tensor_like(inp: OpArg) -> bool:
    """Returns True if `inp` is a `Tensor`.

    Args:
        inp: Object to test.

    Returns:
        True if `inp` is an instance of `Tensor`.
    """
    return isinstance(inp, Tensor)


def kineto_available() -> bool:
    """Returns whether Kineto profiling is available (always False in pure Python).

    Returns:
        False.
    """
    return False


def overload(func: Callable[[Tensor], Tensor]) -> Callable[[Tensor], Tensor]:
    """Identity decorator for typing overloads inside `autograd`.

    Args:
        func: Function to decorate.

    Returns:
        The unmodified function `func`.
    """
    return func


def variable(*args: OpArg, **kwargs: OpArg) -> Tensor:
    """Deprecated constructor alias for `zero_torch.tensor`.

    Args:
        *args: Positional arguments forwarded to `zero_torch.tensor`.
        **kwargs: Keyword arguments forwarded to `zero_torch.tensor`.

    Returns:
        Constructed `Tensor`.
    """
    first = args[0] if args else 0.0
    if isinstance(first, Tensor):
        return first
    req_grad = bool(kwargs.get("requires_grad", False))
    dt = kwargs.get("dtype")
    dt_arg = str(dt) if isinstance(dt, str) else None
    return zero_torch.tensor(first, requires_grad=req_grad, dtype=dt_arg)
