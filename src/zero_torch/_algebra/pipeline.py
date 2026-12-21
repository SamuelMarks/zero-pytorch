"""Cumulative ProvenGraph pipeline, FrozenLogicalGraph lowering, and autograd cotangent Monoid."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Protocol, overload, runtime_checkable

from ml_switcheroo_compiler import ops as _compiler_ops
from ml_switcheroo_compiler.backends.registry import get_active_backend
from ml_switcheroo_compiler.contracts import trace_functionalized_module_to_proven_graph
from ml_switcheroo_compiler.core.config import EagerMode
from ml_switcheroo_compiler.core.shape import OpValue
from ml_switcheroo_compiler.core.tensor import Tensor as SwitcherooTensor
from ml_switcheroo_compiler.interpreter.environment import (
    InterpreterValue,
    as_eval_value,
)
from ml_switcheroo_compiler.interpreter.evaluator import evaluate_graph
from ml_switcheroo_compiler.interpreter.op_handlers import (
    InterpreterBackend,
    _invoke_backend_array,
    _invoke_backend_asarray,
    _invoke_backend_execute_op,
)
from ml_switcheroo_compiler.ops.configs import ConvConfig, WindowConfig
from ml_switcheroo_compiler.ops.reductions.api_utils import _reduce_window_eager
from ml_switcheroo_compiler.transforms.pass_manager import PassManager
from ml_switcheroo_compiler.transforms.passes import (
    common_subexpression_elimination_pass,
    constant_folding_pass,
    dead_code_elimination_pass,
)
from ml_switcheroo_ir import (
    ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE,
    FROZEN_LOGICAL_GRAPH_EQ,
    FROZEN_LOGICAL_GRAPH_HASH,
    FrozenLogicalGraph,
    LogicalGraph,
    ProvenGraph,
    freeze_graph,
    prove_acyclic_sorted,
    upgrade_to_schema_valid,
    upgrade_to_sharding_valid,
)
from ml_switcheroo_types import (
    AcyclicAndSchemaPhase,
    AcyclicSchemaShardingPhase,
    AcyclicSortedPhase,
    AttributeValue,
    Err,
    FullyVerifiedPhase,
    GraphCycleDiagnosticError,
    Invalid,
    LogicalMesh,
    Monoid,
    NodeId,
    Ok,
    PartitionSpec,
    Result,
    SchemaValidationBatchError,
    Semigroup,
    ShardingValidationBatchError,
    TensorSpec,
)
from ml_switcheroo_types import (
    DType as IRDType,
)

from zero_torch._algebra.dialect import ZERO_TORCH_DIALECT_CONTRACT
from zero_torch._algebra.errors import (
    CompilerUpstreamDomainFault,
    IrUpstreamDomainFault,
    ZeroTorchDomainError,
    to_torch_exception,
)
from zero_torch._types import OpArg
from zero_torch.nn.module import Module
from zero_torch.tensor import Tensor

if TYPE_CHECKING:
    from typing import TypeAlias


def _combine_tensor_cotangents(
    lhs: Tensor | None,
    rhs: Tensor | None,
) -> Tensor | None:
    """Associatively combine two optional reverse-mode gradient cotangents (`None` = zero tangent).

    Args:
        lhs: Existing accumulated gradient tensor or `None`.
        rhs: Incoming gradient tensor contribution or `None`.

    Returns:
        Accumulated gradient `Tensor` or `None` when both operands are `None`.
    """
    if lhs is None:
        return rhs
    if rhs is None:
        return lhs
    return lhs + rhs


TENSOR_COTANGENT_SEMIGROUP: Semigroup[Tensor | None] = Semigroup(
    combine=_combine_tensor_cotangents
)
TENSOR_COTANGENT_MONOID: Monoid[Tensor | None] = Monoid(
    empty=lambda: None,
    semigroup=TENSOR_COTANGENT_SEMIGROUP,
)


def accumulate_nonnull_cotangent(
    existing: Tensor | None,
    incoming: Tensor,
) -> Tensor:
    """Combine an optional accumulated cotangent with a non-null incoming cotangent via `TENSOR_COTANGENT_MONOID`.

    Args:
        existing: Previously accumulated gradient tensor or `None`.
        incoming: Non-null incoming gradient tensor.

    Returns:
        Combined non-null gradient `Tensor`.
    """
    return incoming if existing is None else existing + incoming


def prove_torch_graph_acyclic(
    graph: LogicalGraph,
) -> Result[ZeroTorchDomainError, ProvenGraph[AcyclicSortedPhase]]:
    """Prove that `graph` is a topologically sorted DAG, minting `ProvenGraph[AcyclicSortedPhase]`.

    Args:
        graph: Candidate traced `LogicalGraph`.

    Returns:
        `Ok(ProvenGraph[AcyclicSortedPhase])` or `Err(IrUpstreamDomainFault)`.
    """
    acyclic_res = prove_acyclic_sorted(graph)
    if isinstance(acyclic_res, Err):
        cycle_nodes = tuple(NodeId(nid) for nid in graph.nodes)
        return Err(
            IrUpstreamDomainFault(
                GraphCycleDiagnosticError(
                    cycle_nodes=cycle_nodes,
                    message=str(acyclic_res.error),
                )
            )
        )
    return Ok(acyclic_res.value)


def optimize_proven_torch_graph(
    proven: ProvenGraph[AcyclicSortedPhase],
) -> ProvenGraph[AcyclicSortedPhase]:
    """Apply `ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE` (shape/constant prop + CSE + DCE) to `proven`.

    Args:
        proven: Acyclic topologically sorted graph proof witness.

    Returns:
        Optimized `ProvenGraph[AcyclicSortedPhase]`.
    """
    return ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE.apply_acyclic(proven)


def upgrade_torch_graph_schema(
    proven: ProvenGraph[AcyclicSortedPhase],
) -> Result[ZeroTorchDomainError, ProvenGraph[AcyclicAndSchemaPhase]]:
    """Upgrade `ProvenGraph[AcyclicSortedPhase]` to cumulative `ProvenGraph[AcyclicAndSchemaPhase]`.

    Args:
        proven: Acyclic topologically sorted graph proof witness.

    Returns:
        `Ok(ProvenGraph[AcyclicAndSchemaPhase])` or `Err(IrUpstreamDomainFault)`.
    """
    schema_val = upgrade_to_schema_valid(proven)
    if isinstance(schema_val, Invalid):
        return Err(
            IrUpstreamDomainFault(
                SchemaValidationBatchError(diagnostics=schema_val.errors)
            )
        )
    return Ok(schema_val.value)


def upgrade_torch_graph_sharding(
    proven: ProvenGraph[AcyclicAndSchemaPhase],
) -> Result[ZeroTorchDomainError, ProvenGraph[AcyclicSchemaShardingPhase]]:
    """Upgrade `ProvenGraph[AcyclicAndSchemaPhase]` to cumulative `ProvenGraph[AcyclicSchemaShardingPhase]`.

    Args:
        proven: Acyclic and schema-valid graph proof witness.

    Returns:
        `Ok(ProvenGraph[AcyclicSchemaShardingPhase])` or `Err(IrUpstreamDomainFault)`.
    """
    sharding_val = upgrade_to_sharding_valid(proven)
    if isinstance(sharding_val, Invalid):
        return Err(
            IrUpstreamDomainFault(
                ShardingValidationBatchError(diagnostics=sharding_val.errors)
            )
        )
    return Ok(sharding_val.value)


def compile_verified_torch_graph(
    graph: LogicalGraph,
) -> Result[ZeroTorchDomainError, ProvenGraph[AcyclicSchemaShardingPhase]]:
    """Execute acyclic proof, canonical optimization, schema verification, and sharding verification.

    Args:
        graph: Candidate `LogicalGraph` to verify and optimize.

    Returns:
        `Ok(ProvenGraph[AcyclicSchemaShardingPhase])` or first `Err(ZeroTorchDomainError)`.
    """
    acyclic_res = prove_torch_graph_acyclic(graph)
    if isinstance(acyclic_res, Err):
        return acyclic_res
    optimized = optimize_proven_torch_graph(acyclic_res.value)
    schema_res = upgrade_torch_graph_schema(optimized)
    if isinstance(schema_res, Err):
        return schema_res
    return upgrade_torch_graph_sharding(schema_res.value)


def freeze_torch_graph(graph: LogicalGraph) -> FrozenLogicalGraph:
    """Freeze a mutable `LogicalGraph` into an immutable, hashable `FrozenLogicalGraph`.

    Args:
        graph: Mutable `LogicalGraph` instance.

    Returns:
        Immutable `FrozenLogicalGraph` supporting `FROZEN_LOGICAL_GRAPH_EQ` and `FROZEN_LOGICAL_GRAPH_HASH`.
    """
    return freeze_graph(graph)


def render_frozen_torch_ir(
    frozen: FrozenLogicalGraph,
    dialect: str = "aten",
) -> str:
    """Render a deterministic textual IR summary of an immutable `FrozenLogicalGraph`.

    Args:
        frozen: Immutable `FrozenLogicalGraph` to render.
        dialect: Target textual dialect prefix (defaults to `"aten"`).

    Returns:
        Deterministic multi-line textual IR string.
    """
    mod_name = frozen.name or "torch_compiled"
    lines: list[str] = [f"graph @{mod_name} attributes {{dialect = {dialect!r}}} {{"]
    for _node_id, node in frozen.nodes:
        in_list = ", ".join(f"%{inp}" for inp in node.inputs)
        shape_txt = (
            "x".join(str(d) for d in node.shape_metadata)
            if node.shape_metadata
            else "scalar"
        )
        lines.append(
            f"  %{node.id} = {dialect}.{node.op_type.lower()}({in_list}) : tensor<{shape_txt}>"
        )
    out_list = ", ".join(f"%{out_id}" for out_id in frozen.outputs)
    lines.append(f"  return {out_list}")
    lines.append("}")
    return "\n".join(lines)


def estimate_frozen_torch_cost(frozen: FrozenLogicalGraph) -> dict[str, float]:
    """Compute deterministic static FLOP and byte-traffic estimates from a `FrozenLogicalGraph`.

    Args:
        frozen: Immutable `FrozenLogicalGraph` to analyze.

    Returns:
        Dictionary containing `"flops"` and `"bytes_accessed"` estimates.
    """
    flops = 0.0
    bytes_accessed = 0.0
    for _node_id, node in frozen.nodes:
        shape_meta = node.shape_metadata if node.shape_metadata is not None else ()
        dims = tuple(int(d) for d in shape_meta if isinstance(d, int) and d > 0)
        elems = float(math.prod(dims)) if dims else 1.0
        if node.op_type != "Input":
            flops += elems
        bytes_accessed += elems * 4.0
    return {"flops": flops, "bytes_accessed": bytes_accessed}


@runtime_checkable
class VariadicTorchCallable(Protocol):
    """Runtime-checkable protocol for callables accepting positional `Tensor` arguments."""

    def __call__(self, *args: Tensor) -> Tensor | Sequence[Tensor]:
        """Invokes the callable on positional `Tensor` inputs.

        Args:
            *args: Positional input tensors.

        Returns:
            Output tensor or sequence of tensors.
        """


if TYPE_CHECKING:
    CompileCallableSpec: TypeAlias = (
        Callable[[Tensor], Tensor | Sequence[Tensor]]
        | Callable[[Tensor, Tensor], Tensor | Sequence[Tensor]]
        | Callable[[Tensor, Tensor, Tensor], Tensor | Sequence[Tensor]]
        | VariadicTorchCallable
    )


class _CallableModuleAdapter(Module):
    """Wraps a plain Python function as a stateless `zero_torch.nn.Module` for AoT tracing."""

    def __init__(self, fn: VariadicTorchCallable) -> None:
        """Initializes `_CallableModuleAdapter` around `fn`.

        Args:
            fn: Target pure tensor function.
        """
        super().__init__()
        self._fn: VariadicTorchCallable = fn

    def forward(self, *inputs: Tensor) -> Tensor | Sequence[Tensor]:
        """Forwards `inputs` through the wrapped Python callable.

        Args:
            *inputs: Positional input tensors.

        Returns:
            Result of `self._fn(*inputs)`.
        """
        return self._fn(*inputs)


def _parse_serialized_padding(
    raw_pad: AttributeValue,
) -> str | tuple[tuple[int, int], ...]:
    """Normalizes serialized IR `padding` attributes (`'VALID'`, `'SAME'`, or explicit 2-tuples).

    Args:
        raw_pad: Raw `padding` attribute from `ConvGeneralDilated` or `ReduceWindow`.

    Returns:
        Padding mode string or tuple of `(pad_low, pad_high)` integer pairs.
    """
    if isinstance(raw_pad, str):
        return raw_pad
    if isinstance(raw_pad, (list, tuple)):
        pairs = tuple(
            (int(p_item[0]), int(p_item[1]))
            for p_item in raw_pad
            if isinstance(p_item, (list, tuple))
            and len(p_item) == 2
            and isinstance(p_item[0], int)
            and isinstance(p_item[1], int)
        )
        if pairs:
            return pairs
    return "VALID"


class _OnnxEvalBackendAdapter:
    """Adapter normalizing canonical ONNX attributes (`Concat`, `Transpose`, `Reduce*`, `Reshape`) for eager `evaluate_graph`."""

    def __init__(self, inner: InterpreterBackend) -> None:
        """Initializes `_OnnxEvalBackendAdapter` around `inner`.

        Args:
            inner: Underlying active compiler backend.
        """
        self._inner: InterpreterBackend = inner

    def execute_op(
        self,
        op_name: str,
        *args: InterpreterValue,
        **kwargs: AttributeValue,
    ) -> OpValue:
        """Executes `op_name` on `self._inner` after adapting ONNX operator signatures.

        Args:
            op_name: Canonical ONNX or custom operation name.
            *args: Evaluated positional input values.
            **kwargs: Node attribute keyword arguments.

        Returns:
            Evaluated backend result.
        """
        if op_name == "Concat" and (
            len(args) != 1 or not isinstance(args[0], (list, tuple))
        ):
            return _invoke_backend_execute_op(
                self._inner, "Concatenate", list(args), **kwargs
            )
        if op_name == "Gather" and len(args) == 2:
            raw_ax = kwargs.get("axis", 0)
            ax_int = int(raw_ax) if isinstance(raw_ax, int) else 0
            return _invoke_backend_execute_op(
                self._inner, "Take", args[0], args[1], axis=ax_int
            )
        if (
            op_name == "ConvGeneralDilated"
            and len(args) >= 2
            and not (len(args) >= 3 and isinstance(args[2], ConvConfig))
        ):
            return self._execute_conv_general_dilated(args[0], args[1], kwargs)
        if op_name == "ReduceWindow" and len(args) >= 1:
            return self._execute_reduce_window(args[0], kwargs)
        if op_name == "Transpose" and "perm" in kwargs and "axes" not in kwargs:
            kw_t = dict(kwargs)
            kw_t["axes"] = kw_t.pop("perm")
            return _invoke_backend_execute_op(self._inner, "Transpose", *args, **kw_t)
        if op_name == "Reshape" and "shape" in kwargs:
            kw_r = dict(kwargs)
            kw_r["newshape"] = kw_r.pop("shape")
            return _invoke_backend_execute_op(self._inner, "Reshape", *args, **kw_r)
        reduce_map = {
            "ReduceMean": "Mean",
            "ReduceSum": "Sum",
            "ReduceMax": "Max",
            "ReduceMin": "Min",
            "ReduceProd": "Prod",
        }
        if op_name in reduce_map:
            kw_red: dict[str, AttributeValue] = {}
            raw_axes = kwargs.get("axes", kwargs.get("axis"))
            if isinstance(raw_axes, list):
                kw_red["axis"] = [int(a) for a in raw_axes if isinstance(a, int)]
            elif isinstance(raw_axes, int):
                kw_red["axis"] = raw_axes
            if "keepdims" in kwargs:
                kw_red["keepdims"] = bool(kwargs["keepdims"])
            if isinstance(kw_red.get("axis"), list) and isinstance(
                kw_red["axis"], list
            ):
                ax_tuple = tuple(int(a) for a in kw_red["axis"] if isinstance(a, int))
                return self._execute_tuple_axis_reduce(
                    reduce_map[op_name],
                    args,
                    ax_tuple,
                    bool(kw_red.get("keepdims", False)),
                )
            return _invoke_backend_execute_op(
                self._inner, reduce_map[op_name], *args, **kw_red
            )
        return _invoke_backend_execute_op(self._inner, op_name, *args, **kwargs)

    def _execute_conv_general_dilated(
        self,
        lhs: InterpreterValue,
        rhs: InterpreterValue,
        kwargs: dict[str, AttributeValue],
    ) -> OpValue:
        """Executes `ConvGeneralDilated` by reconstructing `ConvConfig` without duplicate `config` kwargs.

        Args:
            lhs: Input activation array.
            rhs: Convolution filter array.
            kwargs: Serialized `ConvGeneralDilated` node attributes.

        Returns:
            Convolved backend array.
        """
        raw_strides = kwargs.get("window_strides")
        strides = (
            tuple(int(s) for s in raw_strides if isinstance(s, int))
            if isinstance(raw_strides, (list, tuple))
            else (1,)
        )
        padding = _parse_serialized_padding(kwargs.get("padding"))
        raw_lhs_d = kwargs.get("lhs_dilation")
        lhs_dil = (
            tuple(int(d) for d in raw_lhs_d if isinstance(d, int))
            if isinstance(raw_lhs_d, (list, tuple))
            else None
        )
        raw_rhs_d = kwargs.get("rhs_dilation")
        rhs_dil = (
            tuple(int(d) for d in raw_rhs_d if isinstance(d, int))
            if isinstance(raw_rhs_d, (list, tuple))
            else None
        )
        raw_grp = kwargs.get("feature_group_count", 1)
        groups = int(raw_grp) if isinstance(raw_grp, int) else 1
        conv_res = _compiler_ops.conv_general_dilated(
            _compiler_ops.asarray(lhs),
            _compiler_ops.asarray(rhs),
            ConvConfig(
                window_strides=strides,
                padding=padding,
                lhs_dilation=lhs_dil,
                rhs_dilation=rhs_dil,
                dimension_numbers=None,
                feature_group_count=groups,
            ),
        )
        return conv_res.data if isinstance(conv_res, SwitcherooTensor) else conv_res

    def _execute_reduce_window(
        self,
        operand: InterpreterValue,
        kwargs: dict[str, AttributeValue],
    ) -> OpValue:
        """Executes `ReduceWindow` by reconstructing `WindowConfig` from serialized IR attributes.

        Args:
            operand: Input activation array.
            kwargs: Serialized `ReduceWindow` node attributes.

        Returns:
            Window-reduced backend array.
        """
        raw_dims = kwargs.get("window_dimensions")
        win_dims = (
            tuple(int(w) for w in raw_dims if isinstance(w, int))
            if isinstance(raw_dims, (list, tuple))
            else (1,)
        )
        raw_st = kwargs.get("window_strides")
        win_strides = (
            tuple(int(s) for s in raw_st if isinstance(s, int))
            if isinstance(raw_st, (list, tuple))
            else None
        )
        padding = _parse_serialized_padding(kwargs.get("padding"))
        raw_init = kwargs.get("init_value", 0.0)
        init_val = float(raw_init) if isinstance(raw_init, (int, float)) else 0.0
        comp = str(kwargs.get("computation", "max"))
        rw_res = _reduce_window_eager(
            _compiler_ops.asarray(operand),
            init_val,
            comp,
            WindowConfig(
                window_dimensions=win_dims,
                window_strides=win_strides,
                padding=padding,
            ),
        )
        return rw_res.data

    def _execute_tuple_axis_reduce(
        self,
        eager_op: str,
        args: tuple[InterpreterValue, ...],
        ax_tuple: tuple[int, ...],
        keepdims: bool,
    ) -> OpValue:
        """Executes multi-axis reduction when `axes` is a list of dimensions.

        Args:
            eager_op: Backend reduction name (`'Mean'`, `'Sum'`, `'Max'`, `'Min'`, `'Prod'`).
            args: Single-element tuple containing the input array.
            ax_tuple: Normalized reduction axis tuple.
            keepdims: Whether reduced dimensions are retained.

        Returns:
            Reduced backend array.
        """
        if len(ax_tuple) == 1:
            return _invoke_backend_execute_op(
                self._inner, eager_op, *args, axis=ax_tuple[0], keepdims=keepdims
            )
        cur: InterpreterValue = args[0]
        for ax in sorted(ax_tuple, reverse=True):
            cur = as_eval_value(
                _invoke_backend_execute_op(
                    self._inner, eager_op, cur, axis=ax, keepdims=keepdims
                )
            )
        return cur

    def asarray(self, data: InterpreterValue) -> OpValue:
        """Converts `data` to a backend array.

        Args:
            data: Input value.

        Returns:
            Backend array.
        """
        return _invoke_backend_asarray(self._inner, data)

    def array(self, data: AttributeValue) -> OpValue:
        """Allocates a backend array from `data`.

        Args:
            data: Constant scalar or nested sequence.

        Returns:
            Backend array.
        """
        return _invoke_backend_array(self._inner, data)


class CompiledTorchModule:
    """Ahead-of-Time traced, `PassManager`-optimized callable wrapper produced by `zero_torch.compile`."""

    def __init__(self, module: Module, graph_name: str = "CompiledTorchModule") -> None:
        """Initializes `CompiledTorchModule` wrapping `module`.

        Args:
            module: Target `zero_torch.nn.Module` to trace and compile on call.
            graph_name: Name assigned to the traced `LogicalGraph`.
        """
        self.module: Module = module
        self.graph_name: str = graph_name
        self.proven_graph: ProvenGraph[FullyVerifiedPhase] | None = None
        self.optimized_graph: ProvenGraph[AcyclicSortedPhase] | None = None
        self._cache: dict[
            tuple[tuple[tuple[int, ...], str], ...],
            tuple[ProvenGraph[FullyVerifiedPhase], ProvenGraph[AcyclicSortedPhase]],
        ] = {}

    def __call__(self, *args: Tensor) -> Tensor | tuple[Tensor, ...]:
        """Traces (on cache miss), optimizes via `PassManager`, and evaluates the compiled graph via `evaluate_graph`.

        Args:
            *args: Positional `zero_torch.Tensor` inputs.

        Returns:
            Compiled output `Tensor` or tuple of `Tensor`s.
        """
        sig_key = tuple(
            (tuple(int(d) for d in a.shape), str(a.dtype.value)) for a in args
        )
        cached = self._cache.get(sig_key)
        if cached is None:
            specs = [
                TensorSpec(
                    shape=tuple(int(d) for d in a.shape),
                    dtype=IRDType(str(a.dtype.value)),
                )
                for a in args
            ]
            proven_res = trace_functionalized_module_to_proven_graph(
                ZERO_TORCH_DIALECT_CONTRACT,
                self.module,
                specs,
                name=self.graph_name,
            )
            if isinstance(proven_res, Err):
                raise to_torch_exception(CompilerUpstreamDomainFault(proven_res.error))
            pm = PassManager()
            pm.add_pass(constant_folding_pass)
            pm.add_pass(common_subexpression_elimination_pass)
            pm.add_pass(dead_code_elimination_pass)
            opt_res = pm.run_proven(proven_res.value)
            opt_proven = opt_res.value if isinstance(opt_res, Ok) else proven_res.value
            self._cache[sig_key] = (proven_res.value, opt_proven)
            self.proven_graph = proven_res.value
            self.optimized_graph = opt_proven
        else:
            self.proven_graph, self.optimized_graph = cached
            opt_proven = cached[1]

        param_dict = {name: p._tensor for name, p in self.module.named_parameters()}
        buf_dict = {name: b._tensor for name, b in self.module.named_buffers()}
        inputs_map: dict[str, OpValue] = {}
        for idx, k in enumerate(sorted(param_dict.keys())):
            inputs_map[f"param_{idx}"] = param_dict[k].data
        for idx, k in enumerate(sorted(buf_dict.keys())):
            inputs_map[f"buffer_{idx}"] = buf_dict[k].data
        for idx, arg in enumerate(args):
            inputs_map[f"input_{idx}"] = arg._tensor.data

        with EagerMode():
            eval_outputs = evaluate_graph(
                opt_proven,
                inputs_map,
                backend=_OnnxEvalBackendAdapter(get_active_backend()),
            )
            out_tensors: list[Tensor] = []
            for out_id in opt_proven.graph.outputs:
                raw_val = eval_outputs[out_id]
                comp_t = (
                    raw_val
                    if isinstance(raw_val, SwitcherooTensor)
                    else _compiler_ops.asarray(raw_val)
                )
                out_tensors.append(Tensor(comp_t))

        if len(out_tensors) == 1:
            return out_tensors[0]
        return tuple(out_tensors)


@overload
def compile_torch_target(
    target: None = None,
    *,
    disable: bool = False,
    name: str | None = None,
) -> Callable[[Module | CompileCallableSpec | OpArg], CompiledTorchModule]:
    """Returns a compilation decorator when `target` is `None`.

    Args:
        target: `None` indicating decorator usage.
        disable: Unused bypass flag.
        name: Optional explicit graph name.

    Returns:
        Decorator wrapping a `Module` or callable into `CompiledTorchModule`.
    """


@overload
def compile_torch_target(
    target: Module | CompileCallableSpec | Tensor | str | int | float | bool,
    *,
    disable: bool = False,
    name: str | None = None,
) -> CompiledTorchModule | Module | CompileCallableSpec | OpArg:
    """Compiles a direct `Module` or callable target, or passes through `OpArg`.

    Args:
        target: Target `Module`, callable function, or passthrough value.
        disable: When `True`, returns `target` unmodified.
        name: Optional explicit graph name.

    Returns:
        `CompiledTorchModule` or unmodified `target`.
    """


@overload
def compile_torch_target(
    target: Module | CompileCallableSpec | OpArg = None,
    *,
    disable: bool = False,
    name: str | None = None,
) -> (
    CompiledTorchModule
    | Callable[[Module | CompileCallableSpec | OpArg], CompiledTorchModule]
    | Module
    | CompileCallableSpec
    | OpArg
):
    """Compiles an optional or union `Module`, callable, or passthrough `OpArg`.

    Args:
        target: Optional `Module`, callable function, or passthrough `OpArg`.
        disable: When `True`, returns `target` unmodified.
        name: Optional explicit graph name.

    Returns:
        `CompiledTorchModule`, decorator callable, or unmodified `target`.
    """


def compile_torch_target(
    target: Module | CompileCallableSpec | OpArg = None,
    *,
    disable: bool = False,
    name: str | None = None,
) -> (
    CompiledTorchModule
    | Callable[[Module | CompileCallableSpec | OpArg], CompiledTorchModule]
    | Module
    | CompileCallableSpec
    | OpArg
):
    """Compiles a `zero_torch.nn.Module` or callable via `ZERO_TORCH_DIALECT_CONTRACT`, `PassManager`, and `evaluate_graph`.

    Args:
        target: `Module`, callable function, `None` (decorator form), or passthrough `OpArg`.
        disable: When `True`, returns `target` unmodified.
        name: Optional explicit graph name.

    Returns:
        `CompiledTorchModule`, decorator callable when `target is None`, or unmodified `target`.
    """
    graph_label = name if isinstance(name, str) and name else "CompiledTorchGraph"
    if target is None:

        def _decorator(
            inner: Module | CompileCallableSpec | OpArg,
        ) -> CompiledTorchModule:
            """Wraps `inner` in a `CompiledTorchModule`.

            Args:
                inner: Target `Module` or callable function to compile.

            Returns:
                `CompiledTorchModule` wrapping `inner`.
            """
            if isinstance(inner, Module):
                return CompiledTorchModule(inner, graph_name=graph_label)
            if isinstance(inner, VariadicTorchCallable):
                return CompiledTorchModule(
                    _CallableModuleAdapter(inner), graph_name=graph_label
                )
            raise TypeError(
                "zero_torch.compile decorator expected a Module or callable"
            )

        return _decorator

    if disable:
        return target
    if isinstance(target, Module):
        return CompiledTorchModule(target, graph_name=graph_label)
    if isinstance(target, VariadicTorchCallable):
        return CompiledTorchModule(
            _CallableModuleAdapter(target), graph_name=graph_label
        )
    return target


__all__ = [
    "FROZEN_LOGICAL_GRAPH_EQ",
    "FROZEN_LOGICAL_GRAPH_HASH",
    "TENSOR_COTANGENT_MONOID",
    "TENSOR_COTANGENT_SEMIGROUP",
    "AcyclicAndSchemaPhase",
    "AcyclicSchemaShardingPhase",
    "AcyclicSortedPhase",
    "CompiledTorchModule",
    "FrozenLogicalGraph",
    "LogicalMesh",
    "PartitionSpec",
    "ProvenGraph",
    "VariadicTorchCallable",
    "accumulate_nonnull_cotangent",
    "compile_torch_target",
    "compile_verified_torch_graph",
    "estimate_frozen_torch_cost",
    "freeze_torch_graph",
    "optimize_proven_torch_graph",
    "prove_torch_graph_acyclic",
    "render_frozen_torch_ir",
    "upgrade_torch_graph_schema",
    "upgrade_torch_graph_sharding",
]
