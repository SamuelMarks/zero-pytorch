"""Cumulative ProvenGraph pipeline, FrozenLogicalGraph lowering, and autograd cotangent Monoid."""

from __future__ import annotations

import math

from ml_switcheroo_ir import (
    ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE,
    FROZEN_LOGICAL_GRAPH_EQ,
    FROZEN_LOGICAL_GRAPH_HASH,
    AcyclicAndSchemaPhase,
    AcyclicSchemaShardingPhase,
    AcyclicSortedPhase,
    Err,
    FrozenLogicalGraph,
    GraphCycleDiagnosticError,
    Invalid,
    LogicalGraph,
    Monoid,
    NodeId,
    Ok,
    ProvenGraph,
    Result,
    SchemaValidationBatchError,
    Semigroup,
    ShardingValidationBatchError,
    freeze_graph,
    prove_acyclic_sorted,
    upgrade_to_schema_valid,
    upgrade_to_sharding_valid,
)

from zero_torch._algebra.errors import IrUpstreamDomainFault, ZeroTorchDomainError
from zero_torch.tensor import Tensor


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


__all__ = [
    "FROZEN_LOGICAL_GRAPH_EQ",
    "FROZEN_LOGICAL_GRAPH_HASH",
    "TENSOR_COTANGENT_MONOID",
    "TENSOR_COTANGENT_SEMIGROUP",
    "AcyclicAndSchemaPhase",
    "AcyclicSchemaShardingPhase",
    "AcyclicSortedPhase",
    "FrozenLogicalGraph",
    "ProvenGraph",
    "accumulate_nonnull_cotangent",
    "compile_verified_torch_graph",
    "estimate_frozen_torch_cost",
    "freeze_torch_graph",
    "optimize_proven_torch_graph",
    "prove_torch_graph_acyclic",
    "render_frozen_torch_ir",
    "upgrade_torch_graph_schema",
    "upgrade_torch_graph_sharding",
]
