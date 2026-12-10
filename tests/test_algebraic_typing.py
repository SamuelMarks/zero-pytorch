"""Exhaustive tests covering 100% of functions, lines, and branches in `zero_torch._algebra` and v0.0.4/v0.0.9 parity endpoints."""

from __future__ import annotations

import pytest
from ml_switcheroo_compiler.core.config import EagerMode
from ml_switcheroo_compiler.core.device import Device as CompilerDevice
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.errors import InvariantViolationFault
from ml_switcheroo_compiler.tracing.tracer import _tracer
from ml_switcheroo_ir import (
    DType as IRDType,
)
from ml_switcheroo_ir import (
    Err,
    IdentifierKind,
    IdentifierParseError,
    Invalid,
    LogicalGraph,
    LogicalMesh,
    LogicalNode,
    NonEmpty,
    Ok,
    PartitionSpec,
    TensorSpec,
    Valid,
)

import zero_torch as torch
import zero_torch.nn.functional as F
from zero_torch import nn
from zero_torch._algebra import (
    COMPILER_TENSOR_VALUE_EQ,
    FROZEN_LOGICAL_GRAPH_EQ,
    FROZEN_LOGICAL_GRAPH_HASH,
    RUNTIME_CONFIG_EQ,
    RUNTIME_CONFIG_PRETTY,
    TENSOR_COTANGENT_MONOID,
    ZERO_TORCH_DEVICE_CODEC,
    ZERO_TORCH_DIALECT_CONTRACT,
    ZERO_TORCH_DTYPE_CODEC,
    ZERO_TORCH_ERROR_EQ,
    ZERO_TORCH_ERROR_PRETTY,
    ZERO_TORCH_RNG_WITNESS,
    ZERO_TORCH_TENSOR_EQ,
    ZERO_TORCH_TENSOR_ISO,
    AutogradGraphFault,
    BatchZeroTorchFault,
    CompilerUpstreamDomainFault,
    DeviceSpecFault,
    DimensionBoundsFault,
    DistributedCollectiveFault,
    DTypePromotionFault,
    GeneratorSeedFault,
    IrUpstreamDomainFault,
    RuntimeConfigRecord,
    ShapeBroadcastFault,
    StateDictKeyFault,
    TorchDeviceSpec,
    TorchGeneratorSeed,
    ZeroTorchDomainError,
    accumulate_nonnull_cotangent,
    apply_runtime_endo,
    compile_verified_torch_graph,
    estimate_frozen_torch_cost,
    fold_zero_torch_error,
    format_runtime_config,
    format_zero_torch_error,
    freeze_torch_graph,
    functionalize_torch_module,
    get_runtime_config,
    optimize_proven_torch_graph,
    parse_device_spec,
    parse_parameter_path,
    prove_torch_graph_acyclic,
    raise_torch_boundary,
    render_frozen_torch_ir,
    reset_runtime_config,
    to_torch_exception,
    upgrade_torch_graph_schema,
    validate_dim_index,
    validate_tensor_shape,
    verify_zero_torch_dialect_contract,
    with_anomaly_enabled,
    with_default_device,
    with_default_dtype,
    with_deterministic_algorithms,
    with_deterministic_debug_mode,
    with_num_interop_threads,
    with_num_threads,
    with_rng_seed,
)
from zero_torch.tensor import Tensor


def test_zero_torch_domain_error_adt_and_boundary_projection() -> None:
    """Exercises all 11 `ZeroTorchDomainError` variants, `fold_zero_torch_error`, `Eq`, `Pretty`, and boundary exceptions."""
    ir_err = IrUpstreamDomainFault(
        IdentifierParseError(
            kind=IdentifierKind.NODE_ID,
            raw_value="bad id",
            reason="spaces disallowed",
        )
    )
    comp_err = CompilerUpstreamDomainFault(
        InvariantViolationFault(
            subsystem="test",
            invariant="inv",
            context="ctx",
        )
    )
    shape_err = ShapeBroadcastFault(
        lhs_shape=(2, 3),
        rhs_shape=(4, 3),
        operation="add",
        detail="mismatch at dim 0",
    )
    dtype_err = DTypePromotionFault(dtypes=("int32", "complex64"), detail="unsupported")
    dim_err = DimensionBoundsFault(dim=5, ndim=2, operation="sum")
    dev_err = DeviceSpecFault(raw_device="quantum:0", detail="unknown backend")
    sd_err = StateDictKeyFault(
        missing_keys=("weight",),
        unexpected_keys=("extra",),
        context="Linear",
    )
    ag_err = AutogradGraphFault(operation="backward", detail="freed graph")
    gen_err = GeneratorSeedFault(seed_shape=(3,), detail="expected (2,)")
    dist_err = DistributedCollectiveFault(group_size=4, rank=7, detail="rank >= size")
    batch_err = BatchZeroTorchFault(
        errors=NonEmpty(head=dim_err, tail=(dtype_err, shape_err))
    )

    all_variants: tuple[ZeroTorchDomainError, ...] = (
        ir_err,
        comp_err,
        shape_err,
        dtype_err,
        dim_err,
        dev_err,
        sd_err,
        ag_err,
        gen_err,
        dist_err,
        batch_err,
    )

    for variant in all_variants:
        assert ZERO_TORCH_ERROR_EQ.eq(variant, variant) is True
        rendered = ZERO_TORCH_ERROR_PRETTY.render(variant)
        assert rendered == format_zero_torch_error(variant)
        assert len(rendered) > 5

    assert ZERO_TORCH_ERROR_EQ.eq(dim_err, dtype_err) is False
    assert isinstance(to_torch_exception(ir_err), RuntimeError)
    assert isinstance(to_torch_exception(comp_err), RuntimeError)
    assert isinstance(to_torch_exception(shape_err), RuntimeError)
    assert isinstance(to_torch_exception(dtype_err), TypeError)
    assert isinstance(to_torch_exception(dim_err), IndexError)
    assert isinstance(to_torch_exception(dev_err), RuntimeError)
    assert isinstance(to_torch_exception(sd_err), RuntimeError)
    assert isinstance(to_torch_exception(ag_err), RuntimeError)
    assert isinstance(to_torch_exception(gen_err), ValueError)
    assert isinstance(to_torch_exception(dist_err), ValueError)
    assert isinstance(to_torch_exception(batch_err), IndexError)

    assert raise_torch_boundary(Ok(42)) == 42
    with pytest.raises(IndexError):
        raise_torch_boundary(Err(dim_err))

    tag = fold_zero_torch_error(
        sd_err,
        on_ir=lambda _f: "ir",
        on_compiler=lambda _f: "comp",
        on_shape=lambda _f: "shape",
        on_dtype=lambda _f: "dtype",
        on_dim=lambda _f: "dim",
        on_device=lambda _f: "dev",
        on_state_dict=lambda _f: "sd",
        on_autograd=lambda _f: "ag",
        on_generator=lambda _f: "gen",
        on_distributed=lambda _f: "dist",
        on_batch=lambda _f: "batch",
    )
    assert tag == "sd"


def test_algebraic_identifiers_and_smart_constructors() -> None:
    """Covers all valid and invalid branches of `validate_dim_index`, `validate_tensor_shape`, `parse_parameter_path`, and `parse_device_spec`."""
    assert validate_dim_index(1, 3) == Ok(1)
    assert validate_dim_index(-1, 3) == Ok(2)
    assert isinstance(validate_dim_index(True, 3), Err)
    assert isinstance(validate_dim_index(0, 0), Err)
    assert isinstance(validate_dim_index(3, 3), Err)
    assert isinstance(validate_dim_index(-4, 3), Err)

    v_ok = validate_tensor_shape([2, 0, 4])
    assert isinstance(v_ok, Valid) and v_ok.value == (2, 0, 4)

    v_bad = validate_tensor_shape([2, True, -3], operation="reshape")
    assert isinstance(v_bad, Invalid)
    assert len(v_bad.errors.to_tuple()) == 2

    p_ok = parse_parameter_path(" encoder.layers.0.weight ")
    assert p_ok == Ok("encoder.layers.0.weight")
    assert isinstance(parse_parameter_path("   "), Err)
    assert isinstance(parse_parameter_path("layer..weight"), Err)
    assert isinstance(parse_parameter_path("layer.bad-name.weight"), Err)

    assert parse_device_spec("CPU") == Ok(("cpu", 0))
    assert parse_device_spec(" cuda:2 ") == Ok(("cuda", 2))
    assert isinstance(parse_device_spec(""), Err)
    assert isinstance(parse_device_spec("cuda:0:1"), Err)
    assert isinstance(parse_device_spec("fpga:0"), Err)
    assert isinstance(parse_device_spec("cuda:abc"), Err)
    assert isinstance(parse_device_spec("cuda:-1"), Err)


def test_runtime_config_record_and_endo_transitions() -> None:
    """Covers `RuntimeConfigRecord`, all 8 `Endo` transitions, `Eq`/`Pretty` witnesses, and `_ops_runtime` delegation."""
    reset_runtime_config()
    base = get_runtime_config()
    assert RUNTIME_CONFIG_EQ.eq(base, RuntimeConfigRecord()) is True
    assert "RuntimeConfigRecord(" in RUNTIME_CONFIG_PRETTY.render(base)
    assert format_runtime_config(base) == RUNTIME_CONFIG_PRETTY.render(base)

    apply_runtime_endo(with_default_device("cuda:0"))
    apply_runtime_endo(with_default_dtype(CompilerDType.float64))
    apply_runtime_endo(with_deterministic_debug_mode("warn"))
    apply_runtime_endo(with_deterministic_algorithms(True))
    apply_runtime_endo(with_num_threads(4))
    apply_runtime_endo(with_num_threads(0))
    apply_runtime_endo(with_num_interop_threads(2))
    apply_runtime_endo(with_num_interop_threads(-5))
    apply_runtime_endo(with_anomaly_enabled(True))
    apply_runtime_endo(with_rng_seed(1234))

    updated = get_runtime_config()
    assert updated.default_device == "cuda:0"
    assert updated.default_dtype == CompilerDType.float64
    assert updated.deterministic_debug_mode == "warn"
    assert updated.deterministic_algorithms is True
    assert updated.num_threads == 1
    assert updated.num_interop_threads == 1
    assert updated.anomaly_enabled is True
    assert updated.rng_seed == 1234

    reset_runtime_config()
    assert get_runtime_config().default_device == "cpu"


def test_frontend_dialect_contract_laws_and_error_branches() -> None:
    """Verifies `ZERO_TORCH_DIALECT_CONTRACT` laws (`Valid(None)`) and exercises every error branch in `_algebra/dialect.py`."""
    law_res = verify_zero_torch_dialect_contract()
    assert law_res == Valid(None)
    assert ZERO_TORCH_DIALECT_CONTRACT.dialect_name == "zero_torch"

    with EagerMode():
        t = Tensor([1.0, 2.0])
        assert ZERO_TORCH_TENSOR_EQ.eq(t, Tensor([1.0, 2.0])) is True
        assert COMPILER_TENSOR_VALUE_EQ.eq(t._tensor, t._tensor) is True

        sparse_t = torch.sparse_coo_tensor([[0], [1]], [3.0], (2, 2))
        assert isinstance(ZERO_TORCH_TENSOR_ISO.to_target(sparse_t), Err)

    # Test codecs and RNG discipline error branches cleanly with properly typed inputs
    assert ZERO_TORCH_DTYPE_CODEC.encode("torch.float64") == CompilerDType.float64
    assert ZERO_TORCH_DTYPE_CODEC.encode("unknown_dtype") == CompilerDType.float32
    assert ZERO_TORCH_DTYPE_CODEC.decode(CompilerDType.int64) == Ok("int64")
    assert isinstance(ZERO_TORCH_DTYPE_CODEC.decode(CompilerDType.int4), Err)

    assert ZERO_TORCH_DEVICE_CODEC.encode(TorchDeviceSpec("mps", 1)) == CompilerDevice(
        "mps", 1
    )
    assert ZERO_TORCH_DEVICE_CODEC.decode(CompilerDevice("CUDA", 0)) == Ok(
        TorchDeviceSpec("cuda", 0)
    )
    assert isinstance(ZERO_TORCH_DEVICE_CODEC.decode(CompilerDevice("  ", 0)), Err)
    assert isinstance(ZERO_TORCH_DEVICE_CODEC.decode(CompilerDevice("cpu", -1)), Err)

    gen = TorchGeneratorSeed(seed=7, offset=0)
    split_ok = ZERO_TORCH_RNG_WITNESS.split_key(gen, 3)
    assert isinstance(split_ok, Ok) and len(split_ok.value) == 3
    assert isinstance(ZERO_TORCH_RNG_WITNESS.split_key(gen, 0), Err)
    assert isinstance(ZERO_TORCH_RNG_WITNESS.split_key(gen, True), Err)
    assert isinstance(
        ZERO_TORCH_RNG_WITNESS.split_key(TorchGeneratorSeed(-1, 0), 2), Err
    )

    assert isinstance(
        ZERO_TORCH_RNG_WITNESS.to_canonical_seed(TorchGeneratorSeed(-1, 0)), Err
    )
    assert isinstance(
        ZERO_TORCH_RNG_WITNESS.to_canonical_seed(TorchGeneratorSeed(True, 0)), Err
    )

    with EagerMode():
        bad_shape_seed = Tensor([1, 2, 3], dtype=CompilerDType.int32)._tensor
        assert isinstance(
            ZERO_TORCH_RNG_WITNESS.from_canonical_seed(bad_shape_seed), Err
        )
        complex_seed = Tensor([1 + 2j, 3 + 4j], dtype=CompilerDType.complex64)._tensor
        assert isinstance(ZERO_TORCH_RNG_WITNESS.from_canonical_seed(complex_seed), Err)
        neg_seed = Tensor([-5, 0], dtype=CompilerDType.int32)._tensor
        assert isinstance(ZERO_TORCH_RNG_WITNESS.from_canonical_seed(neg_seed), Err)

        # Stateful OOP Module functionalization: tuple output, invalid output, missing keys, invalid trees, empty inputs
        class TupleOutModule(nn.Module):
            """Module returning a 2-tuple of `Tensor` outputs."""

            def __init__(self) -> None:
                """Initializes a parameter and a buffer."""
                super().__init__()
                self.w = nn.Parameter(Tensor([2.0, 3.0]))
                self.register_parameter("w", self.w)
                self.register_buffer("b", Tensor([1.0, 1.0]))

            def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
                """Computes `(x * w, x + b)`.

                Args:
                    x: Input tensor.

                Returns:
                    Pair of output tensors.
                """
                buf = self._buffers["b"]
                assert buf is not None
                return (x * self.w, x + buf)

        class IntOutModule(nn.Module):
            """Module returning a non-Tensor integer to exercise output validation."""

            def forward(self, x: Tensor) -> int:
                """Returns static integer `0`.

                Args:
                    x: Input tensor.

                Returns:
                    Integer `0`.
                """
                del x
                return 0

        tup_mod = TupleOutModule()
        f_res = functionalize_torch_module(tup_mod)
        assert isinstance(f_res, Ok)
        f_mod = f_res.value

        inp_t = Tensor([4.0, 5.0])._tensor
        fwd_tup = f_mod.pure_forward(
            f_mod.trainable_params, f_mod.non_trainable_buffers, (inp_t,)
        )
        assert isinstance(fwd_tup, Ok)

        # Empty inputs -> Err
        assert isinstance(
            f_mod.pure_forward(f_mod.trainable_params, f_mod.non_trainable_buffers, ()),
            Err,
        )

        # Non-mapping params tree -> Err
        assert isinstance(f_mod.reconstruct([inp_t], f_mod.non_trainable_buffers), Err)
        # Nested sequence value inside mapping instead of leaf Tensor -> Err
        assert isinstance(
            f_mod.reconstruct({"w": [inp_t]}, f_mod.non_trainable_buffers), Err
        )
        # Non-mapping buffers tree -> Err
        assert isinstance(f_mod.reconstruct(f_mod.trainable_params, [inp_t]), Err)
        # Missing parameter key -> Err
        assert isinstance(f_mod.reconstruct({}, f_mod.non_trainable_buffers), Err)
        # Missing buffer key -> Err
        assert isinstance(f_mod.reconstruct(f_mod.trainable_params, {}), Err)
        # Propagated reconstruct error inside pure_forward -> Err
        assert isinstance(
            f_mod.pure_forward({}, f_mod.non_trainable_buffers, (inp_t,)), Err
        )

        int_mod = IntOutModule()
        f_int = functionalize_torch_module(int_mod)
        assert isinstance(f_int, Ok)
        assert isinstance(f_int.value.pure_forward({}, {}, (inp_t,)), Err)


def test_proven_graph_pipeline_frozen_ir_and_cotangent_monoid() -> None:
    """Covers 100% of functions, lines, and branches in `src/zero_torch/_algebra/pipeline.py`."""
    with EagerMode():
        t1 = Tensor([1.0, 2.0])
        t2 = Tensor([3.0, 4.0])
        assert TENSOR_COTANGENT_MONOID.empty() is None
        assert TENSOR_COTANGENT_MONOID.combine(None, t1) is t1
        assert TENSOR_COTANGENT_MONOID.combine(t1, None) is t1
        combined = TENSOR_COTANGENT_MONOID.combine(t1, t2)
        assert combined is not None and combined.tolist() == [4.0, 6.0]
        folded = TENSOR_COTANGENT_MONOID.mconcat([None, t1, t2])
        assert folded is not None and folded.tolist() == [4.0, 6.0]
        assert accumulate_nonnull_cotangent(None, t1) is t1
        assert accumulate_nonnull_cotangent(t1, t2).tolist() == [4.0, 6.0]

    # 1. Valid acyclic + schema + sharding graph
    valid_g = LogicalGraph(
        name="mlp_step",
        inputs=["x"],
        outputs=["y"],
        input_specs={"x": TensorSpec(shape=(2, 3), dtype=IRDType.float32)},
    )
    valid_g.nodes["x"] = LogicalNode(
        id="x", op_type="Input", inputs=[], shape_metadata=(2, 3)
    )
    valid_g.nodes["s"] = LogicalNode(
        id="s", op_type="Relu", inputs=["x"], shape_metadata=()
    )
    valid_g.nodes["y"] = LogicalNode(
        id="y", op_type="Relu", inputs=["x"], shape_metadata=(2, 3)
    )

    proven_res = compile_verified_torch_graph(valid_g)
    assert isinstance(proven_res, Ok)

    opt_res = prove_torch_graph_acyclic(valid_g)
    assert isinstance(opt_res, Ok)
    opt_g = optimize_proven_torch_graph(opt_res.value)
    assert isinstance(upgrade_torch_graph_schema(opt_g), Ok)

    frozen_a = freeze_torch_graph(valid_g)
    frozen_b = freeze_torch_graph(valid_g)
    assert FROZEN_LOGICAL_GRAPH_EQ.eq(frozen_a, frozen_b) is True
    assert FROZEN_LOGICAL_GRAPH_HASH.hash_value(
        frozen_a
    ) == FROZEN_LOGICAL_GRAPH_HASH.hash_value(frozen_b)

    ir_txt = render_frozen_torch_ir(frozen_a, dialect="aten")
    assert "graph @mlp_step" in ir_txt
    assert "tensor<2x3>" in ir_txt
    assert "tensor<scalar>" in ir_txt

    cost = estimate_frozen_torch_cost(frozen_a)
    assert cost["flops"] > 0.0 and cost["bytes_accessed"] > 0.0

    # 2. Cyclic graph -> `prove_torch_graph_acyclic` & `compile_verified_torch_graph` return `Err`
    cyclic_g = LogicalGraph(name="cycle")
    cyclic_g.nodes["a"] = LogicalNode(id="a", op_type="Relu", inputs=["b"])
    cyclic_g.nodes["b"] = LogicalNode(id="b", op_type="Relu", inputs=["a"])
    assert isinstance(compile_verified_torch_graph(cyclic_g), Err)

    # 3. Schema-invalid graph (live output node referencing nonexistent input) -> `upgrade_torch_graph_schema` returns `Err`
    bad_schema_g = LogicalGraph(name="bad_schema", outputs=["bad_add"])
    bad_schema_g.nodes["bad_add"] = LogicalNode(
        id="bad_add", op_type="Add", inputs=["nonexistent_input"]
    )
    assert isinstance(compile_verified_torch_graph(bad_schema_g), Err)

    # 4. Sharding-invalid graph (elementwise op with mismatched sharding axes) -> `upgrade_torch_graph_sharding` returns `Err`
    bad_shard_g = LogicalGraph(
        name="bad_shard",
        inputs=["x"],
        outputs=["y"],
        input_specs={"x": TensorSpec(shape=(2, 2), dtype=IRDType.float32)},
        mesh=LogicalMesh(shape={"dp": 2}),
    )
    bad_shard_g.nodes["x"] = LogicalNode(
        id="x",
        op_type="Input",
        inputs=[],
        shape_metadata=(2, 2),
        sharding=PartitionSpec(axes=("dp", None)),
    )
    bad_shard_g.nodes["y"] = LogicalNode(
        id="y",
        op_type="Relu",
        inputs=["x"],
        shape_metadata=(2, 2),
        sharding=PartitionSpec(axes=(None, "dp")),
    )
    assert isinstance(compile_verified_torch_graph(bad_shard_g), Err)


def test_pytorch_2_15_new_endpoints_and_gather_axis_compat() -> None:
    """Covers `linalg.eigvals(..., out=...)`, `F.scaled_addmm`, `F.scaled_addmm_`, `aten.sparse_compressed_tensor`, and `gather`."""
    with EagerMode():
        mat = Tensor([[2.0, 0.0], [0.0, 3.0]])
        ev = torch.linalg.eigvals(mat)
        assert ev.shape == (2,)
        out_ev = torch.zeros((2,), dtype=ev.dtype)
        ret_ev = torch.linalg.eigvals(mat, out=out_ev)
        assert ret_ev is out_ev

        acc = Tensor([[1.0, 2.0], [3.0, 4.0]])
        m1 = Tensor([[1.0, 0.0], [0.0, 1.0]])
        m2 = Tensor([[2.0, 3.0], [4.0, 5.0]])
        sa = Tensor([2.0])
        sb = Tensor([0.5])
        s_out = F.scaled_addmm(acc, m1, m2, sa, None, sb, None, beta=2.0, alpha=1.0)
        assert s_out.tolist() == [[4.0, 7.0], [10.0, 13.0]]

        acc_inplace = Tensor([[1.0, 2.0], [3.0, 4.0]])
        s_inp = F.scaled_addmm_(
            acc_inplace, m1, m2, sa, None, sb, None, beta=2.0, alpha=1.0
        )
        assert s_inp is acc_inplace
        assert acc_inplace.tolist() == [[4.0, 7.0], [10.0, 13.0]]

        sp_comp = torch.ops.aten.sparse_compressed_tensor(acc)
        assert sp_comp.shape == (2, 2)

        src = Tensor([[10.0, 20.0], [30.0, 40.0]])
        idx = Tensor([[1, 0], [0, 1]], dtype=CompilerDType.int64)
        assert torch.gather(src, axis=1, index=idx).tolist() == [
            [20.0, 10.0],
            [30.0, 40.0],
        ]
        flat_src = Tensor([10.0, 20.0, 30.0])
        flat_idx = Tensor([2, 0], dtype=CompilerDType.int64)
        assert torch.gather(flat_src, None, flat_idx).tolist() == [30.0, 10.0]

    _tracer.start_tracing()
    try:
        traced_complex = torch.tensor(1 + 2j)
        assert traced_complex.shape == ()
    finally:
        _tracer.stop_tracing()
