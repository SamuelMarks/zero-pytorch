"""Exhaustive tests covering 100% of functions, lines, and branches in `zero_torch._algebra`, Tier-0 `ml_switcheroo_types` v0.0.2 witnesses, and PyTorch 2.16.0 endpoints."""

from __future__ import annotations

from datetime import timedelta

import pytest
from ml_switcheroo_compiler.core.config import EagerMode
from ml_switcheroo_compiler.core.device import Device as CompilerDevice
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.errors import InvariantViolationFault
from ml_switcheroo_compiler.tracing.tracer import _tracer
from ml_switcheroo_ir import (
    LogicalGraph,
    LogicalNode,
)
from ml_switcheroo_types import (
    DType as IRDType,
)
from ml_switcheroo_types import (
    Err,
    IdentifierKind,
    IdentifierParseError,
    Invalid,
    NonEmpty,
    Ok,
    TensorSpec,
    Valid,
)

import zero_torch as torch
import zero_torch.nn.functional as F
from zero_torch import nn
from zero_torch._algebra import (
    CANONICAL_AXIS_INDEX_EQ,
    CANONICAL_AXIS_INDEX_HASH,
    CANONICAL_AXIS_INDEX_ORD,
    COMPILER_TENSOR_VALUE_EQ,
    DEVICE_EQ,
    DEVICE_HASH,
    DEVICE_ORD,
    DEVICE_PRETTY,
    DEVICE_STR_CODEC,
    DTYPE_EQ,
    DTYPE_HASH,
    DTYPE_ORD,
    DTYPE_STR_CODEC,
    FROZEN_LOGICAL_GRAPH_EQ,
    FROZEN_LOGICAL_GRAPH_HASH,
    NON_NEGATIVE_FLOAT_EQ,
    NON_NEGATIVE_FLOAT_HASH,
    NON_NEGATIVE_FLOAT_ORD,
    NON_NEGATIVE_INT_EQ,
    NON_NEGATIVE_INT_HASH,
    NON_NEGATIVE_INT_ORD,
    POSITIVE_INT_EQ,
    POSITIVE_INT_HASH,
    POSITIVE_INT_ORD,
    RUNTIME_CONFIG_EQ,
    RUNTIME_CONFIG_PRETTY,
    SEED_U32_EQ,
    SEED_U32_HASH,
    SEED_U32_ORD,
    TENSOR_COTANGENT_MONOID,
    UNIT_INTERVAL_FLOAT_EQ,
    UNIT_INTERVAL_FLOAT_HASH,
    UNIT_INTERVAL_FLOAT_ORD,
    VALIDATED_SHAPE_EQ,
    VALIDATED_SHAPE_HASH,
    VALIDATED_SHAPE_MONOID,
    VALIDATED_SHAPE_ORD,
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
    ConvKernelLayout,
    Device,
    DeviceSpecFault,
    DeviceType,
    DimensionBoundsFault,
    DistributedCollectiveFault,
    DType,
    DTypePromotionFault,
    GeneratorSeedFault,
    IrUpstreamDomainFault,
    LogicalMesh,
    PartitionSpec,
    RuntimeConfigRecord,
    ShapeBroadcastFault,
    SpatialLayout,
    StateDictKeyFault,
    StateParadigm,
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
    parse_canonical_axis,
    parse_device_spec,
    parse_dtype_result,
    parse_non_negative_float,
    parse_non_negative_int,
    parse_parameter_path,
    parse_positive_int,
    parse_seed_u32,
    parse_unit_interval_float,
    prove_torch_graph_acyclic,
    raise_torch_boundary,
    render_frozen_torch_ir,
    reset_runtime_config,
    to_torch_exception,
    upgrade_torch_graph_schema,
    validate_concrete_shape,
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
from zero_torch._types import parse_torch_dtype, promote_torch_dtypes
from zero_torch.distributed import CollectiveConfig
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
    assert parse_device_spec("rocm:1") == Ok(("rocm", 1))
    assert parse_device_spec("meta") == Ok(("meta", 0))
    assert parse_device_spec("xpu") == Ok(("xpu", 0))
    assert isinstance(parse_device_spec(""), Err)
    assert isinstance(parse_device_spec("cuda:"), Err)
    assert isinstance(parse_device_spec("cuda:0:1"), Err)
    assert isinstance(parse_device_spec("fpga:0"), Err)
    assert isinstance(parse_device_spec("cuda:abc"), Err)
    assert isinstance(parse_device_spec("cuda:-1"), Err)

    pos_ok = parse_positive_int(4)
    assert isinstance(pos_ok, Ok) and POSITIVE_INT_EQ.eq(pos_ok.value, pos_ok.value)
    assert POSITIVE_INT_ORD.le(pos_ok.value, pos_ok.value)
    assert isinstance(POSITIVE_INT_HASH.hash_value(pos_ok.value), int)

    nn_ok = parse_non_negative_int(0)
    assert isinstance(nn_ok, Ok) and NON_NEGATIVE_INT_EQ.eq(nn_ok.value, nn_ok.value)
    assert NON_NEGATIVE_INT_ORD.le(nn_ok.value, nn_ok.value)
    assert isinstance(NON_NEGATIVE_INT_HASH.hash_value(nn_ok.value), int)

    ax_ok = parse_canonical_axis(-1, 4)
    assert isinstance(ax_ok, Ok) and CANONICAL_AXIS_INDEX_EQ.eq(
        ax_ok.value, ax_ok.value
    )
    assert CANONICAL_AXIS_INDEX_ORD.le(ax_ok.value, ax_ok.value)
    assert isinstance(CANONICAL_AXIS_INDEX_HASH.hash_value(ax_ok.value), int)

    sh_a = validate_concrete_shape((2, 3))
    sh_b = validate_concrete_shape((4,))
    assert isinstance(sh_a, Valid) and isinstance(sh_b, Valid)
    sh_comb = VALIDATED_SHAPE_MONOID.combine(sh_a.value, sh_b.value)
    assert tuple(sh_comb) == (2, 3, 4)
    assert VALIDATED_SHAPE_EQ.eq(sh_comb, sh_comb)
    assert VALIDATED_SHAPE_ORD.lt(sh_a.value, sh_comb)
    assert isinstance(VALIDATED_SHAPE_HASH.hash_value(sh_comb), int)

    nnf_ok = parse_non_negative_float(0.5)
    assert isinstance(nnf_ok, Ok) and NON_NEGATIVE_FLOAT_EQ.eq(
        nnf_ok.value, nnf_ok.value
    )
    assert NON_NEGATIVE_FLOAT_ORD.le(nnf_ok.value, nnf_ok.value)
    assert isinstance(NON_NEGATIVE_FLOAT_HASH.hash_value(nnf_ok.value), int)

    uif_ok = parse_unit_interval_float(0.25)
    assert isinstance(uif_ok, Ok) and UNIT_INTERVAL_FLOAT_EQ.eq(
        uif_ok.value, uif_ok.value
    )
    assert UNIT_INTERVAL_FLOAT_ORD.le(uif_ok.value, uif_ok.value)
    assert isinstance(UNIT_INTERVAL_FLOAT_HASH.hash_value(uif_ok.value), int)

    seed_ok = parse_seed_u32(42)
    assert isinstance(seed_ok, Ok) and SEED_U32_EQ.eq(seed_ok.value, seed_ok.value)
    assert SEED_U32_ORD.le(seed_ok.value, seed_ok.value)
    assert isinstance(SEED_U32_HASH.hash_value(seed_ok.value), int)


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
    apply_runtime_endo(with_default_device(DeviceType.META))
    assert get_runtime_config().default_device == "meta"
    apply_runtime_endo(with_default_device(Device(device_type=DeviceType.XPU, index=1)))
    assert get_runtime_config().default_device == "xpu:1"
    apply_runtime_endo(with_default_device("CPU"))
    assert get_runtime_config().default_device == "cpu"
    apply_runtime_endo(with_default_device("custom_dev"))
    assert get_runtime_config().default_device == "custom_dev"
    apply_runtime_endo(with_default_device("   "))
    assert get_runtime_config().default_device == "cpu"
    apply_runtime_endo(with_default_dtype("torch.bfloat16"))
    assert get_runtime_config().default_dtype == DType.bfloat16
    apply_runtime_endo(with_default_dtype("unknown_dtype_xyz"))
    assert get_runtime_config().default_dtype == DType.float32
    reset_runtime_config()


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
    assert ZERO_TORCH_DEVICE_CODEC.encode(
        TorchDeviceSpec("custom_hw", 0)
    ) == CompilerDevice("custom_hw", 0)
    assert TorchDeviceSpec("meta", 0).to_tier0_device() == Ok(
        Device(device_type=DeviceType.META, index=0)
    )
    assert isinstance(TorchDeviceSpec("unknown_hw", 0).to_tier0_device(), Err)
    assert ZERO_TORCH_DEVICE_CODEC.decode(CompilerDevice("CUDA", 0)) == Ok(
        TorchDeviceSpec("cuda", 0)
    )
    assert isinstance(ZERO_TORCH_DEVICE_CODEC.decode(CompilerDevice("  ", 0)), Err)
    assert isinstance(
        ZERO_TORCH_DEVICE_CODEC.decode(CompilerDevice("unknown_hw", 0)), Err
    )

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


def test_tier0_device_and_dtype_surface_ergonomics() -> None:
    """Covers `torch.device`, `torch.dtype`, `parse_torch_dtype`, `promote_torch_dtypes`, `promote_types`, `result_type`, and Tier-0 layout/device/dtype witnesses."""
    assert SpatialLayout.NCHW.value == "NCHW"
    assert ConvKernelLayout.OIHW.value == "OIHW"
    assert StateParadigm.STATEFUL_OOP.value == "stateful_oop"
    assert torch.dtype is DType

    d_cpu = torch.device("cpu")
    assert d_cpu.type == "cpu" and d_cpu.index is None
    assert str(d_cpu) == "cpu" and repr(d_cpu) == "device(type='cpu')"
    assert d_cpu == "cpu"
    assert d_cpu == DeviceType.CPU
    assert d_cpu == d_cpu.to_tier0_device()
    assert (d_cpu == 123) is False

    d_cuda = torch.device("cuda:0")
    d_cuda_pair = torch.device("cuda", 0)
    assert d_cuda == d_cuda_pair
    assert hash(d_cuda) == hash(d_cuda_pair)
    assert d_cuda.index == 0
    assert str(d_cuda) == "cuda:0"
    assert repr(d_cuda) == "device(type='cuda', index=0)"
    assert d_cuda.to_wire_str() == "cuda:0"
    assert torch.device.from_wire_str("cuda:0") == d_cuda

    for name in ("mps", "meta", "xpu", "rocm"):
        dev_n = torch.device(name)
        assert dev_n.type == name and str(dev_n) == name
        assert DEVICE_STR_CODEC.decode(dev_n.to_wire_str()) == Ok(
            dev_n.to_tier0_device()
        )

    d_copy = torch.device(d_cpu)
    assert d_copy == d_cpu
    d_copy_idx = torch.device(d_cpu, 2)
    assert d_copy_idx.index == 2
    d_enum = torch.device(DeviceType.MPS, 1)
    assert str(d_enum) == "mps:1"
    d_from_tier0 = torch.device(Device(device_type=DeviceType.XPU, index=0), 3)
    assert str(d_from_tier0) == "xpu:3"
    assert DEVICE_EQ.eq(d_cuda.to_tier0_device(), d_cuda_pair.to_tier0_device())
    assert DEVICE_ORD.lt(d_cpu.to_tier0_device(), d_from_tier0.to_tier0_device())
    assert DEVICE_PRETTY.render(d_cuda.to_tier0_device()) == "cuda:0"
    assert isinstance(DEVICE_HASH.hash_value(d_cuda.to_tier0_device()), int)

    with pytest.raises(RuntimeError):
        torch.device("cpu", -1)
    with pytest.raises(RuntimeError):
        torch.device("cpu", True)
    with pytest.raises(RuntimeError):
        torch.device("cuda:0", 1)
    with pytest.raises(RuntimeError):
        torch.device("cuda:")
    with pytest.raises(RuntimeError):
        torch.device("unknown_accel_xyz")
    with pytest.raises(RuntimeError):
        torch.device(CompilerDevice("unknown_accel_xyz", 0))
    with pytest.raises(RuntimeError):
        torch.device.from_wire_str("unknown_accel_xyz:0")

    # DType parsing, codecs, witnesses, and promotion rules
    assert parse_torch_dtype(None) is None
    assert parse_torch_dtype(DType.bfloat16) == DType.bfloat16
    assert parse_torch_dtype("torch.half") == DType.float16
    assert parse_torch_dtype("torch.long") == DType.int64
    assert parse_torch_dtype("float8_e4m3fn") == DType.float8_e4m3fn
    assert parse_dtype_result("bfloat16") == Ok(DType.bfloat16)
    assert DTYPE_STR_CODEC.decode(DTYPE_STR_CODEC.encode(DType.float8_e4m3fn)) == Ok(
        DType.float8_e4m3fn
    )
    assert DTYPE_EQ.eq(torch.float32, DType.float32)
    assert isinstance(DTYPE_HASH.hash_value(torch.bfloat16), int)
    assert DTYPE_ORD.le(torch.float32, torch.float32)
    with pytest.raises(TypeError):
        parse_torch_dtype("totally_invalid_dtype_xyz")

    assert promote_torch_dtypes(DType.float32, DType.float32) == DType.float32
    assert promote_torch_dtypes(DType.bool, DType.int32) == DType.int32
    assert promote_torch_dtypes(DType.int32, DType.bool) == DType.int32
    assert promote_torch_dtypes(DType.float32, DType.complex64) == DType.complex64
    assert promote_torch_dtypes(DType.float64, DType.complex64) == DType.complex128
    assert promote_torch_dtypes(DType.float16, DType.bfloat16) == DType.float32
    assert promote_torch_dtypes(DType.float8_e4m3fn, DType.float8_e5m2) == DType.float32
    assert promote_torch_dtypes(DType.float16, DType.float64) == DType.float64
    assert promote_torch_dtypes(DType.float32, DType.int64) == DType.float32
    assert promote_torch_dtypes(DType.int64, DType.float16) == DType.float16
    assert promote_torch_dtypes(DType.int16, DType.int32) == DType.int32
    assert promote_torch_dtypes(DType.uint8, DType.int16) == DType.int16
    assert promote_torch_dtypes(DType.uint8, DType.int8) == DType.int16
    assert promote_torch_dtypes(DType.string, DType.object_) in (
        DType.string,
        DType.object_,
    )

    with EagerMode():
        assert torch.promote_types(torch.int32, torch.float64) == torch.float64
        assert torch.promote_types("int16", "uint16") == torch.int32
        assert torch.promote_types("bad_dt", torch.int8) == torch.float32
        assert (
            torch.result_type(torch.tensor([1], dtype=torch.int32), 2.0)
            == torch.float32
        )
        assert torch.result_type(True, 3) == torch.int64
        assert torch.result_type(1.0, 1 + 2j) == torch.complex64


def test_pytorch_2_16_new_apis_and_parameters() -> None:
    """Covers all 22 new/updated PyTorch 2.16.0 APIs and 4 new ATen normalization kernels with 100% branch coverage."""
    with EagerMode():
        # 1. clamp_max(..., out=...) and clamp_min(..., out=...)
        src = torch.tensor([-2.0, 0.5, 3.0])
        assert torch.clamp_max(src, 1.0).tolist() == [-2.0, 0.5, 1.0]
        assert torch.clamp_min(src, 0.0).tolist() == [0.0, 0.5, 3.0]
        out_max = torch.zeros((3,))
        out_min = torch.zeros((3,))
        assert torch.clamp_max(src, 1.0, out=out_max) is out_max
        assert out_max.tolist() == [-2.0, 0.5, 1.0]
        assert torch.clamp_min(src, 0.0, out=out_min) is out_min
        assert out_min.tolist() == [0.0, 0.5, 3.0]

        # 2. All 14 torch.distributed collectives accepting `config=...`
        cfg = CollectiveConfig(timeout=timedelta(seconds=5), algorithm="ring")
        t_in = torch.tensor([1.0, 2.0])
        t_out = torch.zeros((2,))
        t_list = [torch.zeros((2,))]
        t_nested = [[torch.zeros((2,))]]

        assert torch.distributed.broadcast(t_in, config=cfg) is None
        assert torch.distributed.all_reduce(t_in.clone(), config=cfg) is None
        assert (
            torch.distributed.all_reduce_coalesced([t_in.clone()], config=cfg) is None
        )
        assert torch.distributed.reduce(t_in.clone(), config=cfg) is None
        assert torch.distributed.all_gather(t_list, t_in, config=cfg) is None
        assert torch.distributed.all_gather_into_tensor(t_out, t_in, config=cfg) is None
        assert torch.distributed.all_gather_single(t_out, t_in, config=cfg) is None
        assert (
            torch.distributed.all_gather_coalesced(t_nested, [t_in], config=cfg) is None
        )
        assert (
            torch.distributed.gather_into_tensor(t_in, gather_tensor=t_out, config=cfg)
            is None
        )
        assert (
            torch.distributed.gather_single(t_in, gather_tensor=t_out, config=cfg)
            is None
        )
        assert torch.distributed.reduce_scatter(t_out, [t_in], config=cfg) is None
        assert torch.distributed.reduce_scatter_tensor(t_out, t_in, config=cfg) is None
        assert torch.distributed.reduce_scatter_single(t_out, t_in, config=cfg) is None
        assert torch.distributed.all_to_all_single(t_out, t_in, config=cfg) is None

        bad_cfg = CollectiveConfig(timeout=timedelta(seconds=-1))
        with pytest.raises(ValueError):
            torch.distributed.all_reduce(t_in.clone(), config=bad_cfg)

        # 3. disallow_implicit_grad_accumulation across Tensor.backward, autograd.backward, and autograd.grad
        x_ok = torch.tensor([3.0], requires_grad=True)
        y_ok = x_ok * 2.0
        y_ok.backward(disallow_implicit_grad_accumulation=True)
        assert x_ok.grad is not None and x_ok.grad.tolist() == [2.0]

        # Existing leaf .grad raises when disallow_implicit_grad_accumulation=True
        y_ok2 = x_ok * 3.0
        with pytest.raises(RuntimeError):
            y_ok2.backward(disallow_implicit_grad_accumulation=True)

        # Direct leaf passed to backward when leaf.grad already set
        leaf_direct = torch.tensor([1.0], requires_grad=True)
        leaf_direct.grad = torch.tensor([1.0])
        with pytest.raises(RuntimeError):
            torch.autograd.backward(
                leaf_direct, disallow_implicit_grad_accumulation=True
            )

        # Duplicate tensor in root `tensors` sequence
        dup_leaf = torch.tensor([2.0], requires_grad=True)
        with pytest.raises(RuntimeError):
            torch.autograd.backward(
                [dup_leaf, dup_leaf], disallow_implicit_grad_accumulation=True
            )

        # Multiple forward uses of leaf tensor (`y = x + x`)
        x_dup = torch.tensor([2.0], requires_grad=True)
        y_dup = x_dup + x_dup
        with pytest.raises(RuntimeError):
            y_dup.backward(disallow_implicit_grad_accumulation=True)

        # Multiple forward uses of intermediate node (`h = x * 2; z = h + h`)
        x_mid = torch.tensor([2.0], requires_grad=True)
        h_mid = x_mid * 2.0
        z_mid = h_mid + h_mid
        with pytest.raises(RuntimeError):
            torch.autograd.backward(z_mid, disallow_implicit_grad_accumulation=True)

        # Retained intermediate .grad already populated
        x_ret = torch.tensor([2.0], requires_grad=True)
        h_ret = x_ret * 2.0
        h_ret.retain_grad()
        h_ret.grad = torch.tensor([1.0])
        z_ret = h_ret * 3.0
        with pytest.raises(RuntimeError):
            z_ret.backward(disallow_implicit_grad_accumulation=True)

        # autograd.grad with disallow_implicit_grad_accumulation=True (restores pre-existing .grad on error)
        x_g = torch.tensor([4.0], requires_grad=True)
        prior_grad = torch.tensor([9.0])
        x_g.grad = prior_grad
        g_single = torch.autograd.grad(
            x_g * 5.0, x_g, disallow_implicit_grad_accumulation=True
        )
        assert g_single[0] is not None and g_single[0].tolist() == [5.0]
        assert x_g.grad is prior_grad
        with pytest.raises(RuntimeError):
            torch.autograd.grad(
                x_g + x_g, x_g, disallow_implicit_grad_accumulation=True
            )
        assert x_g.grad is prior_grad

        # 4. torch.nn.functional.quantize_tensor and quantize_tensor_dual
        x_q = torch.reshape(
            torch.arange(0, 2 * 32 * 64, dtype=torch.float32) - 100.0, (2, 32, 64)
        )
        q_swz, s_swz = F.quantize_tensor(
            x_q,
            dim=(1, 2),
            scaling_type=F.ScalingType.BlockWise1x32,
            qdata_dtype=torch.float8_e4m3fn,
            scaling_algorithm=F.ScalingAlgorithm.MXFP_E8M0_RU,
            swizzle_type=F.SwizzleType.SWIZZLE_32_4_4,
        )
        assert q_swz.shape == (2, 32, 64) and q_swz.dtype == torch.float8_e4m3fn
        assert s_swz.shape == (2, 1, 512) and s_swz.dtype == torch.uint8

        q_plain, s_plain = F.quantize_tensor(
            x_q[0],
            dim=(0, 1),
            scaling_type=F.ScalingType.BlockWise1x32,
            qdata_dtype=torch.float8_e4m3fn,
            scaling_algorithm=F.ScalingAlgorithm.MXFP_E8M0_RU,
            swizzle_type=F.SwizzleType.NO_SWIZZLE,
        )
        assert q_plain.shape == (32, 64) and s_plain.shape == (32, 2)

        q_sq, s_sq = F.quantize_tensor(
            x_q[0],
            dim=(-2, -1),
            scaling_type=F.ScalingType.BlockWise1x32,
            qdata_dtype=None,
            scaling_algorithm=F.ScalingAlgorithm.MXFP_E8M0_RU,
            swizzle_type=F.SwizzleType.SWIZZLE_32_4_4,
            scaling_type_use_square_block_size=True,
        )
        assert q_sq.shape == (32, 64) and s_sq.shape == (1, 512)

        # All-zero and NaN/Inf blocks
        special_rows = [[0.0] * 32, [float("nan")] + [1.0] * 31]
        x_spec = torch.tensor(special_rows, dtype=torch.float32)
        q_spec, s_spec = F.quantize_tensor(
            x_spec,
            dim=(0, 1),
            scaling_type=F.ScalingType.BlockWise1x32,
            qdata_dtype=torch.float8_e4m3fn,
            scaling_algorithm=F.ScalingAlgorithm.MXFP_E8M0_RU,
            swizzle_type=F.SwizzleType.NO_SWIZZLE,
        )
        assert s_spec.tolist() == [[0], [255]]
        assert q_spec[0].tolist() == [0.0] * 32

        # Dual quantization along dim and dim[::-1]
        x_dual = torch.ones((64, 32), dtype=torch.float32) * 2.0
        qd0, sc0, qd1, sc1 = F.quantize_tensor_dual(
            x_dual,
            dim=(-2, -1),
            scaling_type=F.ScalingType.BlockWise1x32,
            qdata_dtype=torch.float8_e4m3fn,
            scaling_algorithm=F.ScalingAlgorithm.MXFP_E8M0_RU,
            swizzle_type=F.SwizzleType.SWIZZLE_32_4_4,
        )
        assert qd0.shape == (64, 32) and sc0.shape == (1, 512)
        assert qd1.shape == (64, 32) and sc1.shape == (512, 1)

        # Validation error branches for quantize_tensor and quantize_tensor_dual
        with pytest.raises(ValueError):
            F.quantize_tensor(
                torch.ones((32,)),
                dim=(0, 0),
                scaling_type=F.ScalingType.BlockWise1x32,
                qdata_dtype=torch.float8_e4m3fn,
                scaling_algorithm=F.ScalingAlgorithm.MXFP_E8M0_RU,
                swizzle_type=F.SwizzleType.NO_SWIZZLE,
            )
        with pytest.raises(IndexError):
            F.quantize_tensor(
                x_dual,
                dim=(0, 5),
                scaling_type=F.ScalingType.BlockWise1x32,
                qdata_dtype=torch.float8_e4m3fn,
                scaling_algorithm=F.ScalingAlgorithm.MXFP_E8M0_RU,
                swizzle_type=F.SwizzleType.NO_SWIZZLE,
            )
        with pytest.raises(ValueError):
            F.quantize_tensor(
                x_dual,
                dim=(0, 0),
                scaling_type=F.ScalingType.BlockWise1x32,
                qdata_dtype=torch.float8_e4m3fn,
                scaling_algorithm=F.ScalingAlgorithm.MXFP_E8M0_RU,
                swizzle_type=F.SwizzleType.NO_SWIZZLE,
            )
        with pytest.raises(ValueError):
            F.quantize_tensor(
                x_dual,
                dim=(0, 1),
                scaling_type="BAD_SCALING",
                qdata_dtype=torch.float8_e4m3fn,
                scaling_algorithm=F.ScalingAlgorithm.MXFP_E8M0_RU,
                swizzle_type=F.SwizzleType.NO_SWIZZLE,
            )
        with pytest.raises(ValueError):
            F.quantize_tensor(
                x_dual,
                dim=(0, 1),
                scaling_type=F.ScalingType.BlockWise1x32,
                qdata_dtype=torch.float8_e4m3fn,
                scaling_algorithm="BAD_ALGO",
                swizzle_type=F.SwizzleType.NO_SWIZZLE,
            )
        with pytest.raises(ValueError):
            F.quantize_tensor(
                x_dual,
                dim=(0, 1),
                scaling_type=F.ScalingType.BlockWise1x32,
                qdata_dtype=torch.float8_e4m3fn,
                scaling_algorithm=F.ScalingAlgorithm.MXFP_E8M0_RU,
                swizzle_type="BAD_SWIZZLE",
            )
        with pytest.raises(ValueError):
            F.quantize_tensor(
                x_dual,
                dim=(0, 1),
                scaling_type=F.ScalingType.BlockWise1x32,
                qdata_dtype=torch.float8_e4m3fn,
                scaling_algorithm=F.ScalingAlgorithm.MXFP_E8M0_RU,
                swizzle_type=F.SwizzleType.NO_SWIZZLE,
                scaling_type_use_square_block_size=True,
            )
        with pytest.raises(ValueError):
            F.quantize_tensor(
                torch.ones((32, 16)),
                dim=(0, 1),
                scaling_type=F.ScalingType.BlockWise1x32,
                qdata_dtype=torch.float8_e4m3fn,
                scaling_algorithm=F.ScalingAlgorithm.MXFP_E8M0_RU,
                swizzle_type=F.SwizzleType.NO_SWIZZLE,
            )
        with pytest.raises(ValueError):
            F.quantize_tensor(
                torch.ones((16, 32)),
                dim=(0, 1),
                scaling_type=F.ScalingType.BlockWise1x32,
                qdata_dtype=torch.float8_e4m3fn,
                scaling_algorithm=F.ScalingAlgorithm.MXFP_E8M0_RU,
                swizzle_type=F.SwizzleType.SWIZZLE_32_4_4,
                scaling_type_use_square_block_size=True,
            )
        with pytest.raises(ValueError):
            F.quantize_tensor_dual(
                x_dual,
                dim=(0, 1),
                scaling_type=F.ScalingType.BlockWise1x32,
                qdata_dtype=torch.float8_e4m3fn,
                scaling_algorithm=F.ScalingAlgorithm.MXFP_E8M0_RU,
                swizzle_type=F.SwizzleType.SWIZZLE_32_4_4,
                scaling_type_use_square_block_size=True,
            )

        # 5. torch.ops.aten.{softshrink_backward, batch_norm, group_norm, layer_norm, rms_norm}
        g_in = torch.tensor([10.0, 20.0, 30.0])
        s_in = torch.tensor([-1.0, 0.2, 0.8])
        sb_res = torch.ops.aten.softshrink_backward(g_in, s_in, 0.5)
        assert sb_res.tolist() == [10.0, 0.0, 30.0]
        sb_out = torch.zeros((3,))
        assert (
            torch.ops.aten.softshrink_backward(g_in, s_in, lambd=0.5, out=sb_out)
            is sb_out
        )
        assert sb_out.tolist() == [10.0, 0.0, 30.0]
        assert torch.ops.aten.softshrink_backward(g_in).shape == (3,)

        bn_x = torch.ones((2, 4))
        assert torch.ops.aten.batch_norm(bn_x).shape == (2, 4)
        assert torch.ops.aten.batch_norm(torch.tensor([1.0])).shape == (1,)
        assert torch.ops.aten.group_norm(bn_x, 2).shape == (2, 4)
        assert torch.ops.aten.group_norm(bn_x).shape == (2, 4)
        assert torch.ops.aten.layer_norm(bn_x, [4]).shape == (2, 4)
        assert torch.ops.aten.layer_norm(bn_x).shape == (2, 4)
        assert torch.ops.aten.rms_norm(bn_x, [4]).shape == (2, 4)
        assert torch.ops.aten.rms_norm(bn_x, [4], None, 1e-5).shape == (2, 4)
        assert torch.ops.aten.rms_norm(bn_x).shape == (2, 4)
