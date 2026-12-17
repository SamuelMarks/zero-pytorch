"""Wave 3B v2.15.0 tests covering `Module.register_buffer` `__getattr__`/`__setattr__`, strict `Parameter` annotations, `RotaryPositionalEmbeddings(seq_dim=...)`, zero-centered `RMSNorm`, list-Constant-free causal SDPA, `nn.GroupedQueryAttention` 23-backend lowering, `ZERO_TORCH_LAYOUT_SPEC`, and `hydrate_torch_module_from_archive`."""

from __future__ import annotations

import pytest
from ml_switcheroo_compiler import (
    ConvKernelLayout,
    FrozenTensorArchive,
    SpatialLayout,
)
from ml_switcheroo_compiler.backends.common.domain_eager_helpers import (
    lower_graph_for_backend,
    normalize_graph_input_nodes,
    sanitize_graph_node_identifiers,
)
from ml_switcheroo_compiler.backends.edge.onnx import ONNXCodeGenerator
from ml_switcheroo_compiler.backends.registry import BackendRegistry, get_active_backend
from ml_switcheroo_compiler.contracts import trace_functionalized_module_to_proven_graph
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.interpreter.environment import as_eval_value
from ml_switcheroo_compiler.verification import (
    build_seeded_tensor_archive,
    upgrade_logical_graph_to_fully_verified,
    validate_edge_artifact,
)
from ml_switcheroo_ir import DType as IRDType
from ml_switcheroo_ir import Err, Ok, TensorSpec

import zero_torch as torch
import zero_torch.nn.functional as F
from zero_torch import nn
from zero_torch._algebra import (
    ZERO_TORCH_DIALECT_CONTRACT,
    ZERO_TORCH_LAYOUT_SPEC,
    TorchLayoutSpec,
    hydrate_torch_module_from_archive,
)
from zero_torch._algebra.pipeline import _OnnxEvalBackendAdapter
from zero_torch.tensor import Tensor

ALL_23_BACKENDS: tuple[str, ...] = (
    "pure_python",
    "numpy",
    "jax",
    "pytorch",
    "tensorflow",
    "keras",
    "mlx",
    "dask",
    "numba",
    "cupy",
    "sparse",
    "awkward",
    "dpnp",
    "pyarrow_compute",
    "llvm_cpp",
    "cuda",
    "rocm",
    "metal",
    "webgpu",
    "edge_wasm_simd",
    "edge_webgl",
    "edge_onnx",
    "edge_stablehlo",
)

EDGE_VALIDATED_BACKENDS: frozenset[str] = frozenset(
    {
        "edge_onnx",
        "edge_stablehlo",
        "edge_wasm_simd",
        "webgpu",
        "edge_webgl",
    }
)


def test_register_buffer_getattr_setattr_and_strict_parameter_annotations() -> None:
    """Verifies direct `self.<buf>` resolution after `register_buffer`, consistent `__setattr__` updates, and non-optional `weight: Parameter` annotations."""
    assert torch.__version__ == "2.15.0"

    class BufferCarrier(nn.Module):
        """Module registering persistent and non-persistent buffers without direct `self.<attr> = ...` assignment."""

        cos_cached: Tensor
        ephemeral: Tensor

        def __init__(self) -> None:
            """Initializes `BufferCarrier` with `cos_cached` and `ephemeral` buffers."""
            super().__init__()
            self.register_buffer("cos_cached", torch.tensor([1.0, 0.5]))
            self.register_buffer(
                "ephemeral", torch.tensor([2.0, 3.0]), persistent=False
            )

        def forward(self, x: Tensor) -> Tensor:
            """Combines `x` with registered buffers looked up via `Module.__getattr__`.

            Args:
                x: Input tensor of shape `(2,)`.

            Returns:
                Shifted tensor of shape `(2,)`.
            """
            return x + self.cos_cached + self.ephemeral

    mod = BufferCarrier()
    assert isinstance(mod.cos_cached, Tensor)
    assert mod.cos_cached.tolist() == [1.0, 0.5]
    assert mod(torch.tensor([10.0, 20.0])).tolist() == [13.0, 23.5]

    # Reassign persistent buffer via attribute syntax and verify `_buffers` stays synchronized
    replacement_cos = torch.tensor([4.0, 5.0])
    mod.cos_cached = replacement_cos
    assert mod._buffers["cos_cached"] is replacement_cos
    assert mod.cos_cached is replacement_cos

    # Reassign non-persistent buffer, then replace with non-Tensor scalar, and clear persistent buffer with None
    replacement_eph = torch.tensor([6.0, 7.0])
    mod.ephemeral = replacement_eph
    assert "ephemeral" in mod._non_persistent_buffers_set
    assert mod.ephemeral is replacement_eph
    mod.ephemeral = torch.tensor([8.0, 9.0])
    dyn_buf = nn.Module()
    dyn_buf.register_buffer("ephemeral", torch.tensor([2.0, 3.0]), persistent=False)
    dyn_buf.ephemeral = 42
    assert "ephemeral" not in dyn_buf._buffers
    assert "ephemeral" not in dyn_buf._non_persistent_buffers_set
    assert dyn_buf.ephemeral == 42

    dyn_buf.register_buffer("cos_cached", torch.tensor([1.0, 2.0]))
    dyn_buf.cos_cached = None
    assert "cos_cached" not in dyn_buf._buffers
    assert dyn_buf.cos_cached is None

    # Dynamic post-init parameter and child module registration, reassignment, and non-Tensor/Module eviction
    dyn = nn.Module()
    p1 = nn.Parameter(torch.tensor([1.0, 2.0]))
    p2 = nn.Parameter(torch.tensor([3.0, 4.0]))
    dyn.dyn_param = p1
    assert dyn._parameters["dyn_param"] is p1
    assert dyn.dyn_param is p1
    dyn.dyn_param = p2
    assert dyn._parameters["dyn_param"] is p2
    assert dyn.dyn_param is p2
    dyn.dyn_param = 7
    assert "dyn_param" not in dyn._parameters
    assert dyn.dyn_param == 7

    c1 = nn.Linear(2, 2)
    c2 = nn.Linear(2, 3)
    dyn.dyn_child = c1
    assert dyn._modules["dyn_child"] is c1
    assert dyn.dyn_child is c1
    dyn.dyn_child = c2
    assert dyn._modules["dyn_child"] is c2
    assert dyn.dyn_child is c2
    dyn.dyn_child = "not_a_module"
    assert "dyn_child" not in dyn._modules
    assert dyn.dyn_child == "not_a_module"

    # Reassignment when static slot already exists on instance or class (`_has_static_attr_slot == True`)
    slot_mod = nn.Module()
    slot_mod.pre_slot = None
    slot_p = nn.Parameter(torch.ones((2,)))
    slot_mod.pre_slot = slot_p
    assert slot_mod._parameters["pre_slot"] is slot_p
    slot_c = nn.ReLU()
    slot_mod.pre_slot = slot_c
    assert slot_mod._modules["pre_slot"] is slot_c
    assert "pre_slot" not in slot_mod._parameters
    slot_mod.register_buffer("pre_slot", torch.zeros((2,)))
    slot_mod.pre_slot = torch.ones((2,))
    assert slot_mod._buffers["pre_slot"].tolist() == [1.0, 1.0]

    with pytest.raises(AttributeError):
        _missing = dyn.definitely_missing_attribute
        assert _missing is not None

    # Strict `weight: Parameter` annotations (zero `| None` narrowing boilerplate needed)
    lin = nn.Linear(4, 2)
    bilin = nn.Bilinear(3, 4, 2)
    emb = nn.Embedding(6, 4)
    emb_bag = nn.EmbeddingBag(6, 4)
    lin_w: nn.Parameter = lin.weight
    bilin_w: nn.Parameter = bilin.weight
    emb_w: nn.Parameter = emb.weight
    emb_bag_w: nn.Parameter = emb_bag.weight
    assert lin_w.shape == (2, 4)
    assert bilin_w.shape == (2, 3, 4)
    assert emb_w.shape == (6, 4)
    assert emb_bag_w.shape == (6, 4)


def test_rope_seq_dim_and_zero_centered_rmsnorm() -> None:
    """Verifies `RotaryPositionalEmbeddings` across `seq_dim=1` `(B, T, H, D)` and `seq_dim=-2` `(B, H, T, D)` (including `T == H` and `input_pos`) and `RMSNorm(zero_centered=True)`."""
    torch.manual_seed(11)
    # Test with T == H == 4 to guarantee zero axis-ambiguity between head dim and sequence dim
    x_bthd = torch.randn((2, 4, 4, 6))
    x_bhtd = x_bthd.transpose(1, 2)

    rope_default = nn.RotaryPositionalEmbeddings(dim=6, max_seq_len=16, base=10000.0)
    rope_seq1 = nn.RotaryPositionalEmbeddings(
        dim=6, max_seq_len=16, base=10000.0, seq_dim=1
    )

    out_bhtd = rope_default(x_bhtd, seq_dim=-2)
    out_bhtd_pos2 = rope_default(x_bhtd, seq_dim=2)
    out_bthd_kw = rope_default(x_bthd, seq_dim=1)
    out_bthd_init = rope_seq1(x_bthd)

    assert torch.allclose(out_bhtd, out_bhtd_pos2, atol=1e-6)
    assert torch.allclose(out_bthd_kw, out_bthd_init, atol=1e-6)
    assert torch.allclose(out_bthd_kw.transpose(1, 2), out_bhtd, atol=1e-6)

    # Also test 1-D `(T,)` and 2-D `(B, T)` `input_pos` with both `seq_dim=1` and `seq_dim=-2`
    pos_1d = torch.tensor([0, 1, 2, 3], dtype=DType.int64)
    pos_2d = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=DType.int64)
    assert torch.allclose(
        rope_default(x_bthd, input_pos=pos_1d, seq_dim=1).transpose(1, 2),
        rope_default(x_bhtd, input_pos=pos_1d, seq_dim=-2),
        atol=1e-6,
    )
    assert torch.allclose(
        rope_default(x_bthd, input_pos=pos_2d, seq_dim=1).transpose(1, 2),
        rope_default(x_bhtd, input_pos=pos_2d, seq_dim=-2),
        atol=1e-6,
    )

    # AoT compilation of `RotaryPositionalEmbeddings(seq_dim=1)` and `RotaryPositionalEmbeddings(seq_dim=-2)`
    rope_seq1.eval()
    rope_default.eval()
    aot_bthd = torch.compile(rope_seq1)(x_bthd)
    aot_bhtd = torch.compile(rope_default)(x_bhtd)
    assert isinstance(aot_bthd, Tensor) and isinstance(aot_bhtd, Tensor)
    assert torch.allclose(aot_bthd, out_bthd_init, atol=1e-5)
    assert torch.allclose(aot_bhtd, out_bhtd, atol=1e-5)

    # Zero-centered Gemma-4 RMSNorm: `(1.0 + weight)` vs standard `weight`
    x_norm = torch.tensor([[2.0, -2.0, 2.0, -2.0]])
    rms_std = nn.RMSNorm(4, eps=0.0, zero_centered=False)
    rms_zc = nn.RMSNorm(4, eps=0.0, zero_centered=True)
    rms_no_aff = nn.RMSNorm(4, eps=0.0, elementwise_affine=False, zero_centered=True)
    # At init, `rms_zc.weight` is 0.0 so `(1.0 + 0.0) == 1.0`, matching unit-initialized `rms_std`
    assert torch.allclose(rms_std(x_norm), rms_zc(x_norm), atol=1e-6)
    assert torch.allclose(rms_std(x_norm), rms_no_aff(x_norm), atol=1e-6)

    offset_w = torch.tensor([0.5, -0.25, 0.0, 1.0])
    assert rms_zc.weight is not None and rms_std.weight is not None
    rms_zc.weight.copy_(offset_w)
    rms_std.weight.copy_(1.0 + offset_w)
    assert torch.allclose(rms_zc(x_norm), rms_std(x_norm), atol=1e-6)

    # Exercise odd-width (7 -> 3 -> 1) and multi-axis (2, 2) traced RMSNorm branches
    rms_odd = nn.RMSNorm(7, eps=1e-5, zero_centered=True)
    rms_odd.eval()
    x_odd = torch.randn((2, 7))
    aot_odd = torch.compile(rms_odd)(x_odd)
    assert isinstance(aot_odd, Tensor)
    assert torch.allclose(rms_odd(x_odd), aot_odd, atol=1e-5)

    rms_2d = nn.RMSNorm((2, 2), eps=1e-5)
    rms_2d.eval()
    x_2d = torch.randn((2, 2, 2))
    aot_2d = torch.compile(rms_2d)(x_2d)
    assert isinstance(aot_2d, Tensor)
    assert torch.allclose(rms_2d(x_2d), aot_2d, atol=1e-5)


def test_traced_causal_sdpa_eliminates_list_constants() -> None:
    """Verifies traced `F.scaled_dot_product_attention(..., is_causal=True)` emits zero list-`Constant` nodes across L=1, L=3, and L=4."""

    class CausalSdpaModule(nn.Module):
        """Stateless wrapper around `F.scaled_dot_product_attention(..., is_causal=True, enable_gqa=True)`."""

        def forward(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
            """Computes causal GQA SDPA.

            Args:
                q: Query tensor `(B, H_q, L, D)`.
                k: Key tensor `(B, H_kv, S, D)`.
                v: Value tensor `(B, H_kv, S, D)`.

            Returns:
                Attention output `(B, H_q, L, D)`.
            """
            return F.scaled_dot_product_attention(
                q, k, v, is_causal=True, enable_gqa=True
            )

    sdpa_mod = CausalSdpaModule()
    sdpa_mod.eval()
    for seq_l in (1, 3, 4):
        q_in = torch.randn((1, 4, seq_l, 4))
        k_in = torch.randn((1, 2, seq_l, 4))
        v_in = torch.randn((1, 2, seq_l, 4))
        proven_res = trace_functionalized_module_to_proven_graph(
            ZERO_TORCH_DIALECT_CONTRACT,
            sdpa_mod,
            [
                TensorSpec(shape=(1, 4, seq_l, 4), dtype=IRDType.float32),
                TensorSpec(shape=(1, 2, seq_l, 4), dtype=IRDType.float32),
                TensorSpec(shape=(1, 2, seq_l, 4), dtype=IRDType.float32),
            ],
            name=f"CausalSDPA_L{seq_l}",
        )
        assert isinstance(proven_res, Ok)
        list_constants = [
            node
            for node in proven_res.value.graph.nodes.values()
            if node.op_type == "Constant"
            and isinstance(node.attributes.get("value"), (list, tuple))
        ]
        assert list_constants == []
        aot_out = torch.compile(sdpa_mod)(q_in, k_in, v_in)
        assert isinstance(aot_out, Tensor)
        assert torch.allclose(sdpa_mod(q_in, k_in, v_in), aot_out, atol=1e-5)


def test_grouped_query_attention_validation_and_23_backend_lowering() -> None:
    """Verifies `nn.GroupedQueryAttention` constructor validation, buffer capture, and lowering across all 23 `BackendRegistry` targets."""
    with pytest.raises(ValueError, match="num_heads"):
        nn.GroupedQueryAttention(embed_dim=8, num_heads=0)
    with pytest.raises(ValueError, match="divisible by num_kv_heads"):
        nn.GroupedQueryAttention(embed_dim=8, num_heads=4, num_kv_heads=3)
    with pytest.raises(ValueError, match="divisible by num_heads"):
        nn.GroupedQueryAttention(embed_dim=10, num_heads=4)
    with pytest.raises(ValueError, match="head_dim must be positive"):
        nn.GroupedQueryAttention(embed_dim=8, num_heads=4, head_dim=0)

    # Exercise non-QK-norm, non-RoPE, explicit attn_mask, cross-attention, and runtime `is_causal` override
    gqa_plain = nn.GroupedQueryAttention(
        embed_dim=8,
        num_heads=2,
        bias=True,
        use_qk_norm=False,
        rope_theta=None,
        max_seq_len=8,
        is_causal=False,
    )
    x_q = torch.randn((1, 3, 8))
    x_kv = torch.randn((1, 3, 8))
    explicit_mask = torch.zeros((1, 1, 3, 3))
    assert gqa_plain(x_q, key=x_kv, value=x_kv, attn_mask=explicit_mask).shape == (
        1,
        3,
        8,
    )
    assert gqa_plain(x_q).shape == (1, 3, 8)
    assert gqa_plain(x_q, is_causal=True).shape == (1, 3, 8)

    # Full Gemma-4 / Qwen-3 causal GQA with QK-RMSNorm + RoPE + buffer-backed `causal_bias`
    torch.manual_seed(19)
    gqa = nn.GroupedQueryAttention(
        embed_dim=8,
        num_heads=4,
        num_kv_heads=2,
        head_dim=2,
        bias=False,
        use_qk_norm=True,
        qk_norm_eps=1e-6,
        qk_zero_centered_rmsnorm=True,
        rope_theta=10000.0,
        max_seq_len=16,
        is_causal=True,
    )
    gqa.eval()
    buf_dict = dict(gqa.named_buffers())
    assert "causal_bias" in buf_dict
    assert gqa.causal_bias.shape == (1, 1, 16, 16)
    assert "rope.cos_cached" in buf_dict
    assert "rope.sin_cached" in buf_dict

    x_in = torch.randn((1, 4, 8))
    eager_out = gqa(x_in)
    compiled_out = torch.compile(gqa)(x_in)
    assert isinstance(compiled_out, Tensor)
    assert torch.allclose(eager_out, compiled_out, atol=1e-5)

    traced_res = trace_functionalized_module_to_proven_graph(
        ZERO_TORCH_DIALECT_CONTRACT,
        gqa,
        [TensorSpec(shape=(1, 4, 8), dtype=IRDType.float32)],
        name="GroupedQueryAttention23",
    )
    assert isinstance(traced_res, Ok)
    verified_res = upgrade_logical_graph_to_fully_verified(
        traced_res.value.thaw(),
        workload="gqa_23",
        dialect="zero_torch",
    )
    assert isinstance(verified_res, Ok)
    verified_graph = verified_res.value

    for backend_name in ALL_23_BACKENDS:
        avail = BackendRegistry.detect_runtime_availability(backend_name)
        assert avail.registered is True
        assert avail.codegen_available is True

        sanitized = sanitize_graph_node_identifiers(verified_graph.thaw())
        lowered = normalize_graph_input_nodes(
            lower_graph_for_backend(sanitized, backend_name)
        )
        gen_cls = BackendRegistry.get(backend_name)
        generator = gen_cls(lowered)
        payload: str | bytes = (
            generator.serialize_model_to_bytes()
            if isinstance(generator, ONNXCodeGenerator)
            else generator.generate()
        )
        assert len(payload) > 0
        if backend_name in EDGE_VALIDATED_BACKENDS:
            edge_res = validate_edge_artifact(backend_name, payload)
            assert isinstance(edge_res, Ok)
            assert edge_res.value.signature_valid is True


def test_layout_spec_and_hydrate_torch_module_from_archive() -> None:
    """Verifies `ZERO_TORCH_LAYOUT_SPEC` and `hydrate_torch_module_from_archive` across `Ok` and all `Err` branches."""
    assert isinstance(ZERO_TORCH_LAYOUT_SPEC, TorchLayoutSpec)
    assert ZERO_TORCH_LAYOUT_SPEC.activation_layout is SpatialLayout.NCHW
    assert ZERO_TORCH_LAYOUT_SPEC.conv_kernel_layout is ConvKernelLayout.OIHW
    assert ZERO_TORCH_LAYOUT_SPEC.linear_weight_transposed is True

    class TinyHydratedCNN(nn.Module):
        """`NCHW` CNN with `Conv2d -> BatchNorm2d(eval) -> ReLU -> Flatten -> Linear` plus scalar scale parameter."""

        def __init__(self) -> None:
            """Initializes `TinyHydratedCNN`."""
            super().__init__()
            self.conv = nn.Conv2d(2, 2, kernel_size=2, bias=True)
            self.bn = nn.BatchNorm2d(2)
            self.fc = nn.Linear(2 * 2 * 2, 3, bias=True)
            self.gain = nn.Parameter(torch.tensor(1.0))

        def forward(self, x: Tensor) -> Tensor:
            """Runs `NCHW` forward pass.

            Args:
                x: Input tensor of shape `(B, 2, 3, 3)`.

            Returns:
                Output logits of shape `(B, 3)`.
            """
            h = F.relu(self.bn(self.conv(x)))
            flat = h.reshape(h.shape[0], 8)
            return self.fc(flat) * self.gain

    cnn_template = TinyHydratedCNN()
    cnn_template.eval()
    archive = build_seeded_tensor_archive(
        {
            "conv_w": (2, 2, 2, 2),
            "conv_b": (2,),
            "bn_scale": (2,),
            "bn_bias": (2,),
            "bn_mean": (2,),
            "bn_var": (2,),
            "fc_w": (8, 3),
            "fc_b": (3,),
            "gain_s": (),
        },
        seed=123,
    )
    raw_entries = archive.to_dict()
    positive_var_archive = FrozenTensorArchive.from_dict(
        {
            **raw_entries,
            "bn_var": tuple(abs(v) + 0.5 for v in raw_entries["bn_var"]),
        }
    )

    mapping = {
        "conv.weight": "conv_w",
        "conv.bias": "conv_b",
        "bn.weight": "bn_scale",
        "bn.bias": "bn_bias",
        "bn.running_mean": "bn_mean",
        "bn.running_var": "bn_var",
        "fc.weight": "fc_w",
        "fc.bias": "fc_b",
        "gain": "gain_s",
    }
    hyd_res = hydrate_torch_module_from_archive(
        cnn_template,
        positive_var_archive,
        mapping,
        transpose_linear=("fc.weight",),
        permute_conv_hwio_to_oihw=("conv.weight",),
        flatten_nhwc_to_nchw_linear={"fc.weight": (2, 2, 2)},
    )
    assert isinstance(hyd_res, Ok)
    hydrated_cnn = hyd_res.value
    hydrated_cnn.eval()

    # Also verify archive-key lookup path in `flatten_nhwc_to_nchw_linear` produces identical weights
    hyd_by_archive_key = hydrate_torch_module_from_archive(
        cnn_template,
        positive_var_archive,
        mapping,
        transpose_linear=("fc_w",),
        permute_conv_hwio_to_oihw=("conv_w",),
        flatten_nhwc_to_nchw_linear={"fc_w": (2, 2, 2)},
    )
    assert isinstance(hyd_by_archive_key, Ok)
    hyd_cnn2 = hyd_by_archive_key.value
    hyd_cnn2.eval()
    sample_img = torch.randn((2, 2, 3, 3))
    assert torch.allclose(hydrated_cnn(sample_img), hyd_cnn2(sample_img), atol=1e-6)

    # Error branch 1: unknown module parameter/buffer target key
    err_unknown_target = hydrate_torch_module_from_archive(
        cnn_template,
        positive_var_archive,
        {"nonexistent.weight": "conv_w"},
    )
    assert isinstance(err_unknown_target, Err)

    # Error branch 2: unknown archive entry key
    err_unknown_archive = hydrate_torch_module_from_archive(
        cnn_template,
        positive_var_archive,
        {"conv.bias": "missing_archive_entry"},
    )
    assert isinstance(err_unknown_archive, Err)

    # Error branch 3: element count mismatch
    err_numel = hydrate_torch_module_from_archive(
        cnn_template,
        positive_var_archive,
        {"conv.bias": "fc_b"},
    )
    assert isinstance(err_numel, Err)

    # Error branch 4: `permute_conv_hwio_to_oihw` requested on non-4D tensor
    err_conv_rank = hydrate_torch_module_from_archive(
        cnn_template,
        positive_var_archive,
        {"fc.weight": "fc_w"},
        permute_conv_hwio_to_oihw=("fc.weight",),
    )
    assert isinstance(err_conv_rank, Err)

    # Error branch 5: `transpose_linear` requested on non-2D tensor
    err_lin_rank = hydrate_torch_module_from_archive(
        cnn_template,
        positive_var_archive,
        {"conv.bias": "conv_b"},
        transpose_linear=("conv.bias",),
    )
    assert isinstance(err_lin_rank, Err)

    # Exercise `_OnnxEvalBackendAdapter` ONNX compatibility branches directly
    adapter = _OnnxEvalBackendAdapter(get_active_backend())
    arr_2x3 = as_eval_value(torch.ones((2, 3))._tensor.data)
    idx_1d = as_eval_value(torch.tensor([1, 0], dtype=DType.int64)._tensor.data)
    assert Tensor(adapter.execute_op("Gather", arr_2x3, idx_1d, axis=0)).shape == (
        2,
        3,
    )
    assert Tensor(adapter.execute_op("Transpose", arr_2x3, perm=[1, 0])).shape == (
        3,
        2,
    )
    assert Tensor(adapter.execute_op("Reshape", arr_2x3, shape=[3, 2])).shape == (
        3,
        2,
    )
    assert Tensor(
        adapter.execute_op("ReduceSum", arr_2x3, axes=[0], keepdims=1)
    ).shape == (1, 3)
    lhs_4d = as_eval_value(torch.ones((1, 1, 3, 3))._tensor.data)
    rhs_4d = as_eval_value(torch.ones((1, 1, 2, 2))._tensor.data)
    assert Tensor(
        adapter.execute_op(
            "ConvGeneralDilated",
            lhs_4d,
            rhs_4d,
            window_strides=[1, 1],
            padding="VALID",
            lhs_dilation=[1, 1],
            rhs_dilation=[1, 1],
            feature_group_count=1,
        )
    ).shape == (1, 1, 2, 2)
    lhs_3d = as_eval_value(torch.ones((1, 1, 3))._tensor.data)
    rhs_3d = as_eval_value(torch.ones((1, 1, 2))._tensor.data)
    assert Tensor(adapter.execute_op("ConvGeneralDilated", lhs_3d, rhs_3d)).shape == (
        1,
        1,
        2,
    )
