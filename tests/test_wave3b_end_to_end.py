"""End-to-end Wave 3B tests covering reflection-free `nn.Module` hierarchies, eager IR telemetry, compiler VJPs, `gradcheck`, `zero_torch.compile`, and `ZERO_TORCH_DIALECT_CONTRACT` across `MLP`, `CNN`, `NanoGPT`, `Gemma 4`, `Qwen 3`, and MNIST training."""

from __future__ import annotations

import os
from collections import OrderedDict

import pytest
from ml_switcheroo_compiler.contracts import (
    TensorTree,
    trace_functionalized_module_to_proven_graph,
)
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.errors import CompilerError, FrontendLiftFault
from ml_switcheroo_compiler.core.tensor import Tensor as SwitcherooTensor
from ml_switcheroo_compiler.interpreter.eager_ir import (
    eager_ir_audit_scope,
    get_eager_ir_proven_graphs,
    get_eager_ir_step_count,
    reset_eager_ir_telemetry,
)
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor, TracerSession
from ml_switcheroo_compiler.transforms.autodiff import grad_proven
from ml_switcheroo_ir import DType as IRDType
from ml_switcheroo_ir import Err, Ok, TensorSpec

import zero_torch as torch
import zero_torch.nn.functional as F
from zero_torch import nn, optim
from zero_torch._algebra import ZERO_TORCH_DIALECT_CONTRACT, functionalize_torch_module
from zero_torch._tensor_views import SymbolicDim
from zero_torch._types import _require_not_none
from zero_torch.tensor import Tensor


class MultiLayerMLP(nn.Module):
    """Two-layer MLP with `BatchNorm1d` and `ReLU`."""

    def __init__(self, in_dim: int = 8, hidden_dim: int = 6, out_dim: int = 4) -> None:
        """Initializes `MultiLayerMLP`.

        Args:
            in_dim: Input feature dimension.
            hidden_dim: Hidden feature dimension.
            out_dim: Output class dimension.
        """
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: Tensor) -> Tensor:
        """Runs forward pass through linear, batch norm, ReLU, and output projection.

        Args:
            x: Input tensor of shape `(B, in_dim)`.

        Returns:
            Logits tensor of shape `(B, out_dim)`.
        """
        return self.fc2(self.act(self.bn1(self.fc1(x))))


class NCHWConvNet(nn.Module):
    """Multi-layer `NCHW` CNN with `Conv2d`, `BatchNorm2d`, `MaxPool2d`, and `Linear` head."""

    def __init__(self, num_classes: int = 4) -> None:
        """Initializes `NCHWConvNet`.

        Args:
            num_classes: Number of output classes.
        """
        super().__init__()
        self.conv1 = nn.Conv2d(1, 2, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(2)
        self.pool = nn.MaxPool2d(2, 2)
        self.head = nn.Linear(2 * 3 * 3, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        """Applies `Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d -> Flatten -> Linear`.

        Args:
            x: Input image tensor of shape `(B, 1, 6, 6)`.

        Returns:
            Class logits of shape `(B, num_classes)`.
        """
        h = self.pool(F.relu(self.bn1(self.conv1(x))))
        h_t = h[0] if isinstance(h, tuple) else h
        flat = h_t.reshape(h_t.shape[0], 2 * 3 * 3)
        return self.head(flat)


class TinyNanoGPT(nn.Module):
    """Causal Transformer (`NanoGPT`) with `Embedding`, `MultiheadAttention`, `LayerNorm`, and tied LM head."""

    def __init__(
        self,
        vocab_size: int = 12,
        seq_len: int = 4,
        d_model: int = 8,
        n_heads: int = 2,
    ) -> None:
        """Initializes `TinyNanoGPT` with tied token embeddings and output projection.

        Args:
            vocab_size: Token vocabulary size.
            seq_len: Maximum sequence length.
            d_model: Embedding and hidden dimension.
            n_heads: Number of attention heads.
        """
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Parameter(torch.randn((1, seq_len, d_model)) * 0.05)
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx: Tensor) -> Tensor:
        """Computes causal language-modeling logits for token indices `idx`.

        Args:
            idx: Integer token IDs of shape `(B, T)`.

        Returns:
            Vocabulary logits of shape `(B, T, vocab_size)`.
        """
        seq_t = int(idx.shape[1])
        x = self.tok_emb(idx) + self.pos_emb[:, :seq_t, :]
        h1 = self.ln1(x)
        attn_out, _ = self.attn(h1, h1, h1, need_weights=False, is_causal=True)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return self.lm_head(self.ln_f(x))


class TinyGemma4Block(nn.Module):
    """Gemma-4-style decoder model using `RMSNorm`, `RotaryPositionalEmbeddings`, GQA `scaled_dot_product_attention`, and GeGLU."""

    def __init__(
        self,
        vocab_size: int = 12,
        d_model: int = 8,
        n_heads: int = 4,
        n_kv_heads: int = 2,
    ) -> None:
        """Initializes `TinyGemma4Block`.

        Args:
            vocab_size: Vocabulary size.
            d_model: Model hidden size.
            n_heads: Query head count.
            n_kv_heads: Key/value head count (`n_heads % n_kv_heads == 0`).
        """
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.emb = nn.Embedding(vocab_size, d_model)
        self.norm1 = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.rope = nn.RotaryPositionalEmbeddings(dim=self.head_dim, max_seq_len=16)
        self.norm2 = nn.RMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.up_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.down_proj = nn.Linear(d_model * 2, d_model, bias=False)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: Tensor) -> Tensor:
        """Computes Gemma-4 decoder forward logits.

        Args:
            idx: Token IDs of shape `(B, T)`.

        Returns:
            Logits of shape `(B, T, vocab_size)`.
        """
        bsz = idx.shape[0]
        seq_t = int(idx.shape[1])
        x = self.emb(idx)
        h = self.norm1(x)
        q = (
            self.q_proj(h)
            .reshape(bsz, seq_t, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(h)
            .reshape(bsz, seq_t, self.n_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(h)
            .reshape(bsz, seq_t, self.n_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        q = self.rope(q)
        k = self.rope(k)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        attn_merged = attn.transpose(1, 2).reshape(
            bsz, seq_t, self.n_heads * self.head_dim
        )
        x = x + self.o_proj(attn_merged)
        m = self.norm2(x)
        geglu = F.gelu(self.gate_proj(m)) * self.up_proj(m)
        x = x + self.down_proj(geglu)
        return self.head(x)


class TinyQwen3Block(nn.Module):
    """Qwen-3-style decoder model with `RMSNorm`, QK-RMSNorm, `RotaryPositionalEmbeddings`, GQA, and SwiGLU."""

    def __init__(
        self,
        vocab_size: int = 12,
        d_model: int = 8,
        n_heads: int = 4,
        n_kv_heads: int = 2,
    ) -> None:
        """Initializes `TinyQwen3Block`.

        Args:
            vocab_size: Vocabulary size.
            d_model: Hidden dimension.
            n_heads: Number of query heads.
            n_kv_heads: Number of KV heads.
        """
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.emb = nn.Embedding(vocab_size, d_model)
        self.in_norm = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=True)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.rope = nn.RotaryPositionalEmbeddings(
            dim=self.head_dim, max_seq_len=16, base=1000000.0
        )
        self.post_norm = nn.RMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.up_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.down_proj = nn.Linear(d_model * 2, d_model, bias=False)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.emb.weight

    def forward(self, idx: Tensor) -> Tensor:
        """Computes Qwen-3 decoder forward logits.

        Args:
            idx: Token IDs of shape `(B, T)`.

        Returns:
            Logits of shape `(B, T, vocab_size)`.
        """
        bsz = idx.shape[0]
        seq_t = int(idx.shape[1])
        x = self.emb(idx)
        h = self.in_norm(x)
        q = self.q_norm(
            self.q_proj(h).reshape(bsz, seq_t, self.n_heads, self.head_dim)
        ).transpose(1, 2)
        k = self.k_norm(
            self.k_proj(h).reshape(bsz, seq_t, self.n_kv_heads, self.head_dim)
        ).transpose(1, 2)
        v = (
            self.v_proj(h)
            .reshape(bsz, seq_t, self.n_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        q = self.rope(q)
        k = self.rope(k)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        x = x + self.o_proj(
            attn.transpose(1, 2).reshape(bsz, seq_t, self.n_heads * self.head_dim)
        )
        m = self.post_norm(x)
        swiglu = F.silu(self.gate_proj(m)) * self.up_proj(m)
        x = x + self.down_proj(swiglu)
        return self.lm_head(x)


def test_reflection_free_module_hierarchy_and_containers() -> None:
    """Verifies Workstream 1 reflection-free `_ACTIVE_TORCH_MODULE_INIT_STACK` tracking, pre-built args, containers, and tied weights."""
    prebuilt_bn = nn.BatchNorm1d(4)
    prebuilt_param = nn.Parameter(torch.ones((4,)))

    class CompositeNet(nn.Module):
        """Composite module testing pre-built args, `ModuleList`, `ModuleDict`, `Sequential`, and weight tying."""

        def __init__(self, ext_bn: nn.BatchNorm1d, scale_p: nn.Parameter) -> None:
            """Initializes `CompositeNet`.

            Args:
                ext_bn: Pre-built `BatchNorm1d` passed into `__init__`.
                scale_p: Pre-built `Parameter` passed into `__init__`.
            """
            super().__init__()
            self.ext_bn = ext_bn
            self.scale = scale_p
            local_tmp = nn.Linear(4, 4)
            self.seq = nn.Sequential(
                OrderedDict([("first", local_tmp), ("act", nn.ReLU())])
            )
            self.blocks = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])
            self.heads = nn.ModuleDict({"cls": nn.Linear(4, 2)})
            self.emb = nn.Embedding(6, 4)
            self.out = nn.Linear(4, 6, bias=False)
            self.out.weight = self.emb.weight

        def forward(self, x: Tensor) -> Tensor:
            """Computes forward pass through all registered submodules.

            Args:
                x: Input tensor of shape `(B, 4)`.

            Returns:
                Output tensor of shape `(B, 2)`.
            """
            h = self.seq(self.ext_bn(x) * self.scale)
            for blk in self.blocks:
                h = blk(h)
            return self.heads["cls"](h)

    net = CompositeNet(prebuilt_bn, prebuilt_param)
    param_names = [n for n, _ in net.named_parameters()]
    buf_names = [n for n, _ in net.named_buffers()]

    assert "scale" in param_names
    assert "ext_bn.weight" in param_names
    assert "seq.first.weight" in param_names
    assert "blocks.0.weight" in param_names
    assert "blocks.1.weight" in param_names
    assert "heads.cls.weight" in param_names
    assert "emb.weight" in param_names
    # Tied weight `out.weight is emb.weight` must be deduplicated in `named_parameters()`
    assert "out.weight" not in param_names
    assert "ext_bn.running_mean" in buf_names
    assert "ext_bn.running_var" in buf_names

    # `.eval()` and `.train()` must propagate across the entire hierarchy
    net.eval()
    assert net.training is False
    assert net.ext_bn.training is False
    assert net.blocks[0].training is False
    net.train()
    assert net.ext_bn.training is True

    # `state_dict()` and `load_state_dict()` round-trip across nested hierarchy
    sd = net.state_dict()
    assert "heads.cls.weight" in sd and "ext_bn.running_mean" in sd
    net2 = CompositeNet(nn.BatchNorm1d(4), nn.Parameter(torch.zeros((4,))))
    net2.load_state_dict(sd)
    x_test = torch.ones((2, 4))
    net.eval()
    net2.eval()
    assert torch.allclose(net(x_test), net2(x_test))


def test_eager_ir_telemetry_and_deterministic_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies eager execution routes through `evaluate_eager_op_ir` even with `SWITCHEROO_EAGER_MODE` unset and `manual_seed` is deterministic.

    Args:
        monkeypatch: Pytest environment patch fixture.
    """
    monkeypatch.delenv("SWITCHEROO_EAGER_MODE", raising=False)
    assert "SWITCHEROO_EAGER_MODE" not in os.environ

    reset_eager_ir_telemetry()
    with eager_ir_audit_scope():
        torch.manual_seed(12345)
        r1 = torch.randn((3, 4))
        u1 = torch.rand((3, 4))
        i1 = torch.randint(0, 10, (3, 4))
        s1 = torch.empty((4, 4))
        nn.init.sparse_(s1, sparsity=0.5, std=0.1)
        d1 = torch.empty((4, 2, 3, 3))
        nn.init.dirac_(d1, groups=2)
        prod = torch.matmul(r1, s1) + u1
        steps = get_eager_ir_step_count()
        graphs = get_eager_ir_proven_graphs()

    assert isinstance(r1._tensor, SwitcherooTensor)
    assert steps > 0
    assert len(graphs) > 0
    assert prod.shape == (3, 4)
    assert float(d1.sum().item().real) == 4.0

    torch.manual_seed(12345)
    r2 = torch.randn((3, 4))
    u2 = torch.rand((3, 4))
    i2 = torch.randint(0, 10, (3, 4))
    s2 = torch.empty((4, 4))
    nn.init.sparse_(s2, sparsity=0.5, std=0.1)
    assert r1.tolist() == r2.tolist()
    assert u1.tolist() == u2.tolist()
    assert i1.tolist() == i2.tolist()
    assert s1.tolist() == s2.tolist()


def test_aot_proven_graphs_grad_proven_and_compile_across_five_architectures() -> None:
    """Verifies `trace_functionalized_module_to_proven_graph`, `grad_proven`, and `torch.compile` on `MLP`, `CNN`, `NanoGPT`, `Gemma 4`, and `Qwen 3`."""
    torch.manual_seed(7)

    # 1. Multi-layer MLP (check BatchNorm buffer preservation + functional buffer updates)
    mlp = MultiLayerMLP(8, 6, 4)
    mlp_rm_before = _require_not_none(mlp.bn1.running_mean).tolist()
    mlp_proven_res = trace_functionalized_module_to_proven_graph(
        ZERO_TORCH_DIALECT_CONTRACT,
        mlp,
        [TensorSpec(shape=(2, 8), dtype=IRDType.float32)],
        name="MultiLayerMLP",
    )
    assert isinstance(mlp_proven_res, Ok)
    # Persistent BatchNorm running_mean must NOT be corrupted with ProxyTensor!
    assert not isinstance(
        _require_not_none(mlp.bn1.running_mean)._tensor.data, ProxyTensor
    )
    assert _require_not_none(mlp.bn1.running_mean).tolist() == mlp_rm_before

    mlp_grad_res = grad_proven(
        mlp_proven_res.value,
        wrt=["param_0", "input_0"],
        output_id=mlp_proven_res.value.graph.outputs[0],
    )
    assert isinstance(mlp_grad_res, Ok)

    mlp.eval()
    x_mlp = torch.randn((2, 8))
    compiled_mlp = torch.compile(mlp, name="CompiledMLP")
    out_mlp_eager = mlp(x_mlp)
    out_mlp_aot = compiled_mlp(x_mlp)
    assert isinstance(out_mlp_aot, Tensor)
    assert compiled_mlp.proven_graph is not None
    assert compiled_mlp.optimized_graph is not None
    # Hit compilation cache on second invocation
    out_mlp_aot_cached = compiled_mlp(x_mlp)
    assert isinstance(out_mlp_aot_cached, Tensor)
    assert torch.allclose(out_mlp_eager, out_mlp_aot, atol=1e-5)
    assert torch.allclose(out_mlp_eager, out_mlp_aot_cached, atol=1e-5)

    # 2. NCHW CNN (`Conv2d` + `BatchNorm2d` + `MaxPool2d`)
    cnn = NCHWConvNet(num_classes=4)
    cnn_proven_res = trace_functionalized_module_to_proven_graph(
        ZERO_TORCH_DIALECT_CONTRACT,
        cnn,
        [TensorSpec(shape=(2, 1, 6, 6), dtype=IRDType.float32)],
        name="NCHWConvNet",
    )
    assert isinstance(cnn_proven_res, Ok)
    assert not isinstance(
        _require_not_none(cnn.bn1.running_var)._tensor.data, ProxyTensor
    )
    cnn_grad_res = grad_proven(
        cnn_proven_res.value,
        wrt=["param_0", "input_0"],
        output_id=cnn_proven_res.value.graph.outputs[0],
    )
    assert isinstance(cnn_grad_res, Ok)
    cnn.eval()
    x_cnn = torch.randn((2, 1, 6, 6))
    out_cnn_aot = torch.compile(cnn)(x_cnn)
    assert isinstance(out_cnn_aot, Tensor)
    assert torch.allclose(cnn(x_cnn), out_cnn_aot, atol=1e-5)

    # 3. NanoGPT (Embedding with padding_idx + MultiheadAttention chunk(3) + causal mask + tied weights)
    gpt = TinyNanoGPT(vocab_size=12, seq_len=4, d_model=8, n_heads=2)
    gpt_proven_res = trace_functionalized_module_to_proven_graph(
        ZERO_TORCH_DIALECT_CONTRACT,
        gpt,
        [TensorSpec(shape=(2, 4), dtype=IRDType.int64)],
        name="TinyNanoGPT",
    )
    assert isinstance(gpt_proven_res, Ok)
    op_types_gpt = {n.op_type for n in gpt_proven_res.value.graph.nodes.values()}
    assert "Gather" in op_types_gpt
    assert "Split" in op_types_gpt
    assert "MatMul" in op_types_gpt
    gpt_grad_res = grad_proven(
        gpt_proven_res.value,
        wrt=["param_0"],
        output_id=gpt_proven_res.value.graph.outputs[0],
    )
    assert isinstance(gpt_grad_res, Ok)
    tokens = torch.tensor([[1, 2, 3, 0], [4, 5, 1, 2]], dtype=DType.int64)
    gpt.eval()
    out_gpt_aot = torch.compile(gpt)(tokens)
    assert isinstance(out_gpt_aot, Tensor)
    assert torch.allclose(gpt(tokens), out_gpt_aot, atol=1e-4)

    # 4. Gemma 4 (RMSNorm + RoPE + GQA + GeGLU)
    gemma = TinyGemma4Block(vocab_size=12, d_model=8, n_heads=4, n_kv_heads=2)
    gemma_proven_res = trace_functionalized_module_to_proven_graph(
        ZERO_TORCH_DIALECT_CONTRACT,
        gemma,
        [TensorSpec(shape=(2, 4), dtype=IRDType.int64)],
        name="TinyGemma4",
    )
    assert isinstance(gemma_proven_res, Ok)
    gemma_grad_res = grad_proven(
        gemma_proven_res.value,
        wrt=["param_0"],
        output_id=gemma_proven_res.value.graph.outputs[0],
    )
    assert isinstance(gemma_grad_res, Ok)
    gemma.eval()
    out_gemma_aot = torch.compile(gemma)(tokens)
    assert isinstance(out_gemma_aot, Tensor)
    assert torch.allclose(gemma(tokens), out_gemma_aot, atol=1e-4)

    # 5. Qwen 3 (RMSNorm + QK-Norm + RoPE + GQA + SwiGLU + tied weights)
    qwen = TinyQwen3Block(vocab_size=12, d_model=8, n_heads=4, n_kv_heads=2)
    qwen_proven_res = trace_functionalized_module_to_proven_graph(
        ZERO_TORCH_DIALECT_CONTRACT,
        qwen,
        [TensorSpec(shape=(2, 4), dtype=IRDType.int64)],
        name="TinyQwen3",
    )
    assert isinstance(qwen_proven_res, Ok)
    qwen_grad_res = grad_proven(
        qwen_proven_res.value,
        wrt=["param_0"],
        output_id=qwen_proven_res.value.graph.outputs[0],
    )
    assert isinstance(qwen_grad_res, Ok)
    qwen.eval()
    out_qwen_aot = torch.compile(qwen)(tokens)
    assert isinstance(out_qwen_aot, Tensor)
    assert torch.allclose(qwen(tokens), out_qwen_aot, atol=1e-4)


def test_autograd_vjps_and_gradcheck_comprehensive() -> None:
    """Verifies analytical vs numerical finite-difference Jacobians via `autograd.gradcheck` across all Wave 3B ops."""
    torch.manual_seed(42)

    # 1. Conv2d with stride, padding, dilation, groups, and bias
    x_c = Tensor(
        torch.randn((1, 2, 4, 4))._tensor, dtype=DType.float64, requires_grad=True
    )
    w_c = Tensor(
        torch.randn((2, 1, 2, 2))._tensor, dtype=DType.float64, requires_grad=True
    )
    b_c = Tensor(torch.randn((2,))._tensor, dtype=DType.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda x_in, w_in, b_in: F.conv2d(
            x_in, w_in, b_in, stride=1, padding=1, dilation=2, groups=2
        ),
        (x_c, w_c, b_c),
    )

    # Conv1d & Conv3d backward checks
    x_1d = Tensor(
        torch.randn((1, 2, 5))._tensor, dtype=DType.float64, requires_grad=True
    )
    w_1d = Tensor(
        torch.randn((2, 2, 3))._tensor, dtype=DType.float64, requires_grad=True
    )
    assert torch.autograd.gradcheck(
        lambda a, b: F.conv1d(a, b, stride=2, padding=1), (x_1d, w_1d)
    )
    x_3d = Tensor(
        torch.randn((1, 1, 3, 3, 3))._tensor, dtype=DType.float64, requires_grad=True
    )
    w_3d = Tensor(
        torch.randn((1, 1, 2, 2, 2))._tensor, dtype=DType.float64, requires_grad=True
    )
    b_3d = Tensor(torch.randn((1,))._tensor, dtype=DType.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b, c: F.conv3d(a, b, c), (x_3d, w_3d, b_3d)
    )

    # 2. Gather (including duplicate indices & smaller non-gather index dims) and IndexSelect
    x_g = Tensor(
        torch.randn((2, 4, 3))._tensor, dtype=DType.float64, requires_grad=True
    )
    idx_g = torch.tensor([[[0, 2], [2, 1], [1, 0]]], dtype=DType.int64)
    assert torch.autograd.gradcheck(lambda t_in: t_in.gather(1, idx_g), x_g)
    idx_sel = torch.tensor([2, 0, 2, 1], dtype=DType.int64)
    assert torch.autograd.gradcheck(lambda t_in: t_in.index_select(1, idx_sel), x_g)

    # 3. Embedding with duplicate tokens & padding_idx
    w_emb = Tensor(torch.randn((5, 3))._tensor, dtype=DType.float64, requires_grad=True)
    tok_ids = torch.tensor([[1, 0, 1], [3, 1, 0]], dtype=DType.int64)
    assert torch.autograd.gradcheck(
        lambda w_in: F.embedding(tok_ids, w_in, padding_idx=0), w_emb
    )

    # 4. 1D, 2D, 3D, and 4D broadcasted MatMul
    v1 = Tensor([1.5, -2.0, 0.5], dtype=DType.float64, requires_grad=True)
    v2 = Tensor([0.5, 1.25, -1.0], dtype=DType.float64, requires_grad=True)
    m2 = Tensor(torch.randn((2, 3, 2))._tensor, dtype=DType.float64, requires_grad=True)
    m3 = Tensor(torch.randn((2, 2, 3))._tensor, dtype=DType.float64, requires_grad=True)
    assert torch.autograd.gradcheck(torch.matmul, (v1, v2))
    assert torch.autograd.gradcheck(torch.matmul, (v1, m2))
    assert torch.autograd.gradcheck(torch.matmul, (m3, v1))
    m4_a = Tensor(
        torch.randn((2, 1, 3, 2))._tensor, dtype=DType.float64, requires_grad=True
    )
    m4_b = Tensor(
        torch.randn((1, 2, 2, 3))._tensor, dtype=DType.float64, requires_grad=True
    )
    assert torch.autograd.gradcheck(torch.matmul, (m4_a, m4_b))

    # 5. N-D Ellipsis / step-slicing & RoPE (`apply_rotary_emb` split-half and interleaved)
    x_rope = Tensor(
        torch.randn((1, 2, 3, 4))._tensor, dtype=DType.float64, requires_grad=True
    )
    cos_t = Tensor(torch.cos(torch.ones((3, 2)))._tensor, dtype=DType.float64)
    sin_t = Tensor(torch.sin(torch.ones((3, 2)))._tensor, dtype=DType.float64)
    assert torch.autograd.gradcheck(
        lambda xr: F.apply_rotary_emb(xr, cos_t, sin_t, interleaved=False), x_rope
    )
    assert torch.autograd.gradcheck(
        lambda xr: F.apply_rotary_emb(xr, cos_t, sin_t, interleaved=True), x_rope
    )

    # 6. Norms (`BatchNorm1d`, `LayerNorm`, `RMSNorm`) & GQA `scaled_dot_product_attention`
    x_norm = Tensor(
        torch.randn((3, 4))._tensor, dtype=DType.float64, requires_grad=True
    )
    w_norm = Tensor(torch.ones((4,))._tensor, dtype=DType.float64, requires_grad=True)
    b_norm = Tensor(torch.zeros((4,))._tensor, dtype=DType.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda xn, wn, bn: F.batch_norm(xn, None, None, wn, bn, True, 0.1, 1e-5),
        (x_norm, w_norm, b_norm),
    )
    assert torch.autograd.gradcheck(
        lambda xn, wn, bn: F.layer_norm(xn, (4,), wn, bn, 1e-5),
        (x_norm, w_norm, b_norm),
    )
    assert torch.autograd.gradcheck(
        lambda xn, wn: F.rms_norm(xn, (4,), wn, 1e-5),
        (x_norm, w_norm),
    )

    q_sdpa = Tensor(
        torch.randn((1, 4, 3, 2))._tensor, dtype=DType.float64, requires_grad=True
    )
    k_sdpa = Tensor(
        torch.randn((1, 2, 3, 2))._tensor, dtype=DType.float64, requires_grad=True
    )
    v_sdpa = Tensor(
        torch.randn((1, 2, 3, 2))._tensor, dtype=DType.float64, requires_grad=True
    )
    assert torch.autograd.gradcheck(
        lambda q_i, k_i, v_i: F.scaled_dot_product_attention(
            q_i, k_i, v_i, is_causal=True, enable_gqa=True
        ),
        (q_sdpa, k_sdpa, v_sdpa),
    )

    # 7. Second-order `gradgradcheck` and mismatch detection (`False` / `RuntimeError`)
    x_cubic = Tensor([1.2, -0.7], dtype=DType.float64, requires_grad=True)
    assert torch.autograd.gradgradcheck(lambda z: z * z * z, x_cubic)
    assert (
        torch.autograd.gradcheck(
            lambda z: (2.0 * z).detach(), x_cubic, raise_exception=False
        )
        is False
    )
    with pytest.raises(RuntimeError):
        torch.autograd.gradcheck(
            lambda z: (2.0 * z).detach(), x_cubic, raise_exception=True
        )


def test_synthetic_mnist_sgd_and_adam_training_convergence() -> None:
    """Verifies synthetic MNIST CNN training with `optim.SGD` and MLP training with `optim.Adam` strictly decrease cross-entropy loss."""
    torch.manual_seed(99)
    images = torch.randn((8, 1, 6, 6))
    labels = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=DType.int64)

    # 1. NCHW CNN trained with SGD + momentum
    cnn = NCHWConvNet(num_classes=4)
    sgd = optim.SGD(cnn.parameters(), lr=0.1, momentum=0.5)
    cnn_losses: list[float] = []
    for _ in range(5):
        sgd.zero_grad()
        logits = cnn(images)
        loss = F.cross_entropy(logits, labels)
        cnn_losses.append(float(loss.item().real))
        loss.backward()
        sgd.step()
    assert cnn_losses[-1] < cnn_losses[0]

    # 2. Multi-layer MLP trained with Adam
    flat_imgs = images.reshape(8, 36)
    mlp = MultiLayerMLP(in_dim=36, hidden_dim=12, out_dim=4)
    adam = optim.Adam(mlp.parameters(), lr=0.05)
    mlp_losses: list[float] = []
    for _ in range(5):
        adam.zero_grad()
        logits = mlp(flat_imgs)
        loss = F.cross_entropy(logits, labels)
        mlp_losses.append(float(loss.item().real))
        loss.backward()
        adam.step()
    assert mlp_losses[-1] < mlp_losses[0]


def test_nested_tensor_tree_functionalization_and_edge_branches() -> None:
    """Exercises nested `TensorTree` reconstruction, functional BatchNorm buffer updates, symbolic dims, `torch.compile` modes, and pooling/attention edge cases."""

    # 1. Nested `TensorTree` (`Mapping`, `list`, `tuple`) + functional BatchNorm buffer update in `pure_forward`
    class NestedSeqBN(nn.Module):
        """Module with nested `ModuleList` and `BatchNorm1d`."""

        def __init__(self) -> None:
            """Initializes `NestedSeqBN`."""
            super().__init__()
            self.lin0 = nn.Linear(4, 4, bias=False)
            self.layers = nn.ModuleList([self.lin0])
            self.bn = nn.BatchNorm1d(4)
            self.bn_aux = nn.BatchNorm1d(4, affine=False)
            self.tup_bufs = nn.ModuleList([self.bn_aux])

        def forward(self, x: Tensor) -> dict[str, Tensor]:
            """Returns a dictionary output to exercise `Mapping` output projection.

            Args:
                x: Input tensor of shape `(2, 4)`.

            Returns:
                Dictionary `{"y": normalized_tensor}`.
            """
            h = self.bn(self.layers[0](x))
            return {"y": self.tup_bufs[0](h)}

    nbn = NestedSeqBN()
    f_res = functionalize_torch_module(nbn)
    assert isinstance(f_res, Ok)
    f_mod = f_res.value

    nested_params: TensorTree = {
        "layers": [{"weight": _require_not_none(nbn.lin0.weight)._tensor}],
        "bn": {
            "weight": _require_not_none(nbn.bn.weight)._tensor,
            "bias": _require_not_none(nbn.bn.bias)._tensor,
        },
        "lin0": {"weight": _require_not_none(nbn.lin0.weight)._tensor},
    }
    bn_aux_buf: TensorTree = {
        "running_mean": _require_not_none(nbn.bn_aux.running_mean)._tensor,
        "running_var": _require_not_none(nbn.bn_aux.running_var)._tensor,
        "num_batches_tracked": _require_not_none(
            nbn.bn_aux.num_batches_tracked
        )._tensor,
    }
    bn_main_buf: TensorTree = {
        "running_mean": _require_not_none(nbn.bn.running_mean)._tensor,
        "running_var": _require_not_none(nbn.bn.running_var)._tensor,
        "num_batches_tracked": _require_not_none(nbn.bn.num_batches_tracked)._tensor,
    }
    nested_buffers: TensorTree = {
        "bn": bn_main_buf,
        "bn_aux": bn_aux_buf,
        "tup_bufs": (bn_aux_buf,),
    }
    x_in = (torch.ones((2, 4)) * 5.0)._tensor
    orig_rm = _require_not_none(nbn.bn.running_mean).tolist()
    fwd_res = f_mod.pure_forward(nested_params, nested_buffers, (x_in,))
    assert isinstance(fwd_res, Ok)
    out_tree, updated_buf_tree = fwd_res.value
    assert isinstance(out_tree, dict) and "y" in out_tree
    assert isinstance(updated_buf_tree, dict)
    # Original module buffer untouched while returned functional buffer was updated!
    assert _require_not_none(nbn.bn.running_mean).tolist() == orig_rm
    bn_updated = updated_buf_tree["bn"]
    assert isinstance(bn_updated, dict)
    rm_next = bn_updated["running_mean"]
    assert isinstance(rm_next, SwitcherooTensor)
    assert Tensor(rm_next).tolist() != orig_rm

    # Also test list-structured buffer unflatten
    list_buffers: TensorTree = {
        "bn": bn_main_buf,
        "bn_aux": bn_aux_buf,
        "tup_bufs": [bn_aux_buf],
    }
    fwd_list = f_mod.pure_forward(nested_params, list_buffers, (x_in,))
    assert isinstance(fwd_list, Ok)

    # 2. `torch.compile` decorator form, `disable=True`, callable function, and multi-output
    @torch.compile(name="DecoratedFn")
    def two_out_fn(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
        """Returns `(a + b, a * b)` to exercise multi-output compiled function execution.

        Args:
            a: First tensor.
            b: Second tensor.

        Returns:
            Pair `(sum, product)`.
        """
        return a + b, a * b

    ta = torch.tensor([2.0, 3.0])
    tb = torch.tensor([4.0, 5.0])
    pair_out = two_out_fn(ta, tb)
    assert isinstance(pair_out, tuple)
    s_out, p_out = pair_out
    assert s_out.tolist() == [6.0, 8.0]
    assert p_out.tolist() == [8.0, 15.0]
    dec_mod = torch.compile()(MultiLayerMLP(4, 3, 2))
    dec_out = dec_mod(torch.ones((2, 4)))
    assert isinstance(dec_out, Tensor) and dec_out.shape == (2, 2)
    raw_mlp = MultiLayerMLP(4, 3, 2)
    assert torch.compile(raw_mlp, disable=True) is raw_mlp
    plain_compiled = torch.compile(lambda z: z * 2.0)
    assert isinstance(plain_compiled(ta), Tensor)

    # 3. `F.one_hot` without `.item()` when `num_classes > 0` (works inside `TracerSession` where `.to_backend_array()` raises `FrontendLiftFault`!)
    with TracerSession(name="OneHotAndSymbolicTrace") as sess:
        from ml_switcheroo_compiler.contracts.conversion_pipeline import (
            _register_proxy_input_node,
        )

        sym_idx = Tensor(
            _register_proxy_input_node(
                sess.graph, "tok_in", ("B", 4), DType.int64, None
            )
        )
        assert isinstance(sym_idx.shape[0], SymbolicDim)
        # Confirm `.to_backend_array()` on ProxyTensor raises `CompilerError` carrying `FrontendLiftFault`
        with pytest.raises(CompilerError) as exc_lift:
            sym_idx._tensor.to_backend_array()
        assert isinstance(exc_lift.value.domain_error, FrontendLiftFault)
        oh_traced = F.one_hot(sym_idx, num_classes=6)
        assert len(oh_traced.shape) == 3 and oh_traced.shape[2] == 6

        sym_img = Tensor(
            _register_proxy_input_node(
                sess.graph, "img_in", ("B", 2, 4, 4), DType.float32, None
            )
        )
        bn2 = nn.BatchNorm2d(2)
        in2 = nn.InstanceNorm2d(2, track_running_stats=True)
        out_bn_sym = bn2(sym_img)
        out_in_sym = in2(sym_img)
        pooled_sym = F.max_pool2d(out_bn_sym + out_in_sym, 2)
        avg_sym = F.avg_pool2d(out_bn_sym, 2)
        assert isinstance(pooled_sym, Tensor) and pooled_sym.shape[1:] == (2, 2, 2)
        assert avg_sym.shape[1:] == (2, 2, 2)
        avg_nopad_sym = F.avg_pool2d(out_bn_sym, 2, count_include_pad=False)
        assert avg_nopad_sym.shape[1:] == (2, 2, 2)

    # 4. SDPA boolean/float mask & error validation + RoPE validation & `input_pos` / `(B, T, H, D)` layouts
    q_s = torch.ones((1, 2, 3, 4))
    k_s = torch.ones((1, 2, 3, 4))
    v_s = torch.ones((1, 2, 3, 4))
    bool_mask = torch.tensor(
        [[True, False, False], [True, True, False], [True, True, True]]
    )
    assert F.scaled_dot_product_attention(
        q_s, k_s, v_s, attn_mask=bool_mask, dropout_p=0.1
    ).shape == (1, 2, 3, 4)
    with pytest.raises(RuntimeError):
        F.scaled_dot_product_attention(
            q_s, k_s, v_s, attn_mask=bool_mask, is_causal=True
        )
    with pytest.raises(ValueError):
        F.scaled_dot_product_attention(
            torch.ones((1, 3, 2, 4)),
            torch.ones((1, 2, 2, 4)),
            torch.ones((1, 2, 2, 4)),
            enable_gqa=True,
        )

    with pytest.raises(ValueError):
        nn.RotaryPositionalEmbeddings(dim=3)
    rope_mod = nn.RotaryPositionalEmbeddings(dim=4, max_seq_len=8)
    assert rope_mod(torch.ones((2, 3, 2, 4))).shape == (2, 3, 2, 4)
    assert rope_mod(torch.ones((2, 3, 4))).shape == (2, 3, 4)
    assert rope_mod(torch.ones((3, 4))).shape == (3, 4)
    assert rope_mod(
        torch.ones((2, 2, 3, 4)),
        input_pos=torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=DType.int64),
    ).shape == (2, 2, 3, 4)
    full_cos = torch.ones((3, 4))
    full_sin = torch.zeros((3, 4))
    assert F.apply_rotary_emb(torch.ones((2, 3, 2, 4)), full_cos, full_sin).shape == (
        2,
        3,
        2,
        4,
    )


def test_symbolic_dim_and_wave3b_exhaustive_branches() -> None:
    """Verifies `SymbolicDim` algebra, dialect/pipeline error branches, bitwise dunders, and edge-case VJPs."""
    from ml_switcheroo_compiler.backends.registry import get_active_backend
    from ml_switcheroo_compiler.core.config import config as compiler_config
    from ml_switcheroo_compiler.core.shape import OpValue
    from ml_switcheroo_compiler.core.tensor import TensorConfig
    from ml_switcheroo_compiler.interpreter.environment import as_eval_value
    from ml_switcheroo_ir.shapes import SymInt, SymNode

    from zero_torch._algebra.dialect import _project_module_output_tree
    from zero_torch._algebra.pipeline import (
        _OnnxEvalBackendAdapter,
        _parse_serialized_padding,
        compile_torch_target,
    )
    from zero_torch._tensor_views import (
        _broadcast_symbolic_shapes,
        _coerce_view_dim,
        _resolve_reshape_dims,
        _to_compiler_shape,
    )
    from zero_torch.autograd import _invoke_gradcheck_fn
    from zero_torch.autograd.math_ops import (
        EmbeddingBackward,
        GatherBackward,
        IndexSelectBackward,
        RsqrtBackward,
    )
    from zero_torch.nn.module import (
        _BytecodeOp,
        _expand_raw_op,
        _filtered_instructions,
        _is_relevant_instruction,
        _normalize_instructions,
        _RawBytecodeOp,
    )
    from zero_torch.tensor import _ensure_compiler_mode, _traced_mode_if_active
    from zero_torch.tracing import _tracer

    # 1. `_require_not_none` None branch
    with pytest.raises(RuntimeError, match="expected value"):
        _require_not_none(None, "expected value")

    # 2. `SymbolicDim` dunder algebra & view shape helpers
    sd = SymbolicDim("B")
    sd_t = SymbolicDim("T")
    sd_const = SymbolicDim("6")
    assert str(sd) == "B"
    assert repr(sd) == "SymbolicDim('B')"
    assert isinstance(hash(sd), int)
    bool_tok = True
    none_tok: None = None
    assert sd.__eq__(bool_tok) is False
    assert sd.__eq__(none_tok) is False
    assert sd == SymbolicDim("B")
    assert sd == SymInt("B")
    assert sd == "B"
    assert sd.__eq__(4) is False
    assert sd_const == 6
    assert sd != "C"
    assert isinstance(sd + 2, SymbolicDim)
    assert sd_const + 2 == 8
    assert isinstance(2 + sd, SymbolicDim)
    assert isinstance(sd - 1, SymbolicDim)
    assert sd_const - 2 == 4
    assert isinstance(sd * 3, SymbolicDim)
    assert sd_const * 2 == 12
    assert isinstance(3 * sd, SymbolicDim)
    assert isinstance(sd // 2, SymbolicDim)
    assert sd_const // 2 == 3

    assert _to_compiler_shape([SymInt("B"), SymNode.to_node(4), "8", "T", sd, 2]) == (
        "B",
        4,
        8,
        "T",
        "B",
        2,
    )
    assert isinstance(_coerce_view_dim(SymInt("B")), SymbolicDim)
    assert _coerce_view_dim(SymNode.to_node(4)) == 4
    assert _coerce_view_dim("7") == 7

    res_rem1 = _resolve_reshape_dims((sd, sd_t, 4), (sd, -1))
    assert len(res_rem1) == 2 and isinstance(res_rem1[1], SymbolicDim)
    res_rem2 = _resolve_reshape_dims((sd, sd_t, 4), (-1, 4))
    assert len(res_rem2) == 2 and isinstance(res_rem2[0], SymbolicDim)
    res_unmatched = _resolve_reshape_dims((sd, 4), (sd_t, -1))
    assert len(res_unmatched) == 2
    assert _broadcast_symbolic_shapes() == ()

    # 3. `_project_module_output_tree` & `_OnnxEvalBackendAdapter` & `compile_torch_target` branches
    assert isinstance(_project_module_output_tree(torch.ones((2,))._tensor), Ok)
    assert isinstance(_project_module_output_tree({}), Err)
    assert isinstance(_project_module_output_tree({"bad": 1.0}), Err)
    assert isinstance(_project_module_output_tree(()), Err)
    assert isinstance(_project_module_output_tree((None,)), Err)
    assert isinstance(_project_module_output_tree([torch.ones((2,)), 1.0]), Err)
    list_proj = _project_module_output_tree([torch.ones((2,))])
    assert isinstance(list_proj, Ok) and isinstance(list_proj.value, list)

    assert _parse_serialized_padding("SAME") == "SAME"
    assert _parse_serialized_padding([[1, 2]]) == ((1, 2),)
    assert _parse_serialized_padding(["bad"]) == "VALID"
    assert _parse_serialized_padding(None) == "VALID"

    adapter = _OnnxEvalBackendAdapter(get_active_backend())
    arr_2x3 = as_eval_value(torch.ones((2, 3))._tensor.data)
    arr_2x3x4 = as_eval_value(torch.ones((2, 3, 4))._tensor.data)
    assert Tensor(adapter.execute_op("ReduceSum", arr_2x3, axis=0)).shape == (3,)
    assert Tensor(
        adapter.execute_op("ReduceMean", arr_2x3x4, axes=[0, 2], keepdims=1)
    ).shape == (1, 3, 1)
    assert Tensor(adapter.execute_op("ReduceSum", arr_2x3x4, axes=[0, 2])).shape == (3,)
    assert Tensor(adapter.execute_op("ReduceSum", arr_2x3)).shape == ()

    class BadOutMod(nn.Module):
        """Module returning `None` to verify `CompiledTorchModule` fault propagation."""

        def forward(self, x: Tensor) -> None:
            """Returns `None` instead of a `TensorTree`.

            Args:
                x: Input tensor.
            """
            del x

    with pytest.raises(RuntimeError):
        torch.compile(BadOutMod())(torch.ones((2,)))

    dec_fn = compile_torch_target(None)
    with pytest.raises(TypeError):
        dec_fn("not_a_module_or_callable")

    # 4. `gradcheck` edge branches & `autograd/math_ops.py` edge branches
    with pytest.raises(TypeError):
        _invoke_gradcheck_fn("not_callable", [torch.ones((1,))])

    x_gc = Tensor([1.5, -0.5], dtype=DType.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda z: (z * 2.0, torch.tensor([1, 2], dtype=DType.int64)),
        (x_gc,),
    )
    assert torch.autograd.gradcheck(
        lambda z: (z * 2.0, torch.zeros((0,), dtype=DType.float64)),
        (x_gc,),
    )
    assert torch.autograd.gradcheck(
        lambda z, z_empty: z * 2.0 + z_empty.sum() * 0.0,
        (
            x_gc,
            Tensor(
                torch.zeros((0,), dtype=DType.float64)._tensor,
                dtype=DType.float64,
                requires_grad=True,
            ),
        ),
    )

    # 1x1 conv, over-padded conv, strided odd-spatial conv, and non-grad weight conv backward
    xc_1x1 = torch.ones((1, 2, 3, 3), requires_grad=True)
    wc_1x1 = torch.ones((2, 2, 1, 1), requires_grad=True)
    F.conv2d(xc_1x1, wc_1x1).sum().backward()
    assert xc_1x1.grad is not None and wc_1x1.grad is not None

    xc_overpad = torch.ones((1, 1, 3, 3), requires_grad=True)
    wc_2x2 = torch.ones((1, 1, 2, 2), requires_grad=True)
    F.conv2d(xc_overpad, wc_2x2, padding=2).sum().backward()
    assert xc_overpad.grad is not None

    xc_odd = torch.ones((1, 1, 5, 5), requires_grad=True)
    wc_odd = torch.ones((1, 1, 2, 2), requires_grad=True)
    F.conv2d(xc_odd, wc_odd, stride=2).sum().backward()
    assert wc_odd.grad is not None and wc_odd.grad.shape == (1, 1, 2, 2)

    xc_only = torch.ones((1, 1, 3, 3), requires_grad=True)
    F.conv2d(xc_only, torch.ones((1, 1, 2, 2), requires_grad=False)).sum().backward()
    assert xc_only.grad is not None

    # 2D tensor-indexed SliceBackward, empty IndexSelect/Embedding backward, no-pad Embedding backward, and non-grad contexts
    x2d_sl = torch.ones((3, 2), requires_grad=True)
    x2d_sl[torch.tensor([0, 2], dtype=DType.int64)].sum().backward()
    assert x2d_sl.grad is not None and x2d_sl.grad.shape == (3, 2)

    x_empty_sel = torch.ones((3, 2), requires_grad=True)
    torch.index_select(
        x_empty_sel, 0, torch.zeros((0,), dtype=DType.int64)
    ).sum().backward()
    assert x_empty_sel.grad is not None and x_empty_sel.grad.tolist() == [
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
    ]

    w_emb_grad = torch.ones((4, 2), requires_grad=True)
    F.embedding(torch.zeros((0,), dtype=DType.int64), w_emb_grad).sum().backward()
    assert w_emb_grad.grad is not None
    w_emb_nopad = torch.ones((4, 2), requires_grad=True)
    F.embedding(torch.tensor([1, 3], dtype=DType.int64), w_emb_nopad).sum().backward()
    assert w_emb_nopad.grad is not None

    nograd_t = torch.ones((2, 2), requires_grad=False)
    idx_ng = torch.tensor([[0, 1], [1, 0]], dtype=DType.int64)
    ctx_rs = torch.autograd.Context()
    ctx_rs.save_for_backward(nograd_t, nograd_t)
    assert RsqrtBackward.backward(ctx_rs, torch.ones((2, 2))) is None
    ctx_ga = torch.autograd.Context()
    ctx_ga.save_for_backward(nograd_t, 0, idx_ng)
    assert GatherBackward.backward(ctx_ga, torch.ones((2, 2))) == (None, None, None)
    ctx_is = torch.autograd.Context()
    ctx_is.save_for_backward(nograd_t, 0, torch.tensor([0], dtype=DType.int64))
    assert IndexSelectBackward.backward(ctx_is, torch.ones((1, 2))) == (
        None,
        None,
        None,
    )
    ctx_em = torch.autograd.Context()
    ctx_em.save_for_backward(torch.tensor([0], dtype=DType.int64), nograd_t, None)
    assert EmbeddingBackward.backward(ctx_em, torch.ones((1, 2))) == (
        None,
        None,
        None,
    )

    # 5. Functional / pooling / RoPE / top-level edge branches
    assert F.conv2d(
        torch.ones((1, 1, 3, 3)), torch.ones((1, 1, 2, 2)), bias=None
    ).shape == (
        1,
        1,
        2,
        2,
    )
    assert F.conv3d(
        torch.ones((1, 1, 3, 3, 3)),
        torch.ones((1, 1, 2, 2, 2)),
        bias=torch.ones((1,)),
    ).shape == (1, 1, 2, 2, 2)
    assert F.conv3d(
        torch.ones((1, 1, 3, 3, 3)),
        torch.ones((1, 1, 2, 2, 2)),
        bias=None,
    ).shape == (1, 1, 2, 2, 2)
    assert F.scaled_dot_product_attention(
        torch.ones((1, 2, 3, 4)),
        torch.ones((1, 2, 3, 4)),
        torch.ones((1, 2, 3, 4)),
        enable_gqa=True,
    ).shape == (1, 2, 3, 4)
    assert F.unfold(torch.ones((1, 1, 3, 3)), kernel_size=2, padding=0).shape == (
        1,
        4,
        4,
    )
    assert F.fold(
        torch.ones((1, 1, 1)),
        output_size=(1, 1),
        kernel_size=1,
        padding=1,
        stride=3,
    ).tolist() == [[[[0.0]]]]
    rope_m = nn.RotaryPositionalEmbeddings(dim=4, max_seq_len=8)
    assert rope_m(
        torch.ones((2, 2, 3, 4)),
        input_pos=torch.tensor([0, 1, 2], dtype=DType.int64),
    ).shape == (2, 2, 3, 4)
    assert torch.argsort(torch.tensor(5.0)).shape == ()
    out_sel_buf = torch.zeros((1, 2))
    assert (
        torch.index_select(
            torch.ones((2, 2)), 0, torch.tensor([0], dtype=DType.int64), out=out_sel_buf
        )
        is out_sel_buf
    )

    # 6. `nn/module.py` ternary `JUMP_FORWARD`, buffer/submodule tie propagation, and traced `Parameter.data`
    class _ChildWithBufAndSub(nn.Module):
        """Typed child module exposing a buffer, submodule, and weight parameter."""

        def __init__(self) -> None:
            """Initializes `_ChildWithBufAndSub`."""
            super().__init__()
            self.weight = nn.Parameter(torch.ones((2, 2)))
            self.sub_buf = torch.ones((2,))
            self.register_buffer("sub_buf", self.sub_buf)
            self.sub_act: nn.Module = nn.ReLU()
            self.in_features = 2

    class AliasAndTernaryNet(nn.Module):
        """Module exercising ternary child assignment and parameter/buffer/module alias propagation."""

        def __init__(self, flag: bool) -> None:
            """Initializes `AliasAndTernaryNet`.

            Args:
                flag: Controls ternary branch selection.
            """
            super().__init__()
            self.plain_int = 7
            self.tern = nn.Linear(2, 2) if flag else nn.Linear(2, 3)
            self.sub1 = _ChildWithBufAndSub()
            self.sub2 = _ChildWithBufAndSub()
            self.sub2.sub_buf = self.sub1.sub_buf
            self.sub2.sub_act = self.sub1.sub_act
            self.sub2.in_features = self.sub1.in_features
            self.plain_alias = self.plain_int
            self.root_p = nn.Parameter(torch.ones((2, 2)))
            self.p_alias = self.root_p
            self.sub2.weight = self.root_p
            self.pulled_w = self.sub1.weight
            # Exercise non-module receiver fallthroughs in tie scanner
            self.non_mod_pull = self.root_p.shape
            self.root_p.requires_grad = self.training
            self.root_p.requires_grad = self.sub1.training

    at_true = AliasAndTernaryNet(True)
    at_false = AliasAndTernaryNet(False)
    assert "tern" in at_true._modules and "tern" in at_false._modules
    assert "sub_buf" in at_true.sub2._buffers
    assert "sub_act" in at_true.sub2._modules
    assert "p_alias" in at_true._parameters
    assert "pulled_w" in at_true._parameters
    assert _is_relevant_instruction(
        _BytecodeOp(opname="LOAD_FAST", offset=0, argval="self")
    )
    assert not _is_relevant_instruction(
        _BytecodeOp(opname="NOP", offset=0, argval=None)
    )
    assert not _is_relevant_instruction(
        _BytecodeOp(opname="EXTENDED_ARG", offset=0, argval=1)
    )
    assert not _is_relevant_instruction(_BytecodeOp(opname="CACHE", offset=0, argval=0))
    extended_arg_code = compile(
        "[" + ", ".join(f"x{i}" for i in range(260)) + "]",
        "<extended_arg_probe>",
        "eval",
    )
    filtered_ext_ops = _filtered_instructions(extended_arg_code)
    assert len(filtered_ext_ops) >= 260
    assert all(
        op.opname not in {"CACHE", "EXTENDED_ARG", "NOP"} for op in filtered_ext_ops
    )
    tuple_const_code = compile(
        "(('alpha', 'beta'), ('alpha', 1), (1,), 'sym', 7, True, None)",
        "<tuple_const_probe>",
        "eval",
    )
    filtered_const_ops = _filtered_instructions(tuple_const_code)
    assert len(filtered_const_ops) >= 1
    assert _expand_raw_op(
        _RawBytecodeOp(opname="LOAD_FAST_LOAD_FAST", offset=2, argval=("child", "self"))
    ) == (
        _BytecodeOp(opname="LOAD_FAST", offset=2, argval="child"),
        _BytecodeOp(opname="LOAD_FAST", offset=2, argval="self"),
    )
    assert _expand_raw_op(
        _RawBytecodeOp(opname="STORE_FAST_LOAD_FAST", offset=4, argval=("tmp", "tmp"))
    ) == (
        _BytecodeOp(opname="STORE_FAST", offset=4, argval="tmp"),
        _BytecodeOp(opname="LOAD_FAST", offset=4, argval="tmp"),
    )
    assert _expand_raw_op(
        _RawBytecodeOp(opname="STORE_FAST_STORE_FAST", offset=6, argval=("a", "b"))
    ) == (
        _BytecodeOp(opname="STORE_FAST", offset=6, argval="a"),
        _BytecodeOp(opname="STORE_FAST", offset=6, argval="b"),
    )
    assert _expand_raw_op(
        _RawBytecodeOp(
            opname="LOAD_FAST_BORROW_LOAD_FAST_BORROW",
            offset=8,
            argval=("child", "self"),
        )
    ) == (
        _BytecodeOp(opname="LOAD_FAST", offset=8, argval="child"),
        _BytecodeOp(opname="LOAD_FAST", offset=8, argval="self"),
    )
    assert _expand_raw_op(
        _RawBytecodeOp(opname="LOAD_FAST_BORROW", offset=10, argval="self")
    ) == (_BytecodeOp(opname="LOAD_FAST", offset=10, argval="self"),)
    assert _expand_raw_op(
        _RawBytecodeOp(opname="LOAD_FAST_LOAD_FAST", offset=12, argval=None)
    ) == (_BytecodeOp(opname="LOAD_FAST_LOAD_FAST", offset=12, argval=None),)
    assert _expand_raw_op(
        _RawBytecodeOp(opname="LOAD_CONST", offset=14, argval=("alpha", "beta"))
    ) == (_BytecodeOp(opname="LOAD_CONST", offset=14, argval=None),)
    assert _normalize_instructions([]) == []
    assert _normalize_instructions(
        [
            _RawBytecodeOp(opname="CACHE", offset=0, argval=0),
            _RawBytecodeOp(
                opname="LOAD_FAST_LOAD_FAST", offset=2, argval=("child", "self")
            ),
            _RawBytecodeOp(opname="STORE_ATTR", offset=4, argval="child"),
            _RawBytecodeOp(opname="NOP", offset=6, argval=None),
        ]
    ) == [
        _BytecodeOp(opname="LOAD_FAST", offset=2, argval="child"),
        _BytecodeOp(opname="LOAD_FAST", offset=2, argval="self"),
        _BytecodeOp(opname="STORE_ATTR", offset=4, argval="child"),
    ]

    # 7. `tensor.py` and `zero_torch/__init__.py` bitwise/logical ops, mode guards, and traced top-level ops
    compiler_config.eager_mode = False
    assert _ensure_compiler_mode() is True
    assert compiler_config.eager_mode is True

    _tracer.start_tracing()
    try:
        with _traced_mode_if_active():
            assert compiler_config.eager_mode is False
        proxy_param = nn.Parameter(
            Tensor(ProxyTensor(id="p_tr", shape=(2,), dtype="float32"))
        )
        assert isinstance(proxy_param.data, ProxyTensor)
    finally:
        _tracer.stop_tracing()

    # Ragged list where flattened length exceeds inferred first-row product
    assert Tensor([[1.0], [2.0, 3.0]]).shape == (2, 1)

    class _NonArraySwitcherooTensor(SwitcherooTensor):
        """Subclass returning a non-array token from `.numpy()` to test protocol validation."""

        def numpy(self) -> OpValue:
            """Returns a non-array string value.

            Returns:
                String `'not_numpy'`.
            """
            return "not_numpy"

    t_bad_np = Tensor(
        _NonArraySwitcherooTensor(
            data=[1.0],
            config=TensorConfig(shape=(1,), dtype=DType.float32, device="cpu"),
        )
    )
    with pytest.raises(TypeError):
        t_bad_np.numpy()

    b_a = torch.tensor([True, False])
    b_b = torch.tensor([True, True])
    i_a = torch.tensor([3, 1], dtype=DType.int64)
    i_b = torch.tensor([1, 2], dtype=DType.int64)
    assert (b_a & b_b).tolist() == [True, False]
    assert (i_a & i_b).tolist() == [1, 0]
    assert (True & b_a).tolist() == [True, False]
    assert (1 & i_a).tolist() == [1, 1]
    assert (b_a | b_b).tolist() == [True, True]
    assert (i_a | i_b).tolist() == [3, 3]
    assert (False | b_a).tolist() == [True, False]
    assert (2 | i_a).tolist() == [3, 3]
    assert (b_a ^ b_b).tolist() == [False, True]
    assert (i_a ^ i_b).tolist() == [2, 3]
    assert (True ^ b_a).tolist() == [False, True]
    assert (1 ^ i_a).tolist() == [2, 0]
    assert (~b_a).tolist() == [False, True]
    assert (~i_a).tolist() == [-4, -2]

    assert torch.reshape(torch.ones((2, 2)), 4).shape == (4,)
    assert torch.reshape(torch.ones((2, 2)), None).shape == (2, 2)
    assert len(torch.split(torch.ones((4,)), [4])) == 1
    assert len(torch.split(torch.tensor(5.0), 1)) == 1
    assert torch.swapaxes([[1.0, 2.0], [3.0, 4.0]], 0, 1).shape == (2, 2)

    with TracerSession(name="ExhaustiveTopLevelTrace") as sess2:
        from ml_switcheroo_compiler.contracts.conversion_pipeline import (
            _register_proxy_input_node,
        )

        tx = Tensor(
            _register_proxy_input_node(sess2.graph, "tx", ("B", 4), DType.float32, None)
        )
        ty = Tensor(
            _register_proxy_input_node(sess2.graph, "ty", ("B", 4), DType.float32, None)
        )
        assert len(tx.chunk(2, dim=0)) == 2
        assert len(torch.split(tx, 2, dim=0)) == 1
        assert (tx < ty).dtype == DType.bool
        assert (tx <= ty).dtype == DType.bool
        assert (tx != ty).dtype == DType.bool
        assert torch.arange(4).shape == (4,)
        assert torch.divide(tx, 2.0).shape[1] == 4
        assert torch.true_divide(tx, 2.0).shape[1] == 4
        assert torch.full_like(tx, 3.0).shape[1] == 4
        assert torch.ones_like(tx).shape[1] == 4
        assert torch.zeros_like(tx).shape[1] == 4
        assert len(torch.min(tx, dim=-1).shape) == 1
        assert len(torch.prod(tx, dim=-1).shape) == 1
        assert torch.multiply(tx, 2.0).shape[1] == 4
        assert torch.negative(tx).shape[1] == 4
        assert torch.power(tx, 2.0).shape[1] == 4
        assert torch.subtract(tx, 1.0).shape[1] == 4
        assert torch.permute(tx, (1, 0)).shape[0] == 4
        assert torch.permute(tx).shape[0] == 4
        assert torch.transpose(tx, axes=(1, 0)).shape[0] == 4
        assert torch.transpose(tx).shape[0] == 4
        assert torch.squeeze(tx, dim="none").shape[1] == 4
        assert torch.stack([tx, tx], dim=0).shape[0] == 2
