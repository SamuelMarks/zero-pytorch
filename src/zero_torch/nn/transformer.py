"""Transformer modules."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable

from ml_switcheroo_compiler.core.dtype import DType

import zero_torch
from zero_torch._types import DeviceLike, DTypeLike, _require_not_none
from zero_torch.nn.init import uniform_, xavier_uniform_
from zero_torch.tensor import Tensor
from zero_torch.tracing import _tracer

from .activation import GELU
from .dropout import Dropout
from .functional import _build_traced_causal_bias, _repeat_kv_heads_nd
from .functional_norm import apply_rotary_emb as apply_rotary_emb
from .linear import Linear
from .module import Module, ModuleList, Parameter
from .norm import LayerNorm, RMSNorm
from .relu import ReLU


class MultiheadAttention(Module):
    """Allows the model to jointly attend to information from different representation subspaces."""

    __constants__: list[str] = ["batch_first"]
    bias_k: Parameter | None = None
    bias_v: Parameter | None = None

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        add_bias_kv: bool = False,
        add_zero_attn: bool = False,
        kdim: int | None = None,
        vdim: int | None = None,
        batch_first: bool = False,
        device: DeviceLike = None,
        dtype: DTypeLike = None,
        bias_k: Parameter | None = None,
        bias_v: Parameter | None = None,
    ) -> None:
        """Initializes MultiheadAttention.

        Args:
            embed_dim: Total dimension of the model.
            num_heads: Number of parallel attention heads.
            dropout: Dropout probability on `attn_output_weights`.
            bias: If specified, adds bias to input / output projection layers.
            add_bias_kv: If specified, adds bias to the key and value sequences at `dim=0`.
            add_zero_attn: If specified, adds a new batch of zeros to the key and value sequences at `dim=1`.
            kdim: Total number of features for keys.
            vdim: Total number of features for values.
            batch_first: If True, input and output tensors are provided as `(batch, seq, feature)`.
            device: Desired device of parameters.
            dtype: Desired data type of parameters.
            bias_k: Optional key bias parameter.
            bias_v: Optional value bias parameter.
        """
        _ = (device, dtype)
        super().__init__()
        self.embed_dim: int = embed_dim
        self.kdim: int = kdim if kdim is not None else embed_dim
        self.vdim: int = vdim if vdim is not None else embed_dim
        self._qkv_same_embed_dim: bool = (
            self.kdim == embed_dim and self.vdim == embed_dim
        )

        self.num_heads: int = num_heads
        self.dropout: float = dropout
        self.batch_first: bool = batch_first
        self.add_zero_attn: bool = add_zero_attn
        self.head_dim: int = embed_dim // num_heads

        self.in_proj_weight: Parameter | None
        self.q_proj_weight: Parameter | None
        self.k_proj_weight: Parameter | None
        self.v_proj_weight: Parameter | None
        if self._qkv_same_embed_dim:
            self.in_proj_weight = Parameter(
                zero_torch.empty((3 * embed_dim, embed_dim))
            )
            self.q_proj_weight = None
            self.k_proj_weight = None
            self.v_proj_weight = None
        else:
            self.q_proj_weight = Parameter(zero_torch.empty((embed_dim, embed_dim)))
            self.k_proj_weight = Parameter(zero_torch.empty((embed_dim, self.kdim)))
            self.v_proj_weight = Parameter(zero_torch.empty((embed_dim, self.vdim)))
            self.in_proj_weight = None
        self.register_parameter("in_proj_weight", self.in_proj_weight)
        self.register_parameter("q_proj_weight", self.q_proj_weight)
        self.register_parameter("k_proj_weight", self.k_proj_weight)
        self.register_parameter("v_proj_weight", self.v_proj_weight)

        self.in_proj_bias: Parameter | None
        if bias:
            self.in_proj_bias = Parameter(zero_torch.empty((3 * embed_dim,)))
        else:
            self.in_proj_bias = None
        self.register_parameter("in_proj_bias", self.in_proj_bias)

        if add_bias_kv:
            self.bias_k = (
                bias_k
                if bias_k is not None
                else Parameter(zero_torch.empty((1, 1, embed_dim)))
            )
            self.bias_v = (
                bias_v
                if bias_v is not None
                else Parameter(zero_torch.empty((1, 1, embed_dim)))
            )
        else:
            self.bias_k = bias_k
            self.bias_v = bias_v
        self.register_parameter("bias_k", self.bias_k)
        self.register_parameter("bias_v", self.bias_v)

        self.out_proj: Linear = Linear(embed_dim, embed_dim, bias=bias)
        self.add_module("out_proj", self.out_proj)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Resets all learnable parameters using uniform initialization."""
        stdv = 1.0 / math.sqrt(self.embed_dim)
        for weight in self.parameters():
            uniform_(weight, -stdv, stdv)

    def forward(
        self,
        query: Tensor,
        key: Tensor | None = None,
        value: Tensor | None = None,
        key_padding_mask: Tensor | None = None,
        need_weights: bool = True,
        attn_mask: Tensor | None = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        """Computes multi-head attention.

        Args:
            query: Query embeddings of shape `(L, E_q)`, `(L, N, E_q)`, or `(N, L, E_q)`.
            key: Key embeddings of shape `(S, E_k)`, `(S, N, E_k)`, or `(N, S, E_k)`.
            value: Value embeddings of shape `(S, E_v)`, `(S, N, E_v)`, or `(N, S, E_v)`.
            key_padding_mask: Optional mask for padding keys.
            need_weights: If True, returns `attn_output_weights` in addition to `attn_outputs`.
            attn_mask: Optional 2D or 3D attention mask.
            average_attn_weights: If True, returns attention weights averaged across heads.
            is_causal: If True, applies a causal mask.

        Returns:
            Tuple `(attn_output, attn_output_weights)`.
        """
        k_in = key if key is not None else query
        v_in = value if value is not None else query

        is_batched = query.dim() == 3
        if self.batch_first and is_batched:
            query = query.transpose(0, 1)
            k_in = k_in.transpose(0, 1)
            v_in = v_in.transpose(0, 1)

        if not is_batched:
            query = query.unsqueeze(1)
            k_in = k_in.unsqueeze(1)
            v_in = v_in.unsqueeze(1)

        tgt_len, bsz, embed_dim = query.shape
        src_len = k_in.shape[0]

        if self._qkv_same_embed_dim:
            in_w = _require_not_none(self.in_proj_weight)
            qkv = zero_torch.matmul(query, in_w.transpose(0, 1))
            if self.in_proj_bias is not None:
                qkv = qkv + self.in_proj_bias
            q, k, v = qkv.chunk(3, dim=-1)
        else:
            q_w = _require_not_none(self.q_proj_weight)
            k_w = _require_not_none(self.k_proj_weight)
            v_w = _require_not_none(self.v_proj_weight)
            q = zero_torch.matmul(query, q_w.transpose(0, 1))
            k = zero_torch.matmul(k_in, k_w.transpose(0, 1))
            v = zero_torch.matmul(v_in, v_w.transpose(0, 1))
            if self.in_proj_bias is not None:
                b_q, b_k, b_v = self.in_proj_bias.chunk(3, dim=-1)
                q = q + b_q
                k = k + b_k
                v = v + b_v

        if self.bias_k is not None and self.bias_v is not None:
            k = zero_torch.concatenate([k, self.bias_k.repeat(1, bsz, 1)], dim=0)
            v = zero_torch.concatenate([v, self.bias_v.repeat(1, bsz, 1)], dim=0)
            src_len += 1

        q = q.view(tgt_len, bsz * self.num_heads, self.head_dim).transpose(0, 1)
        k = k.view(src_len, bsz * self.num_heads, self.head_dim).transpose(0, 1)
        v = v.view(src_len, bsz * self.num_heads, self.head_dim).transpose(0, 1)

        if self.add_zero_attn:
            zero_pad = zero_torch.zeros(
                (bsz * self.num_heads, 1, self.head_dim), dtype=k.dtype
            )
            k = zero_torch.concatenate([k, zero_pad], dim=1)
            v = zero_torch.concatenate([v, zero_pad], dim=1)
            src_len += 1

        attn_output_weights = zero_torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(
            self.head_dim
        )

        if is_causal:
            t_sz = int(tgt_len)
            s_sz = int(src_len)
            if _tracer.is_tracing:
                attn_output_weights = attn_output_weights + _build_traced_causal_bias(
                    attn_output_weights, t_sz, s_sz
                )
            else:
                row_idx = zero_torch.unsqueeze(
                    zero_torch.arange(0, t_sz, dtype=DType.int64), 1
                )
                col_idx = zero_torch.unsqueeze(
                    zero_torch.arange(0, s_sz, dtype=DType.int64), 0
                )
                attn_output_weights = zero_torch.where(
                    zero_torch.unsqueeze(col_idx > row_idx, 0),
                    zero_torch.full_like(attn_output_weights, -1e9),
                    attn_output_weights,
                )

        if attn_mask is not None:
            eff_attn_mask = attn_mask
            if eff_attn_mask.shape[-1] < src_len:
                pad_cols = src_len - eff_attn_mask.shape[-1]
                pad_val = False if eff_attn_mask.dtype == DType.Bool else 0.0
                pad_shape = eff_attn_mask.shape[:-1] + (pad_cols,)
                eff_attn_mask = zero_torch.concatenate(
                    [
                        eff_attn_mask,
                        zero_torch.full(pad_shape, pad_val, dtype=eff_attn_mask.dtype),
                    ],
                    dim=-1,
                )
            if eff_attn_mask.dtype == DType.Bool:
                attn_output_weights = zero_torch.where(
                    eff_attn_mask,
                    zero_torch.full_like(attn_output_weights, -1e9),
                    attn_output_weights,
                )
            else:
                attn_output_weights = attn_output_weights + eff_attn_mask

        if key_padding_mask is not None:
            eff_kpm = key_padding_mask
            if eff_kpm.shape[-1] < src_len:
                pad_cols = src_len - eff_kpm.shape[-1]
                pad_val = False if eff_kpm.dtype == DType.Bool else 0.0
                eff_kpm = zero_torch.concatenate(
                    [
                        eff_kpm,
                        zero_torch.full((bsz, pad_cols), pad_val, dtype=eff_kpm.dtype),
                    ],
                    dim=-1,
                )
            weights_4d_kpm = attn_output_weights.view(
                bsz, self.num_heads, tgt_len, src_len
            )
            mask_4d = zero_torch.reshape(eff_kpm, (bsz, 1, 1, src_len))
            if eff_kpm.dtype == DType.Bool:
                weights_4d_kpm = zero_torch.where(
                    mask_4d,
                    zero_torch.full_like(weights_4d_kpm, -1e9),
                    weights_4d_kpm,
                )
            else:
                weights_4d_kpm = weights_4d_kpm + mask_4d
            attn_output_weights = weights_4d_kpm.view(
                bsz * self.num_heads, tgt_len, src_len
            )

        attn_output_weights = zero_torch.nn.functional.softmax(
            attn_output_weights, dim=-1
        )
        attn_output = zero_torch.matmul(attn_output_weights, v)
        attn_output = (
            attn_output.transpose(0, 1).contiguous().view(tgt_len, bsz, embed_dim)
        )
        attn_output = self.out_proj(attn_output)

        if self.batch_first and is_batched:
            attn_output = attn_output.transpose(0, 1)
        elif not is_batched:
            attn_output = attn_output.squeeze(1)

        if need_weights:
            weights_4d = attn_output_weights.view(bsz, self.num_heads, tgt_len, src_len)
            if average_attn_weights:
                weights_out = weights_4d.sum(dim=1) / float(self.num_heads)
            else:
                weights_out = weights_4d
            if not is_batched:
                weights_out = weights_out.squeeze(0)
            return attn_output, weights_out
        return attn_output, None


class TransformerEncoderLayer(Module):
    """TransformerEncoderLayer is made up of self-attention and feedforward network."""

    __constants__: list[str] = ["norm_first"]

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str | Callable[[Tensor], Tensor] = "relu",
        layer_norm_eps: float = 1e-05,
        batch_first: bool = False,
        norm_first: bool = False,
        bias: bool = True,
        device: DeviceLike = None,
        dtype: DTypeLike = None,
    ) -> None:
        """Initializes TransformerEncoderLayer.

        Args:
            d_model: The number of expected features in the input.
            nhead: The number of heads in the multiheadattention models.
            dim_feedforward: The dimension of the feedforward network model.
            dropout: The dropout value.
            activation: The activation function of the intermediate layer (`'relu'`, `'gelu'`, or callable).
            layer_norm_eps: The eps value in layer normalization components.
            batch_first: If True, input and output tensors are provided as `(batch, seq, feature)`.
            norm_first: If True, layer norm is done prior to attention and feedforward operations.
            bias: If False, Linear and LayerNorm layers will not learn an additive bias.
            device: Desired device of parameters.
            dtype: Desired data type of parameters.
        """
        _ = (device, dtype)
        super().__init__()
        self.self_attn: MultiheadAttention = MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=batch_first, bias=bias
        )
        self.linear1: Linear = Linear(d_model, dim_feedforward, bias=bias)
        self.dropout: Dropout = Dropout(dropout)
        self.linear2: Linear = Linear(dim_feedforward, d_model, bias=bias)

        self.norm1: LayerNorm = LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2: LayerNorm = LayerNorm(d_model, eps=layer_norm_eps)
        self.dropout1: Dropout = Dropout(dropout)
        self.dropout2: Dropout = Dropout(dropout)

        if isinstance(activation, str):
            act_mod: Module = ReLU() if activation == "relu" else GELU()
            self.activation: Callable[[Tensor], Tensor] = act_mod
            self.add_module("activation", act_mod)
        else:
            self.activation = activation
        self.norm_first: bool = norm_first
        self.add_module("self_attn", self.self_attn)
        self.add_module("linear1", self.linear1)
        self.add_module("dropout", self.dropout)
        self.add_module("linear2", self.linear2)
        self.add_module("norm1", self.norm1)
        self.add_module("norm2", self.norm2)
        self.add_module("dropout1", self.dropout1)
        self.add_module("dropout2", self.dropout2)

    def forward(
        self,
        src: Tensor,
        src_mask: Tensor | None = None,
        src_key_padding_mask: Tensor | None = None,
        is_causal: bool = False,
    ) -> Tensor:
        """Passes the input through the encoder layer.

        Args:
            src: The sequence to the encoder layer.
            src_mask: The mask for the `src` sequence.
            src_key_padding_mask: The mask for the `src` keys per batch.
            is_causal: If specified, applies a causal mask as `src_mask`.

        Returns:
            Encoded sequence tensor.
        """
        x = src
        if self.norm_first:
            x = x + self._sa_block(
                self.norm1(x), src_mask, src_key_padding_mask, is_causal=is_causal
            )
            x = x + self._ff_block(self.norm2(x))
        else:
            x = self.norm1(
                x
                + self._sa_block(x, src_mask, src_key_padding_mask, is_causal=is_causal)
            )
            x = self.norm2(x + self._ff_block(x))
        return x

    def _sa_block(
        self,
        x: Tensor,
        attn_mask: Tensor | None,
        key_padding_mask: Tensor | None,
        is_causal: bool = False,
    ) -> Tensor:
        """Executes the self-attention sub-block.

        Args:
            x: Input tensor.
            attn_mask: Optional attention mask.
            key_padding_mask: Optional key padding mask.
            is_causal: Whether to apply a causal mask.

        Returns:
            Self-attention output tensor after dropout.
        """
        attn_out, _ = self.self_attn.forward(
            x,
            x,
            x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
            is_causal=is_causal,
        )
        return self.dropout1(attn_out)

    def _ff_block(self, x: Tensor) -> Tensor:
        """Executes the position-wise feed-forward sub-block.

        Args:
            x: Input tensor.

        Returns:
            Feed-forward output tensor after dropout.
        """
        out = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout2(out)


class TransformerDecoderLayer(Module):
    """TransformerDecoderLayer is made up of self-attn, multi-head-attn and feedforward network."""

    __constants__: list[str] = ["norm_first"]

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str | Callable[[Tensor], Tensor] = "relu",
        layer_norm_eps: float = 1e-05,
        batch_first: bool = False,
        norm_first: bool = False,
        bias: bool = True,
        device: DeviceLike = None,
        dtype: DTypeLike = None,
    ) -> None:
        """Initializes TransformerDecoderLayer.

        Args:
            d_model: The number of expected features in the input.
            nhead: The number of heads in the multiheadattention models.
            dim_feedforward: The dimension of the feedforward network model.
            dropout: The dropout value.
            activation: The activation function of the intermediate layer (`'relu'`, `'gelu'`, or callable).
            layer_norm_eps: The eps value in layer normalization components.
            batch_first: If True, input and output tensors are provided as `(batch, seq, feature)`.
            norm_first: If True, layer norm is done prior to self attention, multihead attention and feedforward operations.
            bias: If False, Linear and LayerNorm layers will not learn an additive bias.
            device: Desired device of parameters.
            dtype: Desired data type of parameters.
        """
        _ = (device, dtype)
        super().__init__()
        self.self_attn: MultiheadAttention = MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=batch_first, bias=bias
        )
        self.multihead_attn: MultiheadAttention = MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=batch_first, bias=bias
        )

        self.linear1: Linear = Linear(d_model, dim_feedforward, bias=bias)
        self.dropout: Dropout = Dropout(dropout)
        self.linear2: Linear = Linear(dim_feedforward, d_model, bias=bias)

        self.norm1: LayerNorm = LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2: LayerNorm = LayerNorm(d_model, eps=layer_norm_eps)
        self.norm3: LayerNorm = LayerNorm(d_model, eps=layer_norm_eps)

        self.dropout1: Dropout = Dropout(dropout)
        self.dropout2: Dropout = Dropout(dropout)
        self.dropout3: Dropout = Dropout(dropout)

        if isinstance(activation, str):
            act_mod: Module = ReLU() if activation == "relu" else GELU()
            self.activation: Callable[[Tensor], Tensor] = act_mod
            self.add_module("activation", act_mod)
        else:
            self.activation = activation
        self.norm_first: bool = norm_first
        self.add_module("self_attn", self.self_attn)
        self.add_module("multihead_attn", self.multihead_attn)
        self.add_module("linear1", self.linear1)
        self.add_module("dropout", self.dropout)
        self.add_module("linear2", self.linear2)
        self.add_module("norm1", self.norm1)
        self.add_module("norm2", self.norm2)
        self.add_module("norm3", self.norm3)
        self.add_module("dropout1", self.dropout1)
        self.add_module("dropout2", self.dropout2)
        self.add_module("dropout3", self.dropout3)

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor | None = None,
        tgt_mask: Tensor | None = None,
        memory_mask: Tensor | None = None,
        tgt_key_padding_mask: Tensor | None = None,
        memory_key_padding_mask: Tensor | None = None,
        tgt_is_causal: bool = False,
        memory_is_causal: bool = False,
    ) -> Tensor:
        """Passes the inputs (and masks) through the decoder layer.

        Args:
            tgt: The sequence to the decoder layer.
            memory: The sequence from the last layer of the encoder.
            tgt_mask: The mask for the `tgt` sequence.
            memory_mask: The mask for the `memory` sequence.
            tgt_key_padding_mask: The mask for the `tgt` keys per batch.
            memory_key_padding_mask: The mask for the `memory` keys per batch.
            tgt_is_causal: If specified, applies a causal mask as `tgt_mask`.
            memory_is_causal: If specified, applies a causal mask as `memory_mask`.

        Returns:
            Decoded sequence tensor.
        """
        mem = memory if memory is not None else tgt
        x = tgt
        if self.norm_first:
            x = x + self._sa_block(
                self.norm1(x),
                tgt_mask,
                tgt_key_padding_mask,
                is_causal=tgt_is_causal,
            )
            x = x + self._mha_block(
                self.norm2(x),
                mem,
                memory_mask,
                memory_key_padding_mask,
                is_causal=memory_is_causal,
            )
            x = x + self._ff_block(self.norm3(x))
        else:
            x = self.norm1(
                x
                + self._sa_block(
                    x, tgt_mask, tgt_key_padding_mask, is_causal=tgt_is_causal
                )
            )
            x = self.norm2(
                x
                + self._mha_block(
                    x,
                    mem,
                    memory_mask,
                    memory_key_padding_mask,
                    is_causal=memory_is_causal,
                )
            )
            x = self.norm3(x + self._ff_block(x))
        return x

    def _sa_block(
        self,
        x: Tensor,
        attn_mask: Tensor | None,
        key_padding_mask: Tensor | None,
        is_causal: bool = False,
    ) -> Tensor:
        """Executes the self-attention sub-block.

        Args:
            x: Input tensor.
            attn_mask: Optional attention mask.
            key_padding_mask: Optional key padding mask.
            is_causal: Whether to apply a causal mask.

        Returns:
            Self-attention output tensor after dropout.
        """
        attn_out, _ = self.self_attn.forward(
            x,
            x,
            x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
            is_causal=is_causal,
        )
        return self.dropout1(attn_out)

    def _mha_block(
        self,
        x: Tensor,
        mem: Tensor,
        attn_mask: Tensor | None,
        key_padding_mask: Tensor | None,
        is_causal: bool = False,
    ) -> Tensor:
        """Executes the cross multi-head attention sub-block.

        Args:
            x: Target query tensor.
            mem: Encoder memory tensor.
            attn_mask: Optional cross-attention mask.
            key_padding_mask: Optional memory key padding mask.
            is_causal: Whether to apply a causal mask.

        Returns:
            Cross-attention output tensor after dropout.
        """
        attn_out, _ = self.multihead_attn.forward(
            x,
            mem,
            mem,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
            is_causal=is_causal,
        )
        return self.dropout2(attn_out)

    def _ff_block(self, x: Tensor) -> Tensor:
        """Executes the position-wise feed-forward sub-block.

        Args:
            x: Input tensor.

        Returns:
            Feed-forward output tensor after dropout.
        """
        out = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout3(out)


class TransformerEncoder(Module):
    """TransformerEncoder is a stack of N encoder layers."""

    __constants__: list[str] = ["norm"]

    def __init__(
        self,
        encoder_layer: TransformerEncoderLayer | None,
        num_layers: int,
        norm: Module | None = None,
        enable_nested_tensor: bool = True,
        mask_check: bool = True,
    ) -> None:
        """Initializes TransformerEncoder.

        Args:
            encoder_layer: An instance of the `TransformerEncoderLayer` class.
            num_layers: The number of sub-encoder-layers in the encoder.
            norm: Optional layer normalization component.
            enable_nested_tensor: If True, input will automatically convert to nested tensor.
            mask_check: If True, validates mask properties.
        """
        _ = (enable_nested_tensor, mask_check)
        super().__init__()
        self.layers: ModuleList = ModuleList(
            [copy.deepcopy(encoder_layer) for _ in range(num_layers)]
            if encoder_layer is not None
            else []
        )
        self.num_layers: int = num_layers
        self.norm: Module | None = norm
        self.add_module("layers", self.layers)
        self.add_module("norm", self.norm)

    def forward(
        self,
        src: Tensor,
        mask: Tensor | None = None,
        src_key_padding_mask: Tensor | None = None,
        is_causal: bool | None = None,
    ) -> Tensor:
        """Passes the input through the encoder layers in turn.

        Args:
            src: The sequence to the encoder.
            mask: The mask for the `src` sequence.
            src_key_padding_mask: The mask for the `src` keys per batch.
            is_causal: If specified, applies a causal mask as `mask`.

        Returns:
            Encoded sequence tensor.
        """
        causal_flag = bool(is_causal) if is_causal is not None else False
        output = src
        for mod in self.layers:
            output = mod(
                output,
                src_mask=mask,
                src_key_padding_mask=src_key_padding_mask,
                is_causal=causal_flag,
            )
        if self.norm is not None:
            output = self.norm(output)
        return output


class TransformerDecoder(Module):
    """TransformerDecoder is a stack of N decoder layers."""

    __constants__: list[str] = ["norm"]

    def __init__(
        self,
        decoder_layer: TransformerDecoderLayer | None,
        num_layers: int,
        norm: Module | None = None,
    ) -> None:
        """Initializes TransformerDecoder.

        Args:
            decoder_layer: An instance of the `TransformerDecoderLayer` class.
            num_layers: The number of sub-decoder-layers in the decoder.
            norm: Optional layer normalization component.
        """
        super().__init__()
        self.layers: ModuleList = ModuleList(
            [copy.deepcopy(decoder_layer) for _ in range(num_layers)]
            if decoder_layer is not None
            else []
        )
        self.num_layers: int = num_layers
        self.norm: Module | None = norm
        self.add_module("layers", self.layers)
        self.add_module("norm", self.norm)

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor | None = None,
        tgt_mask: Tensor | None = None,
        memory_mask: Tensor | None = None,
        tgt_key_padding_mask: Tensor | None = None,
        memory_key_padding_mask: Tensor | None = None,
        tgt_is_causal: bool | None = None,
        memory_is_causal: bool = False,
    ) -> Tensor:
        """Passes the inputs (and masks) through the decoder layer in turn.

        Args:
            tgt: The sequence to the decoder.
            memory: The sequence from the last layer of the encoder.
            tgt_mask: The mask for the `tgt` sequence.
            memory_mask: The mask for the `memory` sequence.
            tgt_key_padding_mask: The mask for the `tgt` keys per batch.
            memory_key_padding_mask: The mask for the `memory` keys per batch.
            tgt_is_causal: If specified, applies a causal mask as `tgt_mask`.
            memory_is_causal: If specified, applies a causal mask as `memory_mask`.

        Returns:
            Decoded sequence tensor.
        """
        tgt_causal = bool(tgt_is_causal) if tgt_is_causal is not None else False
        mem = memory if memory is not None else tgt
        output = tgt
        for mod in self.layers:
            output = mod(
                output,
                mem,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
                tgt_is_causal=tgt_causal,
                memory_is_causal=memory_is_causal,
            )
        if self.norm is not None:
            output = self.norm(output)
        return output


class Transformer(Module):
    """A standard encoder-decoder Transformer model."""

    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        custom_encoder: Module | None = None,
        custom_decoder: Module | None = None,
        layer_norm_eps: float = 1e-05,
        batch_first: bool = False,
        norm_first: bool = False,
        bias: bool = True,
        device: DeviceLike = None,
        dtype: DTypeLike = None,
    ) -> None:
        """Initializes Transformer.

        Args:
            d_model: The number of expected features in the encoder/decoder inputs.
            nhead: The number of heads in the multiheadattention models.
            num_encoder_layers: The number of sub-encoder-layers in the encoder.
            num_decoder_layers: The number of sub-decoder-layers in the decoder.
            dim_feedforward: The dimension of the feedforward network model.
            dropout: The dropout value.
            activation: The activation function of encoder/decoder intermediate layer (`'relu'` or `'gelu'`).
            custom_encoder: Optional custom encoder module.
            custom_decoder: Optional custom decoder module.
            layer_norm_eps: The eps value in layer normalization components.
            batch_first: If True, input and output tensors are provided as `(batch, seq, feature)`.
            norm_first: If True, encoder and decoder layers will perform LayerNorms before attention/feedforward.
            bias: If False, Linear and LayerNorm layers will not learn an additive bias.
            device: Desired device of parameters.
            dtype: Desired data type of parameters.
        """
        _ = (device, dtype)
        super().__init__()
        self.d_model: int = d_model
        self.nhead: int = nhead

        self.encoder: Module
        if custom_encoder is not None:
            self.encoder = custom_encoder
        else:
            encoder_layer = TransformerEncoderLayer(
                d_model,
                nhead,
                dim_feedforward,
                dropout,
                activation,
                layer_norm_eps,
                batch_first,
                norm_first,
                bias,
            )
            encoder_norm = LayerNorm(d_model, eps=layer_norm_eps)
            self.encoder = TransformerEncoder(
                encoder_layer, num_encoder_layers, encoder_norm
            )

        self.decoder: Module
        if custom_decoder is not None:
            self.decoder = custom_decoder
        else:
            decoder_layer = TransformerDecoderLayer(
                d_model,
                nhead,
                dim_feedforward,
                dropout,
                activation,
                layer_norm_eps,
                batch_first,
                norm_first,
                bias,
            )
            decoder_norm = LayerNorm(d_model, eps=layer_norm_eps)
            self.decoder = TransformerDecoder(
                decoder_layer, num_decoder_layers, decoder_norm
            )

        self.add_module("encoder", self.encoder)
        self.add_module("decoder", self.decoder)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initiates parameters in the transformer model using Xavier uniform initialization."""
        for p in self.parameters():
            if p.dim() > 1:
                xavier_uniform_(p)

    def forward(
        self,
        src: Tensor,
        tgt: Tensor | None = None,
        src_mask: Tensor | None = None,
        tgt_mask: Tensor | None = None,
        memory_mask: Tensor | None = None,
        src_key_padding_mask: Tensor | None = None,
        tgt_key_padding_mask: Tensor | None = None,
        memory_key_padding_mask: Tensor | None = None,
        src_is_causal: bool | None = None,
        tgt_is_causal: bool | None = None,
        memory_is_causal: bool = False,
    ) -> Tensor:
        """Take in and process masked source/target sequences.

        Args:
            src: The sequence to the encoder.
            tgt: The sequence to the decoder.
            src_mask: The additive mask for the `src` sequence.
            tgt_mask: The additive mask for the `tgt` sequence.
            memory_mask: The additive mask for the encoder output.
            src_key_padding_mask: The Tensor mask for `src` keys per batch.
            tgt_key_padding_mask: The Tensor mask for `tgt` keys per batch.
            memory_key_padding_mask: The Tensor mask for `memory` keys per batch.
            src_is_causal: If specified, applies a causal mask as `src_mask`.
            tgt_is_causal: If specified, applies a causal mask as `tgt_mask`.
            memory_is_causal: If specified, applies a causal mask as `memory_mask`.

        Returns:
            Transformer output tensor.
        """
        target_seq = tgt if tgt is not None else src
        memory = self.encoder(
            src,
            mask=src_mask,
            src_key_padding_mask=src_key_padding_mask,
            is_causal=src_is_causal,
        )
        return self.decoder(
            target_seq,
            memory,
            tgt_mask=tgt_mask,
            memory_mask=memory_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
            tgt_is_causal=tgt_is_causal,
            memory_is_causal=memory_is_causal,
        )


class RotaryPositionalEmbeddings(Module):
    """Rotary Positional Embeddings (`RoPE`) module for Gemma 4, Qwen 3, and Llama-family Transformers."""

    cos_cached: Tensor
    sin_cached: Tensor

    def __init__(
        self,
        dim: int,
        max_seq_len: int = 2048,
        base: float = 10000.0,
        interleaved: bool = False,
        seq_dim: int = -2,
    ) -> None:
        """Initializes `RotaryPositionalEmbeddings` with precomputed cosine and sine frequency buffers.

        Args:
            dim: Per-head rotary embedding dimension (must be positive and even).
            max_seq_len: Maximum sequence length cached in `cos_cached` and `sin_cached`.
            base: Geometric frequency base (`theta`, e.g. `10000.0` or `1000000.0`).
            interleaved: Whether to rotate adjacent even/odd feature pairs instead of split halves.
            seq_dim: Default sequence dimension for 4-D inputs (`-2`/`2` for `(B, H, T, D)`, `1` for `(B, T, H, D)`).
        """
        super().__init__()
        if dim <= 0 or dim % 2 != 0:
            raise ValueError(f"RoPE dim must be positive and even, got {dim}")
        self.dim: int = dim
        self.max_seq_len: int = max_seq_len
        self.base: float = float(base)
        self.interleaved: bool = interleaved
        self.seq_dim: int = seq_dim

        exponents = zero_torch.arange(0, dim, 2, dtype=DType.float32) / float(dim)
        inv_freq = 1.0 / zero_torch.power(self.base, exponents)
        positions = zero_torch.arange(0, max_seq_len, dtype=DType.float32)
        freqs = zero_torch.unsqueeze(positions, 1) * zero_torch.unsqueeze(inv_freq, 0)
        self.register_buffer("cos_cached", zero_torch.cos(freqs))
        self.register_buffer("sin_cached", zero_torch.sin(freqs))

    def forward(
        self,
        x: Tensor,
        input_pos: Tensor | None = None,
        seq_dim: int = -2,
    ) -> Tensor:
        """Applies rotary positional embeddings to `x`.

        Args:
            x: Query or key tensor of shape `(B, H, T, D)`, `(B, T, H, D)`, `(B, T, D)`, or `(T, D)`.
            input_pos: Optional integer position index tensor of shape `(T,)` or `(B, T)`.
            seq_dim: Sequence axis of `x` (`-2`/`2` for `(B, H, T, D)`, `1` for `(B, T, H, D)`).

        Returns:
            Rotary-embedded tensor matching `x.shape`.
        """
        eff_seq_dim = self.seq_dim if seq_dim == -2 else seq_dim
        ndim = len(x.shape)
        norm_sd = eff_seq_dim if eff_seq_dim >= 0 else ndim + eff_seq_dim
        if input_pos is not None:
            cos_sel = self.cos_cached[input_pos]
            sin_sel = self.sin_cached[input_pos]
            if ndim == 4 and len(cos_sel.shape) == 3:
                unsq_dim = 2 if norm_sd == 1 else 1
                cos_sel = zero_torch.unsqueeze(cos_sel, unsq_dim)
                sin_sel = zero_torch.unsqueeze(sin_sel, unsq_dim)
            return apply_rotary_emb(
                x,
                cos_sel,
                sin_sel,
                interleaved=self.interleaved,
                seq_dim=eff_seq_dim,
            )

        seq_len = int(x.shape[norm_sd])
        return apply_rotary_emb(
            x,
            self.cos_cached[:seq_len],
            self.sin_cached[:seq_len],
            interleaved=self.interleaved,
            seq_dim=eff_seq_dim,
        )


class GroupedQueryAttention(Module):
    """Grouped-Query Attention (`GQA`) module with optional QK-RMSNorm, RoPE, and buffer-backed causal mask."""

    causal_bias: Tensor

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_kv_heads: int | None = None,
        head_dim: int | None = None,
        bias: bool = False,
        use_qk_norm: bool = False,
        qk_norm_eps: float = 1e-6,
        qk_zero_centered_rmsnorm: bool = False,
        rope_theta: float | None = None,
        max_seq_len: int = 2048,
        is_causal: bool = False,
    ) -> None:
        """Initializes `GroupedQueryAttention` with projection layers, optional QK-RMSNorm/RoPE, and `causal_bias` buffer.

        Args:
            embed_dim: Input and output model hidden dimension.
            num_heads: Number of query attention heads (`H_q`).
            num_kv_heads: Number of key/value heads (`H_kv`, defaults to `num_heads`; must divide `num_heads`).
            head_dim: Per-head feature dimension (defaults to `embed_dim // num_heads`).
            bias: Whether `q_proj`, `k_proj`, `v_proj`, and `o_proj` include learnable bias vectors.
            use_qk_norm: Whether to apply per-head `RMSNorm` to projected queries and keys before RoPE.
            qk_norm_eps: Epsilon added for numerical stability in `q_norm` and `k_norm`.
            qk_zero_centered_rmsnorm: Whether `q_norm` and `k_norm` use Gemma-style `(1.0 + weight)` scaling.
            rope_theta: Optional geometric RoPE base frequency (`theta`); disables internal RoPE when `None`.
            max_seq_len: Maximum sequence length pre-allocated in `causal_bias` (and `rope` if enabled).
            is_causal: Default causal masking flag applied during `forward`.
        """
        super().__init__()
        resolved_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        if (
            num_heads <= 0
            or resolved_kv_heads <= 0
            or num_heads % resolved_kv_heads != 0
        ):
            raise ValueError(
                f"num_heads ({num_heads}) must be positive and divisible by num_kv_heads ({resolved_kv_heads})"
            )
        if head_dim is None and embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads}) when head_dim is None"
            )
        resolved_head_dim = (embed_dim // num_heads) if head_dim is None else head_dim
        if resolved_head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {resolved_head_dim}")

        self.embed_dim: int = embed_dim
        self.num_heads: int = num_heads
        self.num_kv_heads: int = resolved_kv_heads
        self.num_kv_groups: int = num_heads // resolved_kv_heads
        self.head_dim: int = resolved_head_dim
        self.use_qk_norm: bool = use_qk_norm
        self.qk_norm_eps: float = qk_norm_eps
        self.qk_zero_centered_rmsnorm: bool = qk_zero_centered_rmsnorm
        self.rope_theta: float | None = rope_theta
        self.max_seq_len: int = max_seq_len
        self.is_causal: bool = is_causal
        self.scale: float = 1.0 / math.sqrt(float(resolved_head_dim))

        q_dim = num_heads * resolved_head_dim
        kv_dim = resolved_kv_heads * resolved_head_dim
        self.q_proj: Linear = Linear(embed_dim, q_dim, bias=bias)
        self.k_proj: Linear = Linear(embed_dim, kv_dim, bias=bias)
        self.v_proj: Linear = Linear(embed_dim, kv_dim, bias=bias)
        self.o_proj: Linear = Linear(q_dim, embed_dim, bias=bias)

        self.q_norm: RMSNorm | None
        self.k_norm: RMSNorm | None
        if use_qk_norm:
            self.q_norm = RMSNorm(
                resolved_head_dim,
                eps=qk_norm_eps,
                zero_centered=qk_zero_centered_rmsnorm,
            )
            self.k_norm = RMSNorm(
                resolved_head_dim,
                eps=qk_norm_eps,
                zero_centered=qk_zero_centered_rmsnorm,
            )
        else:
            self.q_norm = None
            self.k_norm = None

        self.rope: RotaryPositionalEmbeddings | None
        if rope_theta is not None:
            self.rope = RotaryPositionalEmbeddings(
                dim=resolved_head_dim,
                max_seq_len=max_seq_len,
                base=rope_theta,
            )
        else:
            self.rope = None

        row_idx = zero_torch.unsqueeze(
            zero_torch.arange(0, max_seq_len, dtype=DType.int64), 1
        )
        col_idx = zero_torch.unsqueeze(
            zero_torch.arange(0, max_seq_len, dtype=DType.int64), 0
        )
        causal_2d = zero_torch.where(
            col_idx > row_idx,
            zero_torch.full((max_seq_len, max_seq_len), -1e9),
            zero_torch.zeros((max_seq_len, max_seq_len)),
        )
        self.register_buffer(
            "causal_bias",
            zero_torch.reshape(causal_2d, (1, 1, max_seq_len, max_seq_len)),
        )

    def forward(
        self,
        x: Tensor,
        key: Tensor | None = None,
        value: Tensor | None = None,
        attn_mask: Tensor | None = None,
        input_pos: Tensor | None = None,
        is_causal: bool | None = None,
    ) -> Tensor:
        """Computes grouped-query attention over `x` (and optional `key`/`value` context).

        Args:
            x: Query hidden states of shape `(B, T_q, embed_dim)`.
            key: Optional key hidden states of shape `(B, T_kv, embed_dim)` (defaults to `x`).
            value: Optional value hidden states of shape `(B, T_kv, embed_dim)` (defaults to `key`).
            attn_mask: Optional additive attention mask broadcastable to `(B, num_heads, T_q, T_kv)`.
            input_pos: Optional position index tensor forwarded to `self.rope` when RoPE is enabled.
            is_causal: Optional override for `self.is_causal`; slices `self.causal_bias` when `True`.

        Returns:
            Output hidden states of shape `(B, T_q, embed_dim)`.
        """
        k_src = x if key is None else key
        v_src = k_src if value is None else value
        bsz = x.shape[0]
        q_len = int(x.shape[1])
        kv_len = int(k_src.shape[1])

        q = self.q_proj(x).reshape(bsz, q_len, self.num_heads, self.head_dim)
        k = self.k_proj(k_src).reshape(bsz, kv_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(v_src).reshape(bsz, kv_len, self.num_kv_heads, self.head_dim)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.rope is not None:
            q = self.rope(q, input_pos=input_pos, seq_dim=-2)
            k = self.rope(k, input_pos=input_pos, seq_dim=-2)

        if self.num_kv_groups > 1:
            k = _repeat_kv_heads_nd(k, self.num_kv_heads, self.num_kv_groups)
            v = _repeat_kv_heads_nd(v, self.num_kv_heads, self.num_kv_groups)

        scores = zero_torch.matmul(q, zero_torch.swapaxes(k, -2, -1)) * self.scale
        eff_causal = self.is_causal if is_causal is None else is_causal
        if attn_mask is not None:
            scores = scores + attn_mask
        elif eff_causal:
            scores = scores + self.causal_bias[:, :, :q_len, :kv_len]

        weights = zero_torch.nn.functional.softmax(scores, dim=-1)
        ctx = (
            zero_torch.matmul(weights, v)
            .transpose(1, 2)
            .reshape(bsz, q_len, self.num_heads * self.head_dim)
        )
        return self.o_proj(ctx)
