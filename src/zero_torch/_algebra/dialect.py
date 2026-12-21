"""ml-switcheroo-compiler v0.0.7 FrontendDialectContract, Tier-0 Device/DType Codecs, LayoutSpec, and Archive Hydration for zero-pytorch."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar, Union

from ml_switcheroo_compiler import FrozenTensorArchive
from ml_switcheroo_compiler.contracts import (
    CheckedIso,
    DialectEqualityWitnesses,
    DialectLawSamples,
    FrontendDialectContract,
    FunctionalizedModule,
    RNGDisciplineWitness,
    TensorTree,
    permute_4d_conv_kernel,
    permute_flattened_spatial_linear_weight,
    verify_frontend_dialect_laws,
)
from ml_switcheroo_compiler.core.config import EagerExecutionScope, EagerMode
from ml_switcheroo_compiler.core.device import Device as CompilerDevice
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    InvariantViolationFault,
)
from ml_switcheroo_compiler.core.tensor import Tensor as SwitcherooTensor
from ml_switcheroo_compiler.ops.dispatcher import dispatch_op
from ml_switcheroo_compiler.verification import build_float_tensor
from ml_switcheroo_types import (
    DTYPE_EQ,
    DTYPE_HASH,
    DTYPE_ORD,
    DTYPE_STR_CODEC,
    Codec,
    CodecError,
    ConvKernelLayout,
    DType,
    Eq,
    Err,
    LogicalMesh,
    NonEmpty,
    Ok,
    PartitionSpec,
    Result,
    SpatialLayout,
    StateParadigm,
    Validation,
    dialect_default_conv_kernel_layout,
    dialect_default_spatial_layout,
    is_non_bool_int,
    parse_dtype_result,
)
from ml_switcheroo_types.device import (
    DEVICE_EQ,
    DEVICE_HASH,
    DEVICE_ORD,
    DEVICE_PRETTY,
    DEVICE_STR_CODEC,
    Device,
    DeviceType,
)
from ml_switcheroo_types.device import (
    parse_device_spec as parse_tier0_device_spec,
)

from zero_torch._types import Scalar, _require_not_none
from zero_torch.nn.functional_norm import _FUNCTIONAL_BUFFER_UPDATES
from zero_torch.nn.linear import Linear
from zero_torch.nn.module import Module
from zero_torch.tensor import Tensor

if TYPE_CHECKING:
    from typing import TypeAlias

_ModT = TypeVar("_ModT", bound=Module)

_ModuleOutputTree: TypeAlias = Union[
    Tensor,
    SwitcherooTensor,
    Scalar,
    Sequence["_ModuleOutputTree"],
    Mapping[str, "_ModuleOutputTree"],
    None,
]

_SUPPORTED_TORCH_DTYPES: frozenset[DType] = frozenset(
    {
        DType.float64,
        DType.float32,
        DType.float16,
        DType.bfloat16,
        DType.float8_e4m3fn,
        DType.float8_e4m3fnuz,
        DType.float8_e5m2,
        DType.float8_e5m2fnuz,
        DType.complex64,
        DType.complex128,
        DType.int64,
        DType.int32,
        DType.int16,
        DType.int8,
        DType.uint64,
        DType.uint32,
        DType.uint16,
        DType.uint8,
        DType.bool,
    }
)


@dataclass(frozen=True)
class TorchDeviceSpec:
    """Immutable PyTorch frontend device witness (`type`, `index`) backed by Tier-0 `ml_switcheroo_types.device.Device`.

    Attributes:
        type: Canonical lowercase device family (`"cpu"`, `"cuda"`, `"mps"`, `"meta"`, `"xpu"`, `"rocm"`).
        index: Non-negative device ordinal index.
    """

    type: str = "cpu"
    index: int = 0

    def to_tier0_device(self) -> Result[CodecError, Device]:
        """Convert this `TorchDeviceSpec` into a Tier-0 `Device` via `DEVICE_STR_CODEC`.

        Returns:
            `Ok(Device)` when valid, otherwise `Err(CodecError)`.
        """
        return DEVICE_STR_CODEC.decode(f"{self.type}:{self.index}")


@dataclass(frozen=True)
class TorchGeneratorSeed:
    """Immutable PyTorch PRNG generator state witness (`seed`, `offset`).

    Attributes:
        seed: Non-negative 31-bit integer seed.
        offset: Non-negative stream offset counter.
    """

    seed: int
    offset: int = 0


@dataclass(frozen=True)
class TorchLayoutSpec:
    """Immutable tensor and weight layout witness for the `zero_torch` frontend dialect.

    Attributes:
        activation_layout: 4-D spatial activation layout (`SpatialLayout.NCHW`).
        conv_kernel_layout: 4-D 2-D convolution filter layout (`ConvKernelLayout.OIHW`).
        linear_weight_transposed: Whether 2-D `Linear` weights use `(out_features, in_features)` layout.
    """

    activation_layout: SpatialLayout = SpatialLayout.NCHW
    conv_kernel_layout: ConvKernelLayout = ConvKernelLayout.OIHW
    linear_weight_transposed: bool = True


ZERO_TORCH_LAYOUT_SPEC: TorchLayoutSpec = TorchLayoutSpec(
    activation_layout=dialect_default_spatial_layout("zero_torch"),
    conv_kernel_layout=dialect_default_conv_kernel_layout("zero_torch"),
    linear_weight_transposed=True,
)


def _torch_tensor_to_compiler(
    tensor: Tensor,
) -> Result[CompilerDomainError, SwitcherooTensor]:
    """Lift a strided `zero_torch.Tensor` into a canonical `ml_switcheroo_compiler.Tensor`.

    Args:
        tensor: Frontend `zero_torch.Tensor` instance.

    Returns:
        `Ok(SwitcherooTensor)` for dense strided tensors, or `Err(InvariantViolationFault)` if sparse.
    """
    if tensor._is_sparse:
        return Err(
            InvariantViolationFault(
                subsystem="zero_torch.tensor_iso",
                invariant="strided_tensor_required",
                context=f"Sparse tensor layout {tensor.layout!r} must be densified before dense Tensor iso",
            )
        )
    return Ok(tensor._tensor)


def _compiler_tensor_to_torch(
    tensor: SwitcherooTensor,
) -> Result[CompilerDomainError, Tensor]:
    """Project a canonical `ml_switcheroo_compiler.Tensor` into a `zero_torch.Tensor`.

    Args:
        tensor: Compiler `Tensor` instance.

    Returns:
        `Ok(Tensor)` wrapping `tensor`.
    """
    return Ok(Tensor(tensor))


ZERO_TORCH_TENSOR_ISO: CheckedIso[Tensor, SwitcherooTensor] = CheckedIso(
    to_target=_torch_tensor_to_compiler,
    from_target=_compiler_tensor_to_torch,
)


def _encode_torch_dtype(dtype_name: str) -> CompilerDType:
    """Encode a canonical PyTorch dtype string into Tier-0 `DType` via `parse_dtype_result`.

    Args:
        dtype_name: Canonical dtype name (e.g. `"float32"` or `"torch.float32"`).

    Returns:
        Corresponding Tier-0 `DType` enum member.
    """
    normalized = (
        dtype_name.strip().lower().removeprefix("torch.").removeprefix("dtype.")
    )
    parsed = parse_dtype_result(normalized)
    if isinstance(parsed, Ok) and parsed.value in _SUPPORTED_TORCH_DTYPES:
        return parsed.value
    return DType.float32


def _decode_torch_dtype(wire_dtype: CompilerDType) -> Result[CodecError, str]:
    """Decode a Tier-0 `DType` wire enum into a canonical PyTorch dtype string via `DTYPE_STR_CODEC`.

    Args:
        wire_dtype: Compiler/Tier-0 `DType` enum value.

    Returns:
        `Ok` canonical dtype string or `Err(CodecError)`.
    """
    if wire_dtype not in _SUPPORTED_TORCH_DTYPES:
        return Err(
            CodecError(
                path=("dtype",),
                expected="supported PyTorch DType",
                actual_description=DTYPE_STR_CODEC.encode(wire_dtype),
                message=f"Unsupported PyTorch dtype {wire_dtype.value!r}",
            )
        )
    return Ok(DTYPE_STR_CODEC.encode(wire_dtype))


ZERO_TORCH_DTYPE_CODEC: Codec[CompilerDType, str] = Codec(
    encode=_encode_torch_dtype,
    decode=_decode_torch_dtype,
)


def _encode_torch_device(dev: TorchDeviceSpec) -> CompilerDevice:
    """Encode a `TorchDeviceSpec` into a `ml_switcheroo_compiler.core.device.Device` via Tier-0 `parse_device_spec`.

    Args:
        dev: Frontend `TorchDeviceSpec` instance.

    Returns:
        Canonical compiler `Device`.
    """
    parsed = parse_tier0_device_spec(f"{dev.type}:{dev.index}")
    if isinstance(parsed, Ok):
        return CompilerDevice(parsed.value.device_type, parsed.value.index)
    return CompilerDevice(dev.type, dev.index)


def _decode_torch_device(
    wire_dev: CompilerDevice,
) -> Result[CodecError, TorchDeviceSpec]:
    """Decode a `ml_switcheroo_compiler.core.device.Device` into `TorchDeviceSpec` via Tier-0 `parse_device_spec`.

    Args:
        wire_dev: Compiler `Device` instance.

    Returns:
        `Ok(TorchDeviceSpec)` or `Err(CodecError)` if device backend is empty or unrecognized.
    """
    raw_type = wire_dev.type.strip()
    if not raw_type:
        return Err(
            CodecError(
                path=("device",),
                expected="non-empty device type with non-negative ordinal",
                actual_description=f"({wire_dev.type!r}, {wire_dev.index})",
                message=f"Invalid compiler device ({wire_dev.type!r}, {wire_dev.index})",
            )
        )
    parsed = parse_tier0_device_spec(f"{raw_type}:{wire_dev.index}")
    if isinstance(parsed, Err):
        return Err(
            CodecError(
                path=("device",),
                expected="supported Tier-0 DeviceType with non-negative ordinal",
                actual_description=f"({wire_dev.type!r}, {wire_dev.index})",
                message=parsed.error.reason,
            )
        )
    return Ok(TorchDeviceSpec(type=parsed.value.type, index=parsed.value.index))


ZERO_TORCH_DEVICE_CODEC: Codec[CompilerDevice, TorchDeviceSpec] = Codec(
    encode=_encode_torch_device,
    decode=_decode_torch_device,
)


def _mix_seed_31bit(seed: int, offset: int, stream_idx: int) -> int:
    """Deterministically mix `(seed, offset, stream_idx)` into a 31-bit non-negative seed integer.

    Args:
        seed: Base seed integer.
        offset: Generator stream offset.
        stream_idx: Subkey index (`0 <= stream_idx < num`).

    Returns:
        Non-negative 31-bit integer sub-seed.
    """
    acc = (seed ^ (offset * 0x9E3779B9) ^ ((stream_idx + 1) * 0x85EBCA6B)) & 0xFFFFFFFF
    acc = ((acc ^ (acc >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    acc = ((acc ^ (acc >> 15)) * 0x846CA68B) & 0xFFFFFFFF
    return (acc ^ (acc >> 16)) & 0x7FFFFFFF


def _split_generator_seed(
    gen: TorchGeneratorSeed,
    num: int,
) -> Result[CompilerDomainError, tuple[TorchGeneratorSeed, ...]]:
    """Deterministically split a `TorchGeneratorSeed` into `num` independent sub-seeds.

    Args:
        gen: Source `TorchGeneratorSeed`.
        num: Positive number of sub-seeds to derive.

    Returns:
        `Ok` tuple of `num` derived `TorchGeneratorSeed` values, or `Err`.
    """
    if not is_non_bool_int(num) or num <= 0 or gen.seed < 0 or gen.offset < 0:
        return Err(
            InvariantViolationFault(
                subsystem="zero_torch.rng_discipline",
                invariant="valid_generator_split_request",
                context=f"Expected non-negative seed/offset and num >= 1, got gen={gen}, num={num}",
            )
        )
    subkeys = tuple(
        TorchGeneratorSeed(
            seed=_mix_seed_31bit(gen.seed, gen.offset, idx),
            offset=gen.offset + idx + 1,
        )
        for idx in range(num)
    )
    return Ok(subkeys)


def _generator_to_canonical_seed(
    gen: TorchGeneratorSeed,
) -> Result[CompilerDomainError, SwitcherooTensor]:
    """Encode a `TorchGeneratorSeed` into a canonical 2-element `int32` seed `SwitcherooTensor`.

    Args:
        gen: Frontend `TorchGeneratorSeed`.

    Returns:
        `Ok(SwitcherooTensor)` of shape `(2,)` and dtype `int32`, or `Err`.
    """
    if (
        not is_non_bool_int(gen.seed)
        or not is_non_bool_int(gen.offset)
        or gen.seed < 0
        or gen.offset < 0
    ):
        return Err(
            InvariantViolationFault(
                subsystem="zero_torch.rng_discipline",
                invariant="non_negative_generator_seed",
                context=f"Expected non-negative int seed/offset, got {gen}",
            )
        )
    seed_t = Tensor([gen.seed, gen.offset], dtype=CompilerDType.int32)
    return Ok(seed_t._tensor)


def _generator_from_canonical_seed(
    seed_tensor: SwitcherooTensor,
) -> Result[CompilerDomainError, TorchGeneratorSeed]:
    """Decode a canonical 2-element seed `SwitcherooTensor` into a `TorchGeneratorSeed`.

    Args:
        seed_tensor: Canonical 2-element seed `SwitcherooTensor`.

    Returns:
        `Ok(TorchGeneratorSeed)` or `Err(InvariantViolationFault)`.
    """
    if seed_tensor.shape != (2,):
        return Err(
            InvariantViolationFault(
                subsystem="zero_torch.rng_discipline",
                invariant="canonical_seed_shape_2",
                context=f"Expected canonical seed shape (2,), got {seed_tensor.shape}",
            )
        )
    vals = Tensor(seed_tensor).tolist()
    if (
        not isinstance(vals, list)
        or len(vals) != 2
        or not isinstance(vals[0], (int, float))
        or not isinstance(vals[1], (int, float))
    ):
        return Err(
            InvariantViolationFault(
                subsystem="zero_torch.rng_discipline",
                invariant="canonical_seed_numeric_pair",
                context=f"Expected 2 numeric seed elements, got {vals!r}",
            )
        )
    seed_val = int(vals[0])
    offset_val = int(vals[1])
    if seed_val < 0 or offset_val < 0:
        return Err(
            InvariantViolationFault(
                subsystem="zero_torch.rng_discipline",
                invariant="canonical_seed_non_negative",
                context=f"Expected non-negative seed pair, got ({seed_val}, {offset_val})",
            )
        )
    return Ok(TorchGeneratorSeed(seed=seed_val, offset=offset_val))


ZERO_TORCH_RNG_WITNESS: RNGDisciplineWitness[TorchGeneratorSeed] = RNGDisciplineWitness(
    split_key=_split_generator_seed,
    to_canonical_seed=_generator_to_canonical_seed,
    from_canonical_seed=_generator_from_canonical_seed,
)


def _flatten_tensor_tree_node(
    node: TensorTree,
    prefix: str,
    out: dict[str, SwitcherooTensor],
) -> None:
    """Recursively flattens an arbitrary nested `TensorTree` into dotted `dict[str, SwitcherooTensor]` entries.

    Args:
        node: Current `TensorTree` leaf, `Mapping`, or `Sequence`.
        prefix: Dotted hierarchical key prefix accumulated from ancestors.
        out: Destination flat dictionary mapping dotted names to compiler `SwitcherooTensor` leaves.
    """
    if isinstance(node, SwitcherooTensor):
        out[prefix] = node
        return
    if isinstance(node, Mapping):
        for k, child in node.items():
            child_key = f"{prefix}.{k}" if prefix else str(k)
            _flatten_tensor_tree_node(child, child_key, out)
        return
    for idx, child in enumerate(node):
        child_key = f"{prefix}.{idx}" if prefix else str(idx)
        _flatten_tensor_tree_node(child, child_key, out)


def _unflatten_like_tensor_tree(
    template: TensorTree,
    flat_values: Mapping[str, SwitcherooTensor],
    prefix: str = "",
) -> TensorTree:
    """Rebuilds a `TensorTree` structurally isomorphic to `template` populated from `flat_values`.

    Args:
        template: Reference `TensorTree` defining the output nesting structure.
        flat_values: Flat dotted-path mapping of updated `SwitcherooTensor` leaves.
        prefix: Current dotted key prefix.

    Returns:
        Updated `TensorTree` matching the nesting structure of `template`.
    """
    if isinstance(template, SwitcherooTensor):
        return flat_values.get(prefix, template)
    if isinstance(template, Mapping):
        return {
            str(k): _unflatten_like_tensor_tree(
                child, flat_values, f"{prefix}.{k}" if prefix else str(k)
            )
            for k, child in template.items()
        }
    if isinstance(template, tuple):
        return tuple(
            _unflatten_like_tensor_tree(
                child, flat_values, f"{prefix}.{idx}" if prefix else str(idx)
            )
            for idx, child in enumerate(template)
        )
    return [
        _unflatten_like_tensor_tree(
            child, flat_values, f"{prefix}.{idx}" if prefix else str(idx)
        )
        for idx, child in enumerate(template)
    ]


def _extract_flat_tensor_dict(
    tree: TensorTree,
    subsystem: str,
) -> Result[CompilerDomainError, dict[str, SwitcherooTensor]]:
    """Validate and flatten a flat or nested `TensorTree` mapping into `dict[str, SwitcherooTensor]`.

    Args:
        tree: Candidate `TensorTree` mapping flat or hierarchical parameter/buffer keys to leaves.
        subsystem: Diagnostic subsystem label.

    Returns:
        `Ok(dict[str, SwitcherooTensor])` or `Err(InvariantViolationFault)`.
    """
    if not isinstance(tree, Mapping):
        return Err(
            InvariantViolationFault(
                subsystem=subsystem,
                invariant="expected_mapping_tensor_tree",
                context=f"Expected Mapping[str, TensorTree], got {type(tree).__name__}",
            )
        )
    extracted: dict[str, SwitcherooTensor] = {}
    _flatten_tensor_tree_node(tree, "", extracted)
    return Ok(extracted)


def _project_module_output_tree(
    raw_out: _ModuleOutputTree,
) -> Result[CompilerDomainError, TensorTree]:
    """Converts a `zero_torch.nn.Module` forward output tree into a canonical `TensorTree`.

    Supports single `Tensor`s, nested `tuple`/`list`s (dropping auxiliary `None` slots such as
    `MultiheadAttention(..., need_weights=False)` returning `(attn_output, None)`), and nested `Mapping`s.

    Args:
        raw_out: Raw output returned by `Module.__call__`.

    Returns:
        `Ok(TensorTree)` or `Err(InvariantViolationFault)`.
    """
    if isinstance(raw_out, Tensor):
        return Ok(raw_out._tensor)
    if isinstance(raw_out, SwitcherooTensor):
        return Ok(raw_out)
    if isinstance(raw_out, Mapping):
        if not raw_out:
            return Err(
                InvariantViolationFault(
                    subsystem="zero_torch.functionalize.forward",
                    invariant="non_empty_mapping_forward_output",
                    context="Module forward returned an empty mapping",
                )
            )
        mapped_out: dict[str, TensorTree] = {}
        for k, child in raw_out.items():
            c_res = _project_module_output_tree(child)
            if isinstance(c_res, Err):
                return c_res
            mapped_out[str(k)] = c_res.value
        return Ok(mapped_out)
    if isinstance(raw_out, (tuple, list)):
        non_none = [elem for elem in raw_out if elem is not None]
        if not non_none:
            return Err(
                InvariantViolationFault(
                    subsystem="zero_torch.functionalize.forward",
                    invariant="non_empty_sequence_forward_output",
                    context="Module forward returned an empty or all-None sequence",
                )
            )
        seq_out: list[TensorTree] = []
        for elem in non_none:
            e_res = _project_module_output_tree(elem)
            if isinstance(e_res, Err):
                return e_res
            seq_out.append(e_res.value)
        if isinstance(raw_out, tuple):
            return Ok(tuple(seq_out))
        return Ok(seq_out)
    return Err(
        InvariantViolationFault(
            subsystem="zero_torch.functionalize.forward",
            invariant="tensor_tree_forward_output",
            context=f"Unsupported Module forward output type {type(raw_out).__name__}",
        )
    )


def _build_functionalized_torch_module(
    module: _ModT,
) -> FunctionalizedModule[_ModT]:
    """Constructs a `FunctionalizedModule` witness preserving the concrete `_ModT` type.

    Args:
        module: Stateful OOP `zero_torch.nn.Module` instance.

    Returns:
        `FunctionalizedModule[_ModT]` decomposition record.
    """
    init_params: dict[str, SwitcherooTensor] = {
        name: param._tensor for name, param in module.named_parameters()
    }
    init_buffers: dict[str, SwitcherooTensor] = {
        name: buf._tensor for name, buf in module.named_buffers()
    }

    def _reconstruct(
        params_tree: TensorTree,
        buffers_tree: TensorTree,
    ) -> Result[CompilerDomainError, _ModT]:
        """Reconstruct an independent `zero_torch.nn.Module` from pure parameter and buffer trees.

        Args:
            params_tree: Mapping of trainable parameter compiler tensors.
            buffers_tree: Mapping of non-trainable buffer compiler tensors.

        Returns:
            `Ok(_ModT)` with injected parameters and buffers, or `Err`.
        """
        p_res = _extract_flat_tensor_dict(
            params_tree, "zero_torch.functionalize.params"
        )
        if isinstance(p_res, Err):
            return p_res
        b_res = _extract_flat_tensor_dict(
            buffers_tree, "zero_torch.functionalize.buffers"
        )
        if isinstance(b_res, Err):
            return b_res

        cloned: _ModT = copy.deepcopy(module)
        for p_name, param_obj in cloned.named_parameters():
            if p_name not in p_res.value:
                return Err(
                    InvariantViolationFault(
                        subsystem="zero_torch.functionalize.params",
                        invariant="complete_parameter_keys",
                        context=f"Missing parameter key {p_name!r} during reconstruction",
                    )
                )
            param_obj._tensor = p_res.value[p_name]

        for b_name, buf_obj in cloned.named_buffers():
            if b_name not in b_res.value:
                return Err(
                    InvariantViolationFault(
                        subsystem="zero_torch.functionalize.buffers",
                        invariant="complete_buffer_keys",
                        context=f"Missing buffer key {b_name!r} during reconstruction",
                    )
                )
            buf_obj._tensor = b_res.value[b_name]

        return Ok(cloned)

    def _pure_forward(
        params_tree: TensorTree,
        buffers_tree: TensorTree,
        inputs: tuple[SwitcherooTensor, ...],
    ) -> Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
        """Execute a pure stateless forward pass over `(params_tree, buffers_tree, inputs)`.

        Args:
            params_tree: Pure trainable parameter tree.
            buffers_tree: Pure non-trainable buffer tree.
            inputs: Tuple of forward input compiler tensors.

        Returns:
            `Ok((output_tree, updated_buffers_tree))` or `Err`.
        """
        if not inputs:
            return Err(
                InvariantViolationFault(
                    subsystem="zero_torch.functionalize.forward",
                    invariant="non_empty_inputs",
                    context="Expected at least one input tensor for Module forward pass",
                )
            )
        rebuilt_res = _reconstruct(params_tree, buffers_tree)
        if isinstance(rebuilt_res, Err):
            return rebuilt_res
        rebuilt_mod = rebuilt_res.value
        buf_updates: dict[int, Tensor] = {}
        tok = _FUNCTIONAL_BUFFER_UPDATES.set(buf_updates)
        try:
            torch_inputs = tuple(Tensor(inp) for inp in inputs)
            raw_out: _ModuleOutputTree = rebuilt_mod(*torch_inputs)
        finally:
            _FUNCTIONAL_BUFFER_UPDATES.reset(tok)
        out_res = _project_module_output_tree(raw_out)
        if isinstance(out_res, Err):
            return out_res
        updated_flat_buffers: dict[str, SwitcherooTensor] = {
            name: (
                buf_updates[id(buf)]._tensor if id(buf) in buf_updates else buf._tensor
            )
            for name, buf in rebuilt_mod.named_buffers()
        }
        updated_buffers = _unflatten_like_tensor_tree(
            buffers_tree, updated_flat_buffers
        )
        return Ok((out_res.value, updated_buffers))

    return FunctionalizedModule(
        trainable_params=init_params,
        non_trainable_buffers=init_buffers,
        pure_forward=_pure_forward,
        reconstruct=_reconstruct,
    )


def functionalize_torch_module(
    module: _ModT,
) -> Result[CompilerDomainError, FunctionalizedModule[_ModT]]:
    """Decompose a stateful OOP `zero_torch.nn.Module` into a pure `FunctionalizedModule` witness.

    Witnesses `StateParadigm.STATEFUL_OOP` and `SpatialLayout.NCHW`: extracts all trainable
    parameters (`named_parameters`) and non-trainable buffers (`named_buffers`), executes
    stateless pure forward passes on deep-copied module instances without mutating `module`,
    and reconstructs independent `Module` instances from updated parameter/buffer trees.

    Args:
        module: Stateful OOP `zero_torch.nn.Module` instance.

    Returns:
        `Ok(FunctionalizedModule[_ModT])`.
    """
    return Ok(_build_functionalized_torch_module(module))


def hydrate_torch_module_from_archive(
    module: _ModT,
    archive: FrozenTensorArchive,
    mapping: Mapping[str, str],
    *,
    transpose_linear: Sequence[str] = (),
    permute_conv_hwio_to_oihw: Sequence[str] = (),
    flatten_nhwc_to_nchw_linear: Mapping[str, tuple[int, int, int]] | None = None,
) -> Result[CompilerDomainError, _ModT]:
    """Hydrates a `zero_torch.nn.Module` from a `FrozenTensorArchive` with canonical layout permutations.

    Args:
        module: Initialized `zero_torch.nn.Module` template whose parameters/buffers will be hydrated.
        archive: Canonical `FrozenTensorArchive` mapping archive entry names to flat float tuples.
        mapping: Mapping from target `module` parameter/buffer dotted path to `archive` entry key.
        transpose_linear: Target parameter paths (or archive keys) whose 2-D `(in, out)` archive weights must be transposed to `(out, in)`.
        permute_conv_hwio_to_oihw: Target parameter paths (or archive keys) whose 4-D `HWIO` archive kernels must be permuted to `OIHW`.
        flatten_nhwc_to_nchw_linear: Optional mapping from target parameter path (or archive key) to pre-flatten `(H, W, C)` spatial dimensions for `NHWC -> NCHW` linear input feature permutation.

    Returns:
        `Ok` reconstructed `_ModT` instance with hydrated parameters and buffers, or `Err(CompilerDomainError)`.
    """
    f_mod = _build_functionalized_torch_module(module)
    params_map: dict[str, SwitcherooTensor] = {
        name: param._tensor for name, param in module.named_parameters()
    }
    buffers_map: dict[str, SwitcherooTensor] = {
        name: buf._tensor for name, buf in module.named_buffers()
    }
    archive_dict = archive.to_dict()
    transpose_set = frozenset(transpose_linear)
    conv_perm_set = frozenset(permute_conv_hwio_to_oihw)
    flat_map: Mapping[str, tuple[int, int, int]] = (
        flatten_nhwc_to_nchw_linear if flatten_nhwc_to_nchw_linear is not None else {}
    )

    for target_key, archive_key in mapping.items():
        is_param = target_key in params_map
        if not is_param and target_key not in buffers_map:
            return Err(
                InvariantViolationFault(
                    subsystem="zero_torch.hydrate_archive",
                    invariant="known_module_state_key",
                    context=f"Target state key {target_key!r} not found in module parameters or buffers",
                )
            )
        if archive_key not in archive_dict:
            return Err(
                InvariantViolationFault(
                    subsystem="zero_torch.hydrate_archive",
                    invariant="known_archive_entry_key",
                    context=f"Archive key {archive_key!r} not found in FrozenTensorArchive",
                )
            )
        existing = params_map[target_key] if is_param else buffers_map[target_key]
        target_shape = tuple(int(d) for d in existing.shape if isinstance(d, int))
        expected_numel = math.prod(target_shape) if target_shape else 1
        flat_vals = archive_dict[archive_key]
        if len(flat_vals) != expected_numel:
            return Err(
                InvariantViolationFault(
                    subsystem="zero_torch.hydrate_archive",
                    invariant="archive_element_count_match",
                    context=(
                        f"Expected {expected_numel} elements for {target_key!r} {target_shape}, "
                        f"got {len(flat_vals)} from {archive_key!r}"
                    ),
                )
            )

        do_conv_perm = target_key in conv_perm_set or archive_key in conv_perm_set
        do_transpose = target_key in transpose_set or archive_key in transpose_set
        spatial_hwc = (
            flat_map[target_key]
            if target_key in flat_map
            else flat_map.get(archive_key)
        )

        if do_conv_perm and len(target_shape) != 4:
            return Err(
                InvariantViolationFault(
                    subsystem="zero_torch.hydrate_archive",
                    invariant="conv_kernel_rank_4",
                    context=f"Expected 4-D conv kernel for {target_key!r}, got shape {target_shape}",
                )
            )
        if (do_transpose or spatial_hwc is not None) and len(target_shape) != 2:
            return Err(
                InvariantViolationFault(
                    subsystem="zero_torch.hydrate_archive",
                    invariant="linear_weight_rank_2",
                    context=f"Expected 2-D linear weight for {target_key!r}, got shape {target_shape}",
                )
            )

        if do_conv_perm:
            src_shape: tuple[int, ...] = (
                target_shape[2],
                target_shape[3],
                target_shape[1],
                target_shape[0],
            )
        elif do_transpose:
            src_shape = (target_shape[1], target_shape[0])
        else:
            src_shape = target_shape

        hydrated = build_float_tensor(
            flat_vals,
            src_shape,
            dtype=str(existing.dtype.value),
        )
        if do_conv_perm:
            hydrated = permute_4d_conv_kernel(
                hydrated,
                ConvKernelLayout.HWIO,
                ConvKernelLayout.OIHW,
            )
        if do_transpose:
            with EagerExecutionScope(True):
                hydrated = dispatch_op("Transpose", hydrated, axes=(1, 0))
        if spatial_hwc is not None:
            hydrated = permute_flattened_spatial_linear_weight(
                hydrated,
                spatial_hwc,
                SpatialLayout.NHWC,
                SpatialLayout.NCHW,
            )

        if is_param:
            params_map[target_key] = hydrated
        else:
            buffers_map[target_key] = hydrated

    return f_mod.reconstruct(params_map, buffers_map)


def _compiler_tensors_equal(lhs: SwitcherooTensor, rhs: SwitcherooTensor) -> bool:
    """Compare two `ml_switcheroo_compiler.Tensor` instances by shape, dtype, and eager values.

    Args:
        lhs: First compiler tensor.
        rhs: Second compiler tensor.

    Returns:
        `True` when shape, dtype, and element values are identical.
    """
    return (
        lhs.shape == rhs.shape
        and lhs.dtype == rhs.dtype
        and Tensor(lhs).tolist() == Tensor(rhs).tolist()
    )


def _torch_tensors_equal(lhs: Tensor, rhs: Tensor) -> bool:
    """Compare two `zero_torch.Tensor` instances by shape, dtype, and eager values.

    Args:
        lhs: First `zero_torch` tensor.
        rhs: Second `zero_torch` tensor.

    Returns:
        `True` when shape, dtype, and element values match.
    """
    return (
        lhs.shape == rhs.shape
        and str(lhs.dtype) == str(rhs.dtype)
        and lhs.tolist() == rhs.tolist()
    )


ZERO_TORCH_TENSOR_EQ: Eq[Tensor] = Eq(eq=_torch_tensors_equal)
COMPILER_TENSOR_VALUE_EQ: Eq[SwitcherooTensor] = Eq(eq=_compiler_tensors_equal)
ZERO_TORCH_DTYPE_STR_EQ: Eq[str] = Eq(eq=lambda a, b: a == b)
ZERO_TORCH_DEVICE_EQ: Eq[TorchDeviceSpec] = Eq(eq=lambda a, b: a == b)
ZERO_TORCH_RNG_EQ: Eq[TorchGeneratorSeed] = Eq(eq=lambda a, b: a == b)

ZERO_TORCH_EQUALITY_WITNESSES: DialectEqualityWitnesses[
    Tensor, str, TorchDeviceSpec, TorchGeneratorSeed
] = DialectEqualityWitnesses(
    frontend_tensor_eq=ZERO_TORCH_TENSOR_EQ,
    compiler_tensor_eq=COMPILER_TENSOR_VALUE_EQ,
    dtype_eq=ZERO_TORCH_DTYPE_STR_EQ,
    device_eq=ZERO_TORCH_DEVICE_EQ,
    rng_eq=ZERO_TORCH_RNG_EQ,
)

ZERO_TORCH_DIALECT_CONTRACT: FrontendDialectContract[
    Tensor, str, TorchDeviceSpec, Module, TorchGeneratorSeed
] = FrontendDialectContract(
    dialect_name="zero_torch",
    spatial_layout=SpatialLayout.NCHW,
    state_paradigm=StateParadigm.STATEFUL_OOP,
    tensor_iso=ZERO_TORCH_TENSOR_ISO,
    dtype_codec=ZERO_TORCH_DTYPE_CODEC,
    device_codec=ZERO_TORCH_DEVICE_CODEC,
    functionalize_module=functionalize_torch_module,
    rng_discipline=ZERO_TORCH_RNG_WITNESS,
)


def build_default_torch_dialect_samples() -> DialectLawSamples[
    Tensor, str, TorchDeviceSpec, Module, TorchGeneratorSeed
]:
    """Construct canonical sample values covering all five `FrontendDialectContract` law axes.

    Returns:
        Sample suite exercising tensor iso, dtype codec, device codec, stateful OOP module
        functionalization (with both parameters and buffers), and PRNG seed laws.
    """
    with EagerMode():
        t_a = Tensor([[1.0, 2.0], [3.0, 4.0]], dtype=CompilerDType.float32)
        t_b = Tensor([10, 20, 30], dtype=CompilerDType.int32)

        linear_mod = Linear(2, 2, bias=True)
        linear_mod.weight.copy_(Tensor([[0.5, -1.0], [1.5, 2.0]]))
        _require_not_none(linear_mod.bias).copy_(Tensor([0.25, -0.25]))
        linear_mod.register_buffer("step_count", Tensor([1], dtype=CompilerDType.int32))

    return DialectLawSamples(
        frontend_tensors=(t_a, t_b),
        compiler_tensors=(t_a._tensor, t_b._tensor),
        frontend_dtypes=(
            "float32",
            "float64",
            "bfloat16",
            "float8_e4m3fn",
            "int64",
            "int32",
            "bool",
        ),
        compiler_dtypes=(
            CompilerDType.float32,
            CompilerDType.float64,
            CompilerDType.bfloat16,
            CompilerDType.float8_e4m3fn,
            CompilerDType.int64,
            CompilerDType.int32,
            CompilerDType.bool,
        ),
        frontend_devices=(
            TorchDeviceSpec("cpu", 0),
            TorchDeviceSpec("cuda", 0),
            TorchDeviceSpec("mps", 0),
            TorchDeviceSpec("meta", 0),
            TorchDeviceSpec("xpu", 0),
            TorchDeviceSpec("rocm", 0),
        ),
        compiler_devices=(
            CompilerDevice("cpu", 0),
            CompilerDevice("cuda", 0),
            CompilerDevice("mps", 0),
            CompilerDevice("meta", 0),
            CompilerDevice("xpu", 0),
            CompilerDevice("rocm", 0),
        ),
        sample_modules=(linear_mod,),
        sample_inputs=(t_a._tensor,),
        sample_rngs=(
            TorchGeneratorSeed(seed=0, offset=0),
            TorchGeneratorSeed(seed=42, offset=3),
        ),
    )


def verify_zero_torch_dialect_contract() -> Validation[
    NonEmpty[CompilerDomainError], None
]:
    """Verify that `ZERO_TORCH_DIALECT_CONTRACT` satisfies all `FrontendDialectContract` laws.

    Returns:
        `Valid(None)` when all five algebraic dialect axes hold.
    """
    with EagerMode():
        return verify_frontend_dialect_laws(
            ZERO_TORCH_DIALECT_CONTRACT,
            ZERO_TORCH_EQUALITY_WITNESSES,
            build_default_torch_dialect_samples(),
        )


__all__ = [
    "COMPILER_TENSOR_VALUE_EQ",
    "DEVICE_EQ",
    "DEVICE_HASH",
    "DEVICE_ORD",
    "DEVICE_PRETTY",
    "DEVICE_STR_CODEC",
    "DTYPE_EQ",
    "DTYPE_HASH",
    "DTYPE_ORD",
    "DTYPE_STR_CODEC",
    "ZERO_TORCH_DEVICE_CODEC",
    "ZERO_TORCH_DEVICE_EQ",
    "ZERO_TORCH_DIALECT_CONTRACT",
    "ZERO_TORCH_DTYPE_CODEC",
    "ZERO_TORCH_DTYPE_STR_EQ",
    "ZERO_TORCH_EQUALITY_WITNESSES",
    "ZERO_TORCH_LAYOUT_SPEC",
    "ZERO_TORCH_RNG_EQ",
    "ZERO_TORCH_RNG_WITNESS",
    "ZERO_TORCH_TENSOR_EQ",
    "ZERO_TORCH_TENSOR_ISO",
    "ConvKernelLayout",
    "DType",
    "Device",
    "DeviceType",
    "LogicalMesh",
    "PartitionSpec",
    "SpatialLayout",
    "StateParadigm",
    "TorchDeviceSpec",
    "TorchGeneratorSeed",
    "TorchLayoutSpec",
    "build_default_torch_dialect_samples",
    "functionalize_torch_module",
    "hydrate_torch_module_from_archive",
    "parse_dtype_result",
    "verify_zero_torch_dialect_contract",
]
