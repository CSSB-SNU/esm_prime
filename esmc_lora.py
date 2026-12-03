"""Activation-space LoRA for the Biohub Transformers ESM-C implementation.

Biohub ESM-C uses Transformer Engine fused modules for QKV and SwiGLU.  V3
keeps the pretrained projections frozen and adds ``B(A(x))`` in activation
space.  This avoids the retired v2 implementation's per-forward rounding of
``W + B@A`` onto the BF16 base-weight grid.

QKV retains its native LayerNormLinear and uses the returned normalized input
for grouped Q/K/V adapters.  The fused LayerNormMLP is split into a frozen TE
LayerNormLinear, explicit SwiGLU, and frozen TE Linear so adapters can be added
on both sides of the non-linearity.  CPU tests and installations without TE use
the equivalent functional PyTorch path.

Adapter parameters are FP32 masters while their GEMMs participate in the
surrounding autocast context.  V3 adapters are never merged: both public merge
helpers fail closed so scientific evaluation cannot reintroduce BF16 weight
rounding.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from importlib import import_module
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


_STATE_FORMAT_VERSION = 3
_EXECUTION_VERSION = 1
_EXECUTION_NAME = "split_te_activation_branch"
_METADATA_PREFIX = "_esmc_lora."
_TARGETS = ("qkv", "attn_out", "ffn_fc1", "ffn_fc2")


@dataclass(frozen=True)
class InjectionReport:
    """Summary of adapters installed in an ESM-C encoder."""

    num_layers: int
    qkv_modules: int
    out_proj_modules: int
    ffn_modules: int
    rank: int
    alpha: float
    adapter_dtype: torch.dtype
    adapter_parameters: int
    trainable_parameters: int


@dataclass(frozen=True)
class AdapterLoadReport:
    """Missing and unexpected keys observed while loading an adapter."""

    missing_keys: tuple[str, ...]
    unexpected_keys: tuple[str, ...]


@dataclass(frozen=True)
class MergeReport:
    """Legacy return type retained while v3 merge call sites are migrated."""

    num_layers: int
    merged_projections: int
    rank: int
    alpha: float


class _LowRankUpdate(nn.Module):
    """A bias-free ``B @ A`` update that never touches its base weight."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        rank: int,
        alpha: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError(f"alpha must be finite and positive, got {alpha}")

        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = float(alpha) / rank
        self.lora_A = nn.Parameter(
            torch.empty(rank, in_features, device=device, dtype=dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(out_features, rank, device=device, dtype=dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _activation_lora(x, self.lora_A, self.lora_B, self.scaling)

    def delta_weight(self) -> torch.Tensor:
        """Return the effective weight delta in FP32."""

        return (self.lora_B.float() @ self.lora_A.float()) * self.scaling


class _GroupedLowRankUpdate(nn.Module):
    """Independent low-rank updates for packed projections such as Q/K/V."""

    def __init__(
        self,
        in_features: int,
        out_features_per_group: int,
        *,
        groups: int,
        rank: int,
        alpha: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        if groups <= 0:
            raise ValueError(f"groups must be positive, got {groups}")
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError(f"alpha must be finite and positive, got {alpha}")

        self.in_features = in_features
        self.out_features_per_group = out_features_per_group
        self.groups = groups
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = float(alpha) / rank
        self.lora_A = nn.Parameter(
            torch.empty(groups, rank, in_features, device=device, dtype=dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(
                groups, out_features_per_group, rank, device=device, dtype=dtype
            )
        )
        for group in range(groups):
            nn.init.kaiming_uniform_(self.lora_A[group], a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pieces = [
            _activation_lora(
                x,
                self.lora_A[group],
                self.lora_B[group],
                self.scaling,
            )
            for group in range(self.groups)
        ]
        return torch.cat(pieces, dim=-1)

    def delta_weight(self) -> torch.Tensor:
        """Return packed group deltas in Q/K/V-compatible row order."""

        pieces = [
            self.lora_B[group].float() @ self.lora_A[group].float()
            for group in range(self.groups)
        ]
        return torch.cat(pieces, dim=0) * self.scaling


class _LoRALayerNormLinear(nn.Module):
    """Fused LayerNorm + packed QKV with grouped activation-space LoRA."""

    def __init__(
        self,
        base: nn.Module,
        *,
        groups: int,
        rank: int,
        alpha: float,
        adapter_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        weight = _required_parameter(base, "weight")
        layer_norm_weight = _required_parameter(base, "layer_norm_weight")
        in_features = weight.shape[1]
        if layer_norm_weight.numel() != in_features:
            raise ValueError(
                "layernorm_qkv LayerNorm and projection input dimensions disagree: "
                f"{layer_norm_weight.numel()} vs {in_features}"
            )
        if weight.shape[0] % groups:
            raise ValueError(
                f"packed output dimension {weight.shape[0]} is not divisible by {groups}"
            )
        if bool(getattr(base, "return_bias", False)):
            raise ValueError("ESM-C QKV return_bias=True is unsupported")

        self.base = base
        self.adapter = _GroupedLowRankUpdate(
            in_features,
            weight.shape[0] // groups,
            groups=groups,
            rank=rank,
            alpha=alpha,
            device=weight.device,
            dtype=adapter_dtype,
        )
        self._native_returns_layernorm = hasattr(base, "return_layernorm_output")
        if self._native_returns_layernorm:
            base.return_layernorm_output = True
            if hasattr(base, "return_layernorm_output_gathered"):
                base.return_layernorm_output_gathered = False

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        output = self.base(x, *args, **kwargs)
        if self._native_returns_layernorm:
            if not (
                isinstance(output, tuple)
                and len(output) == 2
                and all(isinstance(item, torch.Tensor) for item in output)
            ):
                raise RuntimeError(
                    "ESM-C layernorm_qkv did not return (projection, normalized_input)"
                )
            projection, normalized = output
        else:
            if not isinstance(output, torch.Tensor):
                raise RuntimeError("ESM-C layernorm_qkv returned a non-tensor result")
            projection = output
            normalized = _layer_norm_input(self.base, x)
        return _add_activation_update(projection, self.adapter(normalized))


class _LoRALinear(nn.Module):
    """Native linear projection with an activation-space LoRA branch."""

    def __init__(
        self,
        base: nn.Module,
        *,
        rank: int,
        alpha: float,
        adapter_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        weight = _required_parameter(base, "weight")
        if weight.ndim != 2:
            raise ValueError(f"linear weight must be rank 2, got {weight.shape}")
        if bool(getattr(base, "return_bias", False)):
            raise ValueError("ESM-C attention output return_bias=True is unsupported")
        self.base = base
        self.adapter = _LowRankUpdate(
            weight.shape[1],
            weight.shape[0],
            rank=rank,
            alpha=alpha,
            device=weight.device,
            dtype=adapter_dtype,
        )

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        output = self.base(x, *args, **kwargs)
        if not isinstance(output, torch.Tensor):
            raise RuntimeError("ESM-C attention out projection returned a non-tensor")
        return _add_activation_update(output, self.adapter(x))


class _LoRASwiGLUFFN(nn.Module):
    """Split SwiGLU MLP with activation-space LoRA on FC1 and FC2."""

    def __init__(
        self,
        base: nn.Module,
        *,
        rank: int,
        alpha: float,
        adapter_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        fc1_weight = _required_parameter(base, "fc1_weight")
        fc2_weight = _required_parameter(base, "fc2_weight")
        layer_norm_weight = _required_parameter(base, "layer_norm_weight")
        if fc1_weight.ndim != 2 or fc2_weight.ndim != 2:
            raise ValueError("ESM-C FFN weights must both be matrices")
        if fc1_weight.shape[0] % 2:
            raise ValueError("SwiGLU FC1 output dimension must be even")
        hidden_size = fc1_weight.shape[1]
        ffn_hidden_size = fc1_weight.shape[0] // 2
        if fc2_weight.shape != (hidden_size, ffn_hidden_size):
            raise ValueError(
                "ESM-C FC1/FC2 shapes are incompatible with SwiGLU: "
                f"fc1={tuple(fc1_weight.shape)}, fc2={tuple(fc2_weight.shape)}"
            )
        if layer_norm_weight.numel() != hidden_size:
            raise ValueError("ESM-C FFN LayerNorm dimension does not match FC1")
        if getattr(base, "activation", "swiglu") != "swiglu":
            raise ValueError("only ESM-C SwiGLU FFNs are supported")
        if getattr(base, "normalization", "LayerNorm") != "LayerNorm":
            raise ValueError("only ESM-C LayerNorm FFNs are supported")
        if bool(getattr(base, "return_bias", False)):
            raise ValueError("ESM-C FFN return_bias=True is unsupported")
        if int(getattr(base, "tp_size", 1)) != 1:
            raise ValueError("tensor-parallel Transformer Engine FFNs are unsupported")
        if bool(getattr(base, "sequence_parallel", False)):
            raise ValueError(
                "sequence-parallel Transformer Engine FFNs are unsupported"
            )

        self._te_split = _is_transformer_engine_layernorm_mlp(base)
        if self._te_split:
            self.fc1_base, self.fc2_base = _split_transformer_engine_ffn(base)
            self.base = None
        else:
            self.base = base
            self.fc1_base = None
            self.fc2_base = None
        self.fc1_adapter = _LowRankUpdate(
            hidden_size,
            2 * ffn_hidden_size,
            rank=rank,
            alpha=alpha,
            device=fc1_weight.device,
            dtype=adapter_dtype,
        )
        self.fc2_adapter = _LowRankUpdate(
            ffn_hidden_size,
            hidden_size,
            rank=rank,
            alpha=alpha,
            device=fc2_weight.device,
            dtype=adapter_dtype,
        )

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if self._te_split:
            assert self.fc1_base is not None and self.fc2_base is not None
            fc1_result = self.fc1_base(x, *args, **kwargs)
            if not (
                isinstance(fc1_result, tuple)
                and len(fc1_result) == 2
                and all(isinstance(item, torch.Tensor) for item in fc1_result)
            ):
                raise RuntimeError(
                    "split ESM-C FFN FC1 did not return "
                    "(projection, normalized_input)"
                )
            fc1_output, normalized = fc1_result
            fc1_output = _add_activation_update(
                fc1_output, self.fc1_adapter(normalized)
            )
            activated = _swiglu(fc1_output)
            fc2_output = self.fc2_base(activated, *args, **kwargs)
            if not isinstance(fc2_output, torch.Tensor):
                raise RuntimeError("split ESM-C FFN FC2 returned a non-tensor result")
        else:
            assert self.base is not None
            normalized = _layer_norm_input(self.base, x)
            fc1_output = F.linear(
                normalized,
                _required_parameter(self.base, "fc1_weight"),
                _optional_bias(self.base, "fc1_bias"),
            )
            fc1_output = _add_activation_update(
                fc1_output, self.fc1_adapter(normalized)
            )
            activated = _swiglu(fc1_output)
            fc2_output = F.linear(
                activated,
                _required_parameter(self.base, "fc2_weight"),
                _optional_bias(self.base, "fc2_bias"),
            )
        return _add_activation_update(fc2_output, self.fc2_adapter(activated))


def inject_esmc_lora(
    model: nn.Module,
    *,
    rank: int = 16,
    alpha: float = 1.0,
    adapter_dtype: torch.dtype = torch.float32,
    freeze_base: bool = True,
    expected_layers: int | None = 80,
) -> InjectionReport:
    """Inject LoRA into a loaded HF ``ESMCModel`` or ``ESMCForMaskedLM``.

    The model must be fully materialized and moved/cast to its desired base
    device and dtype before calling this function.  Injection mutates the
    model, and must happen before constructing an optimizer or wrapping it in
    DDP.  With the default ``freeze_base=True`` only adapter tensors remain
    trainable, including when ``model`` has an MLM head.
    """

    if rank <= 0:
        raise ValueError(f"rank must be positive, got {rank}")
    if adapter_dtype != torch.float32:
        raise ValueError(f"v3 adapter_dtype must be torch.float32, got {adapter_dtype}")

    backbone = _find_backbone(model)
    blocks = list(backbone.transformer.blocks)
    if expected_layers is not None and len(blocks) != expected_layers:
        raise ValueError(
            f"expected {expected_layers} ESM-C blocks, found {len(blocks)}"
        )
    if any(_block_is_injected(block) for block in blocks):
        raise ValueError("ESM-C model already contains LoRA wrappers")

    # Validate every block before mutating any of them.
    for index, block in enumerate(blocks):
        try:
            _validate_unwrapped_block(block)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"unsupported ESM-C block {index}: {exc}") from exc

    if freeze_base:
        for parameter in model.parameters():
            parameter.requires_grad_(False)

    for block in blocks:
        qkv = _LoRALayerNormLinear(
            block.attn.layernorm_qkv,
            groups=3,
            rank=rank,
            alpha=alpha,
            adapter_dtype=adapter_dtype,
        )
        out_proj = _LoRALinear(
            block.attn.out_proj,
            rank=rank,
            alpha=alpha,
            adapter_dtype=adapter_dtype,
        )
        ffn = _LoRASwiGLUFFN(
            block.ffn,
            rank=rank,
            alpha=alpha,
            adapter_dtype=adapter_dtype,
        )
        qkv.train(block.attn.layernorm_qkv.training)
        out_proj.train(block.attn.out_proj.training)
        ffn.train(block.ffn.training)
        block.attn.layernorm_qkv = qkv
        block.attn.out_proj = out_proj
        block.ffn = ffn

    report = lora_injection_report(model)
    if freeze_base:
        assert_adapter_only_trainable(model)
    return report


def adapter_parameters(model: nn.Module) -> Iterator[nn.Parameter]:
    """Yield each adapter parameter exactly once, suitable for an optimizer."""

    seen: set[int] = set()
    for module in model.modules():
        if isinstance(module, (_LowRankUpdate, _GroupedLowRankUpdate)):
            for parameter in (module.lora_A, module.lora_B):
                if id(parameter) not in seen:
                    seen.add(id(parameter))
                    yield parameter


def assert_adapter_only_trainable(model: nn.Module) -> None:
    """Raise unless every and only LoRA adapter tensor is trainable."""

    adapter_ids = {id(parameter) for parameter in adapter_parameters(model)}
    if not adapter_ids:
        raise AssertionError("model contains no ESM-C LoRA adapter parameters")

    unexpectedly_frozen: list[str] = []
    unexpectedly_trainable: list[str] = []
    for name, parameter in model.named_parameters():
        is_adapter = id(parameter) in adapter_ids
        if is_adapter and not parameter.requires_grad:
            unexpectedly_frozen.append(name)
        elif not is_adapter and parameter.requires_grad:
            unexpectedly_trainable.append(name)
    if unexpectedly_frozen or unexpectedly_trainable:
        raise AssertionError(
            "adapter-only trainability check failed; "
            f"frozen adapters={unexpectedly_frozen}, "
            f"trainable base parameters={unexpectedly_trainable}"
        )


def lora_injection_report(model: nn.Module) -> InjectionReport:
    """Inspect an injected model and return validated adapter counts."""

    backbone = _find_backbone(model)
    blocks = list(backbone.transformer.blocks)
    qkv_wrappers = [
        block.attn.layernorm_qkv
        for block in blocks
        if isinstance(block.attn.layernorm_qkv, _LoRALayerNormLinear)
    ]
    out_wrappers = [
        block.attn.out_proj
        for block in blocks
        if isinstance(block.attn.out_proj, _LoRALinear)
    ]
    ffn_wrappers = [
        block.ffn for block in blocks if isinstance(block.ffn, _LoRASwiGLUFFN)
    ]
    if not (len(qkv_wrappers) == len(out_wrappers) == len(ffn_wrappers) == len(blocks)):
        raise ValueError("ESM-C model is only partially LoRA-injected")

    ranks = {wrapper.adapter.rank for wrapper in [*qkv_wrappers, *out_wrappers]} | {
        adapter.rank
        for wrapper in ffn_wrappers
        for adapter in (wrapper.fc1_adapter, wrapper.fc2_adapter)
    }
    alphas = {wrapper.adapter.alpha for wrapper in [*qkv_wrappers, *out_wrappers]} | {
        adapter.alpha
        for wrapper in ffn_wrappers
        for adapter in (wrapper.fc1_adapter, wrapper.fc2_adapter)
    }
    dtypes = {parameter.dtype for parameter in adapter_parameters(model)}
    if len(ranks) != 1 or len(alphas) != 1 or len(dtypes) != 1:
        raise ValueError(
            f"inconsistent adapter configuration: ranks={ranks}, "
            f"alphas={alphas}, dtypes={dtypes}"
        )
    if dtypes != {torch.float32}:
        raise ValueError(f"v3 adapters must remain FP32 masters, found dtypes={dtypes}")

    adapter_count = sum(parameter.numel() for parameter in adapter_parameters(model))
    trainable_count = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return InjectionReport(
        num_layers=len(blocks),
        qkv_modules=len(qkv_wrappers),
        out_proj_modules=len(out_wrappers),
        ffn_modules=len(ffn_wrappers),
        rank=next(iter(ranks)),
        alpha=next(iter(alphas)),
        adapter_dtype=next(iter(dtypes)),
        adapter_parameters=adapter_count,
        trainable_parameters=trainable_count,
    )


def assert_esmc_lora(
    model: nn.Module,
    *,
    expected_layers: int = 80,
    expected_adapter_parameters: int | None = None,
) -> InjectionReport:
    """Validate injection completeness, count, and adapter-only training."""

    report = lora_injection_report(model)
    if report.num_layers != expected_layers:
        raise AssertionError(
            f"expected {expected_layers} injected blocks, found {report.num_layers}"
        )
    if (
        expected_adapter_parameters is not None
        and report.adapter_parameters != expected_adapter_parameters
    ):
        raise AssertionError(
            f"expected {expected_adapter_parameters} adapter parameters, "
            f"found {report.adapter_parameters}"
        )
    assert_adapter_only_trainable(model)
    return report


def expected_adapter_parameter_count(
    *,
    d_model: int,
    ffn_hidden_size: int,
    num_layers: int,
    rank: int,
) -> int:
    """Return the QKV/out/FC1/FC2 adapter parameter count."""

    if min(d_model, ffn_hidden_size, num_layers, rank) <= 0:
        raise ValueError("all dimensions and rank must be positive")
    qkv = 3 * rank * (d_model + d_model)
    attn_out = rank * (d_model + d_model)
    ffn_fc1 = rank * (d_model + 2 * ffn_hidden_size)
    ffn_fc2 = rank * (ffn_hidden_size + d_model)
    return num_layers * (qkv + attn_out + ffn_fc1 + ffn_fc2)


def esmc_lora_metadata(model: nn.Module) -> dict[str, Any]:
    """Return serializable adapter metadata for experiment checkpoints."""

    report = lora_injection_report(model)
    return {
        "format_version": _STATE_FORMAT_VERSION,
        "num_layers": report.num_layers,
        "rank": report.rank,
        "alpha": report.alpha,
        "adapter_dtype": str(report.adapter_dtype).removeprefix("torch."),
        "targets": list(_TARGETS),
        "execution": _EXECUTION_NAME,
        "execution_version": _EXECUTION_VERSION,
    }


def esmc_lora_state_dict(
    model: nn.Module, *, cpu: bool = True
) -> dict[str, torch.Tensor]:
    """Return a canonical adapter-only state dict plus scalar metadata.

    Keys are rooted at ``transformer.blocks`` whether ``model`` is a bare
    ESMCModel or an ESMCForMaskedLM.  V3 checkpoints must be loaded into an
    injected model and cannot be merged into a bare encoder.
    """

    report = lora_injection_report(model)
    state: dict[str, torch.Tensor] = {
        f"{_METADATA_PREFIX}format_version": torch.tensor(
            _STATE_FORMAT_VERSION, dtype=torch.int64
        ),
        f"{_METADATA_PREFIX}num_layers": torch.tensor(
            report.num_layers, dtype=torch.int64
        ),
        f"{_METADATA_PREFIX}rank": torch.tensor(report.rank, dtype=torch.int64),
        f"{_METADATA_PREFIX}alpha": torch.tensor(report.alpha, dtype=torch.float64),
        f"{_METADATA_PREFIX}execution_version": torch.tensor(
            _EXECUTION_VERSION, dtype=torch.int64
        ),
    }
    for key, parameter in _adapter_tensor_bindings(model).items():
        value = parameter.detach().clone()
        state[key] = value.cpu() if cpu else value
    return state


def load_esmc_lora_state_dict(
    model: nn.Module,
    state: Mapping[str, torch.Tensor],
    *,
    strict: bool = True,
) -> AdapterLoadReport:
    """Load canonical adapter tensors into an already-injected model."""

    report = lora_injection_report(model)
    metadata = _state_metadata(state)
    if metadata["execution_version"] != _EXECUTION_VERSION:
        raise ValueError(
            "unsupported ESM-C LoRA execution version "
            f"{metadata['execution_version']}"
        )
    if metadata["num_layers"] != report.num_layers:
        raise ValueError(
            f"adapter has {metadata['num_layers']} layers, model has {report.num_layers}"
        )
    if metadata["rank"] != report.rank or not math.isclose(
        metadata["alpha"], report.alpha
    ):
        raise ValueError(
            "adapter rank/alpha do not match injected model: "
            f"state=({metadata['rank']}, {metadata['alpha']}), "
            f"model=({report.rank}, {report.alpha})"
        )

    bindings = _adapter_tensor_bindings(model)
    provided = {key for key in state if not key.startswith(_METADATA_PREFIX)}
    expected = set(bindings)
    missing = tuple(sorted(expected - provided))
    unexpected = tuple(sorted(provided - expected))
    load_report = AdapterLoadReport(missing, unexpected)
    if strict and (missing or unexpected):
        raise ValueError(
            f"adapter state mismatch: missing={missing}, unexpected={unexpected}"
        )

    with torch.no_grad():
        for key in sorted(expected & provided):
            source = state[key]
            target = bindings[key]
            if not isinstance(source, torch.Tensor) or not source.is_floating_point():
                raise ValueError(f"adapter tensor {key} must be floating point")
            if source.shape != target.shape:
                raise ValueError(
                    f"shape mismatch for {key}: state={tuple(source.shape)}, "
                    f"model={tuple(target.shape)}"
                )
            target.copy_(source.to(device=target.device, dtype=target.dtype))
    return load_report


def merge_esmc_lora_into_base_(
    bare_model: nn.Module,
    state: Mapping[str, torch.Tensor],
    *,
    expected_layers: int | None = 80,
) -> MergeReport:
    """Reject weight merging for v3 activation-space adapters.

    The arguments remain for a clear failure at legacy call sites.  Loading an
    adapter into an injected encoder is the only supported v3 inference path.
    """

    del bare_model, expected_layers
    version = _state_format_version(state)
    if version != _STATE_FORMAT_VERSION:
        raise ValueError(f"unsupported ESM-C LoRA state version {version}")
    raise RuntimeError(
        "ESM-C LoRA v3 activation-space adapters cannot be merged into base "
        "weights; inject the encoder and call load_esmc_lora_state_dict instead"
    )


def merge_esmc_lora_into_bf16_base_(
    bare_model: nn.Module,
    state: Mapping[str, torch.Tensor],
    *,
    expected_layers: int | None = 80,
) -> MergeReport:
    """Reject the retired BF16 merge path for all v3 scientific evaluation."""

    return merge_esmc_lora_into_base_(
        bare_model,
        state,
        expected_layers=expected_layers,
    )


def _activation_lora(
    x: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """Evaluate an FP32-master adapter in the activation autocast domain."""

    if lora_a.dtype != torch.float32 or lora_b.dtype != torch.float32:
        raise RuntimeError(
            "ESM-C v3 adapters must remain FP32 masters; inject after casting "
            "the base model and do not call model.to(dtype=...) afterwards"
        )
    use_low_precision = x.dtype in {torch.float16, torch.bfloat16}
    autocast_supported = x.device.type in {"cpu", "cuda", "xpu"}
    if use_low_precision and autocast_supported:
        with torch.autocast(
            device_type=x.device.type,
            dtype=x.dtype,
            enabled=True,
        ):
            hidden = F.linear(x, lora_a)
            return F.linear(hidden, lora_b) * scaling
    x_master = x.to(dtype=lora_a.dtype)
    hidden = F.linear(x_master, lora_a)
    return F.linear(hidden, lora_b) * scaling


def _add_activation_update(
    base_output: torch.Tensor, update: torch.Tensor
) -> torch.Tensor:
    """Add at the activation boundary without materializing an effective weight."""

    return base_output + update.to(dtype=base_output.dtype)


def _swiglu(packed: torch.Tensor) -> torch.Tensor:
    if packed.shape[-1] % 2:
        raise RuntimeError("packed SwiGLU activation dimension must be even")
    gate, value = packed.chunk(2, dim=-1)
    return F.silu(gate) * value


def _is_transformer_engine_layernorm_mlp(module: nn.Module) -> bool:
    module_name = type(module).__module__
    return type(module).__name__ == "LayerNormMLP" and module_name.startswith(
        "transformer_engine."
    )


def _split_transformer_engine_ffn(base: nn.Module) -> tuple[nn.Module, nn.Module]:
    """Convert ESM-C's fused TE SwiGLU into two frozen native TE projections."""

    if bool(getattr(base, "use_bias", False)):
        raise ValueError("biased Transformer Engine ESM-C FFNs are unsupported")
    if _optional_bias(base, "fc1_bias") is not None:
        raise ValueError("ESM-C FFN FC1 bias is unsupported")
    if _optional_bias(base, "fc2_bias") is not None:
        raise ValueError("ESM-C FFN FC2 bias is unsupported")
    if bool(getattr(base, "fuse_wgrad_accumulation", False)):
        raise ValueError("fused weight-gradient accumulation is unsupported")

    te = import_module("transformer_engine.pytorch")
    fc1_weight = _required_parameter(base, "fc1_weight")
    fc2_weight = _required_parameter(base, "fc2_weight")
    layer_norm_weight = _required_parameter(base, "layer_norm_weight")
    device = fc1_weight.device
    dtype = fc1_weight.dtype
    hidden_size = fc1_weight.shape[1]
    ffn_hidden_size = fc1_weight.shape[0] // 2

    fc1 = te.LayerNormLinear(
        hidden_size,
        2 * ffn_hidden_size,
        eps=float(getattr(base, "eps", 1e-5)),
        bias=False,
        normalization="LayerNorm",
        return_bias=False,
        params_dtype=dtype,
        return_layernorm_output=True,
        return_layernorm_output_gathered=False,
        zero_centered_gamma=bool(getattr(base, "zero_centered_gamma", False)),
        device=device,
    )
    fc2 = te.Linear(
        ffn_hidden_size,
        hidden_size,
        bias=False,
        return_bias=False,
        params_dtype=dtype,
        device=device,
    )
    _copy_parameter_(fc1.layer_norm_weight, layer_norm_weight)
    source_ln_bias = getattr(base, "layer_norm_bias", None)
    target_ln_bias = getattr(fc1, "layer_norm_bias", None)
    if isinstance(source_ln_bias, nn.Parameter):
        if not isinstance(target_ln_bias, nn.Parameter):
            raise ValueError("split TE FC1 is missing its LayerNorm bias")
        _copy_parameter_(target_ln_bias, source_ln_bias)
    _copy_parameter_(fc1.weight, fc1_weight)
    _copy_parameter_(fc2.weight, fc2_weight)
    fc1.train(base.training)
    fc2.train(base.training)
    return fc1, fc2


def _copy_parameter_(target: nn.Parameter, source: nn.Parameter) -> None:
    if target.shape != source.shape:
        raise ValueError(
            f"parameter-copy shape mismatch: {tuple(target.shape)} vs "
            f"{tuple(source.shape)}"
        )
    with torch.no_grad():
        target.copy_(source)
    target.requires_grad_(source.requires_grad)


def _find_backbone(model: nn.Module) -> nn.Module:
    candidate = getattr(model, "esmc", model)
    transformer = getattr(candidate, "transformer", None)
    blocks = getattr(transformer, "blocks", None)
    if blocks is None:
        raise TypeError(
            "expected a Biohub Transformers ESMCModel or ESMCForMaskedLM with "
            "transformer.blocks"
        )
    return candidate


def _validate_unwrapped_block(block: nn.Module) -> None:
    attn = block.attn
    qkv = attn.layernorm_qkv
    out_proj = attn.out_proj
    ffn = block.ffn

    qkv_weight = _required_parameter(qkv, "weight")
    qkv_ln_weight = _required_parameter(qkv, "layer_norm_weight")
    if qkv_weight.ndim != 2 or qkv_weight.shape != (
        3 * qkv_ln_weight.numel(),
        qkv_ln_weight.numel(),
    ):
        raise ValueError(
            "layernorm_qkv must have packed [Q; K; V] weight shape (3d, d), "
            f"got {tuple(qkv_weight.shape)}"
        )
    out_weight = _required_parameter(out_proj, "weight")
    if out_weight.shape != (qkv_ln_weight.numel(), qkv_ln_weight.numel()):
        raise ValueError(
            f"attention out projection must have shape (d, d), got {out_weight.shape}"
        )

    fc1_weight = _required_parameter(ffn, "fc1_weight")
    fc2_weight = _required_parameter(ffn, "fc2_weight")
    if fc1_weight.ndim != 2 or fc1_weight.shape[0] % 2:
        raise ValueError("FFN FC1 must be a packed SwiGLU matrix")
    if fc2_weight.shape != (fc1_weight.shape[1], fc1_weight.shape[0] // 2):
        raise ValueError(
            f"FFN FC1/FC2 dimensions disagree: {fc1_weight.shape}, {fc2_weight.shape}"
        )


def _block_is_injected(block: nn.Module) -> bool:
    return any(
        (
            isinstance(
                getattr(block.attn, "layernorm_qkv", None), _LoRALayerNormLinear
            ),
            isinstance(getattr(block.attn, "out_proj", None), _LoRALinear),
            isinstance(getattr(block, "ffn", None), _LoRASwiGLUFFN),
        )
    )


def _required_parameter(module: nn.Module, name: str) -> nn.Parameter:
    value = getattr(module, name, None)
    if not isinstance(value, nn.Parameter):
        raise TypeError(
            f"{type(module).__name__}.{name} must be an nn.Parameter, "
            f"got {type(value).__name__}"
        )
    if value.is_meta:
        raise ValueError(f"{type(module).__name__}.{name} is still on the meta device")
    return value


def _optional_bias(module: nn.Module, name: str) -> torch.Tensor | None:
    value = getattr(module, name, None)
    if value is None:
        return None
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{type(module).__name__}.{name} must be a tensor or None")
    # Transformer Engine represents disabled biases as empty, unregistered tensors.
    return value if value.numel() else None


def _layer_norm_input(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    normalization = getattr(module, "normalization", "LayerNorm")
    if normalization != "LayerNorm":
        raise RuntimeError(f"unsupported normalization {normalization!r}")
    weight = _required_parameter(module, "layer_norm_weight")
    bias = getattr(module, "layer_norm_bias", None)
    if bias is not None and not isinstance(bias, torch.Tensor):
        raise TypeError("layer_norm_bias must be a tensor or None")
    if bool(getattr(module, "zero_centered_gamma", False)):
        weight = weight + 1
    eps = float(getattr(module, "eps", 1e-5))
    return F.layer_norm(x, (weight.numel(),), weight, bias, eps)


def _adapter_tensor_bindings(model: nn.Module) -> dict[str, nn.Parameter]:
    backbone = _find_backbone(model)
    bindings: dict[str, nn.Parameter] = {}
    for index, block in enumerate(backbone.transformer.blocks):
        if not (
            isinstance(block.attn.layernorm_qkv, _LoRALayerNormLinear)
            and isinstance(block.attn.out_proj, _LoRALinear)
            and isinstance(block.ffn, _LoRASwiGLUFFN)
        ):
            raise ValueError(f"ESM-C block {index} is not fully LoRA-injected")
        prefix = f"transformer.blocks.{index}"
        bindings.update(
            {
                f"{prefix}.attn.layernorm_qkv.lora_A": block.attn.layernorm_qkv.adapter.lora_A,
                f"{prefix}.attn.layernorm_qkv.lora_B": block.attn.layernorm_qkv.adapter.lora_B,
                f"{prefix}.attn.out_proj.lora_A": block.attn.out_proj.adapter.lora_A,
                f"{prefix}.attn.out_proj.lora_B": block.attn.out_proj.adapter.lora_B,
                f"{prefix}.ffn.fc1.lora_A": block.ffn.fc1_adapter.lora_A,
                f"{prefix}.ffn.fc1.lora_B": block.ffn.fc1_adapter.lora_B,
                f"{prefix}.ffn.fc2.lora_A": block.ffn.fc2_adapter.lora_A,
                f"{prefix}.ffn.fc2.lora_B": block.ffn.fc2_adapter.lora_B,
            }
        )
    return bindings


def _state_format_version(state: Mapping[str, torch.Tensor]) -> int:
    return int(_state_scalar(state, "format_version").item())


def _state_scalar(state: Mapping[str, torch.Tensor], name: str) -> torch.Tensor:
    key = f"{_METADATA_PREFIX}{name}"
    if key not in state:
        raise ValueError(f"adapter state is missing metadata key {key!r}")
    value = state[key]
    if not isinstance(value, torch.Tensor) or value.numel() != 1:
        raise ValueError(f"adapter metadata {key!r} must be a scalar tensor")
    return value


def _state_metadata(state: Mapping[str, torch.Tensor]) -> dict[str, int | float]:
    version = _state_format_version(state)
    if version != _STATE_FORMAT_VERSION:
        raise ValueError(f"unsupported ESM-C LoRA state version {version}")

    required = {
        "format_version": int,
        "num_layers": int,
        "rank": int,
        "alpha": float,
        "execution_version": int,
    }
    expected_keys = {f"{_METADATA_PREFIX}{name}" for name in required}
    provided_keys = {key for key in state if key.startswith(_METADATA_PREFIX)}
    unexpected = sorted(provided_keys - expected_keys)
    if unexpected:
        raise ValueError(f"unexpected ESM-C LoRA metadata keys: {unexpected}")

    metadata: dict[str, int | float] = {
        name: converter(_state_scalar(state, name).item())
        for name, converter in required.items()
    }
    if metadata["num_layers"] <= 0:
        raise ValueError(f"invalid adapter layer count {metadata['num_layers']}")
    if metadata["rank"] <= 0:
        raise ValueError(f"invalid adapter rank {metadata['rank']}")
    if not math.isfinite(float(metadata["alpha"])) or metadata["alpha"] <= 0:
        raise ValueError(f"invalid adapter alpha {metadata['alpha']}")
    return metadata


__all__ = [
    "AdapterLoadReport",
    "InjectionReport",
    "MergeReport",
    "adapter_parameters",
    "assert_adapter_only_trainable",
    "assert_esmc_lora",
    "esmc_lora_metadata",
    "esmc_lora_state_dict",
    "expected_adapter_parameter_count",
    "inject_esmc_lora",
    "load_esmc_lora_state_dict",
    "lora_injection_report",
    "merge_esmc_lora_into_bf16_base_",
    "merge_esmc_lora_into_base_",
]
