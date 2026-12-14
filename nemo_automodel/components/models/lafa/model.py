# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Provenance: the model and its training forward are adapted from large-flow-lms
# (https://github.com/pyther-hub/large-flow-lms) at tag ref-baseline, commit
# 40885e933dd2798e4589e57a8cf1883839c76f0f, Apache License 2.0:
#   src/lafa/flow_model.py (FlowModelWrapper: _setup_dit_adaln lines 168-195, with the shared adaLN of
#     _precompute_shared_adaln lines 295-304, the residual _setup_self_cond lines
#     197-207, _sample_noise and _interpolate lines 248-253, _prepare_flow_input lines 601-667, _full_block_loss_mask
#     lines 669-673, _answer_corruption_mask lines 676-678, _denoising_squared_error lines 680-684,
#     _apply_training_self_condition and _apply_self_cond lines 868-917, _forward_backbone lines 919-955, and the
#     training forward lines 1258-1326 and 1371-1374)
#   src/lafa/loss.py (cross_entropy_loss, lines 5-35)
#   src/lafa/modeling_lafa.py (LafaForCausalLM class attributes, lines 30-35)
#   src/lafa/base_wrapper.py (the backbone wrapper; its no-op _init_weights, lines 42-43, is replaced by Lafa's own
#     initialisation)

"""Lafa: a Qwen2 or Qwen3 causal LM trained by block-wise flow matching in embedding space.

A training forward packs the clean sequence and a noised copy of it, ``[clean L | noisy L]``, into one backbone pass.
Every decoder layer is modulated by the flow time of each position through adaLN, one per layer or one shared by all
layers; the clean half is at time 1. The
forward returns three losses: next-token cross-entropy on the clean half (AR), cross-entropy of the noisy half against
the clean tokens (flow CE), and the squared distance between the noisy half's expected embedding and the clean
embedding (denoise MSE).

Parameter names follow the original checkpoints (``backbone.model.*``, ``backbone.lm_head``, ``time_embed``,
``adaln_layers.<i>``, ``sc_lin_a``, ``sc_lin_b``, ``_embed_init_norm``), so they load without a state-dict adapter. A
shared adaLN is ``adaln_layers.0`` alone, as in the original.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen3Config
from transformers.modeling_utils import PreTrainedModel

from nemo_automodel.components.models.common import (
    BackendConfig,
    HFCheckpointingMixin,
    LMHead,
    initialize_rms_norm_module,
)
from nemo_automodel.components.models.common.tie_word_embeddings import (
    TieSupport,
    reject_unsupported_tie_word_embeddings,
)
from nemo_automodel.components.models.common.utils import cast_model_to_dtype
from nemo_automodel.components.models.lafa.attention_mask import create_lafa_packed_attention_mask
from nemo_automodel.components.models.lafa.config import LafaConfig, LafaFlowSettings
from nemo_automodel.components.models.lafa.layers import (
    LafaAdaLN,
    LafaDecoderLayer,
    LafaModulation,
    LafaQwen3DecoderLayer,
    LafaTimestepEmbedder,
)
from nemo_automodel.components.models.llama.rope_utils import Qwen2RotaryEmbedding

__all__ = ["LafaForCausalLM", "LafaOutput"]

# Label of positions that are not supervised: prompt and padding.
_IGNORE_INDEX = -100


class LafaModel(nn.Module):
    """The decoder stack: token embedding, time-modulated decoder layers, final norm and RoPE.

    The decoder layer follows the backbone's ``model_type``: ``LafaDecoderLayer`` for qwen2 (a ``Qwen2Config``),
    ``LafaQwen3DecoderLayer`` for qwen3 (a ``Qwen3Config``). The parameter names are the backbone's, so its checkpoint's
    ``model.*`` weights load unchanged. The stack does not compute the modulation; its caller passes one per layer.
    """

    def __init__(self, config: Qwen2Config | Qwen3Config, backend: BackendConfig) -> None:
        """Build the stack.

        Args:
            config: The backbone configuration.
            backend: Selects the attention, RMSNorm and RoPE kernels.
        """
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        layers: list[LafaDecoderLayer | LafaQwen3DecoderLayer]
        if isinstance(config, Qwen3Config):
            layers = [LafaQwen3DecoderLayer(config, index, backend) for index in range(config.num_hidden_layers)]
        else:
            layers = [LafaDecoderLayer(config, index, backend) for index in range(config.num_hidden_layers)]
        self.layers = nn.ModuleList(layers)
        self.norm = initialize_rms_norm_module(
            backend.rms_norm, config.hidden_size, eps=config.rms_norm_eps, device=None
        )
        self.rotary_emb = Qwen2RotaryEmbedding(config=config, rope_fusion=backend.rope_fusion)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        *,
        modulations: Sequence[LafaModulation],
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Run the decoder layers on embeddings.

        Args:
            inputs_embeds: Input embeddings ``[B, S, H]``.
            modulations: One modulation per decoder layer, each broadcastable to ``[B, S, H]``. A model with one
                adaLN shared by every layer passes the same modulation for each.
            attention_mask: Additive attention mask ``[1, 1, S, S]``.
            position_ids: Position ids ``[B, S]``.

        Returns:
            The final-normed hidden states ``[B, S, H]``.

        Raises:
            ValueError: If the number of modulations differs from the number of layers.
        """
        if len(modulations) != len(self.layers):
            raise ValueError(
                f"Lafa needs one modulation per decoder layer ({len(self.layers)}), got {len(modulations)}."
            )
        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for layer, modulation in zip(self.layers, modulations, strict=True):
            hidden_states = layer(
                hidden_states,
                modulation=modulation,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )
        return self.norm(hidden_states)


class LafaBackbone(nn.Module):
    """The wrapped causal LM: the decoder stack and its untied LM head, as the original's ``backbone``."""

    def __init__(
        self, config: Qwen2Config | Qwen3Config, backend: BackendConfig, *, logits_dtype: torch.dtype | None
    ) -> None:
        """Build the stack and the head.

        Args:
            config: The backbone configuration.
            backend: Selects the decoder stack's kernels.
            logits_dtype: Dtype of the logits; None keeps the head weight's dtype.
        """
        super().__init__()
        self.model = LafaModel(config, backend)
        self.lm_head = LMHead(config.hidden_size, config.vocab_size, logits_dtype=logits_dtype)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        *,
        modulations: Sequence[LafaModulation],
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Compute logits from embeddings; the arguments are those of ``LafaModel.forward``.

        Returns:
            Logits ``[B, S, V]``.
        """
        hidden_states = self.model(
            inputs_embeds, modulations=modulations, attention_mask=attention_mask, position_ids=position_ids
        )
        return self.lm_head(hidden_states)


@dataclass(frozen=True)
class LafaOutput:
    """Output of a Lafa training forward.

    Attributes:
        loss: The weighted sum of the losses, a scalar.
        logits: Logits ``[B, 2L, V]`` of the packed sequence, clean half first.
        flow_ce_loss: Cross-entropy of the noisy half against the clean tokens, over positions whose whole block is
            supervised.
        ar_loss: Next-token cross-entropy of the clean half; None when ``flow_config.ar_loss`` is off.
        denoise_mse_loss: Squared distance between the noisy half's expected embedding and the clean embedding, over
            the same positions as ``flow_ce_loss``; None when ``flow_config.denoise_mse_weight`` is 0.
    """

    loss: torch.Tensor
    logits: torch.Tensor
    flow_ce_loss: torch.Tensor
    ar_loss: torch.Tensor | None
    denoise_mse_loss: torch.Tensor | None


class LafaForCausalLM(HFCheckpointingMixin, PreTrainedModel):
    """Lafa on a Qwen2 or Qwen3 backbone, with one adaLN per decoder layer or one shared by all of them.

    The released checkpoints cover the combinations: lafa-0.5B (Qwen2, per layer), lafa-7B (Qwen2, shared) and
    lafa-8B (Qwen3, shared). ``forward`` is the training forward. Two-time distilled students are not ported yet.
    """

    config_class = LafaConfig
    base_model_prefix = "backbone"
    _no_split_modules = ["LafaDecoderLayer", "LafaQwen3DecoderLayer", "LafaAdaLN"]
    _keep_in_fp32_modules = ["rotary_emb"]
    # The packed [clean | noisy] mask is a dense additive mask, which FlashAttention cannot take.
    _supports_sdpa = True
    _supports_flash_attn = False
    _supports_flex_attn = False
    tie_word_embeddings_support: TieSupport = TieSupport.UNTIED_ONLY
    # FSDP wraps the decoder layers. Structural discovery would pick adaln_layers: it is as long and less nested.
    parallel_layer_groups = {"language": ("backbone.model.layers",)}

    @dataclass(frozen=True)
    class ModelCapabilities:
        """Declared parallelism capabilities: FSDP only for now."""

        supports_tp: bool = False
        supports_cp: bool = False
        supports_pp: bool = False
        supports_ep: bool = False

    def __init__(
        self,
        config: LafaConfig,
        backend: BackendConfig | None = None,
        *,
        logits_dtype: torch.dtype | None = None,
    ) -> None:
        """Build the backbone, the time embedder, the adaLNs and the self-conditioning layers.

        With ``flow_config.adaln_share_layers`` there is one adaLN, ``adaln_layers.0``; otherwise one per decoder
        layer.

        Args:
            config: The Lafa configuration.
            backend: Selects the kernels; defaults to ``BackendConfig()``.
            logits_dtype: Dtype of the logits; None keeps the head weight's dtype.

        Raises:
            NotImplementedError: If ``config`` ties the word embeddings, has a backbone other than Qwen2 or Qwen3, or
                asks for two-time conditioning, which is not ported yet.
        """
        reject_unsupported_tie_word_embeddings(type(self), config)
        flow = config.flow_settings
        backbone_config = config.backbone_config
        if not isinstance(backbone_config, (Qwen2Config, Qwen3Config)):
            raise NotImplementedError(
                f"Lafa on a {type(backbone_config).__name__} backbone is not supported; Qwen2 and Qwen3 are."
            )
        if flow.two_time:
            raise NotImplementedError("Lafa two-time conditioning (`two_time`, distilled students) is not ported yet.")
        super().__init__(config)
        # Transformers sets the attention implementation on declared sub-configs only.
        backbone_config._attn_implementation = config._attn_implementation
        self.backend = backend or BackendConfig()
        self.flow: LafaFlowSettings = flow
        hidden_size = backbone_config.hidden_size

        self.backbone = LafaBackbone(backbone_config, self.backend, logits_dtype=logits_dtype)
        self.time_embed = LafaTimestepEmbedder(hidden_size, self.backend)
        self.adaln_layers = nn.ModuleList(
            [
                LafaAdaLN(
                    hidden_size,
                    self.backend,
                    no_shift=flow.adaln_no_shift,
                    init_scale=flow.adaln_init_scale,
                    gate_init=flow.adaln_gate_init,
                )
                for _ in range(1 if flow.adaln_share_layers else backbone_config.num_hidden_layers)
            ]
        )
        # Residual self-conditioning; zero weights make it the identity.
        self.sc_lin_a = nn.Linear(hidden_size, hidden_size, bias=False) if flow.enable_self_cond else None
        self.sc_lin_b = nn.Linear(hidden_size, hidden_size, bias=False) if flow.enable_self_cond else None
        # Row norms of the embedding table for the embedding-norm projection, which is not ported yet. Every Lafa
        # checkpoint holds the buffer.
        self.register_buffer("_embed_init_norm", torch.zeros(backbone_config.vocab_size, 1), persistent=True)

        self.post_init()
        if config.dtype is not None:
            cast_model_to_dtype(self, config.dtype)

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        """Initialise one module as the original does; Transformers calls this for every module, children first.

        The backbone's linears and embedding take N(0, ``initializer_range``) of the backbone configuration; norms and
        RoPE take Transformers' default. The Lafa modules are initialised when the model itself comes, last:
        Transformers skips modules that hold no parameter of their own, such as the time embedder and the adaLNs, and
        initialises their linears as plain linears first. The model then resets the time embedder and the adaLNs to
        their own initialisation, the self-conditioning layers to zero and the embedding-norm buffer to zero.

        Args:
            module: The module to initialise.
        """
        std = self.config.backbone_config.initializer_range
        if module is self:
            self.time_embed.reset_parameters()
            for adaln in self.adaln_layers:
                adaln.reset_parameters()
            for linear in (self.sc_lin_a, self.sc_lin_b):
                if linear is not None:
                    nn.init.zeros_(linear.weight)
            nn.init.zeros_(self.get_buffer("_embed_init_norm"))
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=std)
            if module.padding_idx is not None:
                nn.init.zeros_(module.weight[module.padding_idx])
        else:
            super()._init_weights(module)

    def get_input_embeddings(self) -> nn.Module:
        """Return the token embedding."""
        return self.backbone.model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        """Replace the token embedding."""
        self.backbone.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        """Return the LM head."""
        return self.backbone.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        """Replace the LM head."""
        self.backbone.lm_head = new_embeddings

    def _layer_modulations(self, time_embedding: torch.Tensor) -> list[LafaModulation]:
        """Compute each decoder layer's modulation from the time embedding.

        A shared adaLN is computed once and its modulation passed to every layer. The original calls it in each layer
        instead, which gives the same tensors.

        Args:
            time_embedding: Time embedding ``[B, S, H]``.

        Returns:
            One modulation per decoder layer.
        """
        if self.flow.adaln_share_layers:
            return [self.adaln_layers[0](time_embedding)] * self.config.backbone_config.num_hidden_layers
        return [adaln(time_embedding) for adaln in self.adaln_layers]

    def _self_conditioning_layers(self) -> tuple[nn.Linear, nn.Linear]:
        """Return ``(sc_lin_a, sc_lin_b)``.

        Raises:
            ValueError: If the model was built without self-conditioning.
        """
        if self.sc_lin_a is None or self.sc_lin_b is None:
            raise ValueError("Lafa self-conditioning needs `flow_config.enable_self_cond`, which this model has off.")
        return self.sc_lin_a, self.sc_lin_b

    def _full_block_mask(self, supervised: torch.Tensor) -> torch.Tensor:
        """Keep supervised positions whose whole block is supervised.

        Args:
            supervised: Bool ``[B, L]``.

        Returns:
            Bool ``[B, L]``.
        """
        batch_size, length = supervised.shape
        block_size = self.flow.bd_size
        whole_block = supervised.view(batch_size, length // block_size, block_size).all(dim=-1)
        return supervised & whole_block.repeat_interleave(block_size, dim=1)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        *,
        t: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
        self_condition: bool = False,
    ) -> LafaOutput:
        """Run one training forward and compute the losses.

        Answer positions (``labels != -100``) of the noisy half are corrupted; prompt and padding positions stay
        clean at time 1. ``t`` and ``noise`` are drawn here unless given; tests give the original's draws.

        Args:
            input_ids: Token ids ``[B, L]``; ``L`` is a positive multiple of ``flow_config.bd_size``.
            labels: ``input_ids`` with -100 on prompt and padding positions, ``[B, L]``.
            t: Flow time of each position ``[B, L]``, in [0, 1]. Defaults to one uniform draw per block (the
                original's warm-up sampling).
            noise: The noise ``e_0`` ``[B, L, H]``, already scaled. Defaults to standard normal noise times
                ``noise_sigma * noise_scale_mult``.
            self_condition: Run the self-conditioning pass: a no-grad forward whose noisy-half predictions are fed
                back through ``sc_lin_a`` and ``sc_lin_b`` before the main forward. The caller decides per step.

        Returns:
            The losses and the packed logits.

        Raises:
            ValueError: If the shapes disagree, ``L`` is not a positive multiple of ``bd_size``, or
                ``self_condition`` is set on a model without self-conditioning.
        """
        flow = self.flow
        if labels.shape != input_ids.shape:
            raise ValueError(
                f"Lafa input_ids and labels must have the same shape, got {tuple(input_ids.shape)} and "
                f"{tuple(labels.shape)}."
            )
        batch_size, length = input_ids.shape
        if length < flow.bd_size or length % flow.bd_size != 0:
            raise ValueError(
                f"Lafa training sequences must be a positive multiple of bd_size ({flow.bd_size}) long, got {length}."
            )
        if t is not None and t.shape != input_ids.shape:
            raise ValueError(f"Lafa t must have shape {tuple(input_ids.shape)}, got {tuple(t.shape)}.")
        self_conditioning_layers = self._self_conditioning_layers() if self_condition else None
        device = input_ids.device

        embed_tokens = self.backbone.model.embed_tokens
        clean = embed_tokens(input_ids)
        if noise is None:
            noise = torch.randn_like(clean) * self.config.noise_sigma * flow.noise_scale_mult
        elif noise.shape != clean.shape:
            raise ValueError(f"Lafa noise must have shape {tuple(clean.shape)}, got {tuple(noise.shape)}.")
        if t is None:
            t = torch.rand(batch_size, length // flow.bd_size, device=device).repeat_interleave(flow.bd_size, dim=1)

        # Corrupt the answer positions; prompt and padding positions stay clean at time 1.
        answer = labels != _IGNORE_INDEX
        time = t.unsqueeze(-1).to(clean.dtype)
        noisy = torch.where(answer.unsqueeze(-1), (1 - time) * noise + time * clean, clean)
        t = torch.where(answer, t, torch.ones_like(t))
        time_embedding = self.time_embed(torch.cat([torch.ones_like(t), t], dim=1))
        modulations = self._layer_modulations(time_embedding)

        # The noisy half reuses the clean half's positions.
        positions = torch.arange(length, device=device)
        position_ids = torch.cat([positions, positions]).unsqueeze(0).expand(batch_size, -1)
        attention_mask = create_lafa_packed_attention_mask(length, flow.bd_size, device=device, dtype=clean.dtype)

        if self_conditioning_layers is not None:
            sc_lin_a, sc_lin_b = self_conditioning_layers
            with torch.no_grad():
                bootstrap_logits = self.backbone(
                    torch.cat([clean, noisy], dim=1),
                    modulations=modulations,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                )
                probs = F.softmax(bootstrap_logits[:, length:].float(), dim=-1).to(clean.dtype)
                previous = probs @ embed_tokens.weight
            noisy = noisy + sc_lin_a(noisy) + sc_lin_b(previous)
            noisy = torch.where(answer.unsqueeze(-1), noisy, clean)

        logits = self.backbone(
            torch.cat([clean, noisy], dim=1),
            modulations=modulations,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        noisy_logits = logits[:, length:]

        # The flow losses count only answer positions whose whole block is an answer.
        flow_valid = self._full_block_mask(answer)
        flow_weight = flow_valid.float()
        cross_entropy = -F.log_softmax(noisy_logits.float(), dim=-1).gather(-1, labels.clamp(min=0).unsqueeze(-1))
        flow_ce = (cross_entropy.squeeze(-1) * flow_weight).sum() / flow_weight.sum().clamp(min=1.0)
        loss = flow.flow_ce_weight * flow_ce if flow.flow_ce_enable else 0.0 * flow_ce

        ar = None
        if flow.ar_loss:
            next_tokens = F.pad(labels, (0, 1), value=_IGNORE_INDEX)[:, 1:]
            clean_logits = logits[:, :length].float()
            ar = F.cross_entropy(
                clean_logits.reshape(-1, clean_logits.shape[-1]), next_tokens.reshape(-1), ignore_index=_IGNORE_INDEX
            )
            loss = loss + flow.ar_loss_weight * ar

        denoise_mse = None
        if flow.denoise_mse_weight > 0:
            expected = F.softmax(noisy_logits, dim=-1) @ embed_tokens.weight
            squared_error = ((expected - clean.to(expected.dtype)) ** 2).sum(dim=-1)
            squared_error = torch.where(flow_valid, squared_error, torch.zeros_like(squared_error))
            count = flow_valid.sum().clamp(min=1).to(squared_error.dtype)
            denoise_mse = squared_error.sum().float() / count.float()
            loss = loss + flow.denoise_mse_weight * denoise_mse

        return LafaOutput(loss=loss, logits=logits, flow_ce_loss=flow_ce, ar_loss=ar, denoise_mse_loss=denoise_mse)


ModelClass = LafaForCausalLM
