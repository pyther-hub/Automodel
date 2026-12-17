# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""The settings of a Lafa training run: the ``dllm`` section's keys and what the model and recipe give."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import NamedTuple

from nemo_automodel.components.models.lafa.config import LafaFlowSettings
from nemo_automodel.components.models.lafa.time_warper import LafaTimeWarper


@dataclass(frozen=True)
class LafaEMASettings:
    """The weight EMA of a Lafa run: the ``dllm`` section's ``ema_decay`` and ``ema_start_step``.

    The recipe reads these while loading the checkpoint, before the strategy's other settings are parsed, so the EMA
    can be restored with the checkpoint.

    Attributes:
        decay: The EMA decay; 0 or less turns the EMA off, as in the original.
        start_step: Optimizer steps that must complete before the EMA first updates; the original's
            ``ema_start_step``.
    """

    decay: float
    start_step: int

    @classmethod
    def from_section(cls, dllm_cfg: dict) -> LafaEMASettings:
        """Read ``ema_decay`` and ``ema_start_step`` from the ``dllm`` section; a missing key takes the original's default."""
        return cls(
            decay=float(dllm_cfg.get("ema_decay", LafaFlowSettings().ema_decay)),
            start_step=int(dllm_cfg.get("ema_start_step", 0)),
        )


@dataclass(frozen=True)
class _LafaTrainingSettings:
    """Lafa's training behaviour: the ``dllm`` section's keys, each defaulting to the original's value.

    A Lafa checkpoint's ``flow_config`` holds the same keys, as the settings it was trained with; this strategy reads
    them from the ``dllm`` section and :meth:`differences` reports where the two disagree.
    """

    flow_ce_weight: float
    flow_ce_enable: bool
    ar_loss: bool
    ar_loss_weight: float
    denoise_mse_weight: float
    sc_drop_rate: float
    time_warp_start_step: int
    warp_uniform_est: bool
    warp_est_every: int
    warp_est_samples: int
    embed_norm_project: bool
    ema_decay: float
    ema_start_step: int

    # Keys with no counterpart in a checkpoint's flow_config: the original passes ema_start_step to its trainer only.
    _NOT_IN_FLOW_CONFIG = frozenset({"ema_start_step"})

    @classmethod
    def from_flow(cls, flow: LafaFlowSettings) -> _LafaTrainingSettings:
        """Take the training keys of a checkpoint's flow settings."""
        return cls(
            flow_ce_weight=flow.flow_ce_weight,
            flow_ce_enable=flow.flow_ce_enable,
            ar_loss=flow.ar_loss,
            ar_loss_weight=flow.ar_loss_weight,
            denoise_mse_weight=flow.denoise_mse_weight,
            sc_drop_rate=flow.sc_drop_rate,
            time_warp_start_step=flow.time_warp_start_step,
            warp_uniform_est=flow.warp_uniform_est,
            warp_est_every=flow.warp_est_every,
            warp_est_samples=flow.warp_est_samples,
            embed_norm_project=flow.embed_norm_project,
            ema_decay=flow.ema_decay,
            ema_start_step=0,
        )

    @classmethod
    def from_section(cls, dllm_cfg: dict) -> _LafaTrainingSettings:
        """Read the training keys of the ``dllm`` section; a key it leaves out takes the original's default."""
        defaults = cls.from_flow(LafaFlowSettings())
        ema = LafaEMASettings.from_section(dllm_cfg)
        return cls(
            flow_ce_weight=float(dllm_cfg.get("flow_ce_weight", defaults.flow_ce_weight)),
            flow_ce_enable=bool(dllm_cfg.get("flow_ce_enable", defaults.flow_ce_enable)),
            ar_loss=bool(dllm_cfg.get("ar_loss", defaults.ar_loss)),
            ar_loss_weight=float(dllm_cfg.get("ar_loss_weight", defaults.ar_loss_weight)),
            denoise_mse_weight=float(dllm_cfg.get("denoise_mse_weight", defaults.denoise_mse_weight)),
            sc_drop_rate=float(dllm_cfg.get("sc_drop_rate", defaults.sc_drop_rate)),
            time_warp_start_step=int(dllm_cfg.get("time_warp_start_step", defaults.time_warp_start_step)),
            warp_uniform_est=bool(dllm_cfg.get("warp_uniform_est", defaults.warp_uniform_est)),
            warp_est_every=int(dllm_cfg.get("warp_est_every", defaults.warp_est_every)),
            warp_est_samples=int(dllm_cfg.get("warp_est_samples", defaults.warp_est_samples)),
            embed_norm_project=bool(dllm_cfg.get("embed_norm_project", defaults.embed_norm_project)),
            ema_decay=ema.decay,
            ema_start_step=ema.start_step,
        )

    def differences(self, checkpoint: _LafaTrainingSettings) -> list[str]:
        """Describe each key whose value differs from the checkpoint's."""
        own, theirs = asdict(self), asdict(checkpoint)
        return [
            f"{key}: dllm {own[key]!r}, checkpoint {theirs[key]!r}"
            for key in own
            if own[key] != theirs[key] and key not in self._NOT_IN_FLOW_CONFIG
        ]


class _LafaModelSettings(NamedTuple):
    """What :class:`LafaStrategy` reads from the model and the recipe at setup."""

    block_size: int
    hidden_size: int
    noise_std: float
    enable_self_cond: bool
    time_warper: LafaTimeWarper
    defer_fsdp_grad_sync: bool


def check_lafa_flow_settings(flow: LafaFlowSettings) -> None:
    """Refuse the flow settings Lafa training does not support.

    Args:
        flow: The model's flow settings.

    Raises:
        ValueError: If the flow settings freeze the embedding or the LM head.
        NotImplementedError: If the model's time warper is shared by the block positions, which is not ported.
    """
    if flow.freeze_embed or flow.freeze_lm_head:
        raise ValueError(
            "Lafa training with `flow_config.freeze_embed` or `freeze_lm_head` set is not supported; the recipe "
            "does not freeze them. Set both to false in the checkpoint's flow_config, and freeze parameters "
            "through the recipe's `freeze_config` if wanted."
        )
    if not flow.time_warp_per_position:
        raise NotImplementedError(
            "Lafa training with a time warper shared by the block positions (`time_warp_per_position: false`) "
            "is not ported yet."
        )
