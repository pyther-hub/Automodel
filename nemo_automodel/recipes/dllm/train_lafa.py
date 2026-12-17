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
# Provenance: adapted from large-flow-lms (https://github.com/lafa-gh/large-flow-lms) at commit
# 40885e933dd2798e4589e57a8cf1883839c76f0f, Apache License 2.0:
#   src/lafa/flow_model.py (building the time warper, _ensure_time_warper lines 306-331; the loss components of the
#     training forward, lines 1302-1373)
#   src/lafa/callbacks.py (TimeWarpCallback: saving the warper with each checkpoint and restoring it on resume,
#     on_save lines 114-123 and on_train_begin lines 125-136; EmbedNormProjectCallback, lines 139-150; EMACallback,
#     lines 153-191)
#   src/lafa/flow_model.py (the EMA of the trainable parameters, lines 461-490)
# Changes: the recipe's checkpointing saves and restores the warper; the components are summed over the micro-batches
# and data-parallel ranks of the step, like dllm_loss.

"""Lafa SFT recipe: :class:`DiffusionLMSFTRecipe` with Lafa's time warper and loss components.

It trains with ``dllm.mode: lafa``, whose strategy (:class:`~nemo_automodel.recipes.dllm.strategy.LafaStrategy`) runs
each micro-batch. The recipe keeps what outlives a micro-batch:

- the time warper, built from the model's flow settings before the checkpoint loads, so the checkpoint saves it as
  ``time_warper.pt`` and a resumed run restores it;
- the embedding-norm projection (``dllm.embed_norm_project``): the row norms are captured once the checkpoint has
  loaded, and every row is rescaled to them after each optimizer step;
- the weight EMA (``dllm.ema_decay``, ``dllm.ema_start_step``): an fp32 shadow of the trainable parameters, built
  before the checkpoint loads so the checkpoint saves it as ``ema/`` and a resumed run restores it, and updated after
  each optimizer step once ``ema_start_step`` steps are done, after the embedding-norm projection;
- the seeded generators of each sample's draws, from the step and the sample's place in the global batch, so a
  sample's noise and times do not depend on the parallel topology and a resumed run draws the same;
- Lafa's losses in each step's metrics, next to ``loss`` and ``dllm_loss``: ``flow_ce_loss``, and ``ar_loss`` and
  ``denoise_mse_loss`` when they are on.

Usage: ``automodel <config.yaml>`` with ``recipe: LafaSFTRecipe``.
"""

from __future__ import annotations

import os

import torch
from torch.distributed.fsdp import FSDPModule

from nemo_automodel.components.loggers.metric_logger import MetricsSample
from nemo_automodel.components.models.lafa.embed_norm import capture_embedding_row_norms, project_embedding_rows
from nemo_automodel.components.models.lafa.model import LafaForCausalLM
from nemo_automodel.components.models.lafa.settings import LafaEMASettings
from nemo_automodel.components.models.lafa.time_warper import LafaTimeWarper
from nemo_automodel.components.training.ema import EMAManager
from nemo_automodel.recipes.dllm.strategy import LafaStrategy
from nemo_automodel.recipes.dllm.train_ft import DiffusionLMSFTRecipe, corruption_sample_seed

# Seeds of the estimation streams are this far from the training stream's, so no two streams draw alike.
_STREAM_SEED_STRIDE = 3 << 40


class LafaSFTRecipe(DiffusionLMSFTRecipe):
    """Fine-tune a Lafa model (:class:`LafaForCausalLM`) by flow matching, with ``dllm.mode: lafa``."""

    # The weight EMA, built in ``load_checkpoint`` when ``dllm.ema_decay`` is above 0.
    ema: EMAManager | None = None

    def setup(self) -> None:
        """Build every component as :class:`DiffusionLMSFTRecipe` does, then check that ``dllm.mode`` is ``lafa``.

        With ``dllm.embed_norm_project`` the embedding's row norms are captured here, after the checkpoint has loaded:
        a model whose checkpoint holds the norms keeps them, and one that holds none (a converted autoregressive
        model) takes them from its loaded weights, before the first step.

        Raises:
            ValueError: If the dLLM strategy is not :class:`LafaStrategy`.
        """
        super().setup()
        if not isinstance(self.dllm_strategy, LafaStrategy):
            raise ValueError(f"LafaSFTRecipe trains with dllm.mode lafa, got {self.dllm_mode!r}.")
        self.flow_seed = int(self.cfg.get("seed", 42))
        if self.dllm_strategy.embed_norm_project:
            capture_embedding_row_norms(self.model_parts[0])

    def load_checkpoint(self, restore_from: str | None = None) -> None:
        """Build the time warper, then load the checkpoint, which restores the warper on resume.

        The parent's ``setup`` calls this once the model is built.

        Args:
            restore_from: The checkpoint to restore, as for :meth:`BaseRecipe.load_checkpoint`.

        Raises:
            ValueError: If the model is not a :class:`LafaForCausalLM`.
        """
        model = self.model_parts[0]
        if not isinstance(model, LafaForCausalLM):
            raise ValueError(f"LafaSFTRecipe trains a LafaForCausalLM, got {type(model).__name__}.")
        flow = model.flow
        self.time_warper = LafaTimeWarper(
            num_bins=flow.time_warp_num_bins,
            block_size=flow.bd_size,
            per_position=flow.time_warp_per_position,
            device=self.dist_env.device,
        )
        dllm_cfg = self.cfg.get("dllm", None)
        ema = LafaEMASettings.from_section({} if dllm_cfg is None else dllm_cfg)
        self.ema = (
            EMAManager(model, ema.decay, shadow_dtype=torch.float32, start_step=ema.start_step)
            if ema.decay > 0
            else None
        )
        super().load_checkpoint(restore_from)

    def _load_checkpoint_tracked_state(self, ckpt_dir: str):
        """Load the tracked state, after checking that a checkpoint of an EMA run holds the EMA.

        The original re-initialises the EMA from the resumed weights when its sidecar is missing; that would silently
        restart the average, so this raises instead.

        Args:
            ckpt_dir: The checkpoint directory to restore.

        Returns:
            What :meth:`BaseRecipe._load_checkpoint_tracked_state` returns.

        Raises:
            RuntimeError: If the EMA is on and ``ckpt_dir`` has no ``ema`` directory.
        """
        if self.ema is not None and not os.path.isdir(os.path.join(ckpt_dir, "ema")):
            raise RuntimeError(
                f"dllm.ema_decay is {self.ema.decay} but the checkpoint {ckpt_dir} has no ema/ directory, so the "
                "average cannot continue. Resume from a checkpoint of a run that kept the EMA, or set "
                "dllm.ema_decay to 0."
            )
        return super()._load_checkpoint_tracked_state(ckpt_dir)

    def sample_generators(
        self, input_ids: torch.Tensor, *, microbatch_idx: int, stream: int = 0
    ) -> list[torch.Generator]:
        """Return one seeded generator per row of a micro-batch, for the strategy's random draws.

        A row's seed is a function of the step, the row's place in the global batch and ``stream``, as for
        :meth:`DiffusionLMSFTRecipe._apply_corruption`; data-parallel peers that share a shard share the seeds.

        Args:
            input_ids: Token ids, Long Tensor of shape [batch, sequence]; the generators are on its device.
            microbatch_idx: Index of the micro-batch in the step.
            stream: Which independent stream of draws: 0 for the training forward, 1 and up for the time warper's
                estimation forwards.

        Returns:
            ``batch`` generators.
        """
        if torch.distributed.is_initialized():
            dp_rank, dp_size = self._get_dp_rank(), self._get_dp_group_size()
        else:
            dp_rank, dp_size = 0, 1
        batch_size = int(input_ids.size(0))
        return [
            torch.Generator(device=input_ids.device).manual_seed(
                corruption_sample_seed(
                    self.flow_seed + stream * _STREAM_SEED_STRIDE,
                    int(self.step_scheduler.step),
                    dp_rank,
                    dp_size,
                    batch_size,
                    int(self.step_scheduler.grad_acc_steps),
                    microbatch_idx,
                    row,
                )
            )
            for row in range(batch_size)
        ]

    def _finish_optimizer_step(self, strategy: LafaStrategy) -> None:
        """After the optimizer step: shard the parameters again, project the embedding, update the EMA, in that order.

        The root FSDP2 module keeps its parameters unsharded after a no-grad forward, such as the time warper's
        estimation forwards that follow each backward. The model then exposes plain unsharded copies, so a rescale of
        the embedding would change a temporary and the EMA would meet a Tensor where its shadow is a DTensor.
        Resharding first makes both act on the sharded parameters the optimizer updates. The projection comes before
        the EMA update, so the average sees the projected weights, as in the original's callback order.

        Args:
            strategy: The recipe's Lafa strategy, which holds the ``embed_norm_project`` setting.
        """
        model = self.model_parts[0]
        for module in model.modules():
            if isinstance(module, FSDPModule):
                module.reshard()
        if strategy.embed_norm_project:
            project_embedding_rows(model)
        if self.ema is not None:
            # The step counter has not advanced yet: this is the step with index ``step``, so ``step + 1`` are done.
            self.ema.update(model, completed_steps=int(self.step_scheduler.step) + 1)

    def _run_train_optim_step(self, batches: list[dict], max_grad_norm: float | None = None) -> MetricsSample:
        """Run one optimizer step as :class:`DiffusionLMSFTRecipe` does, and add Lafa's loss components to its metrics.

        With ``dllm.embed_norm_project`` the embedding rows are rescaled to their captured norms right after the
        optimizer step, before the step returns, so nothing, a checkpoint included, sees the unprojected weights.

        Each micro-batch's component is divided by the step's token count already, so its sum over the micro-batches
        and the data-parallel ranks is the step's value, as for ``dllm_loss``. The strategy sums over the
        micro-batches; this reduces over the ranks.

        Args:
            batches: The step's micro-batches.
            max_grad_norm: The gradient-clipping norm, or None.

        Returns:
            The step's metrics.
        """
        sample = super()._run_train_optim_step(batches, max_grad_norm)
        strategy = self.dllm_strategy
        if not isinstance(strategy, LafaStrategy):
            raise ValueError(f"LafaSFTRecipe trains with dllm.mode lafa, got {self.dllm_mode!r}.")
        self._finish_optimizer_step(strategy)
        sums = strategy.take_loss_sums()
        components = {name: value for name, value in sums._asdict().items() if value is not None}
        totals = self._dp_allreduce(torch.stack(list(components.values())), include_cp=True).tolist()
        sample.metrics.update(zip(components, totals, strict=True))
        return sample
