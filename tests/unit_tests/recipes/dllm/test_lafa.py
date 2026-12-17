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
# Provenance: the parity tests use fixtures/reference.npz and fixtures/reference_self_cond.npz of
# tests/unit_tests/models/lafa: training forwards of the original FlowModelWrapper from large-flow-lms
# (https://github.com/lafa-gh/large-flow-lms) at commit 40885e933dd2798e4589e57a8cf1883839c76f0f,
# Apache License 2.0, at global steps 0 and 1 (see that directory's tests). The checks mirror src/lafa/flow_model.py
# (the time draws of _prepare_flow_input lines 614-628, _use_self_cond_this_step lines 854-866).

"""LafaStrategy and LafaSFTRecipe on a tiny Lafa model, on CPU: the original's training step, the time and noise
draws, the normalisation over the micro-batches of a step, and the recipe's time warper and metrics."""

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nemo_automodel.components.distributed.config import DDPConfig, FSDP2Config
from nemo_automodel.components.loggers.metric_logger import MetricsSample
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.lafa.config import LafaConfig, LafaFlowSettings
from nemo_automodel.components.models.lafa.loss import LafaLoss, LafaLossSums, lafa_flow_mask
from nemo_automodel.components.models.lafa.model import LafaForCausalLM
from nemo_automodel.components.models.lafa.sampling import LafaFlowDraw
from nemo_automodel.components.models.lafa.settings import LafaEMASettings
from nemo_automodel.components.models.lafa.time_warper import LafaTimeWarper
from nemo_automodel.components.training.ema import EMAManager
from nemo_automodel.recipes.base_recipe import BaseRecipe
from nemo_automodel.recipes.dllm.strategy import (
    LafaStrategy,
    MDLMStrategy,
    get_dllm_strategy,
)
from nemo_automodel.recipes.dllm.train_ft import DiffusionLMSFTRecipe
from nemo_automodel.recipes.dllm.train_lafa import LafaSFTRecipe

pytestmark = pytest.mark.cpu_only

FIXTURES = Path(__file__).parents[2] / "models" / "lafa" / "fixtures"
REFERENCE = np.load(FIXTURES / "reference.npz", allow_pickle=False)
SELF_COND = np.load(FIXTURES / "reference_self_cond.npz", allow_pickle=False)
METADATA = json.loads((FIXTURES / "reference.json").read_text())
SELF_COND_METADATA = json.loads((FIXTURES / "reference_self_cond.json").read_text())
FLOW = METADATA["flow_settings"]
BLOCK = FLOW["bd_size"]
BACKEND = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch", rope="torch", rope_fusion=False)
TOLERANCE = {"atol": 1e-5, "rtol": 0.0}
# The reference run's training settings, which the dllm section carries.
DLLM_CFG = {
    key: FLOW[key]
    for key in (
        "flow_ce_weight",
        "ar_loss",
        "ar_loss_weight",
        "denoise_mse_weight",
        "sc_drop_rate",
        "time_warp_start_step",
        "warp_uniform_est",
        "warp_est_every",
        "warp_est_samples",
        "embed_norm_project",
        "ema_decay",
    )
}


def _model(archive: np.lib.npyio.NpzFile, **flow_changes: object) -> LafaForCausalLM:
    """Return the reference model in float32, with ``archive``'s weights over reference.npz's."""
    config = LafaConfig(
        backbone_config={"model_type": "qwen2", **METADATA["backbone_config"]},
        flow_config={**FLOW, **flow_changes},
        noise_sigma=METADATA["noise_sigma"],
        dtype=torch.float32,
    )
    config._attn_implementation = "eager"
    model = LafaForCausalLM(config, BACKEND)
    state = {}
    for source in (REFERENCE, archive):
        state.update(
            {
                name.removeprefix("state."): torch.from_numpy(source[name])
                for name in source.files
                if name.startswith("state.")
            }
        )
    model.load_state_dict(state, strict=True)
    return model


def _recipe(
    model: LafaForCausalLM, *, step: int, grad_acc_steps: int = 1, dllm_cfg: dict[str, object] | None = None
) -> SimpleNamespace:
    """Return a stand-in for LafaSFTRecipe on one CPU rank, holding what LafaStrategy reads, with its strategy set up.

    Its ``sample_generators`` is the recipe's own: one generator per sample, seeded by the sample's place in the
    global batch. ``dllm_cfg`` replaces the reference run's ``dllm`` section.
    """
    strategy = LafaStrategy()
    flow = model.flow
    recipe = SimpleNamespace(
        dist_env=SimpleNamespace(device=torch.device("cpu")),
        model_parts=[model],
        distributed_config=FSDP2Config(),
        te_quantization=None,
        _forward_autocast_dtype=None,
        mask_token_id=None,
        time_warper=LafaTimeWarper(
            num_bins=flow.time_warp_num_bins, block_size=flow.bd_size, per_position=flow.time_warp_per_position
        ),
        dllm_strategy=strategy,
        dllm_eps=1e-3,
        dllm_block_size=None,
        dllm_half_life_ratio=None,
        flow_seed=42,
        step_scheduler=SimpleNamespace(step=step, grad_acc_steps=grad_acc_steps),
        _dllm_loss_buffer=[],
        _get_dp_rank=lambda: 0,
        _get_dp_group_size=lambda include_cp=False: 1,
        _get_cp_group_size=lambda: 1,
        _get_dp_process_group=lambda include_cp=True: None,
    )
    recipe.sample_generators = lambda input_ids, *, microbatch_idx, stream=0: LafaSFTRecipe.sample_generators(
        recipe, input_ids, microbatch_idx=microbatch_idx, stream=stream
    )
    recipe.dllm_loss_fn = strategy.create_loss_fn(DLLM_CFG if dllm_cfg is None else dllm_cfg)
    strategy.setup_extra(recipe)
    return recipe


def _batch(archive: np.lib.npyio.NpzFile) -> dict[str, torch.Tensor]:
    """Return ``archive``'s micro-batch as the dLLM collator gives it: ``input_ids`` and ``loss_mask``."""
    labels = torch.from_numpy(archive["labels"])
    return {"input_ids": torch.from_numpy(archive["input_ids"]), "loss_mask": (labels != -100).long()}


def _replay(archive: np.lib.npyio.NpzFile):
    """Return a ``sample_flow`` that gives the original's draws of ``archive``: its noise and per-block times."""
    noise = torch.from_numpy(archive["noise"])
    t = torch.from_numpy(archive["t"]).view(noise.shape[0], -1).repeat_interleave(BLOCK, dim=1)

    def sample_flow(input_ids: torch.Tensor, generators: list[torch.Generator], *, step: int) -> LafaFlowDraw:
        return LafaFlowDraw(noise=noise, t=t)

    return sample_flow


def _train_step(recipe: SimpleNamespace, batches: list[dict[str, torch.Tensor]]) -> list[torch.Tensor]:
    """Run one optimizer step's micro-batches as the dLLM recipe does, on one rank; return their losses."""
    strategy = recipe.dllm_strategy
    num_flow_tokens, num_ar_tokens = strategy.pre_step(recipe, batches)
    losses = []
    for index, batch in enumerate(batches):
        strategy.forward_backward(
            recipe,
            index,
            batch,
            loss_buffer=losses,
            num_diffusion_tokens=num_flow_tokens,
            num_ar_tokens=num_ar_tokens,
            num_batches=len(batches),
        )
    return losses


def _embedded_times(recipe: SimpleNamespace, model: LafaForCausalLM, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Run a validation micro-batch and return the times the time embedder saw: Tensor of shape [batch, 2 * sequence].

    Args:
        recipe: The stand-in recipe.
        model: Its model.
        batch: A micro-batch whose ``input_ids`` and ``loss_mask`` are Tensors of shape [batch, sequence].
    """
    times = []
    handle = model.time_embed.register_forward_pre_hook(lambda module, args: times.append(args[0]))
    with torch.no_grad():
        recipe.dllm_strategy.forward_backward(
            recipe, 0, batch, loss_buffer=[], num_diffusion_tokens=1, num_ar_tokens=1, num_batches=1, is_train=False
        )
    handle.remove()
    return times[0]


def test_lafa_mode_is_registered():
    strategy = get_dllm_strategy("lafa")

    assert isinstance(strategy, LafaStrategy)
    assert strategy.normalization_mode == "noise"


@pytest.mark.parametrize(
    "dllm_cfg",
    [
        pytest.param({}, id="defaults"),
        pytest.param(
            {
                "flow_ce_weight": 0.5,
                "flow_ce_enable": False,
                "ar_loss": True,
                "ar_loss_weight": 0.3,
                "denoise_mse_weight": 0.2,
            },
            id="set",
        ),
    ],
)
def test_loss_settings_come_from_the_dllm_section(dllm_cfg):
    defaults = LafaFlowSettings()

    loss_fn = LafaStrategy().create_loss_fn(dllm_cfg)

    assert isinstance(loss_fn, LafaLoss)
    for name in ("flow_ce_weight", "flow_ce_enable", "ar_loss", "ar_loss_weight", "denoise_mse_weight"):
        assert getattr(loss_fn, name) == dllm_cfg.get(name, getattr(defaults, name)), name


def test_setup_gives_a_placeholder_mask_token():
    recipe = _recipe(_model(REFERENCE), step=0)

    assert recipe.mask_token_id == 0


def _not_lafa(recipe: SimpleNamespace) -> None:
    recipe.model_parts = [torch.nn.Linear(2, 2)]


def _ddp(recipe: SimpleNamespace) -> None:
    recipe.distributed_config = DDPConfig()


def _context_parallel(recipe: SimpleNamespace) -> None:
    recipe._get_cp_group_size = lambda: 2


def _no_time_warper(recipe: SimpleNamespace) -> None:
    del recipe.time_warper


@pytest.mark.parametrize(
    ("change", "match"),
    [
        pytest.param(_not_lafa, "one LafaForCausalLM", id="not-lafa"),
        pytest.param(_ddp, "FSDP2", id="ddp"),
        pytest.param(_context_parallel, "context parallelism", id="context-parallel"),
        pytest.param(_no_time_warper, "LafaSFTRecipe", id="no-time-warper"),
    ],
)
def test_setup_rejects_unsupported_setups(change, match):
    recipe = _recipe(_model(REFERENCE), step=0)
    change(recipe)

    with pytest.raises(ValueError, match=match):
        recipe.dllm_strategy.setup_extra(recipe)


def test_shared_time_warper_is_not_ported():
    with pytest.raises(NotImplementedError, match="time_warp_per_position"):
        _recipe(_model(REFERENCE, time_warp_per_position=False), step=0)


def test_pre_step_counts_flow_and_ar_tokens():
    recipe = _recipe(_model(REFERENCE), step=0)
    loss_mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0], [1] * 12])
    batch = {"input_ids": torch.zeros(2, 12, dtype=torch.long), "loss_mask": loss_mask}

    counts = recipe.dllm_strategy.pre_step(recipe, [batch, batch])

    # Flow: answer positions in whole answer blocks, 4 + 12. AR: answer positions after a row's first, 7 + 11.
    assert counts == (2 * 16, 2 * 18)


@pytest.mark.parametrize(
    ("archive", "metadata", "backbone_passes"),
    [
        # Step 0 skips self-conditioning but is a warper-estimation step: the main pass and 4 estimation passes.
        pytest.param(REFERENCE, METADATA, 1 + FLOW["warp_est_samples"], id="step-0"),
        pytest.param(SELF_COND, SELF_COND_METADATA, 2, id="step-1-self-conditioned"),
    ],
)
def test_training_step_reproduces_the_original(archive, metadata, backbone_passes):
    """One micro-batch on one rank, where the step's token counts are the micro-batch's own, with the original's draws:
    the strategy's coin and losses are the original's at that step."""
    model = _model(archive)
    recipe = _recipe(model, step=metadata["global_step"])
    recipe.dllm_strategy.sample_flow = _replay(archive)
    passes = []
    model.backbone.register_forward_hook(lambda module, args, output: passes.append(output))

    (loss,) = _train_step(recipe, [_batch(archive)])

    # The coin skips self-conditioning at step 0 and runs it at step 1, as the original did; the estimation passes
    # run on every warp_est_every-th step only.
    assert len(passes) == backbone_passes
    torch.testing.assert_close(loss, torch.tensor(metadata["loss_total"], dtype=torch.float32), **TOLERANCE)
    sums = recipe.dllm_strategy.take_loss_sums()
    for name, key in (
        ("flow_ce_loss", "loss_flow_ce"),
        ("ar_loss", "loss_ar"),
        ("denoise_mse_loss", "loss_denoise_mse"),
    ):
        torch.testing.assert_close(getattr(sums, name), torch.tensor(archive[key]), **TOLERANCE, msg=name)
    (dllm_loss,) = recipe._dllm_loss_buffer
    torch.testing.assert_close(
        dllm_loss, torch.tensor(archive["loss_flow_ce"] + archive["loss_denoise_mse"]), **TOLERANCE
    )
    assert model.time_embed.mlp[0].weight.grad is not None


def test_micro_batches_of_a_step_add_up_to_the_whole_batch():
    """NeMo divides by the step's token counts, and a sample draws the same noise and times in whichever micro-batch it
    lands, so one row per micro-batch (accumulation 2) gives the loss and gradients of one micro-batch of both rows.
    The original divides each micro-batch by its own counts and averages them, which differs here: the rows hold 12 and
    4 flow tokens."""
    step = SELF_COND_METADATA["global_step"]
    whole_batch = _batch(SELF_COND)
    split_batches = [{key: value[row : row + 1] for key, value in whole_batch.items()} for row in range(2)]
    whole_model, split_model, original_model = _model(SELF_COND), _model(SELF_COND), _model(SELF_COND)

    (whole,) = _train_step(_recipe(whole_model, step=step), [whole_batch])
    split = _train_step(_recipe(split_model, step=step, grad_acc_steps=2), split_batches)
    original_recipe = _recipe(original_model, step=step, grad_acc_steps=2)
    original = []
    for index, batch in enumerate(split_batches):
        num_flow_tokens, num_ar_tokens = original_recipe.dllm_strategy.pre_step(original_recipe, [batch])
        original_recipe.dllm_strategy.forward_backward(
            original_recipe,
            index,
            batch,
            loss_buffer=original,
            num_diffusion_tokens=num_flow_tokens,
            num_ar_tokens=num_ar_tokens,
            num_batches=2,
        )

    assert [original_recipe.dllm_strategy.pre_step(original_recipe, [batch])[0] for batch in split_batches] == [12, 4]
    torch.testing.assert_close(split[0] + split[1], whole, **TOLERANCE)
    for (name, whole_parameter), split_parameter in zip(whole_model.named_parameters(), split_model.parameters()):
        assert (whole_parameter.grad is None) == (split_parameter.grad is None), name
        if whole_parameter.grad is not None:
            torch.testing.assert_close(split_parameter.grad, whole_parameter.grad, atol=1e-6, rtol=1e-5, msg=name)
    assert not torch.allclose((original[0] + original[1]) / 2, whole, rtol=1e-3, atol=0.0)


def test_draws_reproduce_for_a_step_and_change_with_it():
    model = _model(REFERENCE)
    recipe = _recipe(model, step=3)
    batch = _batch(REFERENCE)

    def draw() -> LafaFlowDraw:
        generators = recipe.sample_generators(batch["input_ids"], microbatch_idx=0)
        return recipe.dllm_strategy.sample_flow(batch["input_ids"], generators, step=recipe.step_scheduler.step)

    first, again = draw(), draw()
    recipe.step_scheduler.step = 4
    later = draw()

    assert torch.equal(first.noise, again.noise) and torch.equal(first.t, again.t)
    noise, t = first
    assert not torch.equal(noise, later.noise) and not torch.equal(t, later.t)
    assert noise.shape == (2, 16, METADATA["backbone_config"]["hidden_size"]) and noise.dtype == torch.float32
    assert not torch.equal(noise[0], noise[1])
    expected_std = METADATA["noise_sigma"] * FLOW["noise_scale_mult"]
    assert noise.std().item() == pytest.approx(expected_std, rel=0.05)


def test_times_are_one_per_block_before_the_warper_starts():
    model = _model(REFERENCE)
    recipe = _recipe(model, step=FLOW["time_warp_start_step"] - 1)
    batch = _batch(REFERENCE)
    length = batch["input_ids"].shape[1]
    answer = batch["loss_mask"].bool()

    times = _embedded_times(recipe, model, batch)

    # The clean half and the prompt and padding positions of the noisy half are at time 1.
    assert (times[:, :length] == 1).all()
    assert (times[:, length:][~answer] == 1).all()
    # Answer positions of one block share one time.
    noisy = torch.where(answer, times[:, length:], torch.nan).view(answer.shape[0], -1, BLOCK)
    for block in noisy.flatten(0, 1):
        drawn = block[~block.isnan()]
        assert drawn.numel() == 0 or (drawn == drawn[0]).all()


def test_times_follow_the_time_warper_once_it_starts():
    model = _model(REFERENCE)
    recipe = _recipe(model, step=FLOW["time_warp_start_step"])
    num_bins = FLOW["time_warp_num_bins"]
    span = num_bins // BLOCK
    # Each block position's histogram holds all its mass on its own quarter of reverse time.
    table = torch.zeros(BLOCK, num_bins)
    for position in range(BLOCK):
        table[position, position * span : (position + 1) * span] = 1.0
    recipe.time_warper.loss_ema.copy_(table)
    batch = _batch(REFERENCE)
    length = batch["input_ids"].shape[1]
    answer = batch["loss_mask"].bool()

    times = _embedded_times(recipe, model, batch)[:, length:]

    positions = torch.arange(length).expand_as(answer) % BLOCK
    for position in range(BLOCK):
        drawn = times[answer & (positions == position)]
        assert drawn.numel() > 0
        assert (drawn >= 1 - (position + 1) / BLOCK - 1e-6).all() and (drawn <= 1 - position / BLOCK + 1e-6).all()


def test_validation_does_not_self_condition_or_record_components():
    model = _model(SELF_COND)
    # The coin is up at this step.
    recipe = _recipe(model, step=SELF_COND_METADATA["global_step"])
    passes = []
    model.backbone.register_forward_hook(lambda module, args, output: passes.append(output))

    _embedded_times(recipe, model, _batch(SELF_COND))

    assert len(passes) == 1
    with pytest.raises(RuntimeError, match="No Lafa training micro-batch"):
        recipe.dllm_strategy.take_loss_sums()


def _bare_recipe(model: torch.nn.Module, dllm: dict[str, object] | None = None) -> LafaSFTRecipe:
    """Return a LafaSFTRecipe holding only what ``load_checkpoint`` reads, without running its setup.

    ``dllm`` is the config's ``dllm`` section; None leaves the section out.
    """
    recipe = LafaSFTRecipe.__new__(LafaSFTRecipe)
    recipe.cfg = SimpleNamespace(get=lambda key, default=None: dllm if key == "dllm" and dllm is not None else default)
    recipe.model_parts = [model]
    recipe.dist_env = SimpleNamespace(device=torch.device("cpu"))
    return recipe


def test_recipe_builds_the_time_warper_before_the_checkpoint_loads(monkeypatch):
    loads = []
    monkeypatch.setattr(
        DiffusionLMSFTRecipe,
        "load_checkpoint",
        lambda self, restore_from=None: loads.append((restore_from, self.time_warper)),
    )
    recipe = _bare_recipe(_model(REFERENCE))

    recipe.load_checkpoint("LATEST")

    ((restore_from, time_warper),) = loads
    assert restore_from == "LATEST" and time_warper is recipe.time_warper
    assert time_warper.per_position and time_warper.loss_ema.shape == (BLOCK, FLOW["time_warp_num_bins"])
    # Tracked state: every checkpoint saves it as time_warper.pt and a resumed run loads it back.
    assert "time_warper" in recipe.__dict__["__state_tracked"]


def test_recipe_builds_the_ema_before_the_checkpoint_loads(monkeypatch):
    seen = []
    monkeypatch.setattr(DiffusionLMSFTRecipe, "load_checkpoint", lambda self, restore_from=None: seen.append(self.ema))
    model = _model(REFERENCE).to(torch.bfloat16)
    recipe = _bare_recipe(model, {"ema_decay": 0.9, "ema_start_step": 5})

    recipe.load_checkpoint()

    (ema,) = seen
    assert ema is recipe.ema and (ema.decay, ema.start_step) == (0.9, 5)
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    assert set(ema.state_dict()) == trainable
    assert {t.dtype for t in ema.state_dict().values()} == {torch.float32}
    # Tracked state: every checkpoint saves it, as ema/ through DCP, and a resumed run loads it back.
    assert "ema" in recipe.__dict__["__state_tracked"]


@pytest.mark.parametrize("dllm", [None, {}, {"ema_decay": 0.0}], ids=["no-section", "no-key", "zero"])
def test_recipe_has_no_ema_when_decay_is_not_positive(monkeypatch, dllm):
    monkeypatch.setattr(DiffusionLMSFTRecipe, "load_checkpoint", lambda self, restore_from=None: None)
    recipe = _bare_recipe(_model(REFERENCE), dllm)

    recipe.load_checkpoint()

    assert recipe.ema is None


def test_resume_without_an_ema_directory_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(BaseRecipe, "_load_checkpoint_tracked_state", lambda self, ckpt_dir: ("loaded", ckpt_dir))
    recipe = _bare_recipe(_model(REFERENCE), {"ema_decay": 0.9})
    monkeypatch.setattr(DiffusionLMSFTRecipe, "load_checkpoint", lambda self, restore_from=None: None)
    recipe.load_checkpoint()

    with pytest.raises(RuntimeError, match="no ema/ directory"):
        recipe._load_checkpoint_tracked_state(str(tmp_path))

    (tmp_path / "ema").mkdir()
    assert recipe._load_checkpoint_tracked_state(str(tmp_path)) == ("loaded", str(tmp_path))


def test_resume_without_ema_does_not_need_an_ema_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(BaseRecipe, "_load_checkpoint_tracked_state", lambda self, ckpt_dir: ("loaded", ckpt_dir))
    recipe = LafaSFTRecipe.__new__(LafaSFTRecipe)

    assert recipe._load_checkpoint_tracked_state(str(tmp_path)) == ("loaded", str(tmp_path))


def _step_updating_the_ema(
    monkeypatch, *, step: int, start_step: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the recipe's step 0-based ``step``, whose optimizer step moves every embedding row, with projection and EMA.

    Returns the shadow of the embedding before the step, the embedding after the step (projected), and the shadow after.
    """
    model = _model(REFERENCE)
    weight = model.get_input_embeddings().weight
    name = "backbone.model.embed_tokens.weight"

    def parent_step(self, batches, max_grad_norm=None):
        with torch.no_grad():
            weight.mul_(torch.linspace(0.5, 2.0, weight.size(0)).unsqueeze(-1))
        return MetricsSample(step=step, epoch=0, metrics={})

    monkeypatch.setattr(DiffusionLMSFTRecipe, "_run_train_optim_step", parent_step)
    monkeypatch.setattr(
        LafaStrategy,
        "take_loss_sums",
        lambda self: LafaLossSums(flow_ce_loss=torch.tensor(1.0), ar_loss=None, denoise_mse_loss=None),
    )
    recipe = LafaSFTRecipe.__new__(LafaSFTRecipe)
    recipe.model_parts = [model]
    recipe.step_scheduler = SimpleNamespace(step=step)
    recipe.dllm_strategy = LafaStrategy()
    recipe.dllm_strategy.create_loss_fn({"embed_norm_project": True})
    model.embed_init_norm.copy_(weight.detach().norm(dim=-1, keepdim=True))
    recipe.ema = EMAManager(model, 0.5, shadow_dtype=torch.float32, start_step=start_step)
    before = recipe.ema.state_dict()[name]

    recipe._run_train_optim_step([])

    return before, weight.detach().clone(), recipe.ema.state_dict()[name]


def test_ema_averages_the_projected_weights(monkeypatch):
    before, projected, after = _step_updating_the_ema(monkeypatch, step=0, start_step=0)

    # The rows were rescaled by 0.5..2.0, then projected back to their norms: the EMA must see the projected rows.
    assert not torch.equal(projected, before)
    torch.testing.assert_close(after, 0.5 * before + 0.5 * projected, atol=1e-6, rtol=0.0)


@pytest.mark.parametrize(("step", "start_step", "updates"), [(0, 3, False), (1, 3, False), (2, 3, True), (0, 1, True)])
def test_ema_updates_once_start_step_steps_are_done(monkeypatch, step, start_step, updates):
    before, _, after = _step_updating_the_ema(monkeypatch, step=step, start_step=start_step)

    assert torch.equal(after, before) is (not updates)


def test_ema_settings_default_to_the_originals_and_read_the_dllm_section():
    assert LafaEMASettings.from_section({}) == LafaEMASettings(decay=0.0, start_step=0)
    assert LafaEMASettings.from_section({"ema_decay": 0.999, "ema_start_step": 500}) == LafaEMASettings(0.999, 500)


def test_ema_decay_that_differs_from_the_checkpoint_is_reported_but_the_start_step_is_not(caplog):
    with caplog.at_level(logging.WARNING, logger="nemo_automodel.recipes.dllm.strategy"):
        _recipe(_model(REFERENCE), step=0, dllm_cfg={**DLLM_CFG, "ema_decay": 0.5, "ema_start_step": 7})

    (record,) = caplog.records
    message = record.getMessage()
    assert f"ema_decay: dllm 0.5, checkpoint {FLOW['ema_decay']!r}" in message
    assert "ema_start_step" not in message


def test_recipe_rejects_a_model_that_is_not_lafa():
    with pytest.raises(ValueError, match="LafaForCausalLM"):
        _bare_recipe(torch.nn.Linear(2, 2)).load_checkpoint()


def _recipe_after_checkpoint_load(
    monkeypatch,
    model: LafaForCausalLM,
    *,
    embed_norm_project: bool,
    loaded_weight: torch.Tensor,
    loaded_norms: torch.Tensor,
) -> LafaSFTRecipe:
    """Run LafaSFTRecipe.setup on ``model`` with a parent setup that ends by loading a checkpoint into it.

    The checkpoint holds ``loaded_weight`` for the embedding and ``loaded_norms`` for the norm buffer.
    """

    def parent_setup(self: DiffusionLMSFTRecipe) -> None:
        self.dllm_mode = "lafa"
        self.dllm_strategy = LafaStrategy()
        self.dllm_strategy.create_loss_fn({"embed_norm_project": embed_norm_project})
        self.model_parts = [model]
        self.cfg = SimpleNamespace(get=lambda key, default=None: default)
        with torch.no_grad():
            model.get_input_embeddings().weight.copy_(loaded_weight)
            model.embed_init_norm.copy_(loaded_norms)

    monkeypatch.setattr(DiffusionLMSFTRecipe, "setup", parent_setup)
    recipe = LafaSFTRecipe.__new__(LafaSFTRecipe)
    recipe.setup()
    return recipe


def _loaded_embedding(model: LafaForCausalLM) -> torch.Tensor:
    """A checkpoint's embedding: the model's rows scaled by a different factor per row, so its norms differ."""
    weight = model.get_input_embeddings().weight.detach()
    return weight * torch.linspace(0.5, 2.0, weight.size(0)).unsqueeze(-1)


def test_setup_captures_the_norms_of_the_resumed_weights(monkeypatch):
    model = _model(REFERENCE)
    initial_norms = model.get_input_embeddings().weight.detach().norm(dim=-1)
    loaded = _loaded_embedding(model)

    _recipe_after_checkpoint_load(
        monkeypatch,
        model,
        embed_norm_project=True,
        loaded_weight=loaded,
        loaded_norms=torch.zeros_like(model.embed_init_norm),
    )

    torch.testing.assert_close(model.embed_init_norm[:, 0], loaded.norm(dim=-1), atol=1e-5, rtol=0.0)
    assert (model.embed_init_norm[:, 0] - initial_norms).abs().max() > 0.01, "captured before the checkpoint loaded"


def test_setup_keeps_the_norms_a_checkpoint_holds(monkeypatch):
    model = _model(REFERENCE)
    sentinel = torch.full_like(model.embed_init_norm, 7.0)

    _recipe_after_checkpoint_load(
        monkeypatch, model, embed_norm_project=True, loaded_weight=_loaded_embedding(model), loaded_norms=sentinel
    )

    torch.testing.assert_close(model.embed_init_norm, sentinel)


def test_setup_captures_nothing_without_embed_norm_project(monkeypatch):
    model = _model(REFERENCE)

    _recipe_after_checkpoint_load(
        monkeypatch,
        model,
        embed_norm_project=False,
        loaded_weight=_loaded_embedding(model),
        loaded_norms=torch.zeros_like(model.embed_init_norm),
    )

    assert not model.embed_init_norm.any()


def _step_with_drifting_optimizer(monkeypatch, *, embed_norm_project: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the recipe's step on a model whose captured norms exist and whose optimizer step moves every row.

    Returns the captured row norms and the embedding's row norms when the step returns.
    """
    model = _model(REFERENCE)
    weight = model.get_input_embeddings().weight

    def parent_step(self, batches, max_grad_norm=None):
        with torch.no_grad():
            weight.mul_(torch.linspace(0.5, 2.0, weight.size(0)).unsqueeze(-1))
        return MetricsSample(step=3, epoch=0, metrics={})

    monkeypatch.setattr(DiffusionLMSFTRecipe, "_run_train_optim_step", parent_step)
    monkeypatch.setattr(
        LafaStrategy,
        "take_loss_sums",
        lambda self: LafaLossSums(flow_ce_loss=torch.tensor(1.0), ar_loss=None, denoise_mse_loss=None),
    )
    recipe = LafaSFTRecipe.__new__(LafaSFTRecipe)
    recipe.model_parts = [model]
    recipe.dllm_strategy = LafaStrategy()
    recipe.dllm_strategy.create_loss_fn({"embed_norm_project": embed_norm_project})
    captured = weight.detach().norm(dim=-1)
    model.embed_init_norm.copy_(captured.unsqueeze(-1))

    recipe._run_train_optim_step([])

    return captured, weight.detach().norm(dim=-1)


def test_step_restores_the_norms_after_the_optimizer_step(monkeypatch):
    captured, after = _step_with_drifting_optimizer(monkeypatch, embed_norm_project=True)

    torch.testing.assert_close(after, captured, atol=1e-5, rtol=0.0)


def test_step_leaves_the_embedding_alone_without_embed_norm_project(monkeypatch):
    captured, after = _step_with_drifting_optimizer(monkeypatch, embed_norm_project=False)

    assert (after - captured).abs().max() > 0.1


def test_embed_norm_project_comes_from_the_dllm_section_and_defaults_to_the_originals():
    strategy = LafaStrategy()

    strategy.create_loss_fn({})
    assert strategy.embed_norm_project is LafaFlowSettings().embed_norm_project is False
    strategy.create_loss_fn({"embed_norm_project": True})
    assert strategy.embed_norm_project is True


def test_embed_norm_project_that_differs_from_the_checkpoint_is_reported(caplog):
    with caplog.at_level(logging.WARNING, logger="nemo_automodel.recipes.dllm.strategy"):
        _recipe(_model(REFERENCE), step=0, dllm_cfg={**DLLM_CFG, "embed_norm_project": False})

    (record,) = caplog.records
    assert "embed_norm_project: dllm False, checkpoint True" in record.getMessage()


@pytest.mark.parametrize("flag", ["freeze_embed", "freeze_lm_head"])
def test_setup_rejects_a_frozen_embedding_or_head(flag):
    with pytest.raises(ValueError, match="freeze_embed.*freeze_lm_head.*not supported"):
        _recipe(_model(REFERENCE, **{flag: True}), step=0)


def test_recipe_requires_lafa_mode(monkeypatch):
    def parent_setup(self: DiffusionLMSFTRecipe) -> None:
        self.dllm_mode = "mdlm"
        self.dllm_strategy = MDLMStrategy()

    monkeypatch.setattr(DiffusionLMSFTRecipe, "setup", parent_setup)

    with pytest.raises(ValueError, match="dllm.mode lafa"):
        LafaSFTRecipe.__new__(LafaSFTRecipe).setup()


def test_recipe_adds_the_loss_components_to_the_step_metrics(monkeypatch):
    monkeypatch.setattr(
        DiffusionLMSFTRecipe,
        "_run_train_optim_step",
        lambda self, batches, max_grad_norm=None: MetricsSample(step=3, epoch=0, metrics={"loss": 2.5}),
    )
    # The post-step work (reshard, projection, EMA) has its own tests.
    monkeypatch.setattr(LafaSFTRecipe, "_finish_optimizer_step", lambda self, strategy: None)
    recipe = LafaSFTRecipe.__new__(LafaSFTRecipe)
    recipe.dllm_strategy = LafaStrategy()
    # Two micro-batches' components, summed by the strategy; the AR loss is off.
    monkeypatch.setattr(
        LafaStrategy,
        "take_loss_sums",
        lambda self: LafaLossSums(flow_ce_loss=torch.tensor(1.0), ar_loss=None, denoise_mse_loss=torch.tensor(1.5)),
    )

    sample = recipe._run_train_optim_step([])

    assert sample.metrics == {"loss": 2.5, "flow_ce_loss": 1.0, "denoise_mse_loss": 1.5}


def test_recipe_step_requires_lafa_mode(monkeypatch):
    monkeypatch.setattr(
        DiffusionLMSFTRecipe,
        "_run_train_optim_step",
        lambda self, batches, max_grad_norm=None: MetricsSample(step=3, epoch=0, metrics={}),
    )
    recipe = LafaSFTRecipe.__new__(LafaSFTRecipe)
    recipe.dllm_strategy = MDLMStrategy()
    recipe.dllm_mode = "mdlm"

    with pytest.raises(ValueError, match="dllm.mode lafa"):
        recipe._run_train_optim_step([])


def test_dllm_settings_that_differ_from_the_checkpoint_are_reported(caplog):
    model = _model(REFERENCE)
    differing = {**DLLM_CFG, "ar_loss": not FLOW["ar_loss"], "warp_est_every": 7}

    with caplog.at_level(logging.WARNING, logger="nemo_automodel.recipes.dllm.strategy"):
        _recipe(model, step=0, dllm_cfg=differing)

    (record,) = caplog.records
    message = record.getMessage()
    assert f"ar_loss: dllm {not FLOW['ar_loss']!r}, checkpoint {FLOW['ar_loss']!r}" in message
    assert f"warp_est_every: dllm 7, checkpoint {FLOW['warp_est_every']!r}" in message
    assert "flow_ce_weight" not in message


def test_matching_dllm_settings_are_not_reported(caplog):
    with caplog.at_level(logging.WARNING, logger="nemo_automodel.recipes.dllm.strategy"):
        _recipe(_model(REFERENCE), step=0)

    assert not caplog.records


def test_a_dllm_section_without_keys_takes_the_originals_defaults(caplog):
    # The reference run's ar_loss, denoise_mse_weight and warp settings are not the originals' defaults.
    with caplog.at_level(logging.WARNING, logger="nemo_automodel.recipes.dllm.strategy"):
        recipe = _recipe(_model(REFERENCE), step=0, dllm_cfg={})

    defaults = LafaFlowSettings()
    assert recipe.dllm_loss_fn.ar_loss == defaults.ar_loss and recipe.dllm_loss_fn.ar_loss != FLOW["ar_loss"]
    (record,) = caplog.records
    assert "warp_uniform_est" in record.getMessage()


def test_sample_generators_are_seeded_by_step_row_and_stream():
    recipe = _recipe(_model(REFERENCE), step=3)
    input_ids = torch.zeros(2, 16, dtype=torch.long)

    def seeds(stream: int = 0, microbatch_idx: int = 0) -> list[int]:
        generators = recipe.sample_generators(input_ids, microbatch_idx=microbatch_idx, stream=stream)
        return [generator.initial_seed() for generator in generators]

    assert seeds() == seeds()
    assert len(set(seeds())) == 2
    assert not set(seeds()) & set(seeds(stream=1))
    assert not set(seeds(stream=1)) & set(seeds(stream=2))
    assert not set(seeds()) & set(seeds(microbatch_idx=1))
    step_three = seeds()
    recipe.step_scheduler.step = 4
    assert not set(step_three) & set(seeds())


def _spy_on_warper_updates(recipe: SimpleNamespace) -> list[tuple[int, int]]:
    """Record ``(position, number of samples)`` of each warper update, and let it run."""
    calls = []
    update = recipe.time_warper.update

    def recording_update(t: torch.Tensor, losses: torch.Tensor, *, position: int, process_group: object) -> None:
        calls.append((position, t.numel()))
        update(t, losses, position=position, process_group=process_group)

    recipe.time_warper.update = recording_update
    return calls


def test_warper_reduces_over_the_recipes_data_parallel_group():
    """Every position's update gets the group of the recipe's data-parallel ranks, context-parallel ranks included."""
    sentinel = object()
    asked = []
    recipe = _recipe(_model(REFERENCE), step=0, dllm_cfg={**DLLM_CFG, "warp_uniform_est": False})
    recipe._get_dp_process_group = lambda include_cp=True: asked.append(include_cp) or sentinel
    groups = []
    recipe.time_warper.update = lambda t, losses, *, position, process_group: groups.append(process_group)

    _train_step(recipe, [_batch(REFERENCE)])

    assert asked == [True]
    assert groups == [sentinel] * BLOCK


@pytest.mark.parametrize("ranks", [(0, 1)])
def test_self_conditioning_coin_is_logged_per_rank_and_equal_across_ranks(caplog, ranks):
    """The coin is a function of the step alone, so two ranks at the same step log the same value."""
    logged = {}
    for rank in ranks:
        recipe = _recipe(_model(REFERENCE), step=4)
        recipe._get_dp_rank = lambda rank=rank: rank
        recipe.dllm_strategy.sample_flow = _replay(REFERENCE)
        with caplog.at_level(logging.DEBUG, logger="nemo_automodel.recipes.dllm.strategy"):
            caplog.clear()
            _train_step(recipe, [_batch(REFERENCE)])
        (record,) = [r for r in caplog.records if "self-conditioning coin" in r.getMessage()]
        logged[rank] = record.getMessage()

    assert "step=4 micro_batch=0 dp_rank=0" in logged[0] and "dp_rank=1" in logged[1]
    assert logged[0].split("->")[1] == logged[1].split("->")[1]


def test_validation_does_not_log_the_coin(caplog):
    recipe = _recipe(_model(REFERENCE), step=0)
    batch = _batch(REFERENCE)

    with caplog.at_level(logging.DEBUG, logger="nemo_automodel.recipes.dllm.strategy"):
        recipe.dllm_strategy.forward_backward(
            recipe, 0, batch, loss_buffer=[], num_diffusion_tokens=8, num_batches=1, is_train=False
        )

    assert not [r for r in caplog.records if "self-conditioning coin" in r.getMessage()]


def test_warper_learns_from_the_micro_batchs_own_losses():
    """Without uniform estimation, each micro-batch updates every position's histogram from its flow-masked losses."""
    cfg = {**DLLM_CFG, "warp_uniform_est": False}
    model = _model(REFERENCE)
    recipe = _recipe(model, step=0, dllm_cfg=cfg)
    recipe.dllm_strategy.sample_flow = _replay(REFERENCE)
    passes = []
    model.backbone.register_forward_hook(lambda module, args, output: passes.append(output))
    batch = _batch(REFERENCE)
    answer_mask = batch["loss_mask"].bool()
    flow_mask = lafa_flow_mask(answer_mask, BLOCK)
    # What the update should see: the same forward's flow losses at each block position.
    expected = LafaTimeWarper(num_bins=FLOW["time_warp_num_bins"], block_size=BLOCK, per_position=True)
    with torch.no_grad():
        draw = recipe.dllm_strategy.sample_flow(batch["input_ids"], [], step=0)
        output = _model(REFERENCE)(
            batch["input_ids"], answer_mask, t=draw.t, noise=draw.noise, expected_embeddings=True
        )
        token_loss = recipe.dllm_loss_fn.flow_token_loss(
            output.logits,
            target_ids=batch["input_ids"],
            clean_embeddings=output.clean_embeddings,
            expected_embeddings=output.expected_embeddings,
        )
    positions = torch.arange(16) % BLOCK
    for position in range(BLOCK):
        selected = flow_mask & (positions == position)
        expected.update(draw.t[selected], token_loss[selected], position=position, process_group=None)
    calls = _spy_on_warper_updates(recipe)

    _train_step(recipe, [batch])

    assert len(passes) == 1  # no estimation forwards
    assert calls == [(position, int((flow_mask & (positions == position)).sum())) for position in range(BLOCK)]
    assert not torch.equal(recipe.time_warper.loss_ema, torch.ones(BLOCK, FLOW["time_warp_num_bins"]))
    torch.testing.assert_close(recipe.time_warper.loss_ema, expected.loss_ema, **TOLERANCE)


def test_every_rank_updates_every_position_for_every_micro_batch_even_without_flow_tokens():
    """The update reduces over the data-parallel group, so a micro-batch without flow tokens still calls it, in order."""
    cfg = {**DLLM_CFG, "warp_uniform_est": False}
    recipe = _recipe(_model(REFERENCE), step=0, dllm_cfg=cfg, grad_acc_steps=2)
    calls = _spy_on_warper_updates(recipe)
    batch = _batch(REFERENCE)
    no_answers = {**batch, "loss_mask": torch.zeros_like(batch["loss_mask"])}

    _train_step(recipe, [batch, no_answers])

    sizes = [size for _, size in calls]
    assert [position for position, _ in calls] == list(range(BLOCK)) * 2
    assert all(size > 0 for size in sizes[:BLOCK]) and sizes[BLOCK:] == [0] * BLOCK


def test_uniform_estimation_runs_on_every_nth_step_and_anchors_each_block():
    """On an estimation step each micro-batch runs ``warp_est_samples`` extra forwards at uniform anchor times; on the
    others the warper is left alone."""
    cfg = {**DLLM_CFG, "warp_uniform_est": True, "warp_est_every": 2, "warp_est_samples": 2}
    model = _model(REFERENCE)
    recipe = _recipe(model, step=0, dllm_cfg=cfg)
    # Each position's histogram differs, so the anchor position's time differs from the other positions'.
    table = 0.5 + torch.rand(BLOCK, FLOW["time_warp_num_bins"], generator=torch.Generator().manual_seed(0))
    recipe.time_warper.loss_ema.copy_(table)
    start = recipe.time_warper.loss_ema.clone()
    times, fits = [], []
    model.time_embed.register_forward_pre_hook(lambda module, args: times.append(args[0].clone()))
    sample_fit = recipe.dllm_strategy.sample_fit

    def recording_sample_fit(input_ids, generators):
        fits.append(sample_fit(input_ids, generators))
        return fits[-1]

    recipe.dllm_strategy.sample_fit = recording_sample_fit
    calls = _spy_on_warper_updates(recipe)
    batch = _batch(REFERENCE)
    length = batch["input_ids"].shape[1]
    answer = batch["loss_mask"].bool()
    full_blocks = answer.view(2, -1, BLOCK).all(dim=-1)

    _train_step(recipe, [batch])  # step 0: main forward, then 2 estimation forwards

    assert len(times) == 3 and len(fits) == 2
    # All estimation samples of a position pool into one update per position.
    assert [position for position, _ in calls] == list(range(BLOCK))
    assert not torch.equal(recipe.time_warper.loss_ema, start)
    for fit, seen in zip(fits, times[1:], strict=True):
        noisy_times = seen[:, length:].view(2, -1, BLOCK)
        anchored = noisy_times.gather(-1, fit.anchor.unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(anchored[full_blocks], fit.t[full_blocks], atol=1e-4, rtol=0.0)
        assert fit.anchor.min() >= 0 and fit.anchor.max() < BLOCK
        # The other positions follow the anchor's quantile through their own histograms, so they are not its time.
        others = noisy_times[full_blocks]
        assert (others - fit.t[full_blocks].unsqueeze(-1)).abs().max() > 1e-3

    after_step_zero = recipe.time_warper.loss_ema.clone()
    recipe.step_scheduler.step = 1
    times.clear()
    fits.clear()
    calls.clear()

    _train_step(recipe, [batch])  # step 1: no estimation

    assert len(times) == 1 and not fits and not calls
    assert torch.equal(recipe.time_warper.loss_ema, after_step_zero)


def test_estimation_forwards_do_not_self_condition_and_leave_the_gradients_alone():
    cfg = {**DLLM_CFG, "warp_uniform_est": True, "warp_est_every": 1, "warp_est_samples": 1}
    # The coin is up at this step, so the main forward self-conditions.
    model = _model(SELF_COND)
    recipe = _recipe(model, step=SELF_COND_METADATA["global_step"], dllm_cfg=cfg)
    reference_model = _model(SELF_COND)
    reference = _recipe(
        reference_model, step=SELF_COND_METADATA["global_step"], dllm_cfg={**cfg, "warp_est_every": 10**9}
    )
    for stand_in in (recipe, reference):
        stand_in.dllm_strategy.sample_flow = _replay(SELF_COND)
    passes = []
    model.backbone.register_forward_hook(lambda module, args, output: passes.append(output))

    _train_step(recipe, [_batch(SELF_COND)])
    _train_step(reference, [_batch(SELF_COND)])

    # Main pass with its bootstrap, then one estimation pass; the reference skips estimation (step % 10**9 != 0).
    assert len(passes) == 3
    for (name, parameter), reference_parameter in zip(model.named_parameters(), reference_model.parameters()):
        assert torch.equal(parameter.grad, reference_parameter.grad), name
