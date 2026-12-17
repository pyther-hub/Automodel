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
# Provenance: ORIGINAL_ADALN_SUBSTRINGS and the group rule mirror AdaLNLRTrainer.create_optimizer in train_flow.py
# lines 430-467 of large-flow-lms (https://github.com/lafa-gh/large-flow-lms) at commit
# 40885e933dd2798e4589e57a8cf1883839c76f0f, Apache License 2.0. The original code is not imported; the rule is restated.

"""The documented ``param_group_overrides`` block picks the parameters the original's 5x learning-rate rule picks."""

import re
from pathlib import Path

import pytest
import torch

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.lafa.config import LafaConfig
from nemo_automodel.components.models.lafa.model import LafaForCausalLM
from nemo_automodel.components.optim.optimizer import AdamWConfig, ParamGroupOverride
from nemo_automodel.components.optim.scheduler import OptimizerParamScheduler, require_scheduler_for_group_multipliers

pytestmark = pytest.mark.cpu_only

MODEL_CARD = Path(__file__).parents[4] / "docs" / "model-coverage" / "dllm" / "lafa-hf" / "lafa-0.5b.mdx"
# train_flow.py:433-441: a trainable parameter is in the 5x group when its name *contains* one of these.
ORIGINAL_ADALN_SUBSTRINGS = ("adaln_layers", "time_embed", "sc_proj", "sc_lin_a", "sc_lin_b", "sc_mlp", "sc_scale")
ADALN_LR_MULT = 5.0
BASE_LR = 1.0e-4
BACKEND = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch_fp32", rope="torch", rope_fusion=False)
BACKBONE = {
    "model_type": "qwen2",
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 64,
    "max_position_embeddings": 64,
}


def _documented_pattern() -> str:
    """Return the ``pattern`` of the YAML block in the model card, the one users copy."""
    match = re.search(r"^\s*- pattern: '(?P<pattern>[^']+)'\n\s*lr_mult: 5\.0$", MODEL_CARD.read_text(), re.MULTILINE)
    assert match is not None, f"{MODEL_CARD} has no `pattern` / `lr_mult: 5.0` override block"
    return match["pattern"]


def _model(*, shared_adaln: bool, self_conditioning: bool) -> LafaForCausalLM:
    config = LafaConfig(
        backbone_config=BACKBONE,
        flow_config={"adaln_share_layers": shared_adaln, "enable_self_cond": self_conditioning, "bd_size": 4},
        dtype=torch.float32,
    )
    return LafaForCausalLM(config, BACKEND)


def _optimizer(model: LafaForCausalLM) -> torch.optim.Optimizer:
    overrides = [ParamGroupOverride(pattern=_documented_pattern(), lr_mult=ADALN_LR_MULT)]
    (optimizer,) = AdamWConfig(lr=BASE_LR, param_group_overrides=overrides).build(model)
    return optimizer


def _names(model: LafaForCausalLM, parameters: list[torch.nn.Parameter]) -> set[str]:
    by_id = {id(parameter): name for name, parameter in model.named_parameters()}
    return {by_id[id(parameter)] for parameter in parameters}


@pytest.mark.parametrize("shared_adaln", [False, True], ids=["per_layer_adaln", "shared_adaln"])
@pytest.mark.parametrize("self_conditioning", [True, False], ids=["self_cond", "no_self_cond"])
def test_documented_override_selects_the_originals_parameters(shared_adaln, self_conditioning):
    model = _model(shared_adaln=shared_adaln, self_conditioning=self_conditioning)
    original = {
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and any(part in name for part in ORIGINAL_ADALN_SUBSTRINGS)
    }

    optimizer = _optimizer(model)
    backbone_group, scaled_group = optimizer.param_groups

    assert scaled_group["lr_mult"] == ADALN_LR_MULT
    assert _names(model, scaled_group["params"]) == original
    # The rest of the model, backbone and embedding included, stays in the base group.
    rest = {name for name, _ in model.named_parameters()} - original
    assert _names(model, backbone_group["params"]) == rest
    # Guard against a vacuous pass: the 5x group has the time embedding and adaLN, and the self-conditioning layers
    # exactly when the model has them.
    assert any(name.startswith("time_embed.") for name in original)
    assert any(name.startswith("adaln_layers.") for name in original)
    assert any(name.startswith("sc_lin_") for name in original) is self_conditioning
    assert all(name.startswith("backbone.") for name in rest)


def test_documented_override_is_five_times_base_lr_through_warmup_and_decay():
    """The schedule scales both groups alike, as the original's per-group LambdaLR does."""
    optimizer = _optimizer(_model(shared_adaln=False, self_conditioning=True))
    scheduler = OptimizerParamScheduler(
        optimizer=optimizer,
        init_lr=BASE_LR * 0.1,
        max_lr=BASE_LR,
        min_lr=BASE_LR * 0.01,
        lr_warmup_steps=2,
        lr_decay_steps=6,
        lr_decay_style="cosine",
        start_wd=0.01,
        end_wd=0.01,
        wd_incr_steps=6,
        wd_incr_style="constant",
    )

    for _ in range(8):
        backbone_lr, scaled_lr = (group["lr"] for group in optimizer.param_groups)
        assert backbone_lr > 0.0
        assert scaled_lr == pytest.approx(ADALN_LR_MULT * backbone_lr, rel=1e-12)
        scheduler.step(1)
    # Past the decay the base group sits at min_lr, and the 5x group at five times that.
    assert optimizer.param_groups[0]["lr"] == pytest.approx(BASE_LR * 0.01)
    assert optimizer.param_groups[1]["lr"] == pytest.approx(ADALN_LR_MULT * BASE_LR * 0.01)


def test_documented_override_needs_an_lr_scheduler():
    """Without a scheduler the 5x group would silently train at the base rate, so the recipe's check rejects it."""
    optimizer = _optimizer(_model(shared_adaln=False, self_conditioning=True))

    with pytest.raises(ValueError, match=r"param group 1 sets lr_mult=5\.0.*no lr_scheduler"):
        require_scheduler_for_group_multipliers([optimizer])
