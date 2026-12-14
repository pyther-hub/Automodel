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
# Provenance: fixtures/reference.npz and fixtures/reference_self_cond.npz (with their .json metadata) hold training
# forwards of the original FlowModelWrapper from large-flow-lms (https://github.com/pyther-hub/large-flow-lms) at tag
# ref-baseline, commit 40885e933dd2798e4589e57a8cf1883839c76f0f, Apache License 2.0, on a tiny random Qwen2: one at
# step 0 without self-conditioning, one at step 1 with it. They were written by a generator kept outside this
# repository (it imports the original code), with the settings, seeds and versions recorded in the .json files. The
# checks mirror src/lafa/flow_model.py (_prepare_flow_input lines 601-667, the self-conditioning pass lines 868-917,
# the training forward lines 1258-1326) and src/lafa/loss.py (cross_entropy_loss, lines 5-35).

"""LafaForCausalLM against the original's logits and losses, and its initialisation, checks and registration."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from nemo_automodel._transformers.model_capabilities import ModelCapabilities, query_capabilities
from nemo_automodel._transformers.registry import ModelRegistry
from nemo_automodel.components.checkpoint.checkpointing import Checkpointer
from nemo_automodel.components.distributed.parallelizer import get_model_layer_groups
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.lafa.config import LafaConfig
from nemo_automodel.components.models.lafa.model import LafaForCausalLM, LafaOutput

FIXTURES = Path(__file__).with_name("fixtures")
REFERENCE = np.load(FIXTURES / "reference.npz")
METADATA = json.loads((FIXTURES / "reference.json").read_text())
SELF_COND = np.load(FIXTURES / "reference_self_cond.npz")
SELF_COND_METADATA = json.loads((FIXTURES / "reference_self_cond.json").read_text())
FLOW = METADATA["flow_settings"]
BACKEND = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch_fp32", rope="torch", rope_fusion=False)
TOLERANCE = {"atol": 1e-5, "rtol": 0.0}


def reference_config(**flow_changes: object) -> LafaConfig:
    """Return the reference model's configuration in float32, with ``flow_changes`` applied to its flow settings."""
    return LafaConfig(
        backbone_config={"model_type": "qwen2", **METADATA["backbone_config"]},
        flow_config={**FLOW, **flow_changes},
        noise_sigma=METADATA["noise_sigma"],
        dtype=torch.float32,
    )


def _model(attn: str = "eager", **flow_changes: object) -> LafaForCausalLM:
    config = reference_config(**flow_changes)
    config._attn_implementation = attn
    return LafaForCausalLM(config, BACKEND)


def _state(archive: np.lib.npyio.NpzFile) -> dict[str, torch.Tensor]:
    """Return the reference weights, with those ``archive`` replaces."""
    state = {}
    for source in (REFERENCE, archive):
        state.update(
            {
                name.removeprefix("state."): torch.from_numpy(source[name])
                for name in source.files
                if name.startswith("state.")
            }
        )
    return state


def _reference_model(archive: np.lib.npyio.NpzFile, attn: str = "eager") -> LafaForCausalLM:
    model = _model(attn)
    model.load_state_dict(_state(archive), strict=True)
    return model


def _inputs(archive: np.lib.npyio.NpzFile) -> dict[str, torch.Tensor]:
    """Return the batch and the original's draws; its ``t`` holds one time per block."""
    input_ids = torch.from_numpy(archive["input_ids"])
    t_per_block = torch.from_numpy(archive["t"]).view(input_ids.shape[0], -1)
    return {
        "input_ids": input_ids,
        "labels": torch.from_numpy(archive["labels"]),
        "t": t_per_block.repeat_interleave(FLOW["bd_size"], dim=1),
        "noise": torch.from_numpy(archive["noise"]),
    }


def _assert_matches(output: LafaOutput, archive: np.lib.npyio.NpzFile, loss_total: float) -> None:
    torch.testing.assert_close(output.logits, torch.from_numpy(archive["logits"]), **TOLERANCE)
    torch.testing.assert_close(output.flow_ce_loss, torch.tensor(archive["loss_flow_ce"]), **TOLERANCE)
    assert output.ar_loss is not None and output.denoise_mse_loss is not None
    torch.testing.assert_close(output.ar_loss, torch.tensor(archive["loss_ar"]), **TOLERANCE)
    torch.testing.assert_close(output.denoise_mse_loss, torch.tensor(archive["loss_denoise_mse"]), **TOLERANCE)
    torch.testing.assert_close(output.loss, torch.tensor(loss_total, dtype=torch.float32), **TOLERANCE)


def test_module_tree_matches_original_checkpoint():
    model = _model()
    reference = _state(REFERENCE)
    own = model.state_dict()

    assert {name: tuple(value.shape) for name, value in own.items()} == {
        name: tuple(value.shape) for name, value in reference.items()
    }
    assert {value.dtype for value in own.values()} == {torch.float32}
    model.load_state_dict(reference, strict=True)


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_forward_matches_reference(attn):
    model = _reference_model(REFERENCE, attn)

    output = model(**_inputs(REFERENCE))

    _assert_matches(output, REFERENCE, METADATA["loss_total"])


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_self_conditioned_forward_matches_reference(attn):
    model = _reference_model(SELF_COND, attn)
    backbone_inputs = []
    model.backbone.register_forward_pre_hook(lambda module, args: backbone_inputs.append(args[0].detach()))
    length = SELF_COND["input_ids"].shape[1]

    output = model(**_inputs(SELF_COND), self_condition=True)

    _assert_matches(output, SELF_COND, SELF_COND_METADATA["loss_total"])
    # One no-grad bootstrap pass, then the main pass on the self-conditioned noisy half.
    assert len(backbone_inputs) == 2
    torch.testing.assert_close(
        backbone_inputs[1][:, length:], torch.from_numpy(SELF_COND["self_cond_noisy_embeds"]), **TOLERANCE
    )
    # Without self-conditioning, the forward is the original's bootstrap pass.
    bootstrap = model(**_inputs(SELF_COND), self_condition=False)
    torch.testing.assert_close(bootstrap.logits, torch.from_numpy(SELF_COND["bootstrap_logits"]), **TOLERANCE)


def test_zero_self_conditioning_is_identity():
    # The reference weights keep the zero initialisation of sc_lin_a and sc_lin_b.
    model = _reference_model(REFERENCE)
    assert not model.sc_lin_a.weight.any() and not model.sc_lin_b.weight.any()

    with_self_condition = model(**_inputs(REFERENCE), self_condition=True)
    without = model(**_inputs(REFERENCE), self_condition=False)

    assert torch.equal(with_self_condition.logits, without.logits)


def test_gradients_reach_every_lafa_module():
    model = _reference_model(SELF_COND)

    model(**_inputs(SELF_COND), self_condition=True).loss.backward()

    modules = {
        "time_embed": model.time_embed,
        "sc_lin_a": model.sc_lin_a,
        "sc_lin_b": model.sc_lin_b,
        "embed_tokens": model.backbone.model.embed_tokens,
        "lm_head": model.backbone.lm_head,
        **{f"adaln_layers.{index}": adaln for index, adaln in enumerate(model.adaln_layers)},
        **{f"layers.{index}": layer for index, layer in enumerate(model.backbone.model.layers)},
    }
    for name, module in modules.items():
        gradients = [parameter.grad for parameter in module.parameters()]
        assert all(gradient is not None for gradient in gradients), name
        assert any(gradient.abs().sum() > 0 for gradient in gradients if gradient is not None), name


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_initialisation_matches_original(device):
    config = reference_config()
    if device == "meta":
        with torch.device("meta"):
            model = LafaForCausalLM(config, BACKEND)
        Checkpointer.initialize_model_weights(model, torch.device("cpu"))
    else:
        model = LafaForCausalLM(config, BACKEND)
    hidden_size = METADATA["backbone_config"]["hidden_size"]

    assert all(torch.isfinite(value).all() for value in model.state_dict().values())
    assert not model.sc_lin_a.weight.any() and not model.sc_lin_b.weight.any()
    assert not model.get_buffer("_embed_init_norm").any()
    # adaln_init_scale 0: zero weights; no shift: chunks (attn scale, attn gate, mlp scale, mlp gate).
    for adaln in model.adaln_layers:
        projection = adaln.adaLN_modulation[1]
        assert not projection.weight.any()
        chunks = projection.bias.view(4, hidden_size)
        assert not chunks[0::2].any()
        assert (chunks[1::2] == FLOW["adaln_gate_init"]).all()
    # The time embedder: weights from N(0, 0.02), biases within nn.Linear's default U(±1/√fan_in).
    for linear in (model.time_embed.mlp[0], model.time_embed.mlp[2]):
        assert linear.weight.std().item() == pytest.approx(0.02, rel=0.1)
        assert linear.bias.abs().max() <= 1 / linear.weight.shape[1] ** 0.5
        assert linear.bias.any()
    std = METADATA["backbone_config"].get("initializer_range", 0.02)
    assert model.backbone.model.embed_tokens.weight.std().item() == pytest.approx(std, rel=0.1)


def test_meta_built_model_matches_reference_after_loading():
    with torch.device("meta"):
        model = LafaForCausalLM(reference_config(), BACKEND)
    Checkpointer.initialize_model_weights(model, torch.device("cpu"))
    model.load_state_dict(_state(REFERENCE), strict=True)

    _assert_matches(model(**_inputs(REFERENCE)), REFERENCE, METADATA["loss_total"])


def test_tied_embeddings_are_rejected():
    config = LafaConfig(
        backbone_config={"model_type": "qwen2", **METADATA["backbone_config"], "tie_word_embeddings": True},
        flow_config=FLOW,
        noise_sigma=METADATA["noise_sigma"],
    )

    with pytest.raises(NotImplementedError, match="tie_word_embeddings"):
        LafaForCausalLM(config, BACKEND)


@pytest.mark.parametrize(
    ("config", "message"),
    [
        pytest.param(
            lambda: LafaConfig(
                backbone_config={"model_type": "qwen3", **METADATA["backbone_config"], "head_dim": 16},
                flow_config=FLOW,
                noise_sigma=METADATA["noise_sigma"],
            ),
            "Qwen3Config backbone",
            id="qwen3",
        ),
        pytest.param(lambda: reference_config(adaln_share_layers=True), "adaln_share_layers", id="shared-adaln"),
        pytest.param(lambda: reference_config(two_time=True), "two_time", id="two-time"),
    ],
)
def test_unported_variants_are_rejected(config, message):
    with pytest.raises(NotImplementedError, match=message):
        LafaForCausalLM(config(), BACKEND)


def test_parallel_capabilities_and_fsdp_layers():
    model = _model()

    # FSDP is the supported path; tensor, context, pipeline and expert parallelism are not.
    assert query_capabilities(LafaForCausalLM) == ModelCapabilities()
    # FSDP wraps the decoder layers, not the adaLNs.
    layer_groups = get_model_layer_groups(model)
    assert list(layer_groups) == ["language"]
    assert all(
        found is expected for found, expected in zip(layer_groups["language"], model.backbone.model.layers, strict=True)
    )
    assert LafaForCausalLM._no_split_modules == ["LafaDecoderLayer", "LafaAdaLN"]


def test_registry_resolves_lafa():
    config = reference_config()

    assert ModelRegistry.get_model_cls_from_model_arch("LafaForCausalLM") is LafaForCausalLM
    assert ModelRegistry.resolve_custom_model_cls("LafaForCausalLM", config) is LafaForCausalLM


def test_default_draws_are_one_time_per_block():
    model = _reference_model(REFERENCE)
    embedded_times = []
    model.time_embed.register_forward_pre_hook(lambda module, args: embedded_times.append(args[0]))
    inputs = _inputs(REFERENCE)
    length = inputs["input_ids"].shape[1]

    output = model(inputs["input_ids"], inputs["labels"])

    times = embedded_times[0]
    answer = inputs["labels"] != -100
    # The clean half and the prompt and padding positions of the noisy half are at time 1.
    assert (times[:, :length] == 1).all()
    assert (times[:, length:][~answer] == 1).all()
    # Answer positions of one block share one time.
    noisy = torch.where(answer, times[:, length:], torch.nan).view(answer.shape[0], -1, FLOW["bd_size"])
    for block in noisy.flatten(0, 1):
        drawn = block[~block.isnan()]
        assert drawn.numel() == 0 or (drawn == drawn[0]).all()
    assert torch.isfinite(output.loss)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        pytest.param({"input_ids": torch.zeros(2, 6, dtype=torch.long)}, "same shape", id="mismatched-labels"),
        pytest.param(
            {"input_ids": torch.ones(2, 6, dtype=torch.long), "labels": torch.ones(2, 6, dtype=torch.long)},
            "multiple of bd_size",
            id="misaligned-length",
        ),
        pytest.param(
            {"input_ids": torch.ones(2, 2, dtype=torch.long), "labels": torch.ones(2, 2, dtype=torch.long)},
            "multiple of bd_size",
            id="short-length",
        ),
        pytest.param({"t": torch.ones(2, 4)}, "t must have shape", id="t-shape"),
        pytest.param({"noise": torch.zeros(2, 16, 8)}, "noise must have shape", id="noise-shape"),
    ],
)
def test_invalid_inputs_are_rejected(change, message):
    model = _model()
    inputs = {**_inputs(REFERENCE), **change}

    with pytest.raises(ValueError, match=message):
        model(**inputs)


def test_self_conditioning_needs_self_conditioning_layers():
    model = _model(enable_self_cond=False)

    assert model.sc_lin_a is None and model.sc_lin_b is None
    with pytest.raises(ValueError, match="enable_self_cond"):
        model(**_inputs(REFERENCE), self_condition=True)
