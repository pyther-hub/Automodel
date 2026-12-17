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

"""Export of a Lafa training checkpoint: EMA at the root, raw weights in ``raw/``, release-format config."""

import json
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file, save_file

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.lafa.config import LafaConfig
from nemo_automodel.components.models.lafa.export import export_lafa, main
from nemo_automodel.components.models.lafa.model import LafaForCausalLM
from nemo_automodel.components.models.lafa.time_warper import LafaTimeWarper

pytestmark = pytest.mark.cpu_only

BACKEND = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch_fp32", rope="torch", rope_fusion=False)
FLOW = {
    "bd_size": 4,
    "freeze_embed": True,
    "freeze_lm_head": True,
    "embed_norm_project": True,
    "ema_decay": 0.9,
    "time_warp_num_bins": 10,
    "time_warp_init_path": "/somewhere/else.pt",
}


def _config() -> LafaConfig:
    return LafaConfig(
        backbone_config={
            "model_type": "qwen2",
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "tie_word_embeddings": False,
        },
        flow_config=FLOW,
        noise_sigma=0.02,
        dtype=torch.float32,
    )


def _make_checkpoint(root: Path, *, with_ema: bool = True) -> tuple[dict, dict]:
    """Write a recipe-style checkpoint; return the raw state and the EMA state."""
    torch.manual_seed(0)
    config = _config()
    model = LafaForCausalLM(config, BACKEND)
    raw = {k: torch.randn_like(v) for k, v in model.state_dict().items()}
    consolidated = root / "model" / "consolidated"
    consolidated.mkdir(parents=True)
    save_file(
        {k: v.contiguous() for k, v in raw.items()}, str(consolidated / "model.safetensors"), metadata={"format": "pt"}
    )
    config.save_pretrained(consolidated)
    (consolidated / "tokenizer.json").write_text("{}")
    ema = {k: torch.randn(v.shape) for k, v in model.named_parameters()}
    if with_ema:
        dcp.save(ema, checkpoint_id=str(root / "ema"))
    warper = LafaTimeWarper(num_bins=10, block_size=4, per_position=True)
    warper.loss_ema = torch.rand(4, 10) + 0.5
    torch.save(warper.state_dict(), root / "time_warper.pt")
    return raw, ema


def test_export_writes_ema_at_the_root_and_raw_weights_in_raw(tmp_path: Path) -> None:
    raw, ema = _make_checkpoint(tmp_path / "ckpt")
    out = export_lafa(tmp_path / "ckpt", tmp_path / "out", dtype=torch.float32)
    root, raw_dir = load_file(str(out / "model.safetensors")), load_file(str(out / "raw" / "model.safetensors"))
    assert set(root) == set(raw) == set(raw_dir)
    for name, tensor in raw.items():
        torch.testing.assert_close(raw_dir[name], tensor, atol=0, rtol=0)
        expected = ema[name] if name in ema else tensor
        torch.testing.assert_close(root[name], expected, atol=0, rtol=0)
    assert not torch.equal(root["backbone.model.embed_tokens.weight"], raw_dir["backbone.model.embed_tokens.weight"])
    torch.testing.assert_close(root["_embed_init_norm"], raw["_embed_init_norm"], atol=0, rtol=0)


def test_export_casts_floating_tensors_to_bfloat16_by_default(tmp_path: Path) -> None:
    _make_checkpoint(tmp_path / "ckpt")
    out = export_lafa(tmp_path / "ckpt", tmp_path / "out")
    for directory in (out, out / "raw"):
        assert {t.dtype for t in load_file(str(directory / "model.safetensors")).values()} == {torch.bfloat16}


def test_export_config_follows_the_release(tmp_path: Path) -> None:
    _make_checkpoint(tmp_path / "ckpt")
    out = export_lafa(tmp_path / "ckpt", tmp_path / "out")
    root, raw = (json.loads((d / "config.json").read_text()) for d in (out, out / "raw"))
    assert (root["weight_variant"], raw["weight_variant"]) == ("ema", "raw")
    for config in (root, raw):
        assert config["architectures"] == ["LafaForCausalLM"]
        assert config["backbone_config"]["architectures"] == ["Qwen2ForCausalLM"]
        assert config["flow_config"]["freeze_embed"] is False
        assert config["flow_config"]["freeze_lm_head"] is False
        assert config["flow_config"]["time_warp_init_path"] is None
        assert config["auto_map"]["AutoModelForCausalLM"] == "modeling_lafa.LafaForCausalLM"
        assert config["provenance"]["source_checkpoint"] == "ckpt"
        assert set(config["provenance"]["source_ema_sha256"]) and set(config["provenance"]["source_weights_sha256"])
        assert config["dtype"] == "bfloat16"


def test_export_loads_strictly_into_the_model_and_keeps_warper_and_tokenizer(tmp_path: Path) -> None:
    _make_checkpoint(tmp_path / "ckpt")
    out = export_lafa(tmp_path / "ckpt", tmp_path / "out", dtype=torch.float32)
    for directory in (out, out / "raw"):
        config = LafaConfig.from_pretrained(directory)
        model = LafaForCausalLM(config, BACKEND)
        model.load_state_dict(load_file(str(directory / "model.safetensors")), strict=True)
        warper = LafaTimeWarper(num_bins=10, block_size=4, per_position=True)
        warper.load_state_dict(torch.load(directory / "time_warper.pt", weights_only=True))
        assert (directory / "tokenizer.json").is_file()
    manifest = json.loads((out / "export_manifest.json").read_text())
    assert {"config.json", "model.safetensors", "raw/model.safetensors", "time_warper.pt"} <= set(manifest["files"])
    assert all(len(entry["sha256"]) == 64 for entry in manifest["files"].values())


def test_export_rejects_a_checkpoint_without_consolidated_weights(tmp_path: Path) -> None:
    (tmp_path / "ckpt").mkdir()
    with pytest.raises(FileNotFoundError, match="offline_hf_consolidation"):
        export_lafa(tmp_path / "ckpt", tmp_path / "out")


def test_export_rejects_a_checkpoint_without_ema(tmp_path: Path) -> None:
    _make_checkpoint(tmp_path / "ckpt", with_ema=False)
    with pytest.raises(FileNotFoundError, match="ema_decay"):
        export_lafa(tmp_path / "ckpt", tmp_path / "out")


def test_export_rejects_an_ema_that_misses_a_parameter(tmp_path: Path) -> None:
    _make_checkpoint(tmp_path / "ckpt", with_ema=False)
    model = LafaForCausalLM(_config(), BACKEND)
    partial = {k: torch.zeros(v.shape) for k, v in model.named_parameters() if k != "time_embed.mlp.0.weight"}
    dcp.save(partial, checkpoint_id=str(tmp_path / "ckpt" / "ema"))
    with pytest.raises(ValueError, match="EMA keys differ"):
        export_lafa(tmp_path / "ckpt", tmp_path / "out")


def test_export_rejects_a_non_finite_ema(tmp_path: Path) -> None:
    _make_checkpoint(tmp_path / "ckpt", with_ema=False)
    model = LafaForCausalLM(_config(), BACKEND)
    state = {k: torch.zeros(v.shape) for k, v in model.named_parameters()}
    state["backbone.model.norm.weight"][0] = float("nan")
    dcp.save(state, checkpoint_id=str(tmp_path / "ckpt" / "ema"))
    with pytest.raises(ValueError, match="Invalid EMA tensor"):
        export_lafa(tmp_path / "ckpt", tmp_path / "out")


def test_export_rejects_weights_that_do_not_match_the_config(tmp_path: Path) -> None:
    _make_checkpoint(tmp_path / "ckpt")
    path = tmp_path / "ckpt" / "model" / "consolidated" / "model.safetensors"
    weights = load_file(str(path))
    weights.pop("_embed_init_norm")
    save_file(weights, str(path), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="do not match"):
        export_lafa(tmp_path / "ckpt", tmp_path / "out")


def test_main_exports_from_the_command_line(tmp_path: Path) -> None:
    _make_checkpoint(tmp_path / "ckpt")
    main(["--checkpoint", str(tmp_path / "ckpt"), "--output", str(tmp_path / "out"), "--dtype", "float32"])
    assert (tmp_path / "out" / "raw" / "config.json").is_file()
