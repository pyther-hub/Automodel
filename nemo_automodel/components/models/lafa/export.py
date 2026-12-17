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
#   scripts/export_hf.py (export, lines 28-121: the EMA weights at the root and the raw weights in raw/, the weight
#     variant and flow settings written to config.json (lines 41-47), the backbone architecture (lines 36-37), the
#     bfloat16 conversion of the weights and the norm buffer (lines 69-73), the EMA key and tensor checks (lines
#     79-84), the sha256 provenance (lines 60-65) and export_manifest.json (lines 117-121))
#   src/lafa/modeling_lafa.py (save_pretrained, lines 86-100: time_warper.pt beside the weights)
# Changes: the source is a NeMo recipe checkpoint (consolidated safetensors, a DCP ``ema/`` and ``time_warper.pt``)
# rather than a Trainer checkpoint, and the weights are written by safetensors, not by instantiating the original's
# classes. The authors' ``.py`` files, LICENSE, NOTICE and README are not written.

"""Export a Lafa training checkpoint as a release-format package: EMA weights at the root, raw weights in ``raw/``.

The package has the layout of the released ``lafa-hf`` checkpoints: ``config.json``, the safetensors weights with the
original key names (the norm buffer ``_embed_init_norm`` included), ``time_warper.pt``, the tokenizer files and an
``export_manifest.json`` of file sizes and sha256 sums. The root holds the EMA weights (``weight_variant: ema``) and
``raw/`` holds the training weights (``weight_variant: raw``), both in the requested dtype, bfloat16 by default.

The authors' modeling files are not copied. The ``auto_map`` of the released checkpoints is written, so
``trust_remote_code`` loading works once those files are placed in the folder; this repository's ``LafaForCausalLM``
loads the folder as it is.

The source is the checkpoint of a run with ``dllm.ema_decay`` above 0 whose model weights were consolidated:
``<checkpoint>/model/consolidated`` (final checkpoints have it by default; otherwise run
``tools/offline_hf_consolidation.py``), ``<checkpoint>/ema`` and ``<checkpoint>/time_warper.pt``.

Usage::

    python -m nemo_automodel.components.models.lafa.export --checkpoint <ckpt_dir> --output <export_dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

import torch
from huggingface_hub import split_torch_state_dict_into_shards
from safetensors.torch import save_file
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

from nemo_automodel.components.models.lafa.config import LafaConfig
from nemo_automodel.components.models.lafa.convert import TOKENIZER_FILES, load_safetensors_weights
from nemo_automodel.components.models.lafa.model import LafaForCausalLM
from nemo_automodel.components.models.lafa.time_warper import LafaTimeWarper
from nemo_automodel.shared.parameter_names import canonical_parameter_fqn

__all__ = ["export_lafa"]

# The released checkpoints' auto_map, which loads the authors' modeling files.
_AUTO_MAP = {
    "AutoConfig": "configuration_lafa.LafaConfig",
    "AutoModel": "modeling_lafa.LafaForCausalLM",
    "AutoModelForCausalLM": "modeling_lafa.LafaForCausalLM",
}
_BACKBONE_ARCHITECTURES = {"qwen2": "Qwen2ForCausalLM", "qwen3": "Qwen3ForCausalLM"}
_NORM_BUFFER = "_embed_init_norm"
_MAX_SHARD_SIZE = "5GB"
_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def _sha256(path: Path) -> str:
    """Return the sha256 of a file, read in 16 MiB blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _checksums(directory: Path, pattern: str) -> dict[str, str]:
    """Return the sha256 of each file of ``directory`` matching ``pattern``, by file name."""
    return {path.name: _sha256(path) for path in sorted(directory.glob(pattern)) if path.is_file()}


def _read_ema(ema_dir: Path) -> dict[str, torch.Tensor]:
    """Read a recipe's DCP ``ema/`` directory into full float tensors keyed by canonical parameter name.

    Returns:
        A dict of the shadow tensors, each of the parameter's full shape, keyed as ``model.named_parameters()``
        without the activation-checkpoint wrapper components.
    """
    with tempfile.TemporaryDirectory() as scratch:
        merged = Path(scratch) / "ema.pt"
        dcp_to_torch_save(str(ema_dir), str(merged))
        shadows = torch.load(merged, map_location="cpu", weights_only=True)
    return {canonical_parameter_fqn(name): tensor for name, tensor in shadows.items()}


def _check_ema(ema: dict[str, torch.Tensor], expected_shapes: dict[str, tuple[int, ...]]) -> None:
    """Check that the EMA holds every parameter once, with its shape, and only finite values.

    Raises:
        ValueError: If the keys differ from the parameters', or a tensor has the wrong shape or a non-finite value.
    """
    if set(ema) != set(expected_shapes):
        raise ValueError(
            f"EMA keys differ from the model's parameters: missing={sorted(set(expected_shapes) - set(ema))[:5]}, "
            f"extra={sorted(set(ema) - set(expected_shapes))[:5]}."
        )
    for name, tensor in ema.items():
        if tuple(tensor.shape) != expected_shapes[name] or not torch.isfinite(tensor).all():
            raise ValueError(
                f"Invalid EMA tensor {name}: shape {tuple(tensor.shape)}, expected {expected_shapes[name]}."
            )


def _write_weights(state: dict[str, torch.Tensor], directory: Path, dtype: torch.dtype) -> None:
    """Write ``state`` as safetensors shards with an index, floating tensors cast to ``dtype``."""
    state = {name: (t.to(dtype) if t.is_floating_point() else t).contiguous() for name, t in state.items()}
    split = split_torch_state_dict_into_shards(
        state, filename_pattern="model{suffix}.safetensors", max_shard_size=_MAX_SHARD_SIZE
    )
    for filename, names in split.filename_to_tensors.items():
        save_file({name: state[name] for name in names}, str(directory / filename), metadata={"format": "pt"})
    if split.is_sharded:
        index = {"metadata": split.metadata, "weight_map": split.tensor_to_filename}
        (directory / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))


def _write_variant(
    directory: Path,
    state: dict[str, torch.Tensor],
    config: dict,
    *,
    variant: str,
    dtype: torch.dtype,
    warper_file: Path,
    tokenizer_dir: Path,
) -> None:
    """Write one variant's weights, ``config.json``, ``time_warper.pt`` and tokenizer files."""
    directory.mkdir(parents=True, exist_ok=True)
    _write_weights(state, directory, dtype)
    variant_config = {**config, "weight_variant": variant, "dtype": str(dtype).removeprefix("torch.")}
    (directory / "config.json").write_text(json.dumps(variant_config, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(warper_file, directory / "time_warper.pt")
    for name in TOKENIZER_FILES:
        if (tokenizer_dir / name).is_file():
            shutil.copyfile(tokenizer_dir / name, directory / name)


def export_lafa(checkpoint_dir: str | Path, output_dir: str | Path, *, dtype: torch.dtype = torch.bfloat16) -> Path:
    """Write a release-format package of a Lafa training checkpoint.

    Args:
        checkpoint_dir: A recipe checkpoint holding ``model/consolidated``, ``ema`` and ``time_warper.pt``.
        output_dir: The directory to write; the EMA package goes at its root and the raw one in ``raw/``.
        dtype: Dtype of the written floating-point tensors, the norm buffer included.

    Returns:
        ``output_dir``.

    Raises:
        FileNotFoundError: If the checkpoint lacks the consolidated weights, the EMA or the time warper.
        ValueError: If the weights do not match the model the config describes, or the EMA or the time warper is
            invalid.
    """
    checkpoint_dir, output_dir = Path(checkpoint_dir), Path(output_dir)
    consolidated, ema_dir, warper_file = (
        checkpoint_dir / "model" / "consolidated",
        checkpoint_dir / "ema",
        checkpoint_dir / "time_warper.pt",
    )
    if not (consolidated / "config.json").is_file() or not list(consolidated.glob("*.safetensors")):
        raise FileNotFoundError(
            f"{consolidated} has no config.json and safetensors weights. Only the final checkpoint is consolidated by "
            "default; consolidate this one with tools/offline_hf_consolidation.py first."
        )
    if not ema_dir.is_dir():
        raise FileNotFoundError(f"{ema_dir} not found: the run needs dllm.ema_decay above 0 to export an EMA.")
    if not warper_file.is_file():
        raise FileNotFoundError(f"{warper_file} not found.")

    config = LafaConfig.from_pretrained(consolidated)
    with torch.device("meta"):
        meta_model = LafaForCausalLM(config)
    expected_state = meta_model.state_dict()
    raw = load_safetensors_weights(consolidated)
    if set(raw) != set(expected_state):
        raise ValueError(
            f"The consolidated weights do not match a LafaForCausalLM: missing={sorted(set(expected_state) - set(raw))[:5]}, "
            f"extra={sorted(set(raw) - set(expected_state))[:5]}."
        )
    parameter_shapes = {name: tuple(parameter.shape) for name, parameter in meta_model.named_parameters()}
    ema = _read_ema(ema_dir)
    _check_ema(ema, parameter_shapes)
    flow_settings = config.flow_settings
    warper = LafaTimeWarper(
        num_bins=flow_settings.time_warp_num_bins,
        block_size=flow_settings.bd_size,
        per_position=flow_settings.time_warp_per_position,
    )
    warper.load_state_dict(torch.load(warper_file, map_location="cpu", weights_only=True))

    config_dict = json.loads((consolidated / "config.json").read_text())
    flow = dict(config_dict["flow_config"])
    flow.update(time_warp_init_path=None, freeze_embed=False, freeze_lm_head=False)
    backbone = dict(config_dict["backbone_config"])
    backbone["architectures"] = [_BACKBONE_ARCHITECTURES[config.backbone_config.model_type]]
    provenance = {
        **config_dict.get("provenance", {}),
        "source_checkpoint": checkpoint_dir.name,
        "source_weights_sha256": _checksums(consolidated, "*.safetensors"),
        "source_ema_sha256": _checksums(ema_dir, "*"),
        "exporter": "nemo_automodel.components.models.lafa.export",
    }
    config_dict.update(
        architectures=[LafaForCausalLM.__name__],
        auto_map=_AUTO_MAP,
        backbone_config=backbone,
        flow_config=flow,
        provenance=provenance,
    )

    ema_state = {**raw, **ema}
    ema_state[_NORM_BUFFER] = raw[_NORM_BUFFER]
    for variant, directory, state in (("raw", output_dir / "raw", raw), ("ema", output_dir, ema_state)):
        _write_variant(
            directory,
            state,
            config_dict,
            variant=variant,
            dtype=dtype,
            warper_file=warper_file,
            tokenizer_dir=consolidated,
        )
    manifest = {
        "source_checkpoint": checkpoint_dir.name,
        "flow_config": flow,
        "noise_sigma": config_dict["noise_sigma"],
        "provenance": provenance,
        "files": {
            str(path.relative_to(output_dir)): {"bytes": path.stat().st_size, "sha256": _sha256(path)}
            for path in sorted(output_dir.rglob("*"))
            if path.is_file()
        },
    }
    (output_dir / "export_manifest.json").write_text(json.dumps(manifest, indent=2))
    return output_dir


def main(argv: Sequence[str] | None = None) -> None:
    """Run the export from the command line.

    Args:
        argv: The arguments; defaults to ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True, type=Path, help="Recipe checkpoint directory to export.")
    parser.add_argument("--output", required=True, type=Path, help="Directory to write.")
    parser.add_argument("--dtype", choices=sorted(_DTYPES), default="bfloat16", help="Dtype of the written weights.")
    args = parser.parse_args(argv)
    export_lafa(args.checkpoint, args.output, dtype=_DTYPES[args.dtype])
    print(f"Exported {args.checkpoint} to {args.output}.")


if __name__ == "__main__":
    main()
