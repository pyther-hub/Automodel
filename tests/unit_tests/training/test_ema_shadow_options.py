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
# Provenance: the expected behaviour (an fp32 shadow of the trainable parameters, updated once the step counter reaches
# the start step) is that of FlowModelWrapper.ema_initialize / ema_update, src/lafa/flow_model.py lines 467-490, and
# EMACallback.on_step_end, src/lafa/callbacks.py lines 172-179, of large-flow-lms
# (https://github.com/lafa-gh/large-flow-lms) at commit 40885e933dd2798e4589e57a8cf1883839c76f0f,
# Apache License 2.0. The original code is not imported; the expected values are restated as the recurrence.

"""EMAManager's fp32 shadow and start step, on a plain model and under FSDP2 on two gloo ranks."""

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, init_device_mesh

from nemo_automodel.components.training.ema import EMAManager

pytestmark = pytest.mark.cpu_only

DECAY = 0.9
WORLD_SIZE = 2


def _linear(dtype: torch.dtype = torch.float32) -> nn.Linear:
    torch.manual_seed(0)
    return nn.Linear(3, 5, bias=True).to(dtype)


def _set(model: nn.Linear, value: float) -> None:
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(value)


@pytest.mark.parametrize(
    ("start_step", "updating_steps"),
    [(0, [0, 1, 2]), (1, [0, 1, 2]), (3, [2])],
    ids=["start0", "start1", "start3"],
)
def test_update_waits_for_start_step_counted_in_completed_steps(start_step, updating_steps):
    """The original updates when the trainer's already-incremented global step reaches ``start_step``.

    For the 0-based step index ``i`` that is ``completed_steps = i + 1``: start 3 skips steps 0 and 1 and updates
    from step 2. Each step moves the weights to ``i + 1``, so a skipped step leaves the shadow where it was.
    """
    model = _linear()
    _set(model, 0.0)
    ema = EMAManager(model, DECAY, start_step=start_step)
    expected = 0.0
    for step in range(3):
        _set(model, float(step + 1))
        ema.update(model, completed_steps=step + 1)
        if step in updating_steps:
            expected = DECAY * expected + (1 - DECAY) * (step + 1)
        assert ema.state_dict()["weight"][0, 0].item() == pytest.approx(expected, abs=1e-6), f"step {step}"


def test_update_without_completed_steps_always_updates():
    model = _linear()
    _set(model, 0.0)
    ema = EMAManager(model, DECAY, start_step=100)
    _set(model, 1.0)

    ema.update(model)

    assert ema.state_dict()["bias"][0].item() == pytest.approx(1 - DECAY)


def test_negative_start_step_is_rejected():
    with pytest.raises(ValueError, match="start_step"):
        EMAManager(_linear(), DECAY, start_step=-1)


def test_float32_shadow_of_a_bfloat16_model_keeps_what_bfloat16_would_round_away():
    model = _linear(torch.bfloat16)
    _set(model, 256.0)
    ema = EMAManager(model, 0.999, shadow_dtype=torch.float32)
    _set(model, 258.0)

    ema.update(model)

    shadow = ema.state_dict()["weight"]
    assert shadow.dtype == torch.float32
    # 256.002 is not representable in bfloat16 (spacing 2 at 256), but is in float32.
    assert shadow[0, 0].item() == pytest.approx(256.0 * 0.999 + 258.0 * 0.001, abs=1e-4)
    assert shadow[0, 0].item() != 256.0


def test_default_shadow_dtype_follows_each_parameter():
    assert EMAManager(_linear(torch.bfloat16), DECAY).state_dict()["weight"].dtype == torch.bfloat16


def test_only_trainable_parameters_are_tracked():
    model = _linear()
    model.bias.requires_grad_(False)

    assert list(EMAManager(model, DECAY, shadow_dtype=torch.float32).state_dict()) == ["weight"]


def test_state_dict_round_trip_keeps_the_float32_shadow():
    model = _linear(torch.bfloat16)
    ema = EMAManager(model, DECAY, shadow_dtype=torch.float32)
    _set(model, 3.0)
    ema.update(model)
    restored = EMAManager(_linear(torch.bfloat16), DECAY, shadow_dtype=torch.float32)

    restored.load_state_dict(ema.state_dict())

    for name, value in ema.state_dict().items():
        assert restored.state_dict()[name].dtype == torch.float32
        assert torch.equal(restored.state_dict()[name], value)


def _fsdp_worker(rank: int, init_file: str) -> None:
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD_SIZE)
    torch.set_num_threads(1)
    try:
        mesh = init_device_mesh("cpu", (WORLD_SIZE,), mesh_dim_names=("dp_shard",))
        # 5 rows over 2 ranks: uneven shards.
        model = fully_shard(_linear(torch.bfloat16), mesh=mesh)
        ema = EMAManager(model, DECAY, shadow_dtype=torch.float32, start_step=2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        reference = {name: p.full_tensor().float().clone() for name, p in model.named_parameters()}
        generator = torch.Generator().manual_seed(7)
        for step in range(5):
            for parameter in model.parameters():
                gradient = torch.randn(parameter.shape, generator=generator)
                parameter.grad = torch.distributed.tensor.distribute_tensor(
                    gradient.to(parameter.dtype), parameter.device_mesh, parameter.placements
                )
            optimizer.step()
            optimizer.zero_grad()
            ema.update(model, completed_steps=step + 1)
            if step + 1 >= 2:
                for name, parameter in model.named_parameters():
                    reference[name] = DECAY * reference[name] + (1 - DECAY) * parameter.full_tensor().float()
        for name, shadow in ema._shadow.items():
            assert isinstance(shadow, DTensor) and shadow.dtype == torch.float32, name
            assert shadow.placements == dict(model.named_parameters())[name].placements, name
            torch.testing.assert_close(shadow.full_tensor(), reference[name], atol=1e-6, rtol=0.0, msg=name)
    finally:
        dist.destroy_process_group()


def test_sharded_shadow_equals_the_ema_of_the_gathered_parameters(tmp_path: Path):
    """On 2 FSDP2 ranks the shadow is a float32 DTensor with the parameter's placement and matches a full EMA."""
    mp.spawn(_fsdp_worker, args=(str(tmp_path / "init"),), nprocs=WORLD_SIZE, join=True)
