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

"""Packed grouped-linear storage must preserve the per-expert HF conversion contract."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import PretrainedConfig

from megatron.bridge.models.conversion.utils import (
    _named_parameters_with_expert_views,
    get_module_and_param_from_name,
)
from megatron.bridge.models.qwen.qwen3_moe_bridge import Qwen3MoEBridge


class PackedLinear(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.num_gemms = shape[0]
        self.single_grouped_weight = True
        self.tensor_model_parallel = True
        self.partition_dim = 0
        self.weight = torch.nn.Parameter(torch.zeros(shape))
        self.weight.tensor_model_parallel = True
        self.weight.partition_dim = 1
        self.weight.partition_stride = 1
        for i in range(self.num_gemms):
            self.register_parameter(f"weight{i}", None)


@pytest.mark.unit
@pytest.mark.parametrize("partition_dim", [1, 2])
def test_packed_views_share_storage_and_preserve_tp_metadata(partition_dim):
    module = PackedLinear((3, 4, 2))
    module.weight.partition_dim = partition_dim
    module.weight.allreduce = False
    parameters = dict(_named_parameters_with_expert_views(module))
    assert set(parameters) == {"weight0", "weight1", "weight2"}
    assert list(dict(module.named_parameters())) == ["weight"]
    for i in range(3):
        owner, view = get_module_and_param_from_name(module, f"absolute.path.weight{i}")
        assert owner is module
        assert view.untyped_storage().data_ptr() == module.weight.untyped_storage().data_ptr()
        assert view.partition_dim == partition_dim - 1
        assert view.tensor_model_parallel
        assert not view.allreduce
        view.fill_(i + 1)
        assert torch.equal(module.weight[i], torch.full((4, 2), i + 1))
    with pytest.raises(ValueError, match="not found"):
        get_module_and_param_from_name(module, "weight3")


@pytest.mark.unit
def test_ordinary_parameters_are_unchanged():
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(torch.zeros(3, 4, 2))
    assert list(_named_parameters_with_expert_views(module)) == [("weight", module.weight)]
    with pytest.raises(ValueError, match="not found"):
        get_module_and_param_from_name(module, "weight0")
    module.register_parameter("weight0", torch.nn.Parameter(torch.ones(4, 2)))
    assert get_module_and_param_from_name(module, "weight0")[1] is module.weight0


@pytest.mark.unit
@pytest.mark.parametrize("ep_rank", [0, 1])
def test_qwen_packed_tasks_and_hf_round_trip(ep_rank):
    """Every packed slice maps to the correct global expert and exports updated values."""
    model = torch.nn.Module()
    model.config = SimpleNamespace(num_moe_experts=4, share_embeddings_and_output_weights=False)
    model.decoder = torch.nn.Module()
    model.decoder.layers = torch.nn.ModuleList([torch.nn.Module()])
    layer = model.decoder.layers[0]
    layer.mlp = torch.nn.Module()
    layer.mlp.experts = torch.nn.Module()
    layer.mlp.experts.linear_fc1 = PackedLinear((2, 8, 3))
    layer.mlp.experts.linear_fc2 = PackedLinear((2, 3, 4))
    layer.mlp.experts.linear_fc2.partition_dim = 1
    layer.mlp.experts.linear_fc2.weight.partition_dim = 2
    group = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
    ep = SimpleNamespace(size=lambda: 2, rank=lambda: ep_rank)
    bridge = Qwen3MoEBridge()

    def gather(output, value, group):
        output[0] = value

    with (
        patch("megatron.bridge.models.conversion.model_bridge._get_pp_group", return_value=group),
        patch("megatron.bridge.models.conversion.model_bridge._get_pp_rank", return_value=0),
        patch("megatron.bridge.models.conversion.model_bridge._get_ep_group", return_value=ep),
        patch("megatron.bridge.models.conversion.model_bridge.get_pg_size", side_effect=lambda group: group.size()),
        patch("torch.distributed.all_gather_object", side_effect=gather),
    ):
        tasks = bridge.build_conversion_tasks(PretrainedConfig(), [model])
    assert len(tasks) == 4
    assert all(task is not None and task.megatron_module is not None for task in tasks)
    for task in tasks:
        expert = int(task.global_param_name.rsplit("weight", 1)[1])
        local_expert = expert - ep_rank * 2
        assert local_expert in (0, 1)
        assert task.param_weight.shape == task.megatron_module.weight[local_expert].shape
        # Isolate layout conversion from distributed collectives (EP numbering tested above).
        if isinstance(task.mapping.hf_param, dict):
            hf = {key: torch.full((4, 3), expert * 10 + i + 1.0) for i, key in enumerate(task.mapping.hf_param)}
        else:
            hf = torch.full((3, 4), expert + 1.0)
        # Mapping process groups are uninitialized here; size/rank default to one.
        converted = task.mapping.hf_to_megatron(hf, task.megatron_module)
        task.param_weight.copy_(converted)
        assert torch.equal(task.megatron_module.weight[local_expert], converted)
        task.param_weight.add_(0.25)
        # Storage changes remain visible when the export path resolves the parameter again.
        _, current = get_module_and_param_from_name(model, task.param_name)
        assert torch.equal(current, converted + 0.25)
        exported = task.mapping.megatron_to_hf(current, task.megatron_module)
        expected = (
            {task.mapping.hf_param[key]: value + 0.25 for key, value in hf.items()}
            if isinstance(hf, dict)
            else {task.mapping.hf_param: hf + 0.25}
        )
        assert exported.keys() == expected.keys()
        for name, value in expected.items():
            assert torch.equal(exported[name], value)

    # Emulate offload/reload that replaces Parameter.data while conversion tasks are cached.
    for module in (layer.mlp.experts.linear_fc1, layer.mlp.experts.linear_fc2):
        module.weight.data = module.weight.data.clone() + 2
    with patch.object(bridge, "_should_skip_mtp_duplicate_embedding_export", return_value=False):
        exported = dict(
            bridge.stream_weights_megatron_to_hf(
                [model], PretrainedConfig(), show_progress=False, conversion_tasks=tasks, merge_adapter_weights=False
            )
        )
    for task in tasks:
        _, current = get_module_and_param_from_name(model, task.param_name)
        expected = task.mapping.megatron_to_hf(current, task.megatron_module)
        for name, value in expected.items():
            assert torch.equal(exported[name], value)
