# Copyright 2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
import time
import numpy as np
import mindspore as ms
from collections import defaultdict
from mindspore import nn, Tensor, mint
from mindspore.communication.management import init, get_rank, get_group_size
from mindspore.parallel.mpmd.pipeline_parallel import Schedule1F1B, PipelineStage, ScheduleInterleaved1F1B
from mindspore.parallel import Layout
from mindspore.parallel.spmd.hsdp import hsdp
from mindspore.parallel.mpmd.pipeline_parallel.schedule import add_send_recv


class MLP(nn.Cell):
    """MLP net."""
    def __init__(self, hidden_size, compute_dtype=np.float32):
        super().__init__()
        # initializing with "ones" is for the convenience of precision compare
        self.weight = ms.Parameter(
            Tensor(np.ones([hidden_size, hidden_size]).astype(compute_dtype)),
            name="weight")
        self.relu = mint.nn.ReLU()

    def construct(self, x):
        x = mint.matmul(x, self.weight)
        x = self.relu(x)
        return x


class SimpleMLP(nn.Cell):
    """SimpleMLP net."""
    def __init__(self, num_layers, hidden_size):
        super().__init__()
        self.mlp_layers = nn.CellDict()
        for mlp_id in range(num_layers):
            self.mlp_layers[str(mlp_id)] = MLP(hidden_size)

    def construct(self, x):
        for mlp in self.mlp_layers.values():
            x = mlp(x)
        return x

def model0_split_manual(model, stage_index, num_layers):
    """pipeline parallel split."""
    for i in range(num_layers):
        if i == stage_index:
            continue
        del model.mlp_layers[str(i)]


def model1_split_manual(model, stage_index, num_layers):
    """pipeline parallel split."""
    for i in range(num_layers):
        if i == stage_index:
            continue
        del model.mlp_layers[str(i)]

def model2_split_manual(model, stage_index, num_layers):
    """pipeline parallel split."""
    for i in range(num_layers):
        if i == stage_index:
            continue
        del model.mlp_layers[str(i)]




def test_simple_mlp_8_4():
    """
    Feature: HSDP + SHARD + PP.
    Description: Test simple mlp net.
    Expectation: Run success.
    """
    ms.set_seed(0)
    #ms.runtime.launch_blocking()
    #np.set_printoptions(threshold=np.inf)
    init("hccl")

    # pp config
    num_stages = 4
    micro_batch_num = 21
    rank_id = get_rank()
    device_num = get_group_size()
    device_num_per_stage = device_num // num_stages
    stage_index = rank_id // device_num_per_stage

    # model config
    local_batch_size = micro_batch_num
    num_layers = 8
    local_hidden_size = 4
    model0 = SimpleMLP(num_layers, local_hidden_size)
    model0_split_manual(model0, stage_index, num_layers)
    model1 = SimpleMLP(num_layers, local_hidden_size)
    model1_split_manual(model1, stage_index+4, num_layers)

    # shard config
    dp = 2
    mp = 1
    layout = Layout((dp, mp), ("dp", "mp"),
                    rank_list=[device_num_per_stage*stage_index + i for i in range(device_num_per_stage)])
    x_layout = layout("dp", "None")
    local_x = Tensor(np.ones((local_batch_size, local_hidden_size)), dtype=ms.float32)
    local_x.local_to_global(x_layout)
    w_layout = layout("None", "None")
    model0.mlp_layers[str(stage_index)].weight.local_to_global(w_layout)
    model1.mlp_layers[str(stage_index+4)].weight.local_to_global(w_layout)

    shard_size = 1
    threshold = 9999999
    learning_rate = 0.01
    optimizer_level = "level1"
    enable_accu = True
    model0 = hsdp(model0, shard_size, threshold, optimizer_level, enable_accu)
    model1 = hsdp(model1, shard_size, threshold, optimizer_level, enable_accu)
    optimizer = nn.Adam(model0.trainable_params() + model1.trainable_params(), learning_rate=learning_rate)

    # pp stage
    pipeline_stage0 = PipelineStage(model0, stage_index, num_stages+4)
    pipeline_stage1 = PipelineStage(model1, stage_index+4, num_stages+4)



    schedule = ScheduleInterleaved1F1B([pipeline_stage0, pipeline_stage1], micro_batch_num)
    res = add_send_recv(schedule.exec_order, 8, 4)
    schedule.exec_order = res

def test_simple_mlp_9_3():
    """
    Feature: HSDP + SHARD + PP.
    Description: Test simple mlp net.
    Expectation: Run success.
    """
    ms.set_seed(0)
    #ms.runtime.launch_blocking()
    #np.set_printoptions(threshold=np.inf)
    init("hccl")

    # pp config
    num_stages = 3
    micro_batch_num = 54
    rank_id = get_rank()
    device_num = get_group_size()
    device_num_per_stage = device_num // num_stages
    stage_index = rank_id // device_num_per_stage

    # model config
    local_batch_size = micro_batch_num
    num_layers = 9
    local_hidden_size = 4
    model0 = SimpleMLP(num_layers, local_hidden_size)
    model0_split_manual(model0, stage_index, num_layers)
    model1 = SimpleMLP(num_layers, local_hidden_size)
    model1_split_manual(model1, stage_index+3, num_layers)
    model2 = SimpleMLP(num_layers, local_hidden_size)
    model2_split_manual(model2, stage_index+6, num_layers)

    # shard config
    dp = 2
    mp = 1
    layout = Layout((dp, mp), ("dp", "mp"),
                    rank_list=[device_num_per_stage*stage_index + i for i in range(device_num_per_stage)])
    x_layout = layout("dp", "None")
    local_x = Tensor(np.ones((local_batch_size, local_hidden_size)), dtype=ms.float32)
    local_x.local_to_global(x_layout)
    w_layout = layout("None", "None")
    model0.mlp_layers[str(stage_index)].weight.local_to_global(w_layout)
    model1.mlp_layers[str(stage_index+3)].weight.local_to_global(w_layout)
    model2.mlp_layers[str(stage_index+6)].weight.local_to_global(w_layout)

    shard_size = 1
    threshold = 9999999
    learning_rate = 0.01
    optimizer_level = "level1"
    enable_accu = True
    model0 = hsdp(model0, shard_size, threshold, optimizer_level, enable_accu)
    model1 = hsdp(model1, shard_size, threshold, optimizer_level, enable_accu)
    model2 = hsdp(model2, shard_size, threshold, optimizer_level, enable_accu)
    optimizer = nn.Adam(model0.trainable_params() + model1.trainable_params() + model2.trainable_params(), learning_rate=learning_rate)

    # pp stage
    pipeline_stage0 = PipelineStage(model0, stage_index, num_stages + 6)
    pipeline_stage1 = PipelineStage(model1, stage_index + 3, num_stages + 6)
    pipeline_stage2 = PipelineStage(model1, stage_index + 6, num_stages + 6)

    schedule = ScheduleInterleaved1F1B([pipeline_stage0, pipeline_stage1, pipeline_stage2], micro_batch_num)
    res = add_send_recv(schedule.exec_order, 9, 3)
    schedule.exec_order = res