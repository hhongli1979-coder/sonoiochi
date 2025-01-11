# Copyright 2024-2025 Huawei Technologies Co., Ltd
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
"""test communication step profiler"""
import glob
import os
import tempfile

import mindspore.context as context
import mindspore.nn as nn
import numpy as np
from mindspore.common.initializer import initializer
from mindspore.common.parameter import Parameter
from mindspore.communication.management import init, HCCL_WORLD_COMM_GROUP, get_rank, get_group_size

import mindspore as ms
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore.profiler import ProfilerLevel, schedule, tensor_board_trace_handler, Profiler
from mindspore.profiler.profiler_interface import ProfilerInterface
from tests.mark_utils import arg_mark

from file_check import FileChecker

init()
rank = get_rank()
size = get_group_size()
x = Tensor(np.random.rand(32, 4096).astype(np.float16) * 0.01)
weight1 = np.random.rand(4096, 2048).astype(np.float16) * 0.01
weight2 = np.random.rand(2048, 16).astype(np.float16) * 0.01


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.weight1 = Parameter(initializer(
            Tensor(weight1), weight1.shape), name='weight1')
        self.weight2 = Parameter(initializer(
            Tensor(weight2), weight2.shape), name='weight2')
        self.matmul1 = P.MatMul()
        self.matmul2 = P.MatMul()

        self.op0 = "sum"
        self.op1 = "sum"

        self.all_reduce1 = P.AllReduce(self.op0, group=HCCL_WORLD_COMM_GROUP)
        self.all_reduce2 = P.AllReduce(self.op1, group=HCCL_WORLD_COMM_GROUP)

    def construct(self, input_x):
        output = self.matmul1(input_x, self.weight1)
        output = self.all_reduce1(output)
        output = output * 0.01
        output = self.matmul2(output, self.weight2)
        output = self.all_reduce2(output)
        return output


def train(net):
    optimizer = nn.Momentum(net.trainable_params(), 1, 0.9)
    loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
    model = ms.train.Model(net, loss, optimizer)
    model(x)


def _train_profiler(tmpdir, net, step_num, schedule, context_mode, jit_level=None):
    """ Collect performance data according to step"""
    context.set_context(mode=context_mode, device_target="Ascend")
    if jit_level:
        context.set_context(jit_config={"jit_level": jit_level})
    with Profiler(profiler_level=ProfilerLevel.Level1,
                  data_process=False,
                  l2_cache=True,
                  output_path=tmpdir,
                  schedule=schedule,
                  on_trace_ready=tensor_board_trace_handler) as profiler:
        for _ in range(step_num):
            train(net)
            profiler.step()
    ProfilerInterface.finalize()
    ProfilerInterface.clear()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_dynamic_step_kbk_profiler():
    step_num = 7
    with tempfile.TemporaryDirectory(suffix="_communication_step_profiler") as tmpdir:
        schedule = schedule(wait=1, warmup=1, active=1, repeat=1, skip_first=1)
        net = Net()
        _train_profiler(tmpdir, net, step_num, schedule, ms.GRAPH_MODE, "O0")
        # Check whether the number of generated files is the same as the data collected by the step
        ascend_ms_dir_nums = len([d for d in os.listdir(tmpdir) if os.path.isdir(os.path.join(tmpdir, d))])
        assert ascend_ms_dir_nums == 8
        # Check communication.json file
        communication_json = os.path.join(
            glob.glob(f"{tmpdir}/*_ascend_ms")[0],
            "ASCEND_PROFILER_OUTPUT",
            "communication.json"
        )
        # Check communication_matrix.json file
        communication_matrix_json = os.path.join(
            glob.glob(f"{tmpdir}/*_ascend_ms")[0],
            "ASCEND_PROFILER_OUTPUT",
            "communication_matrix.json"
        )
        FileChecker.check_json_keys(communication_json, ["step3"])
        FileChecker.check_json_keys(communication_matrix_json, ["step3"])


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_dynamic_step_pynative_profiler():
    context.set_context(mode=context.GRAPH_MODE, device_target='Ascend')
    context.set_context(jit_level='O0')
    step_num = 7
    with tempfile.TemporaryDirectory(suffix="_communication_step_profiler") as tmpdir:
        schedule = schedule(wait=1, warmup=1, active=1, repeat=1, skip_first=1)
        net = Net()
        _train_profiler(tmpdir, net, step_num, schedule, ms.PYNATIVE_MODE)
        # Check whether the number of generated files is the same as the data collected by the step
        ascend_ms_dir_nums = len([d for d in os.listdir(tmpdir) if os.path.isdir(os.path.join(tmpdir, d))])
        assert ascend_ms_dir_nums == 8
        # Check communication.json file
        communication_json = os.path.join(
            glob.glob(f"{tmpdir}/*_ascend_ms")[0],
            "ASCEND_PROFILER_OUTPUT",
            "communication.json"
        )
        # Check communication_matrix.json file
        communication_matrix_json = os.path.join(
            glob.glob(f"{tmpdir}/*_ascend_ms")[0],
            "ASCEND_PROFILER_OUTPUT",
            "communication_matrix.json"
        )
        FileChecker.check_json_keys(communication_json, ["step3"])
        FileChecker.check_json_keys(communication_matrix_json, ["step3"])
