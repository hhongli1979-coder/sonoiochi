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
"""train matmul all reduce profiler"""

import mindspore.context as context
from mindspore.communication.management import init, get_rank, get_group_size
from mindspore.profiler import ProfilerLevel, tensor_board_trace_handler, Profiler
from mindspore.profiler.common.path_manager import PathManager
from mindspore.profiler.profiler_interface import ProfilerInterface

import mindspore as ms
from model_zoo import AllReduceNet

context.set_context(mode=context.GRAPH_MODE, device_target='Ascend')
context.set_context(jit_level='O0')

init()
rank = get_rank()
size = get_group_size()


def train_kbk_all_reduce_profiler():
    from mindspore.profiler import schedule
    kbk_output_path = "./kbk_communication"
    PathManager.make_dir_safety(kbk_output_path)
    step_num = 7
    schedule = schedule(wait=0, warmup=1, active=4, repeat=1, skip_first=0)
    _train_profiler(kbk_output_path, step_num, schedule, ms.GRAPH_MODE, "O0")


def train_pynative_all_reduce_profiler():
    from mindspore.profiler import schedule
    pynative_output_path = "./pynative_communication"
    PathManager.make_dir_safety(pynative_output_path)
    step_num = 6
    schedule = schedule(wait=0, warmup=1, active=4, repeat=1, skip_first=0)
    _train_profiler(pynative_output_path, step_num, schedule, ms.PYNATIVE_MODE)


def _train_profiler(tmpdir, step_num, schedule, context_mode, jit_level=None):
    """ Collect performance data according to step"""
    all_reduce_net = AllReduceNet()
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
            all_reduce_net()
            profiler.step()
    ProfilerInterface.finalize()
    ProfilerInterface.clear()


if __name__ == '__main__':
    train_kbk_all_reduce_profiler()
    train_pynative_all_reduce_profiler()
