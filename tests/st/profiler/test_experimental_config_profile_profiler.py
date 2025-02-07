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
"""test experimental config profile profiler"""
import tempfile
import numpy as np

from tests.mark_utils import arg_mark
from model_zoo import TinyAddNet
import mindspore
from mindspore import context, Tensor
from mindspore.profiler import ProfilerLevel, AicoreMetrics


def train(add):
    """ Train add net"""
    x = np.random.randn(1, 3, 3, 4).astype(np.float32)
    y = np.random.randn(1, 3, 3, 4).astype(np.float32)
    add(Tensor(x), Tensor(y))


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_experimental_config_start_stop_profile_profiler():
    with tempfile.TemporaryDirectory(suffix="_start_stop_profile") as tmpdir:
        add = TinyAddNet()
        context.set_context(mode=mindspore.GRAPH_MODE)
        mindspore.set_device("Ascend")
        context.set_context(jit_config={"jit_level": "O2"})
        experimental_config = mindspore.profiler._ExperimentalConfig(profiler_level=ProfilerLevel.Level0,
                                                                     aic_metrics=AicoreMetrics.AiCoreNone)
        prof = mindspore.profiler.profile(start_profile=False, profile_memory=False,
                                          experimental_config=experimental_config)
        prof.start()
        train(add)
        prof.stop()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_experimental_config_step_profile_profiler():
    with tempfile.TemporaryDirectory(suffix="_step_profile") as tmpdir:
        steps = 10
        add = TinyAddNet()
        context.set_context(mode=mindspore.GRAPH_MODE)
        mindspore.set_device("Ascend")
        context.set_context(jit_config={"jit_level": "O2"})
        experimental_config = mindspore.profiler._ExperimentalConfig(profiler_level=ProfilerLevel.Level0,
                                                                     aic_metrics=AicoreMetrics.AiCoreNone)
        with mindspore.profiler.profile(profile_memory=False,
                                        experimental_config=experimental_config) as prof:
            for _ in range(steps):
                train(add)
                prof.step()





