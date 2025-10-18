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
"""test ascend profiler base function"""

import tempfile
import json
import numpy as np

import mindspore
from mindspore import nn, context
import mindspore.dataset as ds
from mindspore.profiler import ProfilerLevel, ProfilerActivity, AicoreMetrics, ExportType
from mindspore.profiler.profiler_interface import ProfilerInterface

from tests.mark_utils import arg_mark


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.fc = nn.Dense(2, 2)

    def construct(self, x):
        return self.fc(x)


def generator():
    for _ in range(2):
        yield np.ones([2, 2]).astype(np.float32), np.ones([2]).astype(np.int32)


def train(net):
    optimizer = nn.Momentum(net.trainable_params(), 1, 0.9)
    loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True)
    data = ds.GeneratorDataset(generator, ["data", "label"])
    model = mindspore.train.Model(net, loss, optimizer)
    model.train(1, data)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='unessential')
def test_profile_base_function():
    """
    Feature: Profile base function
    Description: This test case verifies that the profiler can correctly profile the network at CPU device.
    Expectation: The profiler should profile the network without any exceptions and
    generate the expected profiling data.
    """
    # pylint: disable=protected-access
    experimental_config = mindspore.profiler._ExperimentalConfig(
        profiler_level=ProfilerLevel.Level0,
        aic_metrics=AicoreMetrics.AiCoreNone,
        l2_cache=False,
        mstx=False,
        data_simplification=False,
        export_type=[ExportType.Text])

    steps = 5
    net = Net()

    with tempfile.TemporaryDirectory(suffix="_step_profiler_npu") as tmpdir:
        schedule = mindspore.profiler.schedule(wait=1, warmup=1, active=1, repeat=1, skip_first=1)
        context.set_context(mode=mindspore.PYNATIVE_MODE, device_target="Ascend")
        # pylint: disable=protected-access
        prof = mindspore.profiler.profile(activities=[ProfilerActivity.NPU],
                                          schedule=schedule,
                                          on_trace_ready=mindspore.profiler.tensorboard_trace_handler(dir_name=tmpdir),
                                          experimental_config=experimental_config)

        prof.add_metadata("test_a", "123")
        prof.add_metadata_json("test_b", json.dumps({"aaa": 1, "bbb": 2}))
        for step in range(steps):
            # try twice
            if step == 2 or step == 4:
                prof.start()
            train(net)
            prof.step()
        # test twice
        prof.stop()
        prof.stop()

        # test del
        del prof

    ProfilerInterface.finalize()
    ProfilerInterface.clear()
