# Copyright 2023 Huawei Technologies Co., Ltd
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
""" test ge pass `ge_squeeze_axis` """
import numpy as np

from tests.st.ge import ge_infer_env  # pylint: disable=unused-import
import mindspore.context as context
import mindspore.nn as nn
import mindspore as ms
from mindspore.ops import operations as op
from mindspore.common.tensor import Tensor


class SqueezeNet(nn.Cell):
    def __init__(self, axis):
        super(SqueezeNet, self).__init__()
        self.squeeze = op.Squeeze(axis)

    def construct(self, input_x):
        return self.squeeze(input_x)


def run_ge_squeeze():
    """
    Feature: test sequeeze axis is negative
    Description: test sequeeze axis is negative
    Expectation: success
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    net = SqueezeNet(axis=-1)
    input_x = Tensor(np.ones(shape=[3, 1]), ms.float32)
    output = net(input_x)
    assert (len(output.shape) == 1) and (output.shape[0] == 3)


if __name__ == "__main__":
    run_ge_squeeze()
