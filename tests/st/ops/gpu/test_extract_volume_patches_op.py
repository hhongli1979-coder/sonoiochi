# Copyright 2022 Huawei Technologies Co., Ltd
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

import numpy as np
import pytest
from mindspore import Tensor
from mindspore.ops.operations import _inner_ops as inner
import mindspore.nn as nn
import mindspore.context as context
from mindspore.ops import operations as P
import mindspore.common.dtype as mstype
from operator import mul
from functools import reduce
from mindspore.ops.functional import vmap
import mindspore.ops as ops

context.set_context(device_id=7)

class Net(nn.Cell):
    def __init__(self, kernel_size, strides, padding):
        super(Net, self).__init__()
        self.extractvolumepatches = ops.ExtractVolumePatches(kernel_size, strides, padding)

    def construct(self, input_x):
        return self.extractvolumepatches(input_x)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_extract_volume_patches_valid():
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    net = Net([1, 1, 2, 2, 2], [1, 1, 1, 1, 1], "VALID")
    input_x = Tensor(np.arange(18).reshape(1, 1, 2, 3, 3).astype(np.float32))
    output = net(input_x)
    expect = Tensor(1, 8, 2, 2, 2)
    assert (output.asnumpy() == expect).all()


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
def test_extract_volume_patches_same():
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    net = Net([1, 1, 2, 2, 2], [1, 1, 1, 1, 1], "SAME")
    input_x = Tensor(np.arange(18).reshape(1, 1, 2, 3, 3).astype(np.float32))
    output = net(input_x)
    expect = Tensor(1, 3, 3, 3, 8)
    assert (output.asnumpy() == expect).all()
