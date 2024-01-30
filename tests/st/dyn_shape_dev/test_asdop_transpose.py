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

""" Test transpose. """

import numpy as np
import pytest

import mindspore as ms
from mindspore import ops
import mindspore.ops.functional as F
import test_utils

def transpose_func(x1, perm):
    return F.transpose(x1, perm)


def forward_datas_prepare(shape, perm, need_expect=True):
    np_input = np.random.rand(*shape).astype(np.float32)
    tensor_input = ms.Tensor(np_input)
    np_expect = np.transpose(np_inpus, perm) if need_expect else None
    return tensor_input, np_expect


@pytest.mark.level1
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.parametrize("mode", [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_transpose_forward_dynamic(mode):
    """
    Feature: test dynamic.
    Description: test op concat.
    Expectation: expect correct result.
    """
    ms.set_context(mode=mode)
    dyn_tensor_shape = [None, None]
    x1_dyn = ms.Tensor(shape=dyn_tensor_shape, dtype=ms.float32)
    perm = ()
    fwd_cell = test_utils.to_cell_obj(transpose_func)
    fwd_cell.set_inputs(x1_dyn, perm)
    
    shape1 = (2, 4)
    perm = (1,0)
    tensor_inputs1, expect1 = forward_datas_prepare(shape1, perm)
    out1 = fwd_cell(tensor_inputs1, perm)
    assert np.allclose(out1.asnumpy(), expect1)

    shape2 = (3, 3, 4)
    perm = (1,0,2)
    tensor_inputs2, expect2 = forward_datas_prepare(shape2, perm)
    out2 = fwd_cell(tensor_inputs2, perm)
    assert np.allclose(out2.asnumpy(), expect2)