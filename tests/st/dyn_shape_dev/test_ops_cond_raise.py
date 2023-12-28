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

import numpy as np
import pytest
import test_utils

import mindspore as ms
import mindspore.ops.functional as F
ms.context.set_context(ascend_config={"precision_mode": "force_fp32"})


@test_utils.run_with_cell
def cond_raise_forward_func(*args):
    return F.cond_raise(*args)


@pytest.mark.level0
@pytest.mark.env_onecard
@pytest.mark.platform_x86_cpu
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@test_utils.run_test_func
def test_cond_raise_forward_graph(mode):
    """
    Feature: Ops.
    Description: test op cond_raise.
    Expectation: expect correct result.
    """
    ms.context.set_context(mode=mode)
    input_x = ms.Tensor(1, ms.bool_)
    y = np.array([1.1, 2.5, -1.5]).astype(np.float32)
    input_bool = ms.Tensor(y, ms.bool_)
    input_int32 = ms.Tensor(y, ms.int32)
    input_int64 = ms.Tensor(y, ms.int64)
    input_float32 = ms.Tensor(y, ms.float32)
    input_float64 = ms.Tensor(y, ms.float64)
    input_complex64 = ms.Tensor(y, ms.complex64)
    input_complex128 = ms.Tensor(y, ms.complex128)
    cond_raise_forward_func(False, "TypeError", ("input_str", input_bool, input_int32,\
        input_int64, input_float32, input_float64, input_complex64, input_complex128))
    with pytest.raises(ValueError):
        cond_raise_forward_func(input_x, "TypeError1", ("input_str", input_bool, input_int32,\
            input_int64, input_float32, input_float64, input_complex64, input_complex128))
    with pytest.raises(TypeError):
        cond_raise_forward_func(input_x, "TypeError", ("input_str", input_bool, input_int32,\
            input_int64, input_float32, input_float64, input_complex64, input_complex128))
