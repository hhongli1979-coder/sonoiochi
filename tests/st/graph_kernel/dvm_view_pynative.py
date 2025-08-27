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

import numpy as np
import mindspore.ops as ops
import mindspore.context as context
from tests.st.graph_kernel.gk_utils import gen_input, compare_outputs

np.random.seed(1)
context.set_context(mode=context.PYNATIVE_MODE)


def test_tranpose_elemwise():
    """
    Feature: tranpose + elemwise
    Description: pynative mode
    Expectation: the result match with the expected result
    """
    x0 = gen_input((4, 576, 224, 16), "float32")
    x1 = gen_input((4, 224, 576,  16), "float32")
    x2 = gen_input((224, 576, 1, 16), "float32")
    x1 = ops.transpose(x1, (0, 2, 1, 3))
    x2 = ops.transpose(x2, (2, 1, 0, 3))
    y0 = ops.mul(x0, ops.transpose(x1, (0, 2, 1, 3)))
    y1 = ops.add(x2, ops.mul(y0, 5.0))
    compare_outputs("test_elemwise", [y0, y1])


def test_slice_elemwise_broadcast():
    """
    Feature: slice + broadcast + elemwise
    Description: Apply slicing, then perform elementwise operations with broadcasting in pynative mode
    Expectation: the result matches the expected result
    """
    # Generate inputs
    x0 = gen_input((102, 1048, 32), "float32").to("Ascend")
    x1 = gen_input((102, 1048, 32), "float32").to("Ascend")
    x2 = gen_input((102, 1048, 32), "float32").to("Ascend")
    x3 = gen_input((102, 1048, 32), "float32").to("Ascend")

    s0 = x0[0:50, 0:500, :]   # shape: (50, 500, 32)
    s1 = x1[0:50, 0:500, :]   # shape: (50, 500, 32)
    s2 = x2[0:50, 0:1, :]     # shape: (50, 1, 32) -> will broadcast
    s3 = x3[0:1, 0:500, :]    # shape: (1, 500, 32) -> will broadcast

    y0 = ops.div(s0, s1)
    y1 = ops.add(y0, s2)
    y2 = ops.mul(y1, s3)

    y3 = ops.auto_generate.SumExt()(y2, (0, 1), False)

    compare_outputs("test_slice_elemwise_broadcast", y3, cmp_precision=1e-4)
