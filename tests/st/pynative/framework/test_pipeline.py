# Copyright 2024 Huawei Technologies Co., Ltd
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
import mindspore as ms
from mindspore import Tensor, ops
from mindspore.ops.operations._sequence_ops import TupleToTensor
from mindspore.ops.operations import _grad_ops as G
from mindspore.ops import composite as C
from mindspore.nn import Cell
from tests.mark_utils import arg_mark


def test_grad_with_sens_param():
    """
    Feature: Multi-stage pipeline.
    Description: Test multi-stage pipeline in PyNative mode.
    Expectation: success.
    """
    class RsqrtGrad(Cell):
        def __init__(self):
            super().__init__()
            self.grad = G.RsqrtGrad()

        def construct(self, out, dout):
            return self.grad(out, dout)


    class RsqrtGradGrad(Cell):
        def __init__(self, forward_net):
            super().__init__()
            self.forward_net = forward_net
            self.grad_ops = C.GradOperation(get_all=True, sens_param=True)

        def construct(self, y, grad, dout):
            backward_net = self.grad_ops(self.forward_net)
            return backward_net(y, grad, dout)

    np.random.seed(42)
    input_shape = [6]
    dtype = np.float16

    x = np.random.uniform(0.1, 0.9, input_shape).astype(dtype=dtype)
    y = 1 / np.sqrt(x)
    grad = -0.5 * np.power(x, -1.5)
    dout = np.ones_like(x).astype(dtype)

    grad_net = RsqrtGrad()
    grad_grad_net = RsqrtGradGrad(grad_net)
    output, _ = grad_grad_net(Tensor(y), Tensor(grad), Tensor(dout))
    assert (output.asnumpy() == np.array([7.42, 1.092, 1.928, 2.938, 31.28, 31.28])).all()



@arg_mark(plat_marks=['cpu_linux', 'platform_gpu', 'platform_ascend910b'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_pynative_pipeline():
    """
    Feature: Pynative pipeline
    Description: Test pynative pipeline
    Expectation: run success
    """
    fillv2 = ops.FillV2()
    greater = ops.Greater()
    tuple_to_tensor = TupleToTensor()
    x = Tensor(np.arange(24).reshape(1, 2, 3, 4), ms.float32)
    thr = 16
    value = Tensor(16, x.dtype)
    input_shape = x.shape
    shape_tensor = tuple_to_tensor(input_shape, ms.int64)
    for _ in range(20):
        cond = greater(x, thr)
        fillv2(shape_tensor, value)
        assert (cond.asnumpy() == np.array([[[[False, False, False, False],
                                              [False, False, False, False],
                                              [False, False, False, False]],
                                             [[False, False, False, False],
                                              [False, True, True, True],
                                              [True, True, True, True]]]])).all()

    test_grad_with_sens_param()
