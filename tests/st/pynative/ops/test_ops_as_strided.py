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
""" test_bprop """

import numpy as np
from mindspore import Tensor, nn
from mindspore.mint import as_strided
from tests.st.pynative.utils import GradOfAllInputs
from tests.mark_utils import arg_mark

class AsStridedNet(nn.Cell):
    def construct(self, x):
        z = x * 2
        view = as_strided(z, (2, 2), (3, 1))
        return view


class AsStridedExpandNet(nn.Cell):
    def construct(self, x):
        y = as_strided(x, (3, 3), (1, 0))
        return y


def as_strided_expand(x):
    y = x.as_strided((3, 3), (1, 0))
    y.sum().backward()


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_view():
    """
    Feature: Test view inplace grad.
    Description: test view copy grad.
    Expectation: No exception.
    """
    x1 = Tensor([[1., 2., 3.], [2.0, 1.0, 3.0]])
    view_copy_net = AsStridedNet()
    grad_fn1 = GradOfAllInputs(view_copy_net, sens_param=False)
    grads1 = grad_fn1(x1)
    np.testing.assert_almost_equal(grads1[0].asnumpy(), np.array([[2., 2., 0], [2.0, 2.0, 0]]))


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_as_strided_overlap_grad():
    """
    Feature: Test as strided grad.
    Description: test as strided grad.
    Expectation: with valid exception.
    """
    x1 = Tensor([1., 2., 3.])
    sens = Tensor([[1., 1., 1.], [1., 1., 1.], [1., 1., 1.]])
    as_strided_net = AsStridedExpandNet()
    grad_fn1 = GradOfAllInputs(as_strided_net, sens_param=True)
    grads1 = grad_fn1(x1, sens)
    np.testing.assert_almost_equal(grads1[0].asnumpy(), np.array([3., 3., 3.]))
