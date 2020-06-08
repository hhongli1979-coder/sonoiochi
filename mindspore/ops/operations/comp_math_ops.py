# Copyright 2020 Huawei Technologies Co., Ltd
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

"""
contains math operators' backprop operators
"""

from mindspore.ops import operations as P
from mindspore.nn import Composite

class MaximumGrad(Composite):
    """ Backprop function for Maximum operator
    compares x and y elementwise, dout should has the same shape with x and y.

    Inputs:
        x (Tensor):
        y (Tensor): x and y should have same shape
        dout (Tensor): has the same shape as x and y, next operator's backprop output

    Outputs:
        dx (Tensor): has the same shape as x and y, returns dout element if
        `x >= y` returns true at the same position, or returns zero at that
        position
        dy (Tensor): has the same shape as x and y, dy = dout - dx

    Examples:
        >>> layer = MaximumGrad()
        >>> output = layer(Tensor([1,2,3], [3, 2, 1], [4, 5, 6]))

    """

    def __init__(self, grad_x=True, grad_y=True):
        super(MaximumGrad, self).__init__()
        self.grad_x = grad_x
        self.grad_y = grad_y
        self.select = P.Select()
        self.greater_equal = P.GreaterEqual()
        self.zeros_like = P.ZerosLike()
        self.sub = P.Sub()

    def construct(self, x, y, dout):
        cmp_result = self.greater_equal(x, y)
        dx = self.select(cmp_result, dout, self.zeros_like(dout))
        dy = self.select(cmp_result, self.zeros_like(dout), dout)

        return dx, dy

class MinimumGrad(Composite):
    """ Backprop function for Minimum operator
    compares x and y elementwise, dout should has the same shape with x and y.

    Inputs:
        x (Tensor):
        y (Tensor): x and y should have same shape
        dout (Tensor): has the same shape as x and y, next operator's backprop output

    Outputs:
        dx (Tensor): has the same shape as x and y, returns dout element if
        `x <= y` returns true at the same position, or returns zero at that
        position
        dy (Tensor): has the same shape as x and y, dy = dout - dx

    Examples:
        >>> layer = MinimumGrad()
        >>> output = layer(Tensor([1,2,3], [3, 2, 1], [4, 5, 6]))

    """
    def __init__(self, grad_x=True, grad_y=True):
        super(MinimumGrad, self).__init__()
        self.grad_x = grad_x
        self.grad_y = grad_y
        self.select = P.Select()
        self.less_equal = P.LessEqual()
        self.zeros_like = P.ZerosLike()
        self.sub = P.Sub()

    def construct(self, x, y, dout):
        cmp_result = self.less_equal(x, y)
        dx = self.select(cmp_result, dout, self.zeros_like(dout))
        dy = self.select(cmp_result, self.zeros_like(dout), dout)

        return dx, dy
