# Copyright 2021 Huawei Technologies Co., Ltd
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
import pytest
from mindspore import Tensor, nn
from mindspore.common import dtype as mstype


# pylint: disable=unreachable, pointless-string-statement
def test_explanation_after_return():
    class SingleIfNet(nn.Cell):
        def construct(self, x, y):
            y = x + y + 1
            return y
            """
            Test explanation
            """

    x = Tensor(1, mstype.int32)
    y = Tensor(2, mstype.int32)
    net = SingleIfNet()
    out = net(x, y)
    print(out)

# pylint: disable=unreachable, pointless-string-statement
def test_explanation_after_return_exception():
    class SingleIfNet(nn.Cell):
        def construct(self, x, y):
            y = x + y + 1
            return y
            """
            Test explanation
            """
            x = x + 1

    x = Tensor(1, mstype.int32)
    y = Tensor(2, mstype.int32)
    net = SingleIfNet()
    with pytest.raises(ValueError) as info:
        out = net(x, y)
        print(out)
    assert "Dead code" in str(info.value)
