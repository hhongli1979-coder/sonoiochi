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
""" test_hypermap_specialize """

import mindspore.nn as nn
from mindspore import context
from mindspore.common.api import ms_function
from mindspore.ops import composite as C
from mindspore.ops import functional as F

context.set_context(mode=context.GRAPH_MODE)

def test_hypermap_specialize_int():
    class Net(nn.Cell):
        """ Net definition """

        def __init__(self):
            super(Net, self).__init__()

        def construct(self, x, y):
            ret = x * y
            return ret

    factor1 = 5
    y = 2
    net = Net()
    hypermap = C.HyperMap()

    @ms_function
    def hypermap_specialize_int():
        ret1 = hypermap(F.partial(net, factor1), y)
        return ret1

    expected_ret = 10
    ret = hypermap_specialize_int()
    assert ret == expected_ret
