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
from mindspore import Tensor, export, load, Parameter, dtype, context, nn
from mindspore.train.serialization import get_weight_of_graph
def test_get_weight_of_graph():
    class TestCell(nn.Cell):
        def __init__(self):
            super(TestCell, self).__init__()
            self.w = Parameter(Tensor([-2], dtype.float32), name = "weight")
            self.b = Parameter(Tensor([-5], dtype.float32), name = "bias")

        def construct(self,x ):
            return self.w * x + self.b

    x = Tensor([-1], dtype.float32)
    net = TestCell()

    export(net, x, file_name = "x.mindir", file_format="MINDIR")
    graph = load("x.mindir")
    param_dict = get_weight_of_graph(graph)
    ans_dict = {"weight":np.array([-2], dtype=np.float32),"bias":np.array([-5], np.float32)}
    for key, value in param_dict.items():
        ans_value = ans_dict[key]
        assert np.allclose(ans_value, value.asnumpy())