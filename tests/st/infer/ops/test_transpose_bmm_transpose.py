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

from tests.mark_utils import arg_mark
import numpy as np

from mindspore.ops import operations as P
from mindspore import nn, Tensor, context
from tests.st.common.random_generator import generate_numpy_ndarray_by_randn

class PatternNet(nn.Cell):
    '''Pattern net for fusion'''
    def __init__(self):
        super(PatternNet, self).__init__()
        self.trans = P.Transpose()
        self.bmm = P.BatchMatMul(transpose_a=False, transpose_b=False)

    def construct(self, x1, perm1, x2, perm2):
        transpose_in = self.trans(x1, perm1)
        bmm = self.bmm(transpose_in, x2)
        out = self.trans(bmm, perm2)
        return out

@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
def test_transpose_bmm_transpose():
    """
    Feature: Test TransposeBMMTranspose fusion pass
    Description: Test fusion for TransposeBMMTranspose
    Expectation: Run success
    """
    context.set_context(jit_config={"jit_level": "O0", "infer_boost": "on"})
    net = PatternNet()
    x1 = generate_numpy_ndarray_by_randn((1, 1, 4, 128), np.float32, 'x1', seed=0)
    perm_1 = (0, 2, 1, 3)
    x2 = generate_numpy_ndarray_by_randn((4, 128, 512), np.float32, 'x2', seed=0)
    perm_2 = (0, 2, 1, 3)
    out = net(Tensor(x1), perm_1, Tensor(x2), perm_2)
    print(out)
