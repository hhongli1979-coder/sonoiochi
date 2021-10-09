# copyright 2019 Huawei Technologies Co., Ltd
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
import tensorflow as tf
import mindspore.context as context
import mindspore.nn as nn
import mindspore.ops.composite as C
from mindspore import Tensor
from mindspore.nn import Cell
from mindspore.ops import operations as P


        
class DynamicShapeAccumulateNV2Net(nn.Cell):
    def __init__(self):
        super().__init__()
        self.accumulatenv2 = P.AccumulateNV2()

    def construct(self, x, y):
        return self.accumulatenv2((x, y))


class MetaFactory:
    def __init__(self):
        self.device_target = context.get_context('device_target')
        self.rank_size = None
        self.device_id = None
        self.global_rank_id = None

class AccumulateNV2DynamicShapeFactory(MetaFactory):
    def __init__(self, x, y, loss=0.0):
        super().__init__()
        self.x = x
        self.y = y
        self.loss = loss


    def forward_tensorflow_impl(self):
        out_tf = tf.math.accumulate_n((self.x,self.y))
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            out_tf = sess.run(out_tf)
        return out_tf

    def forward_mindspore_impl(self):
        ms_net = DynamicShapeAccumulateNV2Net()
        out_ms = ms_net(Tensor(self.x), Tensor(self.y))
        return out_ms

    def forward_cmp(self):
        out_tf = self.forward_tensorflow_impl()
        out_ms = self.forward_mindspore_impl()
        allclose_nparray(out_tf, out_ms.asnumpy(), self.loss, self.loss)


def _count_unequal_element(data_expected, data_me, rtol, atol):
    assert data_expected.shape == data_me.shape
    total_count = len(data_expected.flatten())
    error = np.abs(data_expected - data_me)
    greater = np.greater(error, atol + np.abs(data_me) * rtol)
    loss_count = np.count_nonzero(greater)
    assert (loss_count / total_count) < rtol, \
        "\ndata_expected_std:{0}\ndata_me_error:{1}\nloss:{2}". \
        format(data_expected[greater], data_me[greater], error[greater])


def allclose_nparray(data_expected, data_me, rtol, atol, equal_nan=True):
    if np.any(np.isnan(data_expected)):
        assert np.allclose(data_expected, data_me, rtol, 
                           atol, equal_nan=equal_nan)
    elif not np.allclose(data_expected, data_me, rtol, atol, equal_nan=equal_nan):
        _count_unequal_element(data_expected, data_me, rtol, atol)
    else:
        assert True    


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.add = P.AccumulateNV2()

    def construct(self, x, y):
        return self.add((x, y))

'''
TEST_SUMMARY: test accumulatenv2 with dynamic shape input, dtype=float32, 4d
'''
def test_net():
    x = np.random.randn(1, 3, 3, 4).astype(np.float32)
    y = np.random.randn(1, 3, 3, 4).astype(np.float32)
    add = Net()
    output = add(Tensor(x), Tensor(y))
    print(x)
    print(y)
    print(output.asnumpy())

def test_dynamic_shape_accumulatenv2_4d_float32():
    x = np.random.randn(2, 3, 1, 5).astype(np.float32)
    y = np.random.randn(2, 3, 1, 5).astype(np.float32)
    fact = AccumulateNV2DynamicShapeFactory(x, y)
    fact.forward_cmp()
