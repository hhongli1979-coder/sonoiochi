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

import numpy as np
import pytest

import mindspore.context as context
import mindspore.nn as nn
from mindspore.common.api import ms_function
from mindspore.ops import operations as P
from mindspore.ops.operations import _grad_ops as G
from mindspore.common.tensor import Tensor

context.set_context(mode=context.GRAPH_MODE, device_target='CPU')

np.random.seed(0)


class NetGru(nn.Cell):
    def __init__(self, input_size, hidden_size):
        super(NetGru, self).__init__()
        self.net = nn.GRUCell(input_size, hidden_size)

    @ms_function
    def construct(self, x, h, w):
        output, h, _ = self.net(x, h, w)
        return output, h


class GRUNetForwardBackward(nn.Cell):
    def __init__(self,
                 input_size,
                 hidden_size,
                 has_bias=True,
                 batch_first=False,
                 dropout=0,
                 bidirectional=False):
        super(GRUNetForwardBackward, self).__init__()
        self.gru = P.DynamicGRUV2()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.gate_num = 3
        self.wi_start = 0
        self.wi_end = self.gate_num * self.input_size * self.hidden_size
        self.wh_start = self.wi_end
        self.wh_end = self.wh_start + self.gate_num * self.hidden_size * self.hidden_size
        self.bi_start = self.wh_end
        self.bi_end = self.bi_start + self.gate_num * self.hidden_size
        self.bh_start = self.bi_end
        self.bh_end = self.bh_start + self.gate_num * self.hidden_size
        direction = 'UNIDIRECTIONAL'
        cell_depth = 1
        keep_prob = 1.0
        cell_clip = -1.0
        num_proj = 0
        time_major = True
        gate_order = 'rzh'
        reset_after = True
        self.gruGrad = G.DynamicGRUV2Grad(direction, cell_depth, keep_prob, cell_clip, num_proj, time_major,
                                          gate_order, reset_after)
        num_step = 3
        batch_size = 5
        input_size = 10
        hidden_size = 12
        self.x = Tensor(np.ones((num_step, batch_size, input_size)).astype(np.float32))
        self.new = Tensor(np.ones((num_step, batch_size, hidden_size)).astype(np.float32))
        self.hidden_new = Tensor(np.ones((num_step, batch_size, hidden_size)).astype(np.float32))
        self.weight_input = Tensor(np.ones((input_size, 3 * hidden_size)).astype(np.float32))
        self.weight_hidden = Tensor(np.ones((hidden_size, 3 * hidden_size)).astype(np.float32))
        self.init_h = Tensor(np.ones((batch_size, hidden_size)).astype(np.float32))
        self.dy = Tensor(np.ones((num_step, batch_size, hidden_size)).astype(np.float32))
        self.dh = Tensor(np.ones((batch_size, hidden_size)).astype(np.float32))
        self.mask = Tensor(np.ones((batch_size, hidden_size)).astype(np.float32))

    def construct(self, x, h, w):
        wi = w[self.wi_start:self.wi_end].reshape(self.input_size, self.gate_num * self.hidden_size)
        wh = w[self.wh_start:self.wh_end].reshape(self.hidden_size, self.gate_num * self.hidden_size)
        bi = w[self.bi_start:self.bi_end].reshape(1, -1)[0]
        bh = w[self.bh_start:self.bh_end].reshape(1, -1)[0]
        h = h.reshape(h.shape[1], h.shape[2])
        y, h, update, reset, new, hidden_new = self.gru(x, wi, wh, bi, bh, None, h)
        dw_input, dw_hidden, db_input, db_hidden, dx, dh_prev = self.gruGrad(self.x, self.weight_input,
                                                                             self.weight_hidden, y, self.init_h, h,
                                                                             self.dy, self.dh, update, reset, new,
                                                                             hidden_new, None, self.mask)
        return dw_input, dw_hidden, db_input, db_hidden, dx, dh_prev


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_grucell_forward_shape():
    gru = NetGru(input_size=10, hidden_size=12)
    x = Tensor(np.ones((3, 5, 10)).astype(np.float32))
    h = Tensor(np.ones((1, 5, 12)).astype(np.float32))
    w = Tensor(np.random.rand(864).astype(np.float32))
    y, h = gru(x, h, w)
    expect_y_shape = (3, 5, 12)
    expect_h_shape = (3, 5, 12)
    assert y.shape == expect_y_shape
    assert h.shape == expect_h_shape


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_grucell_forward():
    batch_size = 16
    input_size = 10
    hidden_size = 1
    gru = NetGru(input_size=input_size, hidden_size=hidden_size)
    x = [[[1.7640524, 0.4001572, 0.978738, 2.2408931, 1.867558,
           -0.9772779, 0.95008844, -0.1513572, -0.10321885, 0.41059852],
          [0.14404356, 1.4542735, 0.7610377, 0.12167501, 0.44386324,
           0.33367434, 1.4940791, -0.20515826, 0.3130677, -0.85409576],
          [-2.5529897, 0.6536186, 0.8644362, -0.742165, 2.2697546,
           -1.4543657, 0.04575852, -0.18718386, 1.5327792, 1.4693588],
          [0.15494743, 0.37816253, -0.88778573, -1.9807965, -0.34791216,
           0.15634897, 1.2302907, 1.2023798, -0.3873268, -0.30230275],
          [-1.048553, -1.420018, -1.7062702, 1.9507754, -0.5096522,
           -0.4380743, -1.2527953, 0.7774904, -1.6138978, -0.21274029],
          [-0.89546657, 0.3869025, -0.51080513, -1.1806322, -0.02818223,
           0.42833188, 0.06651722, 0.3024719, -0.6343221, -0.36274117],
          [-0.67246044, -0.35955316, -0.8131463, -1.7262826, 0.17742614,
           -0.40178093, -1.6301984, 0.46278226, -0.9072984, 0.0519454],
          [0.7290906, 0.12898292, 1.1394007, -1.2348258, 0.40234163,
           -0.6848101, -0.87079716, -0.5788497, -0.31155252, 0.05616534],
          [-1.1651498, 0.9008265, 0.46566245, -1.5362437, 1.4882522,
           1.8958892, 1.1787796, -0.17992483, -1.0707526, 1.0544517],
          [-0.40317693, 1.222445, 0.20827498, 0.97663903, 0.3563664,
           0.7065732, 0.01050002, 1.7858706, 0.12691209, 0.40198937],
          [1.8831507, -1.347759, -1.270485, 0.9693967, -1.1731234,
           1.9436212, -0.41361898, -0.7474548, 1.922942, 1.4805148],
          [1.867559, 0.90604466, -0.86122566, 1.9100649, -0.26800337,
           0.8024564, 0.947252, -0.15501009, 0.61407936, 0.9222067],
          [0.37642553, -1.0994008, 0.2982382, 1.3263859, -0.69456786,
           -0.14963454, -0.43515354, 1.8492638, 0.67229474, 0.40746182],
          [-0.76991606, 0.5392492, -0.6743327, 0.03183056, -0.6358461,
           0.67643327, 0.57659084, -0.20829876, 0.3960067, -1.0930616],
          [-1.4912575, 0.4393917, 0.1666735, 0.63503146, 2.3831449,
           0.94447947, -0.91282225, 1.1170163, -1.3159074, -0.4615846],
          [-0.0682416, 1.7133427, -0.74475485, -0.82643855, -0.09845252,
           -0.6634783, 1.1266359, -1.0799315, -1.1474687, -0.43782005]]]

    h = [[[-0.49803245], [1.929532], [0.9494208], [0.08755124],
          [-1.2254355], [0.844363], [-1.0002153], [-1.5447711],
          [1.1880298], [0.3169426], [0.9208588], [0.31872764],
          [0.8568306], [-0.6510256], [-1.0342429], [0.6815945]]]

    w = [
        -0.6895, -0.3540, -2.2234, -1.1044, 1.5430, -0.0393, -0.1715, 2.1632, -0.2394, 0.6401,
        -0.8034, 0.0175, -0.6436, -1.6021, -0.7396, 0.2671, 0.5233, 0.8235, -0.3692, 0.6553,
        -0.4555, -1.3750, 0.6252, 0.0522, -1.2929, -1.1681, 0.7718, 1.3365, 1.0997, -1.6170,
        -0.7380,
        -0.0243,
        0.2799,
        0, 0, 0,
        0, 0, 0
    ]

    x = Tensor(np.array(x).astype(np.float32))
    h = Tensor(np.array(h).astype(np.float32))
    W = Tensor(np.array(w).astype(np.float32))
    y, h = gru(x, h, W)

    expect_y = [[[-0.9487], [0.2067], [0.8945], [0.0906],
                 [-1.2136], [0.7743], [-1.0001], [-1.1008],
                 [1.0662], [0.2592], [-0.8477], [-0.9014],
                 [0.9116], [0.1492], [-1.0342], [-0.5925]]]
    diff_y = y.asnumpy() - expect_y
    error_y = np.ones([1, batch_size, hidden_size]) * 1.0e-4
    assert np.all(diff_y < error_y)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_grucell_backward_shape():
    gru = GRUNetForwardBackward(input_size=10, hidden_size=12)
    x = Tensor(np.ones((3, 5, 10)).astype(np.float32))
    h = Tensor(np.ones((1, 5, 12)).astype(np.float32))
    w = Tensor(np.random.rand(864).astype(np.float32))
    dw_input, dw_hidden, db_input, db_hidden, dx, dh_prev = gru(x, h, w)
    expect_dw_input_shape = (10, 36)
    expect_dw_hidden_shape = (12, 36)
    expect_db_input_shape = (36,)
    expect_db_hidden_shape = (36,)
    expect_dx_shape = (3, 5, 10)
    expect_dh_prev_shape = (5, 12)
    assert dw_input.shape == expect_dw_input_shape
    assert dw_hidden.shape == expect_dw_hidden_shape
    assert db_input.shape == expect_db_input_shape
    assert db_hidden.shape == expect_db_hidden_shape
    assert dx.shape == expect_dx_shape
    assert dh_prev.shape == expect_dh_prev_shape


test_grucell_forward_shape()
test_grucell_forward()
test_grucell_backward_shape()
