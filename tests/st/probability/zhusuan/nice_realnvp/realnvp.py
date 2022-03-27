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
""" RealNVP """

import math
import mindspore
from mindspore import nn
import mindspore.numpy as np
from mindspore.ops import operations as P
from mindspore.common.initializer import initializer, Zero
from mindspore.nn.probability.distribution import Logistic
from utils import FlowBayesNet, TransformedDistributionProb, TransformedDistributionSample


class ONCEREALNVP(mindspore.nn.probability.bijector.Bijector):
    """ the structure of RealNVP """
    def __init__(self, name, n_dim, n_mask, in_out_dim, mid_dim, hidden):
        print(name)
        super().__init__(name=name, param={})

        # construct the mask
        masks = []
        mask = np.arange(n_dim, dtype='float32') % 2
        for _ in range(n_mask):
            masks.append(mask)
            mask = 1. - mask
        self.mask = masks

        self.log_scale = mindspore.Parameter(default_input=initializer(Zero(), [1, in_out_dim]),
                            name="log_scale")
        # construct the affine coupling layer
        stdv = 1. / math.sqrt(mid_dim)
        stdv2 = 1. / math.sqrt(in_out_dim)

        self.nn_1_s = []
        self.nn_1_s += [mindspore.nn.Dense(in_out_dim, mid_dim, weight_init=mindspore.common.initializer.Zero(),
                                           bias_init=mindspore.common.initializer.Zero()),
                        mindspore.nn.ReLU()]
        for _ in range(hidden - 1):
            self.nn_1_s += [mindspore.nn.Dense(mid_dim, mid_dim, weight_init=mindspore.common.initializer.Zero(),
                                               bias_init=mindspore.common.initializer.Zero()),
                            mindspore.nn.ReLU()]
        self.nn_1_s.append(mindspore.nn.Dense(mid_dim, in_out_dim,
                                              weight_init=mindspore.common.initializer.Zero(),
                                              bias_init=mindspore.common.initializer.Zero()))
        self.nn_1_s = mindspore.nn.SequentialCell(*self.nn_1_s)

        self.nn_2_s = []
        self.nn_2_s += [mindspore.nn.Dense(in_out_dim, mid_dim, weight_init=mindspore.common.initializer.Zero(),
                                           bias_init=mindspore.common.initializer.Zero()),
                        mindspore.nn.ReLU()]
        for _ in range(hidden - 1):
            self.nn_2_s += [mindspore.nn.Dense(mid_dim, mid_dim, weight_init=mindspore.common.initializer.Zero(),
                                               bias_init=mindspore.common.initializer.Zero()),
                            mindspore.nn.ReLU()]
        self.nn_2_s.append(mindspore.nn.Dense(mid_dim, in_out_dim,
                                              weight_init=mindspore.common.initializer.Zero(),
                                              bias_init=mindspore.common.initializer.Zero()))
        self.nn_2_s = mindspore.nn.SequentialCell(*self.nn_2_s)

        self.nn_3_s = []
        self.nn_3_s += [mindspore.nn.Dense(in_out_dim, mid_dim, weight_init=mindspore.common.initializer.Zero(),
                                           bias_init=mindspore.common.initializer.Zero()),
                        mindspore.nn.ReLU()]
        for _ in range(hidden - 1):
            self.nn_3_s += [mindspore.nn.Dense(mid_dim, mid_dim, weight_init=mindspore.common.initializer.Zero(),
                                               bias_init=mindspore.common.initializer.Zero()),
                            mindspore.nn.ReLU()]
        self.nn_3_s.append(
            mindspore.nn.Dense(mid_dim, in_out_dim, weight_init=mindspore.common.initializer.Zero(),
                               bias_init=mindspore.common.initializer.Zero()))
        self.nn_3_s = mindspore.nn.SequentialCell(*self.nn_3_s)

        self.nn_4_s = []
        self.nn_4_s += [mindspore.nn.Dense(in_out_dim, mid_dim, weight_init=mindspore.common.initializer.Zero(),
                                           bias_init=mindspore.common.initializer.Zero()),
                        mindspore.nn.ReLU()]
        for _ in range(hidden - 1):
            self.nn_4_s += [mindspore.nn.Dense(mid_dim, mid_dim, weight_init=mindspore.common.initializer.Zero(),
                                               bias_init=mindspore.common.initializer.Zero()),
                            mindspore.nn.ReLU()]
        self.nn_4_s.append(
            mindspore.nn.Dense(mid_dim, in_out_dim, weight_init=mindspore.common.initializer.Zero(),
                               bias_init=mindspore.common.initializer.Zero()))
        self.nn_4_s = mindspore.nn.SequentialCell(*self.nn_4_s)

        self.nn_5_s = []
        self.nn_5_s += [mindspore.nn.Dense(in_out_dim, mid_dim, weight_init=mindspore.common.initializer.Zero(),
                                           bias_init=mindspore.common.initializer.Zero()),
                        mindspore.nn.ReLU()]
        for _ in range(hidden - 1):
            self.nn_5_s += [mindspore.nn.Dense(mid_dim, mid_dim, weight_init=mindspore.common.initializer.Zero(),
                                               bias_init=mindspore.common.initializer.Zero()),
                            mindspore.nn.ReLU()]
        self.nn_5_s.append(
            mindspore.nn.Dense(mid_dim, in_out_dim, weight_init=mindspore.common.initializer.Zero(),
                               bias_init=mindspore.common.initializer.Zero()))
        self.nn_5_s = mindspore.nn.SequentialCell(*self.nn_5_s)

        self.nn_6_s = []
        self.nn_6_s += [mindspore.nn.Dense(in_out_dim, mid_dim, weight_init=mindspore.common.initializer.Zero(),
                                           bias_init=mindspore.common.initializer.Zero()),
                        mindspore.nn.ReLU()]
        for _ in range(hidden - 1):
            self.nn_6_s += [mindspore.nn.Dense(mid_dim, mid_dim, weight_init=mindspore.common.initializer.Zero(),
                                               bias_init=mindspore.common.initializer.Zero()),
                            mindspore.nn.ReLU()]
        self.nn_6_s.append(
            mindspore.nn.Dense(mid_dim, in_out_dim, weight_init=mindspore.common.initializer.Zero(),
                               bias_init=mindspore.common.initializer.Zero()))
        self.nn_6_s = mindspore.nn.SequentialCell(*self.nn_6_s)

        self.nn_1_t = []
        self.nn_1_t += [mindspore.nn.Dense(in_out_dim, mid_dim, weight_init=mindspore.common.initializer.Uniform(stdv),
                                           bias_init=mindspore.common.initializer.Uniform(stdv)),
                        mindspore.nn.ReLU()]
        for _ in range(hidden - 1):
            self.nn_1_t += [mindspore.nn.Dense(mid_dim, mid_dim, weight_init=mindspore.common.initializer.Uniform(stdv),
                                               bias_init=mindspore.common.initializer.Uniform(stdv)),
                            mindspore.nn.ReLU()]
        self.nn_1_t.append(mindspore.nn.Dense(mid_dim, in_out_dim,
                                              weight_init=mindspore.common.initializer.Uniform(stdv2),
                                              bias_init=mindspore.common.initializer.Uniform(stdv2)))
        self.nn_1_t = mindspore.nn.SequentialCell(*self.nn_1_t)

        self.nn_2_t = []
        self.nn_2_t += [mindspore.nn.Dense(in_out_dim, mid_dim, weight_init=mindspore.common.initializer.Uniform(stdv),
                                           bias_init=mindspore.common.initializer.Uniform(stdv)),
                        mindspore.nn.ReLU()]
        for _ in range(hidden - 1):
            self.nn_2_t += [mindspore.nn.Dense(mid_dim, mid_dim, weight_init=mindspore.common.initializer.Uniform(stdv),
                                               bias_init=mindspore.common.initializer.Uniform(stdv)),
                            mindspore.nn.ReLU()]
        self.nn_2_t.append(mindspore.nn.Dense(mid_dim, in_out_dim,
                                              weight_init=mindspore.common.initializer.Uniform(stdv2),
                                              bias_init=mindspore.common.initializer.Uniform(stdv2)))
        self.nn_2_t = mindspore.nn.SequentialCell(*self.nn_2_t)

        self.nn_3_t = []
        self.nn_3_t += [mindspore.nn.Dense(in_out_dim, mid_dim, weight_init=mindspore.common.initializer.Uniform(stdv),
                                           bias_init=mindspore.common.initializer.Uniform(stdv)),
                        mindspore.nn.ReLU()]
        for _ in range(hidden - 1):
            self.nn_3_t += [mindspore.nn.Dense(mid_dim, mid_dim, weight_init=mindspore.common.initializer.Uniform(stdv),
                                               bias_init=mindspore.common.initializer.Uniform(stdv)),
                            mindspore.nn.ReLU()]
        self.nn_3_t.append(
            mindspore.nn.Dense(mid_dim, in_out_dim, weight_init=mindspore.common.initializer.Uniform(stdv2),
                               bias_init=mindspore.common.initializer.Uniform(stdv2)))
        self.nn_3_t = mindspore.nn.SequentialCell(*self.nn_3_t)

        self.nn_4_t = []
        self.nn_4_t += [mindspore.nn.Dense(in_out_dim, mid_dim, weight_init=mindspore.common.initializer.Uniform(stdv),
                                           bias_init=mindspore.common.initializer.Uniform(stdv)),
                        mindspore.nn.ReLU()]
        for _ in range(hidden - 1):
            self.nn_4_t += [mindspore.nn.Dense(mid_dim, mid_dim, weight_init=mindspore.common.initializer.Uniform(stdv),
                                               bias_init=mindspore.common.initializer.Uniform(stdv)),
                            mindspore.nn.ReLU()]
        self.nn_4_t.append(
            mindspore.nn.Dense(mid_dim, in_out_dim, weight_init=mindspore.common.initializer.Uniform(stdv2),
                               bias_init=mindspore.common.initializer.Uniform(stdv2)))
        self.nn_4_t = mindspore.nn.SequentialCell(*self.nn_4_t)

        self.nn_5_t = []
        self.nn_5_t += [mindspore.nn.Dense(in_out_dim, mid_dim, weight_init=mindspore.common.initializer.Uniform(stdv),
                                           bias_init=mindspore.common.initializer.Uniform(stdv)),
                        mindspore.nn.ReLU()]
        for _ in range(hidden - 1):
            self.nn_5_t += [mindspore.nn.Dense(mid_dim, mid_dim, weight_init=mindspore.common.initializer.Uniform(stdv),
                                               bias_init=mindspore.common.initializer.Uniform(stdv)),
                            mindspore.nn.ReLU()]
        self.nn_5_t.append(
            mindspore.nn.Dense(mid_dim, in_out_dim, weight_init=mindspore.common.initializer.Uniform(stdv2),
                               bias_init=mindspore.common.initializer.Uniform(stdv2)))
        self.nn_5_t = mindspore.nn.SequentialCell(*self.nn_5_t)

        self.nn_6_t = []
        self.nn_6_t += [mindspore.nn.Dense(in_out_dim, mid_dim, weight_init=mindspore.common.initializer.Uniform(stdv),
                                           bias_init=mindspore.common.initializer.Uniform(stdv)),
                        mindspore.nn.ReLU()]
        for _ in range(hidden - 1):
            self.nn_6_t += [mindspore.nn.Dense(mid_dim, mid_dim, weight_init=mindspore.common.initializer.Uniform(stdv),
                                               bias_init=mindspore.common.initializer.Uniform(stdv)),
                            mindspore.nn.ReLU()]
        self.nn_6_t.append(
            mindspore.nn.Dense(mid_dim, in_out_dim, weight_init=mindspore.common.initializer.Uniform(stdv2),
                               bias_init=mindspore.common.initializer.Uniform(stdv2)))
        self.nn_6_t = mindspore.nn.SequentialCell(*self.nn_6_t)

    def inverse(self, x, *args, **kwargs):
        """ the forward flow """
        _, _ = args, kwargs
        x1, x2 = self.mask[0] * x, (1. - self.mask[0]) * x
        s = self.nn_1_s(x1)
        t = self.nn_1_t(x1)
        y1, y2 = x1, (t + x2 * np.exp(s)) * (1. - self.mask[0])
        x = y1 + y2

        x1, x2 = self.mask[1] * x, (1. - self.mask[1]) * x
        s = self.nn_2_s(x1)
        t = self.nn_2_t(x1)
        y1, y2 = x1, (t + x2 * np.exp(s)) * (1. - self.mask[1])
        x = y1 + y2

        x1, x2 = self.mask[2] * x, (1. - self.mask[2]) * x
        s = self.nn_3_s(x1)
        t = self.nn_3_t(x1)
        y1, y2 = x1, (t + x2 * np.exp(s)) * (1. - self.mask[2])
        x = y1 + y2

        x1, x2 = self.mask[3] * x, (1. - self.mask[3]) * x
        s = self.nn_4_s(x1)
        t = self.nn_4_t(x1)
        y1, y2 = x1, (t + x2 * np.exp(s)) * (1. - self.mask[3])
        x = y1 + y2

        x1, x2 = self.mask[4] * x, (1. - self.mask[4]) * x
        s = self.nn_5_s(x1)
        t = self.nn_5_t(x1)
        y1, y2 = x1, (t + x2 * np.exp(s)) * (1. - self.mask[4])
        x = y1 + y2

        x1, x2 = self.mask[5] * x, (1. - self.mask[5]) * x
        s = self.nn_6_s(x1)
        t = self.nn_6_t(x1)
        y1, y2 = x1, (t + x2 * np.exp(s)) * (1. - self.mask[5])
        x = y1 + y2

        x *= np.exp(self.log_scale)

        return x

    def inverse_log_jacobian(self, x, *args, **kwargs):
        """ jacobian of the forward flow """
        _, _ = args, kwargs
        x1, x2 = self.mask[0] * x, (1. - self.mask[0]) * x
        s = self.nn_1_s(x1)
        t = self.nn_1_t(x1)
        y1, y2 = x1, (t + x2 * np.exp(s)) * (1. - self.mask[0])
        x = y1 + y2

        s_sum = s

        x1, x2 = self.mask[1] * x, (1. - self.mask[1]) * x
        s = self.nn_2_s(x1)
        t = self.nn_2_t(x1)
        y1, y2 = x1, (t + x2 * np.exp(s)) * (1. - self.mask[1])
        x = y1 + y2
        s_sum += s

        x1, x2 = self.mask[2] * x, (1. - self.mask[2]) * x
        s = self.nn_3_s(x1)
        t = self.nn_3_t(x1)
        y1, y2 = x1, (t + x2 * np.exp(s)) * (1. - self.mask[2])
        x = y1 + y2
        s_sum += s

        x1, x2 = self.mask[3] * x, (1. - self.mask[3]) * x
        s = self.nn_4_s(x1)
        t = self.nn_4_t(x1)
        y1, y2 = x1, (t + x2 * np.exp(s)) * (1. - self.mask[3])
        x = y1 + y2
        s_sum += s

        x1, x2 = self.mask[4] * x, (1. - self.mask[4]) * x
        s = self.nn_5_s(x1)
        t = self.nn_5_t(x1)
        y1, y2 = x1, (t + x2 * np.exp(s)) * (1. - self.mask[4])
        x = y1 + y2
        s_sum += s

        x1, x2 = self.mask[5] * x, (1. - self.mask[5]) * x
        s = self.nn_6_s(x1)
        t = self.nn_6_t(x1)
        y1, y2 = x1, (t + x2 * np.exp(s)) * (1. - self.mask[5])
        x = y1 + y2
        s_sum += s

        return s_sum + self.log_scale

    def forward(self, x, *args, **kwargs):
        """ the backward flow """
        _, _ = args, kwargs
        x *= np.exp(-self.log_scale)

        x1, x2 = self.mask[5] * x, (1. - self.mask[5]) * x
        s = self.nn_6_s(x1)
        t = self.nn_6_t(x1)
        y1, y2 = x1, (x2 - t) * np.exp(-s) * (1. - self.mask[5])
        x = y1 + y2
        s_sum = s

        x1, x2 = self.mask[4] * x, (1. - self.mask[4]) * x
        s = self.nn_5_s(x1)
        t = self.nn_5_t(x1)
        y1, y2 = x1, (x2 - t) * np.exp(-s) * (1. - self.mask[4])
        x = y1 + y2
        s_sum += s

        x1, x2 = self.mask[3] * x, (1. - self.mask[3]) * x
        s = self.nn_4_s(x1)
        t = self.nn_4_t(x1)
        y1, y2 = x1, (x2 - t) * np.exp(-s) * (1. - self.mask[3])
        x = y1 + y2
        s_sum += s

        x1, x2 = self.mask[2] * x, (1. - self.mask[2]) * x
        s = self.nn_3_s(x1)
        t = self.nn_3_t(x1)
        y1, y2 = x1, (x2 - t) * np.exp(-s) * (1. - self.mask[2])
        x = y1 + y2
        s_sum += s

        x1, x2 = self.mask[1] * x, (1. - self.mask[1]) * x
        s = self.nn_2_s(x1)
        t = self.nn_2_t(x1)
        y1, y2 = x1, (x2 - t) * np.exp(-s) * (1. - self.mask[1])
        x = y1 + y2
        s_sum += s

        x1, x2 = self.mask[0] * x, (1. - self.mask[0]) * x
        s = self.nn_1_s(x1)
        t = self.nn_1_t(x1)
        y1, y2 = x1, (x2 - t) * np.exp(-s) * (1. - self.mask[0])
        x = y1 + y2
        s_sum += s

        return x

    def forward_log_jacobian(self, x, *args, **kwargs):
        """ jacobian of the backward flow """
        _, _ = args, kwargs
        x1, x2 = self.mask[5] * x, (1. - self.mask[5]) * x
        s = self.nn_6_s(x1)
        t = self.nn_6_t(x1)
        y1, y2 = x1, (x2 - t) * np.exp(-s) * (1. - self.mask[5])
        x = y1 + y2
        s_sum = s

        x1, x2 = self.mask[4] * x, (1. - self.mask[4]) * x
        s = self.nn_5_s(x1)
        t = self.nn_5_t(x1)
        y1, y2 = x1, (x2 - t) * np.exp(-s) * (1. - self.mask[4])
        x = y1 + y2
        s_sum += s

        x1, x2 = self.mask[3] * x, (1. - self.mask[3]) * x
        s = self.nn_4_s(x1)
        t = self.nn_4_t(x1)
        y1, y2 = x1, (x2 - t) * np.exp(-s) * (1. - self.mask[3])
        x = y1 + y2
        s_sum += s

        x1, x2 = self.mask[2] * x, (1. - self.mask[2]) * x
        s = self.nn_3_s(x1)
        t = self.nn_3_t(x1)
        y1, y2 = x1, (x2 - t) * np.exp(-s) * (1. - self.mask[2])
        x = y1 + y2
        s_sum += s

        x1, x2 = self.mask[1] * x, (1. - self.mask[1]) * x
        s = self.nn_2_s(x1)
        t = self.nn_2_t(x1)
        y1, y2 = x1, (x2 - t) * np.exp(-s) * (1. - self.mask[1])
        x = y1 + y2
        s_sum += s

        x1, x2 = self.mask[0] * x, (1. - self.mask[0]) * x
        s = self.nn_1_s(x1)
        t = self.nn_1_t(x1)
        y1, y2 = x1, (x2 - t) * np.exp(-s) * (1. - self.mask[0])
        x = y1 + y2
        s_sum += s

        return s_sum + self.log_scale

class RealNVP(FlowBayesNet):
    """ the RealNVP network """
    def __init__(self, num_coupling, in_out_dim, mid_dim, hidden):
        super().__init__()
        self.in_out_dim = in_out_dim
        self.flow = ONCEREALNVP(name="RealNVP", n_dim=in_out_dim, n_mask=num_coupling, in_out_dim=in_out_dim,
                                       mid_dim=mid_dim,
                                       hidden=hidden)
        self.prior_x_dist = Logistic(loc=0., scale=1.)
        self.transformed_latent_sample = TransformedDistributionSample(self.flow, self.prior_x_dist)
        self.transformed_latent_prob = TransformedDistributionProb(self.flow, self.prior_x_dist)

    def construct(self, observed):
        nodes = {}

        nodes, _ = self.Transformed(name='x', transformed_latent_sample=self.transformed_latent_sample,
                                    transformed_latent_prob=self.transformed_latent_prob, sample_num=0,
                                    observed=observed, nodes=nodes)

        (_, logprob) = nodes['x']

        return -logprob.mean()

    def sample(self, num):
        nodes, _ = self.Transformed(name='x', transformed_latent_sample=self.transformed_latent_sample,
                                    transformed_latent_prob=self.transformed_latent_prob, sample_num=num,
                                    observed={}, nodes={})

        (y, _) = nodes['x']

        return y

class Model(nn.Cell):
    """ RealNVP used in training """
    def __init__(self, net):
        super().__init__()
        self.reshape_op = P.Reshape()
        self.net = net

    def construct(self, x):
        x = self.reshape_op(x, (32, 32 * 32))
        result = self.net({'x': x})
        return result
