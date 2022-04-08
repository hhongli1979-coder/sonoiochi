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
""" NICE """

import math
import mindspore
from mindspore import nn
import mindspore.numpy as np
from mindspore.ops import operations as P
from mindspore.common.initializer import initializer, Zero
from mindspore.nn.probability.distribution import Logistic
from utils import FlowBayesNet, TransformedDistributionProb, TransformedDistributionSample


class ONCENICE(nn.probability.bijector.Bijector):
    """ the structure of NICE """
    def __init__(self, name, n_dim, n_mask, in_out_dim, mid_dim, hidden):
        print(name)
        super().__init__(name=name, param={})

        self.log_scale = mindspore.Parameter(default_input=initializer(Zero(), [1, in_out_dim]),
                            name="log_scale")
        # construct the mask
        masks = []
        mask = np.arange(n_dim, dtype='float32') % 2
        for _ in range(n_mask):
            masks.append(mask)
            mask = 1. - mask
        self.mask = masks

        # construct the additive coupling layer
        stdv = 1. / math.sqrt(mid_dim)
        stdv2 = 1. / math.sqrt(in_out_dim)

        self.nn_1 = []
        self.nn_1 += [mindspore.nn.Dense(in_out_dim, mid_dim, weight_init=mindspore.common.initializer.Uniform(stdv),
                                         bias_init=mindspore.common.initializer.Uniform(stdv)),
                      mindspore.nn.ReLU()]
        for _ in range(hidden - 1):
            self.nn_1 += [mindspore.nn.Dense(mid_dim, mid_dim, weight_init=mindspore.common.initializer.Uniform(stdv),
                                             bias_init=mindspore.common.initializer.Uniform(stdv)),
                          mindspore.nn.ReLU()]
        self.nn_1.append(mindspore.nn.Dense(mid_dim, in_out_dim,
                                            weight_init=mindspore.common.initializer.Uniform(stdv2),
                                            bias_init=mindspore.common.initializer.Uniform(stdv2)))
        self.nn_1 = mindspore.nn.SequentialCell(*self.nn_1)

        self.nn_2 = []
        self.nn_2 += [mindspore.nn.Dense(in_out_dim, mid_dim, weight_init=mindspore.common.initializer.Uniform(stdv),
                                         bias_init=mindspore.common.initializer.Uniform(stdv)),
                      mindspore.nn.ReLU()]
        for _ in range(hidden - 1):
            self.nn_2 += [mindspore.nn.Dense(mid_dim, mid_dim, weight_init=mindspore.common.initializer.Uniform(stdv),
                                             bias_init=mindspore.common.initializer.Uniform(stdv)),
                          mindspore.nn.ReLU()]
        self.nn_2.append(mindspore.nn.Dense(mid_dim, in_out_dim,
                                            weight_init=mindspore.common.initializer.Uniform(stdv2),
                                            bias_init=mindspore.common.initializer.Uniform(stdv2)))
        self.nn_2 = mindspore.nn.SequentialCell(*self.nn_2)

        self.nn_3 = []
        self.nn_3 += [mindspore.nn.Dense(in_out_dim, mid_dim, weight_init=mindspore.common.initializer.Uniform(stdv),
                                         bias_init=mindspore.common.initializer.Uniform(stdv)),
                      mindspore.nn.ReLU()]
        for _ in range(hidden - 1):
            self.nn_3 += [mindspore.nn.Dense(mid_dim, mid_dim, weight_init=mindspore.common.initializer.Uniform(stdv),
                                             bias_init=mindspore.common.initializer.Uniform(stdv)),
                          mindspore.nn.ReLU()]
        self.nn_3.append(mindspore.nn.Dense(mid_dim, in_out_dim,weight_init=mindspore.common.initializer.Uniform(stdv2)
                                            ,bias_init=mindspore.common.initializer.Uniform(stdv2)))
        self.nn_3 = mindspore.nn.SequentialCell(*self.nn_3)

        self.nn_4 = []
        self.nn_4 += [mindspore.nn.Dense(in_out_dim, mid_dim, weight_init=mindspore.common.initializer.Uniform(stdv),
                                         bias_init=mindspore.common.initializer.Uniform(stdv)),
                      mindspore.nn.ReLU()]
        for _ in range(hidden - 1):
            self.nn_4 += [mindspore.nn.Dense(mid_dim, mid_dim, weight_init=mindspore.common.initializer.Uniform(stdv),
                                             bias_init=mindspore.common.initializer.Uniform(stdv)),
                          mindspore.nn.ReLU()]
        self.nn_4.append(mindspore.nn.Dense(mid_dim, in_out_dim,weight_init=mindspore.common.initializer.Uniform(stdv2)
                                            ,bias_init=mindspore.common.initializer.Uniform(stdv2)))
        self.nn_4 = mindspore.nn.SequentialCell(*self.nn_4)

    def clip_small(self, x):
        """ clip the small value around zero """
        x_pos = np.clip(x, 0, 1e5)
        x_neg = np.clip(x, -1e5, 0)
        x_pos = np.clip(x_pos, 1e-6, 1e5)
        x_neg = np.clip(x_neg, -1e5, -1e-6)
        x = x_pos + x_neg
        return x

    def inverse(self, x, *args, **kwargs):
        """ the forward flow """
        _, _ = args, kwargs
        x1, x2 = self.mask[0] * x, (1. - self.mask[0]) * x
        shift = self.nn_1(x1)
        y1, y2 = x1, x2 + shift * (1. - self.mask[0])
        x = y1 + y2

        x1, x2 = self.mask[1] * x, (1. - self.mask[1]) * x
        shift = self.nn_2(x1)
        y1, y2 = x1, x2 + shift * (1. - self.mask[1])
        x = y1 + y2

        x1, x2 = self.mask[2] * x, (1. - self.mask[2]) * x
        shift = self.nn_3(x1)
        y1, y2 = x1, x2 + shift * (1. - self.mask[2])
        x = y1 + y2

        x1, x2 = self.mask[3] * x, (1. - self.mask[3]) * x
        shift = self.nn_4(x1)
        y1, y2 = x1, x2 + shift * (1. - self.mask[3])
        x = y1 + y2

        x *= np.exp(self.log_scale)
        x = self.clip_small(x)

        return x

    def inverse_log_jacobian(self, value, *args, **kwargs):

        """ jacobian of the forward flow """
        _, _, _ = value, args, kwargs
        ans = self.clip_small(self.log_scale)
        return ans

    def forward(self, x, *args, **kwargs):
        """ the backward flow """
        _, _ = args, kwargs
        x *= np.exp(-self.log_scale)
        y1, y2 = self.mask[3] * x, (1. - self.mask[3]) * x
        shift = self.nn_4(y1)
        x1, x2 = y1, y2 - shift * (1. - self.mask[3])
        x = x1 + x2

        y1, y2 = self.mask[2] * x, (1. - self.mask[2]) * x
        shift = self.nn_3(y1)
        x1, x2 = y1, y2 - shift * (1. - self.mask[2])
        x = x1 + x2

        y1, y2 = self.mask[1] * x, (1. - self.mask[1]) * x
        shift = self.nn_2(y1)
        x1, x2 = y1, y2 - shift * (1. - self.mask[1])
        x = x1 + x2

        y1, y2 = self.mask[0] * x, (1. - self.mask[0]) * x
        shift = self.nn_1(y1)
        x1, x2 = y1, y2 - shift * (1. - self.mask[0])
        x = x1 + x2

        return x

    def forward_log_jacobian(self, value, *args, **kwargs):
        """ jacobian of the backward flow """
        _, _, _ = value, args, kwargs
        ans = self.clip_small(self.log_scale)
        return ans


class NICE(FlowBayesNet):
    """ the NICE network """
    def __init__(self, num_coupling, in_out_dim, mid_dim, hidden):
        super().__init__()
        self.in_out_dim = in_out_dim
        self.flow = ONCENICE(name="NICE", n_dim=in_out_dim, n_mask=num_coupling, in_out_dim=in_out_dim,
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
    """ NICE used in training """
    def __init__(self, net):
        super().__init__()
        self.reshape_op = P.Reshape()
        self.net = net

    def construct(self, x):
        x = self.reshape_op(x, (32, 32 * 32))
        result = self.net({'x': x})
        return result
