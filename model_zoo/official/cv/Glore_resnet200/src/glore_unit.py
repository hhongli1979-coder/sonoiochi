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
import mindspore.nn as nn
import mindspore.ops as ops


class GCN(nn.Cell):
    """
     Graph convolution unit (single layer)
    """

    def __init__(self, num_state, num_mode, bias=False):
        super(GCN, self).__init__()
        self.conv1 = nn.Conv1d(num_mode, num_mode, kernel_size=1)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(num_state, num_state, kernel_size=1, has_bias=bias)
        self.transpose = ops.Transpose()

    def construct(self, x):
        # (n, num_state, num_node) -> (n, num_node, num_state)
        #                          -> (n, num_state, num_node)
        out = self.transpose(self.conv1(self.transpose(x, (0, 2, 1))), (0, 2, 1))
        out = out + x
        out = self.conv2(self.relu(out))
        return out


class GloreUnit(nn.Cell):
    """
    Graph-based Global Reasoning Unit
    Parameter:
        'normalize' is not necessary if the input size is fixed
    Args:
        num_in: Input channel
        num_mid:
    """

    def __init__(self, num_in, num_mid,
                 ConvNd=nn.Conv2d,
                 BatchNormNd=nn.BatchNorm2d,
                 normalize=False):
        super(GloreUnit, self).__init__()
        self.normalize = normalize
        self.num_s = int(2 * num_mid)
        self.num_n = int(1 * num_mid)
        # reduce dim
        self.conv_state = ConvNd(num_in, self.num_s, kernel_size=1)
        # projection map
        self.conv_proj = ConvNd(num_in, self.num_n, kernel_size=1)
        self.gcn = GCN(num_state=self.num_s, num_mode=self.num_n)
        self.conv_extend = ConvNd(self.num_s, num_in, kernel_size=1, has_bias=False)
        self.bn = BatchNormNd(num_in, eps=1e-4)
        self.reshape = ops.Reshape()
        self.matmul = ops.BatchMatMul()
        self.transpose = ops.Transpose()

    def construct(self, x):
        n = x.shape[0]

        # (n, num_in, h, w) --> (n, num_state, h, w)
        #                   --> (n, num_state, h*w)
        x_state_reshaped = self.reshape(self.conv_state(x), (n, self.num_s, -1))

        # (n, num_in, h, w) --> (n, num_node, h, w)
        #                   --> (n, num_node, h*w)
        x_proj_reshaped = self.reshape(self.conv_proj(x), (n, self.num_n, -1))

        # (n, num_in, h, w) --> (n, num_node, h, w)
        #                   --> (n, num_node, h*w)
        x_rproj_reshaped = x_proj_reshaped

        # projection: coordinate space -> interaction space
        # (n, num_state, h*w) x (n, num_node, h*w)T --> (n, num_state, num_node)

        x_n_state = self.matmul(x_state_reshaped, self.transpose(x_proj_reshaped, (0, 2, 1)))
        if self.normalize:
            x_n_state = x_n_state * (1. / x_state_reshaped.shape[2])

        # reasoning: (n, num_state, num_node) -> (n, num_state, num_node)
        x_n_rel = self.gcn(x_n_state)

        # reverse projection: interaction space -> coordinate space
        # (n, num_state, num_node) x (n, num_node, h*w) --> (n, num_state, h*w)
        x_state_reshaped = self.matmul(x_n_rel, x_rproj_reshaped)

        # (n, num_state, h*w) --> (n, num_state, h, w)
        x_state = self.reshape(x_state_reshaped, (n, self.num_s, x.shape[2], x.shape[3]))

        # (n, num_state, h, w) -> (n, num_in, h, w)
        out = x + self.bn(self.conv_extend(x_state))
        return out
