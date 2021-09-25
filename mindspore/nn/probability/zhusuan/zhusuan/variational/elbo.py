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
""" ELBO """

import mindspore.nn as nn

from mindspore.ops import operations as P


class ELBO(nn.Cell):
    """ ELBO class """
    def __init__(self, generator, variational):
        super().__init__()
        self.generator = generator
        self.variational = variational
        self.reduce_mean = P.ReduceMean(keep_dims=False)
        self.support_non_tensor_inputs = True

    def log_joint(self, nodes):
        log_joint_ = 0.
        for node in nodes.keys():
            _, logp = nodes[node]
            if logp is not None:
                log_joint_ += logp
        return log_joint_

    def construct(self, observed, reduce_mean=True):
        nodes_q, _ = self.variational(observed)

        g_observed = {}
        for v_name in nodes_q.keys():
            g_observed[v_name] = nodes_q[v_name][0]
        for x_name in observed.keys():
            g_observed[x_name] = observed[x_name]

        nodes_p, _ = self.generator(g_observed)

        logpxz = self.log_joint(nodes_p)
        logqz = self.log_joint(nodes_q)

        if logqz.shape and reduce_mean:
            elbo = self.reduce_mean(logpxz - logqz)
        else:
            elbo = logpxz - logqz

        return -elbo
