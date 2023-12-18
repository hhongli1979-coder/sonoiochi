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
"""CAME"""
from __future__ import absolute_import

from mindspore.ops.operations import _inner_ops as P
from mindspore.experimental.optim.optimizer import Optimizer


class Came(Optimizer):
    r"""
    Implements CAME algorithm.

    .. math::
        \begin{aligned}
        \end{aligned}

    .. warning::
        This is an experimental optimizer API that is subject to change.
        This module must be used with lr scheduler module in `LRScheduler Class
        <https://www.mindspore.cn/docs/en/master/api_python/mindspore.nn.html#learningrateschedule-class>`_ .

    Args:

    Inputs:

    Raises:

    Supported Platforms:
        ``Ascend``

    Examples:

    """
    def __init__(self, params, lr, betas, eps, weight_decay, clip_threshold, use_first_moment=False, sum_r=None, global_shape=None):
        '''check args value and shape'''

        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay
            clip_threshold=clip_threshold,
            use_first_moment=use_first_moment,
            sum_r=sum_r,
            global_shape=global_shape
        )
        super(Came, self).__init__(params, defaults)

        self.op_applycamepart1 = P.ApplyCamePart1()
        self.op_applycamepart2 = P.ApplyCamePart2()
        self.op_applycamepart3 = P.ApplyCamePart3()
        self.op_applycamepart4 = P.ApplyCamePart4()


        def construct(self, gradients, r, c):
            for group_id, group in enumerate(self.param_groups):
                start_id = self.group_start_id[group_id]
                end_id = self.group_start_id[group_id + 1]
                lr = self.lrs[group_id]
                beta1, beta2, beta3 = group.get("betas")
                eps = group.get("eps")
                weight_decay = group.get("weight_decay")
                clip_threshold = group.get("clip_threshold")
                use_first_moment = group.get("use_first_moment")
                sum_r = group.get("sum_r")
                global_shape = group.get("global_shape")

                params = self.parameters[start_id: end_id]

                sum_grad_r, sum_grad_c, sum_grad_rc = self.op_applycamepart1(gradients, eps)
                r, c, u, sum_square_u = self.op_applycamepart2(gradients, sum_grad_r, sum_grad_c, sum_grad_rc, r, c, beta2, sum_r, global_shape)
                m, sum_u_r, sum_u_c, sum_u_rc = self.op_applycamepart3(u, m, eps, beta1, clip_threshold, sum_square_u, global_shape, use_first_moment)
                params, r, c = self.op_applycamepart4(params, m, r, c, weight_decay, lr, beta3, sum_r, sum_u_r, sum_u_c, sum_u_rc, global_shape)
            return True
