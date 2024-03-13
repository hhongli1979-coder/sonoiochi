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

import re
import numpy as np

import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer
import mindspore.common.dtype as mstype
from mindspore import context
from mindspore.common.api import _cell_graph_executor
from mindspore.ops import operations as P


class LlamaRMSNorm(nn.Cell):
    def __init__(self):
        super().__init__()
        self.eps = 1e-6
        self.compute_type = mstype.float32
        self.weight = Parameter(initializer('ones', (512,), dtype=mstype.float32), parallel_optimizer=False)
        self.norm = P.RmsNorm(1e-6)
        self.rms_norm = self._rms_norm
        self.self_define = False

    def _rms_norm(self, x):
        original_type = x.dtype
        return self.norm(x, self.cast(self.weight, original_type))[0]

    def construct(self, x):
        """Forward of RMSNorm."""
        return self.rms_norm(x)



def test_auto_parallel_sapp_batch_parallel_operator():
    """
    Feature: test batch parallel operator's strategy in SAPP
    Description: auto parallel
    Expectation: compile success and strategy correct
    """

    context.set_auto_parallel_context(dataset_strategy="full_batch")
    context.set_auto_parallel_context(device_num=8, global_rank=0)
    context.set_auto_parallel_context(parallel_mode="auto_parallel", search_mode="recursive_programming")

    x = Tensor(np.ones([4096, 320]), dtype=ms.float32)
    net = LlamaRMSNorm()
    net.set_train()
    _cell_graph_executor.compile(net, x, phase='train')
    strategies = _cell_graph_executor._get_shard_strategy(net)
    for (k, v) in strategies.items():
        if re.search('RmsNorm-op0', k) is not None:
            assert v == [[8, 1], [1]]



