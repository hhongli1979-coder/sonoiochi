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
"""Cell of auto parallel"""

from mindspore import context
from mindspore.nn.cell import Cell
from mindspore.parallel._dp_allreduce_fusion import _set_fusion_strategy_by_idx


class DataParallel(Cell):
    def __init__(self, net, all_reduce_fusion_config=None):
        super(DataParallel, self).__init__()
        self.net = net
        self._is_data_parallel = True
        if all_reduce_fusion_config is not None:
            self.set_all_reduce_fusion(all_reduce_fusion_config)

    def set_all_reduce_fusion(self, all_reduce_fusion_config):
        if isinstance(all_reduce_fusion_config, (list)):
            for index in all_reduce_fusion_config:
                if not isinstance(index, int) or isinstance(index, bool):
                    raise TypeError(
                        "The argument 'index' must be int or bool, but got the type : {} .".format(type(index)))
        else:
            raise TypeError("The argument 'all_reduce_fusion_config' must be list, but got the type : {} .".format(
                type(all_reduce_fusion_config)))

        if len(set(all_reduce_fusion_config)) != len(all_reduce_fusion_config):
            raise ValueError("The all_reduce_fusion_config has duplicate elements")

        if sorted(all_reduce_fusion_config) != all_reduce_fusion_config:
            raise ValueError("The elements in argument 'all_reduce_fusion_config' must be sorted in ascending order")

        if context.get_context("device_target") == "Ascend" and context.get_context("enable_ge"):
            _set_fusion_strategy_by_idx(all_reduce_fusion_config)

    def construct(self, input):

        return self.net(input)
