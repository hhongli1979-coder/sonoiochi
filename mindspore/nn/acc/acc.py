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
"""acc norm"""
from easydict import EasyDict as edict

from .less_batch_normalization import *
from .grad_freeze import *
from .utils import OptimizerProcess
from mindspore.parallel._auto_parallel_context import auto_parallel_context


__all__ = ["AutoAcc"]


_acc_config_level = {
    "O0": {
        "less_bn": False,
        "grad_freeze": False},
    "O1": {
        "less_bn": True,
        "grad_freeze": True}}


class AutoAcc:
    def __init__(self, level='O0', **kwargs):
        if level not in _acc_config_level.keys():
            level = 'O0'
        acc_config = _acc_config_level[level]
        self._acc_config = edict(acc_config)

        self._param_groups_number = 10
        self._freeze_type = 1
        self._freeze_p = 0.5
        self._total_steps = -1
        if 'total_steps' in kwargs:
            self._total_steps = kwargs['total_steps']

        gradient_allreduce_split = os.getenv("SPLIT_POINT")
        if gradient_allreduce_split:
            gradient_allreduce_split = list(map(int, gradient_allreduce_split.split(',')))
            if not self._acc_config.less_bn and not self._acc_config.grad_freeze:
                auto_parallel_context().set_all_reduce_fusion_split_indices(gradient_allreduce_split)
        
    def network_auto_process_train(self, network, optimizer):
        if self._acc_config.less_bn:
            network = LessBN(network, fn_flag=self._fn_flag)

            optimizer_process = OptimizerProcess(optimizer)
            split_group = ParameterSplitGroup()
            group_params = split_group.assign_parameter_group(network.trainable_params())
            optimizer_process.origin_params = self._generate_group_params(group_params)
            if self._gc_flag:
                parameters = optimizer_process.add_grad_centralization()
            else:
                parameters = optimizer_process.origin_params
            optimizer = optimizer_process.generate_new_optimizer(parameters)

        if self._acc_config.grad_freeze:
            train_para_groups = split_parameters_groups(network, self._param_groups_number)
            for i in range(self._param_groups_number):
                train_para_groups[i] = self._generate_group_params(train_para_groups[i])

            train_strategy = generate_freeze_index_sequence(self._param_groups_number, self._freeze_type, self._freeze_p, self._total_steps)
            optimizer = FreezeOpt(optimizer, train_para_groups, train_strategy)
    
        return network, optimizer

    def network_auto_process_eval(self, network):
        if self._acc_config.less_bn:
            network = LessBN(network)
    
        return network

    def _generate_group_params(self, parameters):
        decayed_params = []
        no_decayed_params = []
        for param in parameters:
            if 'beta' not in param.name and 'gamma' not in param.name and 'bias' not in param.name:
                decayed_params.append(param)
            else:
                no_decayed_params.append(param)
        group_params = [{'params': decayed_params, 'weight_decay': 0.0001},
                        {'params': no_decayed_params},
                        {'order_params': parameters}]

        return group_params
        
    
