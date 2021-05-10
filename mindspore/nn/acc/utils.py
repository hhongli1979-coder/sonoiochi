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
"""utils"""
from mindspore.nn.optim import LARS
from mindspore import log as logger
from mindspore.common import Parameter


__all__ = ["OptimizerProcess"]


class OptimizerProcess:
    def __init__(self, opt):
        if isinstance(opt, LARS):
            self.is_lars = True
            self.opt_class = type(opt.opt)
            self.opt_init_args = opt.opt.init_args
            self.lars_init_args = opt.init_args
        else:
            self.is_lars = False
            self.opt_class = type(opt)
            self.opt_init_args = opt.init_args
        self.origin_params = opt.init_params
        
    def add_grad_centralization(self):
        parameters = self.origin_params
        if parameters is not None and not isinstance(parameters, list):
            parameters = list(parameters)
            
        if not parameters:
            raise ValueError("Optimizer got an empty parameter list.")
        
        if not isinstance(parameters[0], (dict, Parameter)):
            raise TypeError("Only a list of Parameter or dict can be supported.")
        
        if isinstance(parameters[0], Parameter):
            logger.warning("Only group parameters support gradient centralization.")
            return parameters
        
        change_dict = parameters[0]
        if 'order_params' in change_dict.keys():
            logger.warning("Only support normal parameters for gradient centralization.")
            return parameters
        
        change_dict['grad_centralization'] = True
        self.origin_params[0] = change_dict
        
        return self.origin_params

    def generate_new_optimizer(self, params):
        if not self.is_lars:
            opt = self.opt_class(params=params, **self.opt_init_args)
        else:
            opt = LARS(self.opt_class(params=params, **self.opt_init_args), **self.lars_init_args)

        return opt
        
        
    