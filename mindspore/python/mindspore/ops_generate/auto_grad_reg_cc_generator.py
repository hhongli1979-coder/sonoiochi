# Copyright 2024 Huawei Technologies Co., Ltd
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

import os

import template

from template import Template
import gen_constants as K
from gen_utils import save_file
from base_generator import BaseGenerator


class AutoGradRegHeaderGenerator(BaseGenerator):
    def __init__(self):
        self.AUTO_GRAD_REG_H_TEMPLATE = template.AUTO_GRAD_REG_H_TEMPLATE
        self.op_type_enum_template = Template("k${class_name} = ${enum_val},\n")
        self.op_grad_func_template = Template("using ${class_name}GradFunc = void (*)(${grad_func_args})")

    def generate(self, work_path, op_protos):
        op_type_enum_list = []
        op_grad_func_list = []
        for index, op_proto in enumerate(op_protos):
            op_type_enum_list.append(self.op_type_enum_template.replace(class_name=op_proto.op_class.name,
                                                                        enum_val=index))
            op_grad_func_list.append(self.op_grad_func_template.replace(class_name=op_proto.op_class.name,
                                                                        grad_func_args=""))

        pyboost_func_h_str = self.AUTO_GRAD_REG_H_TEMPLATE.replace(op_enum=op_type_enum_list,
                                                                   op_grad_func=op_grad_func_list)
        save_path = os.path.join(work_path, K.MS_OPS_KERNEL_FUNCTIONS_AUTO_GEN_PATH)
        file_name = "auto_grad_reg.h"
        save_file(save_path, file_name, pyboost_func_h_str)


class AutoGradRegGenerator(BaseGenerator):
    def __init__(self):
        self.AUTO_GRAD_REG_CC_TEMPLATE = template.AUTO_GRAD_REG_CC_TEMPLATE

    def generate(self, work_path, op_protos):
        pyboost_func_h_str = self.AUTO_GRAD_REG_CC_TEMPLATE.replace()
        save_path = os.path.join(work_path, K.MS_OPS_KERNEL_FUNCTIONS_AUTO_GEN_PATH)
        file_name = "auto_grad_reg.cc"
        save_file(save_path, file_name, pyboost_func_h_str)
