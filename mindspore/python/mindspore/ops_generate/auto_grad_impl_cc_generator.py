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


class AutoGradImplGenerator(BaseGenerator):
    def __init__(self):
        self.AUTO_GRAD_IMPL_CC_TEMPLATE = template.AUTO_GRAD_IMPL_CC_TEMPLATE
        self.auto_grad_reg_template = Template(
            "MS_AUTO_GRAD_REG(kernel::pyboost::OpType::k${class_name}, DoGrad${class_name});")

    def generate(self, work_path, op_protos):
        auto_grad_reg_list = []
        for op_proto in op_protos:
            auto_grad_reg_list.append(self.auto_grad_reg_template.replace(class_name=op_proto.op_class.name))
        pyboost_func_h_str = self.AUTO_GRAD_IMPL_CC_TEMPLATE.replace(do_grad_op="",
                                                                     auto_grad_reg=auto_grad_reg_list)
        save_path = os.path.join(work_path, K.MS_OPS_KERNEL_FUNCTIONS_AUTO_GEN_PATH)
        file_name = "auto_grad_impl.cc"
        save_file(save_path, file_name, pyboost_func_h_str)