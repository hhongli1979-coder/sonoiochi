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
"""
This module defines the `PyboostFunctionsHeaderGenerator` class, which is responsible for generating
the header file (`pyboost_functions.h`) for Pyboost function declarations.

The class uses templates and operation prototypes to create function declarations based on the
operation's primitive and arguments. The generated file is saved to the specified path.
"""

import os

import template

from template import Template
import gen_constants as K
from gen_utils import save_file
from op_template_parser import OpTemplateParser
from base_generator import BaseGenerator


class FunctionsHeaderGenerator(BaseGenerator):
    def __init__(self):
        self.FUNCTIONS_H_TEMPLATE = template.FUNCTIONS_H_TEMPLATE
        self.function_interface_template = Template("tensor::BaseTensorPtr BACKEND_EXPORT ${op_name}(${input_args});")


    def generate(self, work_path, op_protos):
        functions_list = []
        for op_proto in op_protos:
            functions = self.function_interface_template.replace(op_name=op_proto.op_name,
                                                                 input_args="")
            functions_list.append(functions)
        pyboost_func_h_str = self.FUNCTIONS_H_TEMPLATE.replace(op_call_with_grad=functions_list)
        save_path = os.path.join(work_path, K.MS_OPS_KERNEL_FUNCTIONS_AUTO_GEN_PATH)
        file_name = "functions.h"
        save_file(save_path, file_name, pyboost_func_h_str)


class FunctionsGenerator(BaseGenerator):
    def __init__(self):
        self.FUNCTIONS_CC_TEMPLATE = template.FUNCTIONS_CC_TEMPLATE

    def generate(self, work_path, op_protos):
        pyboost_func_h_str = self.FUNCTIONS_CC_TEMPLATE.replace(op_call_with_grad="",
                                                                pyboost_op_header_include="")
        save_path = os.path.join(work_path, K.MS_OPS_KERNEL_FUNCTIONS_AUTO_GEN_PATH)
        file_name = "functions.cc"
        save_file(save_path, file_name, pyboost_func_h_str)