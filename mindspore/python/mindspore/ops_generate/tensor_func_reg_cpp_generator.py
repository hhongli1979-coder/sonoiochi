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
This module defines the PyboostInnerPrimGenerator class, which is responsible for generating Python primitive
wrappers for Pyboost operations. The generator constructs Python function definitions based on operator prototypes,
generates necessary import statements, and writes the generated content into Python source files.

The primary functionality is to take operator prototypes, extract relevant fields, and create Python function wrappers
that can be used to call the Pyboost primitive implementations.
"""

import os
import template
import gen_constants as K
from gen_utils import save_file
from template import Template
from base_generator import BaseGenerator
from op_proto import OpProto
from tensor_func_proto import TensorFuncProto


class TensorFuncRegCppGenerator(BaseGenerator):

    def __init__(self):
        self.func_def_reg = Template("tensor_class->def(\"${func_name}\", Tensor${class_name});\n")

        self.TENSOR_FUNC_CC_REG = template.TENSOR_FUNC_CC_REG
        self.TENSOR_FUNC_HEADER_REG = template.TENSOR_FUNC_HEADER_REG
        self.TENSOR_FUNC_HEADER_BODY = template.TENSOR_FUNC_HEADER_BODY
        self.TENSOR_FUNC_CALL_BODY = template.TENSOR_FUNC_CALL_BODY
        self.TENSOR_FUNC_OVERLOAD_CALL_BODY_REG = template.TENSOR_FUNC_OVERLOAD_CALL_BODY_REG
        self.func_signatures_template = Template(
            'static mindspore::pynative::PythonArgParser parser({\n'
            '  ${signatures}});')
        self.signature_template = Template("\"$func_name(${args})\"")
        self.func_dispatch_template = Template(
            'switch (sig.index_){\n'
            '  ${dispatch}\n'
            '}\n')
        self.dispatch_case_template = Template(
            'case ${index}: {\n'
            '  ${dispatch_func_name}\n'
            '}\n'
        )
        self.dispatch_func = Template(
            'return ToPython(Tensor${class_name}Register::GetOp()(args_list));'
        )

    def generate(self, work_path, func_protos_data):
        func_header_body_str = ''
        func_call_body_str = ''
        func_def_body_str = ''
        for func_name, func_protos in func_protos_data.items():
            func_signatures_str = self._generate_func_signatures_str(func_protos)
            if len(func_protos) == 1:
                func_proto = func_protos[0]
                class_name = func_proto.op_proto.op_class.name
                func_header_body_str += self.TENSOR_FUNC_HEADER_BODY.replace(
                    class_name=class_name)
                func_call_body_str += self.TENSOR_FUNC_CALL_BODY.replace(
                    class_name=class_name, func_signatures=func_signatures_str)
                func_def_body_str += self.func_def_reg.replace(func_name=func_proto.func_name,
                                                               class_name=class_name)
            else:
                func_header_body_str += self._generate_registers_str(func_protos)
                func_def_body_str += self.func_def_reg.replace(func_name=func_name,
                                                               class_name=func_name.capitalize())
                dispatch_str = self._generate_dispatch_str(func_protos)
                # Process overload cases
                # func_call_body_str += self._get_overload_func_call_body(func_name, func_protos)
                func_call_body_str += self.TENSOR_FUNC_OVERLOAD_CALL_BODY_REG.replace(
                    class_name=func_name.capitalize(), func_signatures=func_signatures_str,
                    dispatch_body=dispatch_str)

        func_cc_reg = self.TENSOR_FUNC_CC_REG.replace(func_call_body=func_call_body_str,
                                                      func_def_body=func_def_body_str)
        func_header_reg = self.TENSOR_FUNC_HEADER_REG.replace(func_header_body=func_header_body_str)
        save_file(os.path.join(work_path, K.TENSOR_FUNC_REGISTER_PATH), "tensor_func_reg.h", func_header_reg)
        save_file(os.path.join(work_path, K.TENSOR_FUNC_REGISTER_PATH), "tensor_func_reg.cc", func_cc_reg)

    def _generate_func_signatures_str(self, func_protos) -> str:
        sig_str = ''
        first_sig = True
        for tensor_proto in func_protos:
            op_proto = tensor_proto.op_proto
            if not first_sig:
                sig_str += ',\n'
            first_sig = False
            sig_str += self._generate_single_signature_str(op_proto)
        return self.func_signatures_template.replace(signatures=sig_str)

    def _generate_single_signature_str(self, op_proto: OpProto) -> str:
        args_str = ''
        first_arg = True
        for index, arg in enumerate(op_proto.op_args):
            single_arg = ''
            if not first_arg:
                single_arg = ', '
            first_arg = False
            arg_dtype = arg.arg_dtype
            for cast_type in arg.type_cast:
                arg_dtype += '|'
                arg_dtype += cast_type
            arg_name = arg.arg_name
            single_arg += f"{arg_dtype} {arg_name}"
            if arg.as_init_arg:
                arg_default = str(arg.default)
                single_arg += '='
                single_arg += arg_default
            args_str += single_arg
        return self.signature_template.replace(func_name=op_proto.op_class.name, args=args_str)

    def _generate_dispatch_str(self, func_protos) -> str:
        index_num = 0
        dispatch_str = ''
        for tensor_proto in func_protos:
            op_proto = tensor_proto.op_proto
            func_name = self.dispatch_func.replace(class_name=op_proto.op_class.name)
            dispatch_single_str = self.dispatch_case_template.replace(index=index_num,
                                                                      dispatch_func_name=func_name)
            dispatch_str += dispatch_single_str
            index_num += 1
        return self.func_dispatch_template.replace(dispatch=dispatch_str)

    def _generate_registers_str(self, func_protos) -> str:
        registers_str = ''
        for tensor_proto in func_protos:
            op_proto = tensor_proto.op_proto
            registers_str += self.TENSOR_FUNC_HEADER_BODY.replace(class_name=op_proto.op_class.name)
        return registers_str

    def _get_overload_func_call_body(self) -> str:
        pass
