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
Generate pyboost function from pyboost_op.yaml
"""

from pyboost_inner_prim_generator import PyboostInnerPrimGenerator
from pyboost_functions_py_generator import PyboostFunctionsPyGenerator
from pyboost_functions_h_generator import PyboostFunctionsHeaderGenerator
from pyboost_functions_cpp_generator import PyboostFunctionsGenerator
from pyboost_grad_function_cpp_generator import PyboostGradFunctionsGenerator
from pyboost_native_grad_functions_generator import (
    PyboostGradFunctionsHeaderGenerator,
    PyboostGradFunctionsCppGenerator,
)
from pyboost_op_cpp_code_generator import (
    PyboostCommonOpHeaderGenerator,
    PyboostOpHeaderGenerator,
    PyboostOpCppGenerator,
    PyboostViewOpCppGenerator,
    AclnnOpCppCodeGenerator,
    delete_residual_files,
    PyboostOpRegisterCppCodeGenerator,
)
from pyboost_overload_functions_cpp_generator import PyboostOverloadFunctionsGenerator
from auto_grad_impl_cc_generator import AutoGradImplGenerator
from auto_grad_reg_cc_generator import AutoGradRegHeaderGenerator
from functions_cc_generator import FunctionsGenerator, FunctionsHeaderGenerator


def get_enable_device(args):
    enable_device = []
    if args.enable_ascend:
        enable_device.append('ascend')
    if args.enable_cpu:
        enable_device.append('cpu')
    if args.enable_gpu:
        enable_device.append('gpu')
    return enable_device


def gen_pyboost_code(work_path, op_protos, doc_yaml_data, tensor_method_protos, mint_func_protos, alias_func_mapping,
                     args):
    """ gen_pyboost_code """
    call_pyboost_inner_prim_generator(work_path, op_protos)
    call_pyboost_functions_py_generator(work_path, op_protos, doc_yaml_data)
    call_pyboost_functions_h_generator(work_path, op_protos)
    call_pyboost_functions_cpp_generator(work_path, op_protos, tensor_method_protos)
    call_pyboost_overload_functions_cpp_generator(work_path, op_protos, mint_func_protos, alias_func_mapping)
    call_pyboost_grad_functions_cpp_generator(work_path, op_protos)
    call_pyboost_native_grad_functions_generator(work_path, op_protos)
    enable_device = get_enable_device(args)
    call_pyboost_op_cpp_code_generator(work_path, op_protos, enable_device)
    # op splice
    call_pyboost_auto_grad_cpp_code_generator(work_path, op_protos)


def call_pyboost_auto_grad_cpp_code_generator(work_path, op_protos):
    call_auto_grad_impl_cc_generator(work_path, op_protos)
    call_auto_grad_reg_header_generator(work_path, op_protos)
    call_functions_header_generator(work_path, op_protos)
    call_functions_cc_generator(work_path, op_protos)


def call_auto_grad_impl_cc_generator(work_path, op_protos):
    generator = AutoGradImplGenerator()
    generator.generate(work_path, op_protos)


def call_auto_grad_reg_header_generator(work_path, op_protos):
    generator = AutoGradRegHeaderGenerator()
    generator.generate(work_path, op_protos)


def call_functions_header_generator(work_path, op_protos):
    generator = FunctionsHeaderGenerator()
    generator.generate(work_path, op_protos)


def call_functions_cc_generator(work_path, op_protos):
    generator = FunctionsGenerator()
    generator.generate(work_path, op_protos)


def call_pyboost_inner_prim_generator(work_path, op_protos):
    generator = PyboostInnerPrimGenerator()
    generator.generate(work_path, op_protos)


def call_pyboost_functions_py_generator(work_path, op_protos, doc_yaml_data):
    generator = PyboostFunctionsPyGenerator()
    generator.generate(work_path, op_protos, doc_yaml_data)


def call_pyboost_functions_h_generator(work_path, op_protos):
    generator = PyboostFunctionsHeaderGenerator()
    generator.generate(work_path, op_protos)


def call_pyboost_functions_cpp_generator(work_path, op_protos, tensor_method_protos):
    generator = PyboostFunctionsGenerator()
    generator.generate(work_path, op_protos, tensor_method_protos)


def call_pyboost_overload_functions_cpp_generator(work_path, op_protos, mint_func_protos, alias_func_mapping):
    generator = PyboostOverloadFunctionsGenerator()
    generator.generate(work_path, op_protos, mint_func_protos, alias_func_mapping)


def call_pyboost_grad_functions_cpp_generator(work_path, op_protos):
    generator = PyboostGradFunctionsGenerator()
    generator.generate(work_path, op_protos)


def call_pyboost_native_grad_functions_generator(work_path, op_protos):
    h_generator = PyboostGradFunctionsHeaderGenerator()
    h_generator.generate(work_path, op_protos)

    cc_generator = PyboostGradFunctionsCppGenerator()
    cc_generator.generate(work_path, op_protos)


def call_pyboost_op_cpp_code_generator(work_path, op_protos, enable_device):
    call_PyboostCommonOpCppCodeGenerator(work_path, op_protos)
    delete_residual_files(work_path, op_protos)
    call_PyboostOpRegisterCppCodeGenerator(work_path, op_protos)
    for device in enable_device:
        call_PyboostOpHeaderGenerator(work_path, op_protos, device)
        call_PyboostOpCppGenerator(work_path, op_protos, device)
        call_PyboostViewOpCppGenerator(work_path, op_protos, device)
        call_AclnnOpCppCodeGenerator(work_path, op_protos, device)


def call_PyboostCommonOpCppCodeGenerator(work_path, op_protos):
    generator = PyboostCommonOpHeaderGenerator()
    generator.generate(work_path, op_protos)


def call_PyboostOpHeaderGenerator(work_path, op_protos, device):
    generator = PyboostOpHeaderGenerator(device)
    generator.generate(work_path, op_protos)


def call_PyboostOpCppGenerator(work_path, op_protos, device):
    ascend_op_cpp_generator = PyboostOpCppGenerator(device)
    ascend_op_cpp_generator.generate(work_path, op_protos)


def call_PyboostViewOpCppGenerator(work_path, op_protos, device):
    ascend_view_op_cpp_generator = PyboostViewOpCppGenerator(device)
    ascend_view_op_cpp_generator.generate(work_path, op_protos)


def call_AclnnOpCppCodeGenerator(work_path, op_protos, device):
    ascend_aclnn_cpp_generator = AclnnOpCppCodeGenerator(device)
    ascend_aclnn_cpp_generator.generate(work_path, op_protos)


def call_PyboostOpRegisterCppCodeGenerator(work_path, op_protos):
    op_register_cpp_generator = PyboostOpRegisterCppCodeGenerator()
    op_register_cpp_generator.generate(work_path, op_protos)
