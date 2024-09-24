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

"""Tensor Func Proto module for defining tensor_py function prototypes and their arguments."""

from pyboost_utils import convert_python_func_name_to_c


class TensorFuncProto:

    def __init__(self,
                 func_name,
                 op_name,
                 class_name,
                 prim_adapter,
                 ascend, gpu, cpu):
        self.func_name = func_name
        self.op_name = op_name
        self.class_name = class_name
        self.prim_adapter = prim_adapter
        self.ascend = ascend
        self.gpu = gpu
        self.cpu = cpu

    @staticmethod
    def load_from_yaml(func_name, func_data):
        op_name = func_data.get('op_name', '')
        prim_adapter = func_data.get('prim_adapter', '')
        class_name = convert_python_func_name_to_c(op_name)
        if op_name == '' or prim_adapter == '':
            raise TypeError("op_name and prim_adapter should not be empty")
        ascend = func_data.get('Ascend', 'aclnn')
        gpu = func_data.get('GPU', 'python')
        cpu = func_data.get('CPU', 'python')
        tensor_func_proto = TensorFuncProto(func_name=func_name, op_name=op_name, class_name=class_name,
                                            prim_adapter=prim_adapter, ascend=ascend, gpu=gpu, cpu=cpu)
        return tensor_func_proto
