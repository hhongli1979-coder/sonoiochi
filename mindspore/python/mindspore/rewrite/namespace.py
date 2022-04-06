# Copyright 2022 Huawei Technologies Co., Ltd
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
"""Define the namespace of a symboltree."""

import mindspore.nn as nn
from mindspore import log as logger
from .._extends.parse.namespace import CellNamespace

cell_container = ("SequentialCell", "CellList")


class Namespace():
    def __init__(self):
        self.ms_common_ns = CellNamespace('mindspore.common')
        self.ms_nn_ns = CellNamespace('mindspore.nn')
        self.ms_ops_ns = CellNamespace('mindspore.ops')
        self.ms_ops_c_ns = CellNamespace('mindspore.ops.composite')
        self.ms_ops_c_multitype_ns = CellNamespace('mindspore.ops.composite.multitype_ops')
        self.ms_ops_p_ns = CellNamespace('mindspore.ops.operations')
        # Used to resolve the function's globals namespace. 
        self.global_namespace: CellNamespace = None

    def update_global_namespace(self, network):
        """ Update 'global namespace' of network. """
        if isinstance(network, nn.Cell):
            self.global_namespace = CellNamespace(network.__module__)
        elif issubclass(network, nn.Cell):
            self.global_namespace = CellNamespace(network)
        else:
            raise ValueError("unsupported type, type: ", type(network))

    def get_symbole_namesapce(self, symbole_name: str):
        """ Get the namespace of symbole_name. """
        if symbole_name in self.ms_common_ns:
            return self.ms_common_ns[symbole_name], repr(self.ms_common_ns), False
        elif symbole_name in self.ms_nn_ns:
            return self.ms_nn_ns[symbole_name], repr(self.ms_nn_ns), False
        elif symbole_name in self.ms_ops_ns:
            return self.ms_ops_ns[symbole_name], repr(self.ms_ops_ns), False
        elif symbole_name in self.ms_ops_c_ns:
            return self.ms_ops_c_ns[symbole_name], repr(self.ms_ops_c_ns), False
        elif symbole_name in self.ms_ops_c_multitype_ns:
            return self.ms_ops_c_multitype_ns[symbole_name], repr(self.ms_ops_c_multitype_ns), False
        elif symbole_name in self.ms_ops_p_ns:
            return self.ms_ops_p_ns[symbole_name], repr(self.ms_ops_p_ns), False
        elif symbole_name in self.global_namespace:
            return self.global_namespace[symbole_name], repr(self.global_namespace), True
        elif symbole_name in self.closure_namespace:
            return self.closure_namespace[symbole_name], repr(self.closure_namespace), True
        else:
            logger.warning(f"get namespace failed, func_name: {symbole_name}")
            return None, None, True

    def is_leaf_node(self, cls_name):
        """Determine whether the class is a leaf node"""
        if cls_name in cell_container:
            return False
        if cls_name in self.ms_common_ns or cls_name in self.ms_nn_ns or cls_name in self.ms_ops_ns or \
                cls_name in self.ms_ops_c_ns or cls_name in self.ms_ops_c_multitype_ns or cls_name in self.ms_ops_p_ns:
            return True
        else:
            return False
