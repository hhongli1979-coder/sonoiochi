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
"""
Arithmetic ops with axis distributed operator implementation.
"""

from mindspore.parallel import Layout
from .parallel_ops import DistributedOp

class ArithmeticDistributedOp(DistributedOp):
    """
    Distributed implementation for arithmetic operators (e.g., softmax).

    Inherits from DistributedOp and provides arithmetic specific implementations.
    """

    def infer_layout(self, layouts):
        """
        Infer output layouts for arithmetic operations.

        For arithmetic operations, all inputs should have the same layout,
        and the output will have the same layout.

        Args:
            primitive: Primitive instance
            layouts: Layouts of input tensors

        Returns:
            tuple: Layout for output tensor.

        Raises:
            ValueError: If input layouts are not compatible.
        """
        self.check_inputlayout(layouts)
        x_layout, y_layout = layouts[:2]
        x_dict, y_dict = x_layout.to_dict(), y_layout.to_dict()
        if x_dict == y_dict:
            return x_layout

        tensormap0 = x_layout.alias_tensor_map
        tensormap1 = y_layout.alias_tensor_map
        len_diff = 0
        tensormap_big, tensormap_small, output_layout = (tensormap0, tensormap1, x_layout) \
            if len(tensormap0) > len(tensormap1) else (tensormap1, tensormap0, y_layout)
        output_tensormap = tensormap_big
        len_diff = len(tensormap_big) - len(tensormap_small)
        for i in range(len(tensormap_small)):
            output_tensormap[i + len_diff] = tensormap_small[i] if abs(tensormap_big[i + len_diff]) == 1 else \
                tensormap_big[i + len_diff]

        output_layout = Layout(
            device_matrix=output_layout.device_matrix,
            alias_name=output_layout.alias_name,
            rank_list=output_layout.rank_list
        )
        output_layout = output_layout(*output_tensormap)
        return output_layout

    def check_inputlayout(self, layouts):
        """
        check_layout
        """
        if len(layouts) != 2:
            raise ValueError(f"Operation {self.op_name} requires 2 input layouts but got {len(layouts)}")
        in_layout0, in_layout1 = layouts[:2]
        if in_layout0.alias_tensor_map != in_layout1.alias_tensor_map:
            raise ValueError(
                f"Operation {self.op_name}: The device_matrix of input0 {in_layout0.alias_tensor_map} "
                f"does not equal to device_matrix of input1 {in_layout1.alias_tensor_map}")
