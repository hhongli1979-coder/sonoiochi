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
Distributed implementation for OneHot operator.
"""

from mindspore.parallel import Layout
from .parallel_ops import DistributedOp

class OneHotExtDistributedOp(DistributedOp):
    """Distributed implementation for OneHot operator."""

    def infer_layout(self, input_layouts, extra_args):
        """
        Infer output layout for OneHot operator.

        OneHot rules:
        1. The layout of input indices determines most of the output layout
        2. The OneHot dimension (specified by axis) is typically not sharded
        3. Special relationship between input and output layouts when axis=0

        Args:
            layouts (list): List of input Layouts, contains only one Layout for indices
            extra_args (dict): Additional parameters including axis information

        Returns:
            Layout: Layout for the output tensor
        """
        layout = input_layouts[0]
        if not layout:
            raise ValueError(f"input_layouts is empty: {layout}")

        axis = extra_args[-1]

        indices_dict = layout.to_dict()
        device_matrix = indices_dict["device_matrix"]
        alias_name = indices_dict["alias_name"]
        rank_list = indices_dict["rank_list"]
        tensor_map = indices_dict["tensor_map"]
        output_map = tuple("None" if num == -1 else s for num, s in zip(tensor_map, alias_name))
        if axis == 0:
            output_map = output_map[::-1]
        if output_map[-1] != -1:
            raise ValueError(f"OneHot output dimension must be -1, got {output_map[-1]}")
        output_layout = Layout(
            device_matrix=device_matrix,
            alias_name=alias_name,
            rank_list=rank_list
        )
        return output_layout(*output_map)
