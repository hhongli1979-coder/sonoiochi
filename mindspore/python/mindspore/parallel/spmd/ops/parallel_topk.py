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
Distributed implementation for Topk operator.
"""

from mindspore.parallel import Layout
from .parallel_ops import DistributedOp

class TopKDistributedOp(DistributedOp):
    """Distributed implementation for TopK operator."""

    def infer_layout(self, layouts, extra_args = None):
        """
        Infer output layouts for TopK operator.

        TopK: values, indices = topk(input, k)

        Rules:
        1. Output layouts must match input layout exactly
        2. Both values and indices have same layout as input

        Args:
            input_layout (Layout): Layout of input tensor
            k (int, optional): The k in topk, not affecting layout

        Returns:
            tuple: Layouts for values and indices tensors
        """
        # Convert layout to dictionary for easier access
        if len(layouts) < 1:
            raise ValueError(f"TopK requires at least 1 input layout, got {len(layouts)}")
        input_dict = layouts[0].to_dict()
        if not input_dict:
            raise ValueError(f"x_layout is invalid: {input_dict}")
        # Get input tensor map and device matrix
        input_aliases = input_dict["alias_name"]
        device_matrix = input_dict["device_matrix"]
        rank_list = input_dict["rank_list"]
        output_layout = Layout(
            device_matrix=device_matrix,
            alias_name=input_aliases,
            rank_list=rank_list
        )
        values_layout = output_layout(*input_aliases)
        indices_layout = output_layout(*input_aliases)
        return values_layout, indices_layout