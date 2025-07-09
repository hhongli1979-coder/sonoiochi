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
Distributed operator implementation.
"""

from .parallel_layout import register_distributed_op

class DistributedOp:
    """
    Base class for distributed operator implementations.

    This class provides default implementations for distributed operators.
    Subclasses should override methods as needed for specific operators.

    Args:
        op_name (str): Name of the operator to register.
    """
    def __init__(self, op_name):
        self.op_name = op_name
        register_distributed_op(op_name, self)

    def need_replace_op(self, *args, **kwargs):
        """
        Determine if the original operator should be replaced by the distributed implementation.

        Default implementation returns True if all inputs are DTensors with valid layouts.

        Args:
            primitive: Primitive instance
            args: Input arguments
            kwargs: Keyword arguments

        Returns:
            bool: True if replacement is needed, False otherwise.
        """
        return False

    def parallel_op_func(self, *args, **kwargs):
        """
        Distributed implementation of the operator.

        Subclasses must override this method to provide distributed implementation.

        Args:
            primitive: Primitive instance
            args: Input arguments
            kwargs: Keyword arguments

        Returns:
            Result of the distributed operator.
        """
        raise NotImplementedError(
            f"Distributed operator {self.op_name} must implement parallel_op_func")

    def infer_layout(self, *layouts, **kwargs):
        """
        Infer output layouts based on input layouts.

        Default implementation returns the first input layout for element-wise operations.

        Args:
            primitive: Primitive instance
            layouts: Layouts of input tensors
            kwargs: Additional keyword arguments

        Returns:
            tuple: Layouts for output tensors.
        """
        if layouts:
            return (layouts[0],)
        return None


