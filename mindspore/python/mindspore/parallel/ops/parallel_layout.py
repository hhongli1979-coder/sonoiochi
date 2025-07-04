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
Parallel layout decorator
"""
_DISTRIBUTED_OPS = {}

def register_distributed_op(op_name, op_class):
    """
    Register a distributed operator implementation.

    Args:
        op_name (str): Name of the operator
        op_class (class): Distributed operator implementation class
    """
    global _DISTRIBUTED_OPS
    _DISTRIBUTED_OPS[op_name] = op_class

def get_distributed_op(op_name):
    """
    Get distributed operator implementation by operator name.

    Args:
        op_name (str): Name of the operator

    Returns:
        object: Distributed operator instance or None if not found
    """
    global _DISTRIBUTED_OPS
    return _DISTRIBUTED_OPS.get(op_name, None)

def parallel_layout(op_name):
    """
    Decorator for automatically inferring and setting distributed tensor layouts.

    This decorator:
    1. Infers output layouts based on input layouts before executing the operator
    2. Sets the inferred layouts on the output tensors after execution

    Args:
        op_name (str): Name of the operator to apply layout inference for

    Returns:
        function: Decorated function with automatic layout handling
    """
    def decorator(func):
        def wrapper(self, *args, **kwargs):
            # Step 1: Get distributed operator implementation
            distribute_op = get_distributed_op(op_name)
            # If no distributed implementation, just run the original function
            if distribute_op is None:
                return func(self, *args, **kwargs)
            # Step 2: Execute the original operator
            need_replace = distribute_op.need_replace_op(*args, **kwargs)
            if need_replace:
                result = distribute_op.parallel_op_func(self, *args, **kwargs)
            else:
                result = func(self, *args, **kwargs)
            if isinstance(result, (tuple, list)):
                for tensor in result:
                    if tensor.layout is not None:
                        return result
            else:
                if result.layout is not None:
                    return result

            # Step 3: Collect input layouts from DTensors
            input_layouts = []
            for arg in args:
                if hasattr(arg, 'layout') and arg.layout is not None:
                    input_layouts.append(arg.layout)
                else:
                    input_layouts.append(None)

            # Step 4: Infer output layouts
            try:
                output_layouts = distribute_op.infer_layout(*input_layouts, **kwargs)
            except Exception as e:
                raise RuntimeError(
                    f"Failed to infer layout for {op_name}: {str(e)}"
                ) from e

            # Step 5: Set layouts on output tensors
            if output_layouts:
                if isinstance(result, (tuple, list)):
                    for tensor, layout in zip(result, output_layouts):
                        tensor.layout = layout
                else:
                    result.layout = output_layouts[0]

            return result
        return wrapper
    return decorator
