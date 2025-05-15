# This is the Python adaptation and derivative work of Myia (https://github.com/mila-iqia/myia/).
#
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
"""Define enable_dynamic decorator."""
import types
import inspect
from mindspore import log as logger
from mindspore.common.tensor import Tensor
from mindspore.common._utils import setattr_with_func, getattr_with_func, is_dim_unknown
from mindspore.common.dynamic_shape.auto_dynamic_shape import SHAPE_DIM_ANY


ENABLE_DYNAMIC = "__enable_dynamic__"


def _check_element_valid(item, shape, name):
    """Check elements in shape."""
    if item is not SHAPE_DIM_ANY and (isinstance(item, int) and item <= 0):
        raise TypeError(f"The argument '{name}' has invalid shape '{shape}', only supports None " \
                        f"or a tuple/list of positive integers and None.")
    return True


def _check_arg_shape_valid(arg, name):
    """Check if the shape of arg is valid"""
    #if the shape of arg is None
    if isinstance(arg, Tensor) and is_dim_unknown(arg.shape):
        return True
    if isinstance(arg, Tensor) and SHAPE_DIM_ANY in arg.shape and all(_check_element_valid(item, arg.shape, name) for item in arg.shape):
        return True
    if isinstance(arg, (tuple, list)) and any(_check_arg_shape_valid(item, name) for item in arg):
        return True
    return False

def _check_arg_type_valid(arg, name):
    """Check if the type of arg is valid."""
    if isinstance(arg, Tensor):
        return True
    if isinstance(arg, (tuple, list)) and all(_check_arg_type_valid(item, name) for item in arg):
        return True
    raise TypeError(f"The decorator enable_dynamic only supports Tensor " \
                    f"or a tuple/list of Tensor, but the argument : {name} has type :{type(arg)}.")

def _check_input_valid(arg):
    """Check if real argument is valid."""
    if isinstance(arg, Tensor) and all(isinstance(item, int) and item > 0 for item in arg.shape):
        return True
    if isinstance(arg, (tuple, list)) and all(_check_input_valid(item) for item in arg):
        return True
    if isinstance(arg, Tensor) and not all(isinstance(item, int) and item > 0 for item in arg.shape):
        raise ValueError(f"When using decorator enable_dynamic, the corresponding shape of inputs should be " \
                         f"a tuple/list of positive integers")
    raise TypeError(f"When using decorator enable_dynamic, the corresponding inputs only supports Tensor " \
                    f"or a tuple/list of Tensor.")  

def _check_arg_type_shape_dtype(args_list, dyn_args_list):
    """Check the type, shape and dtype of real argument."""
    if len(args_list) != len(dyn_args_list):
        raise ValueError("Input sequences must have the same structure and length.")
    for (arg, dyn_arg) in zip(args_list, dyn_args_list):
        if isinstance(arg, Tensor) and isinstance(dyn_arg, Tensor):
            if arg.dtype != dyn_arg.dtype:
                logger.warning(f"Input tensor dtype = {arg.dtype}, dynamic tensor dtype = {dyn_arg.dtype}, " \
                               f"tensor types are not same.")
            if is_dim_unknown(dyn_arg.shape):
                return True
            if len(arg.shape) != len(dyn_arg.shape) or any(y is not SHAPE_DIM_ANY and x != y for x, y in zip(arg.shape, dyn_arg.shape)):
                raise ValueError(f"Input tensor shape = {arg.shape}, dynamic tensor shape = {dyn_arg.shape}, " \
                                 f"tensor shapes are not same.")
        elif isinstance(arg, (tuple, list)) and isinstance(dyn_arg, (tuple, list)):
            res = _check_arg_type_shape_dtype(arg, dyn_arg)
            if not res:
                return False
        elif not isinstance(arg, dyn_arg):
            return False
    return True

def generate_dynamic_sequence_args(args_list, dyn_args_list):
    """Generate dynamic shapes for input sequence"""
    if isinstance(args_list, Tensor) and isinstance(dyn_args_list, Tensor):
        if args_list.shape != dyn_args_list.shape:
            return dyn_args_list
        else:
            return args_list
    elif isinstance(args_list, (list, tuple)) and isinstance(dyn_args_list, (list, tuple)):
        result = []
        for x, y in zip(args_list, dyn_args_list):
            result.append(generate_dynamic_sequence_args(x, y))
        return type(args_list)(result)


def generate_dynamic_tensor_args(args_list, dynamic_shapes):
    """Generate compile args with dynamic_shapes"""
    new_compile_args = list(args_list)
    for index, arg in enumerate(args_list):
        if isinstance(arg, (tuple, list)) and not hasattr(arg, "__ms_mutable__"):
            raise ValueError(f"When using decorator enable_dynamic, the corresponding attribute of input should have " \
                             f"__ms_mutable__")
        if index not in dynamic_shapes:
            continue
        _check_input_valid(arg)
        name, dyn_arg = dynamic_shapes[index]
        args_list = []
        dyn_args_list = []
        args_list.append(arg)
        dyn_args_list.append(dyn_arg)
        if not _check_arg_type_shape_dtype(args_list, dyn_args_list):
            raise TypeError(f"When using decorator enable_dynamic, the type between argument '{name}' " \
                             f"and corresponding input are not same.")
        new_compile_args[index] = generate_dynamic_sequence_args(arg, dyn_arg)
    logger.debug(f"args_list: {args_list}, dynamic_shapes: {dynamic_shapes}, " \
                 f"new_compile_args: {new_compile_args}")
    return new_compile_args

def enable_dynamic(*args, **kwargs):
    """Define enable_dynamic decorator"""
    # Check inputs at first.
    if args:
        raise ValueError(f"Decorator enable_dynamic only supports keyword arguments as inputs, but got {args}.")
    if not kwargs:
        raise ValueError(f"When using decorator enable_dynamic, the input cannot be empty!")
    for name, arg in kwargs.items():
        _check_arg_type_valid(arg, name)
        if not _check_arg_shape_valid(arg, name):
            raise TypeError(f"When using decorator enable_dynamic, the shape of argument '{name}' at least have one None.")

    def decorator(func):
        if not isinstance(func, (types.FunctionType, types.MethodType)):
            raise ValueError(f"Decorator enable_dynamic can only be used for function or method " \
                             f"decrocated by ms.jit, but got {func}.")
        signature = inspect.signature(func)
        sigs_name = [sig_name for sig_name in signature.parameters if sig_name != "self"]
        if len(kwargs) > len(sigs_name):
            raise ValueError(f"When using decorator enable_dynamic, the number of arguments {len(kwargs)} " \
                             f"exceeds the number of function arguments {len(sigs_name)}.")
        # Generate dynamic args.
        dynamic_args = dict()
        for key, value in kwargs.items():
            index = sigs_name.index(key)
            if index in dynamic_args:
                raise ValueError(f"keyword argument repeated: {key}")
            dynamic_args[index] = (key, value)
        # Set dynamic_tensor_shape to func.
        inner_func = inspect.unwrap(func, stop=lambda f: not hasattr(f, '__wrapped__'))
        setattr_with_func(inner_func, ENABLE_DYNAMIC, dynamic_args)
        logger.info(f"Set enable dynamic: {dynamic_args} to {inner_func}")
        return func
    return decorator
