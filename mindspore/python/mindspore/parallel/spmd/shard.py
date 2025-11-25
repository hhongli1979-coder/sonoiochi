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
"""shard"""
import inspect
from typing import Union, Callable, Dict
from functools import wraps
from mindspore import nn
from mindspore.parallel.shard import Shard, Layout
import mindspore as ms
from mindspore import Tensor


def _has_kwargs(func):
    """_has_kwargs"""
    sig = inspect.signature(func)
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWAORD:
            return True
    return False

def _get_param_name(func):
    """_get_param_name"""
    sig = inspect.signature(func)
    return list(sig.parameters.keys())

def _parallel_in(func, args, kwargs, layouts):
    """_parallel_in"""
    if not isinstance(layouts, (list, dict, tuple)):
        raise ValueError(f"The in_layout must be a list, tuple or dict, but got {type(layouts)}.")

    params_name = _get_param_name(func)
    def _get_layout(index, is_list):
        """_get_layout"""
        if is_list:
            return layouts[i]
        param_name = params_name[index]
        return layouts[param_name]

    is_list = isinstance(cell.in_layout, (list, tuple))
    for i, arg in enumerate(args):
        if not isinstance(arg, Tensor) or arg is None:
            continue

        to_layout = _get_layout(i, is_list)
        processed_args[i] = arg.redistribute(to_layout)
    new_kwargs = {}
    if kwargs:
        for k, v in kwargs.items():
            if not isinstance(v, Tensor) or v.layout is None:
                new_kwargs[k] = v
                continue
            to_layout = cell.in_layout[k]
            new_kwargs[k] = v.redistribute(to_layout)

    return tuple(processed_args), new_kwargs

def _parallel_out(outputs, layouts):
    """_parallel_out"""
    if not isinstance(outputs, (list, tuple)):
        raise ValueError(f"The out_layout must be a list or tuple, but got {type(layouts)}.")
    if isinstance(outputs, (tuple, list)):
        if len(outputs) != len(layouts):
            raise ValueError(f"The size of outputs and out_layout must be equal, but got {len(outputs)} and "
                             f"{len(layouts)}")
        new_outputs = []
        for i, arg in enumerate(outputs):
            if not isinstance(arg, Tensor) or arg is None:
                new_outputs.append(arg)
                continue
            to_layout = layouts[i]
            new_outputs.append(arg.redistribute(to_layout))
        return tuple(new_outputs)
    if len(layouts) != 1:
        raise ValueError(f"The size of outputs and out_layout must be equal, but got 1 and "
                         f"{len(layouts)}")
    return outputs.redistribute(layouts[0])

def _forward_pre_hook(cell, args):
    """_forward_pre_hook"""
    if cell.in_layout is None:
        return args
    processed_args, _ = _parallel_in(cell.construct, args, {}, cell.in_layout)
    return processed_args

def _forward_pre_with_kwargs_hook(cell, args, kwargs):
    """_forward_pre_with_kwargs_hook"""
    if cell.in_layout is None:
        return args, kwargs
    return _parallel_in(cell.construct, args, kwargs, cell.in_layout)

def _forward_hook(cell, inputs, outputs):
    """_forward_hook"""
    if cell.out_layout is None:
        return outputs
    return _parallel_out(outputs, cell.out_layouts)

def _forward_with_kwargs_hook(cell, inputs, kwargs, outputs):
    """_forward_with_kwargs_hook"""
    return _forward_hook(cell, inputs, outputs)

def _register_hook(model: nn.Cell, sharding_plan: Dict):
    """_register_hook"""
    def _register_cell_hook(model, has_inputs_layout, has_outputs_layout):
        """_register_cell_hook"""
        has_kwargs = _has_kwargs(model.construct)
        pre_hook = _forward_pre_with_kwargs_hook if has_kwargs else _forward_pre_hook
        hook = _forward_with_kwargs_hook if has_kwargs else _forward_hook
        if has_inputs_layout:
            model.register_forward_pre_hook(pre_hook, with_kwargs=has_kwargs)

        if has_outputs_layout:
            model.register_forward_hook(hook, with_kwargs=has_kwargs)

    def _set_layouts(model, layouts, set_inputs_layout, set_outputs_layout):
        """_set_layouts"""
        if set_inputs_layout:
            model.in_layout = layouts

        if set_outputs_layout:
            model.out_layout = layouts

    cell_dict = {}
    for name, cell in model.cells_and_names():
        cell_dict[name] = cell

    valid_suffix = ["input", "output"]
    for key, value in sharding_plan.items():
        if value is None:
            continue
        has_dot = '.' in key
        split_key = key.rsplit('.', 1)
        prefix = split_key[0] if has_dot else ""
        suffix = split_key[1] if has_dot else key
        if suffix not in valid_suffix:
            raise ValueError(f"In python shard, sharding_plan's forward key must end with input or output, "
                             f"but got type {suffix}")

        set_inputs_layout = suffix == "input"
        set_outputs_layout = not set_inputs_layout
        register_cell = cell_dict[prefix]

        _set_layouts(register_cell, value, set_inputs_layout, set_outputs_layout)
        _register_cell_hook(register_cell, set_inputs_layout, set_outputs_layout)


def _shard_callable(func: Callable, sharding_plan:Dict):
    """_shard_callable"""
    forward_sharding_plan = sharding_plan.get("forward")
    if forward_sharding_plan is None:
        return func
    @wraps(func)
    def _shard_wrapper(*args, **kwargs):
        """_shard_wrapper"""
        input_layout = sharding_plan.get("input")
        output_layout = sharding_plan.get("output")
        if input_layout is not None:
            args, kwargs = _parallel_in(func, args, kwargs, input_layout)
        outputs = func(*args, **kwargs)
        if output_layout is not None:
            outputs = _parallel_out(outputs, output_layout)
        return outputs
    return _shard_wrapper



def shard(model: Union[nn.Cell, Callable], sharding_plan: Dict):
    """
        Defining the input, output and parameters layouts of this cell or Callable.

        Note:
            - It is valid only in pynative mode.

        .. warning::
            The method is currently not supported in Graph mode.

        Args:
            model (Cell or Callable): The model to be sharded.
            sharding_plan (Dict): Define the layout for the specified parameters, inputs or outputs.

        Examples:
            >>> import numpy as np
            >>> import mindspore as ms
            >>> import mindspore.nn as nn
            >>> from mindspore.parallel import Layout
            >>> from mindspore.parallel.spmd.shard import shard
            >>> import mindspore.communication.management as D
            >>> ms.context.set_context(mode=ms.context.PYNATIVE_MODE, device_target="Ascend")
            >>>
            >>> class SimpleNet(nn.Cell):
            ...     def __init__(self, strategy_list):
            ...         super().__init__()
            ...         relu_net = ms.mint.nn.ReLU()
            ...         shard(relu_net, sharding_plan = strategy_list)
            ...
            ...     def construct(self, x):
            ...         x = x.contiguous()
            ...         x = cell(x)
            ...     return x
            >>>
            >>> np_x = np.random.randn(16, 256).astype(np.float32)
            >>> 
            >>> base_device_matrix = (2, 4)  # dp=2, mp=4
            >>> base_alias_name = ("dp", "mp")
            >>> base_rank_list = list(range(8))
            >>> layout = Layout(base_device_matrix, base_alias_name, base_rank_list)
            >>> in_strategy_1 = (layout("dp", "mp"),)
            >>> out_strategy_1 = None
            >>> strategy_list = { "forward": { "input": in_strategy_1, "output": out_strategy_1}}
            >>> net = SimpleNet(strategy_list=strategy_list)
            >>> x = Tensor(np, dtype=ms.float16)
            >>> output = net(x)
    """
    if ms.communication.management.get_group_size() == 1:
        return None
    if not isinstance(model, nn.Cell):
        return _shard_callable(model, sharding_plan)

    param_sharding_plan = sharding_plan.get("parameter")
    forward_sharding_plan = sharding_plan.get("forward")
    if param_sharding_plan is not None:
        param_dict = model.parameters_dict()
        for param_path, layout in param_sharding_plan.items():
            param = param_dict[param_path]
            if param is None:
                logger.warning(f"{param_path} is not exist, ignored its setting.")
                continue

            if not isinstance(layout, Layout):
                raise ValueError(f"In python shard, the type of setting in sharding_plan must be Layout, "
                                 f"but got type {type(layout)}.")
            if param.layout is not None:
                raise ValueError(f"Parameter {param_path} has been configured layout, "
                                 f"cannot be set repeatedly.")
            Shard._set_layout_into_parameter(param, layout)
    if forward_sharding_plan is not None:
        _register_hook(model, forward_sharding_plan)
    return model
