# Copyright 2023 Huawei Technologies Co., Ltd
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
"""Defines other operators with functional form."""

from collections import OrderedDict
from types import MethodType
from mindspore import log as logger
from mindspore.nn.cell import Cell
from mindspore import context
from mindspore.common.tensor import Tensor
from mindspore import ops, hal
from mindspore.ops.composite import GradOperation
from mindspore.common._register_for_asnycswap import asnycswap_registry
from mindspore.common.api import _pynative_executor, _no_grad
from mindspore.common.generator import get_rng_state, set_rng_state
from mindspore.train.amp import amp_decorator
from mindspore._c_expression.amp import get_curr_amp_strategy


class _WrapCell(Cell):
    """
    The warp cell is used by AsnycSwap cell,
    which can set mixed precision to warp cell
    """

    def __init__(self, function):
        super(_WrapCell, self).__init__(auto_prefix=False)
        self.function = function

    def construct(self, *args, **kwargs):
        return self.function(*args, **kwargs)


class _AsnycSwapCell(Cell):
    """
    AsnycSwap cell, given the sub block, this cell will recompute the block, rather than
    storing the intermediate activation computed in forward pass, we will recompute it in backward pass.
    Note:
     - RecomputeCell now only support pynative mode.
     - When use recompute function, block object should not decorated by @jit.
    """

    def __init__(self, block, stream1, stream2, event):
        """Initialize Recompute cell."""
        super(_AsnycSwapCell, self).__init__(auto_prefix=False)
        self.args = []
        self.kwargs = []
        self.wrap_cell = _WrapCell(block)
        self.net = block
        self.internal_params = []
        #self._add_attr("is_cell_recompute", "True")
        self.grad = GradOperation(
            get_all=True, get_by_list=True, sens_param=True)
        self.stream1 = stream1
        self.stream2 = stream2
        self.event = event

    def construct(self, *args, **kwargs):
        _check_input_args_validate(self.net, args, kwargs)
        self.args.append(args)
        self.kwargs.append(kwargs)
        with _no_grad():
            out = self.net(*args, **kwargs)
            with hal.StreamCtx(self.stream1):
                if isinstance(out, Tensor):
                    out = out.move_to("CPU", blocking=False)
                elif isinstance(out, tuple) or isinstance(out, list):
                    for output in out:
                        if isinstance(output, Tensor):
                            output = output.move_to("CPU", blocking=False)
                self.event.record()
            return out

    def bprop(self, *args):
        """
        Custom grad method for recompute
        :param args:
        :return: input grad and weight grads
        """
        grad_input = args[-1]
        with hal.StreamCtx(self.stream2):
            self.event.synchronize()
            for input in grad_input:
                input = input.move_to("Ascend", blocking=False)
        hal.synchronize()
        grads = self.grad(self.net, self.internal_params)(*self.args, grad_input)
        input_args = self.args[-1]
        kwargs = self.kwargs[-1]
        self.args.pop()
        self.kwargs.pop()
        weights = OrderedDict()
        if kwargs:
            input_args_for_check = list(input_args) + list(kwargs.values())
        else:
            input_args_for_check = list(input_args)
        # To detach inputs to avoid erasing auto grad meta info of origin inputs.
        input_args = _detach_input(input_args)
        kwargs = _detach_input(kwargs)
        kwargs['sens'] = grad_input
        input_grads = list(grads[0])
        _padding_input_grads(input_args_for_check, input_grads)
        for i, param in enumerate(self.internal_params):
            weights[param] = grads[1][i]
        return tuple(input_grads), weights


def asnycswap_generator(block, stream1, stream2, event):
    """
    generator of asnycswap object.
    :param block:
    :return:
    """
    return _AsnycSwapCell(block, stream1, stream2, event)


def _detach_input(input_arg):
    """
    Detach input
    :param input_arg:
    :return: detach output
    """
    if isinstance(input_arg, Tensor):
        return ops.stop_gradient(input_arg)
    if isinstance(input_arg, (list, tuple)):
        detach_inputs = []
        for arg in input_arg:
            detach_inputs.append(_detach_input(arg))
        return detach_inputs if isinstance(input_arg, list) else tuple(detach_inputs)
    if isinstance(input_arg, dict):
        detach_inputs = {}
        for key, val in input_arg.items():
            if isinstance(val, Tensor):
                detach_inputs[key] = ops.stop_gradient(val)
            else:
                detach_inputs[key] = val
        return detach_inputs
    return input_arg


def _padding_input_grads(args, input_grads):
    """
    Padding input grads to same as input args
    :param args:
    :param input_grads:
    :return:
    """
    for i, arg in enumerate(args):
        if isinstance(arg, (list, tuple)):
            if all([not isinstance(data, Tensor) for data in arg]):
                input_grads.insert(i, None)
            else:
                # None is placeholder
                grads = [None for data in arg]
                input_grads.insert(i, grads)
        elif not isinstance(arg, Tensor):
            input_grads.insert(i, None)
    if len(args) != len(input_grads):
        raise ValueError("For recompute cell, the input grads size should be same as input args size: {}, "
                         "but got {}".format(len(args), len(input_grads)))


def _check_input_args_validate(block, args, kwargs):
    """
    Check recompute input args validate
    :param args:
    :return:
    """
    if not (any([isinstance(arg, Tensor) for arg in args]) or
            any([isinstance(arg, Tensor) for arg in kwargs.values()])):
        logger.warning(
            "None of the inputs of function are tensors, which not need use recompute!")
    for arg in args:
        if isinstance(arg, (tuple, list)):
            for data in arg:
                if isinstance(data, Tensor):
                    logger.info("For recompute block {}, tensor input in Tuple or list "
                                "will not calculate grads!".format(block))
                    break


asnycswap_registry.register(asnycswap_generator)

__all__ = ['asnycswap']
__all__.sort()
