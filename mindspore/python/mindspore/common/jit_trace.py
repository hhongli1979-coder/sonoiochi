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

"""JIT Context for trace JIT."""

from functools import wraps
from mindspore import log as logger
from mindspore.common.api import _convert_python_data
from mindspore.common.jit_context import JitContext, set_jit_context
from mindspore._checkparam import is_stub_tensor
from mindspore._c_expression import TraceRecorder as tr
from mindspore._c_expression import GraphExecutor_


class TraceJitContext(JitContext):
    def __init__(self):
        JitContext.__init__(self)

    def run_op(self, prim, prim_res, *args):
        logger.debug(f'prim: {prim}, args: {args}, prim_res: {prim_res}')
        convert_stub_tensor = lambda x: x.stub_sync() if is_stub_tensor(x) else x
        args = tuple(convert_stub_tensor(arg) for arg in args)
        tr.get_instance().new_node(prim, prim_res, *args)
        return prim_res


_trace_jit_context = TraceJitContext()
_trace_compile_cache = set()
_graph_executor = GraphExecutor_.get_instance()



def jit_trace(fn):
    """
    Create a callable MindSpore graph from a Python function by trace method.

    This allows the MindSpore runtime to apply optimizations based on traced func graph.

    Args:
        fn (Function): The Python function that will be run as a graph. Default: ``None`` .

    Returns:
        Function, if `fn` is not None, returns a callable function that will execute the compiled function; If `fn` is
        None, returns a decorator and when this decorator invokes with a single `fn` argument, the callable function is
        equal to the case when `fn` is not None.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import numpy as np
        >>> from mindspore import Tensor
        >>> from mindspore import jit_trace
        ...
        >>> x = Tensor(np.ones([1, 1, 3, 3]).astype(np.float32))
        >>> y = Tensor(np.ones([1, 1, 3, 3]).astype(np.float32))
        ...
        >>> # To create a callable MindSpore graph by calling decorator @jit_trace
        >>> def tensor_add(x, y):
        ...     z = x + y
        ...     return z
        ...
        >>> tensor_add_graph = jit_trace(fn=tensor_add)
        >>> out = tensor_add_graph(x, y)
    """

    @wraps(fn)
    def jit_trace_wrap(*args, **kwargs):
        # Start trace process.
        if kwargs:
            bound_arguments = inspect.signature(fn).bind(*args, **kwargs)
            bound_arguments.apply_defaults()
            args = bound_arguments.args
            kwargs = bound_arguments.kwargs
        jit_args = args[1:] if hasattr(args[0], fn.__name__) else args

        obj = args[0]
        generate_name = fn.__module__
        if hasattr(obj, fn.__name__):  # Add class name for Cell.
            generate_name = generate_name + "." + obj.__class__.__name__
        generate_name = generate_name + "." + fn.__name__ + "." + str(id(fn))
        if hasattr(obj, fn.__name__):  # Add create time for Cell.
            generate_name = generate_name  + '.created_' + str(args[0].create_time)

        new_compile = _jit_trace_begin(generate_name, *jit_args)
        if new_compile:
            fn_res = fn(*args, **kwargs)
            line_str = fn.__code__.co_filename + ":" + str(fn.__code__.co_firstlineno)
            logger.debug(f'fn: {fn}, fn_res: {fn_res}, line: {line_str}')
            output = _jit_trace_end(fn_res)  # Use fn's output to build func graph's output.
        else:
            output = _jit_trace_end(None)  # Run with compilation.
        logger.debug(f'output: {output}')
        return output

    return jit_trace_wrap


def _jit_trace_begin(fn_name, *args):
    """
    Start to build a MindIR func graph for a code snippet by trace method.

    This allows the MindSpore runtime to apply optimizations based on traced func graph.

    Note:
        Use it with `_jit_trace_end` cooperatively.

    Also see: :func:`_jit_trace_end`.

    Args:
        fn_name (str): The name of func graph to be built.
        args (tuple): The arguments of func graph.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import numpy as np
        >>> from mindspore import Tensor
        >>> from mindspore.common.jit_trace import _jit_trace_begin, _jit_trace_end
        ...
        >>> x = Tensor(np.ones([1, 1, 3, 3]).astype(np.float32))
        >>> y = Tensor(np.ones([1, 1, 3, 3]).astype(np.float32))
        >>> def tensor_add(x, y):
        ...     _jit_trace_begin(x, y)
        ...     z = x + y
        ...     z = _jit_trace_end(z)
        ...     return z
        ...
        >>> out = tensor_add(x, y)
    """
    logger.debug(f'_jit_trace_begin, args: {args}')
    set_jit_context(_trace_jit_context)
    convert_stub_tensor = lambda x: x.stub_sync() if is_stub_tensor(x) else x
    args = tuple(convert_stub_tensor(arg) for arg in args)
    for arg in args:
        logger.debug(f'_jit_trace_begin, arg: {arg}, {type(arg)}')

    # Generate phase for compile pipeline.
    key = _graph_executor.generate_arguments_key(None, args, dict(), False)

    phase = fn_name + '.' + str(key)
    logger.debug(f'phase: {phase}')
    # Compiled before, just run.
    if phase in _trace_compile_cache:
        logger.debug('Had compiled, just run.')
        _trace_jit_context.compiled = True
        _trace_jit_context.result = _convert_python_data(_graph_executor(args, phase))
        logger.debug(f'_trace_jit_context.result: {_trace_jit_context.result}')
        return False
    logger.debug('Start compiling...')
    tr.get_instance().begin_graph(fn_name, phase, *args)
    _trace_compile_cache.add(phase)
    return True


def _jit_trace_end(*output_args):
    """
    Finish building a MindIR func graph for a code snippet by trace method.

    This allows the MindSpore runtime to apply optimizations based on traced func graph.

    Note:
        Use it with `_jit_trace_begin` cooperatively.

    Also see: :func:`_jit_trace_begin`.

    Args:
        output_args (tuple): The output of func graph.

    Returns:
        The same as args `output_args`.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import numpy as np
        >>> from mindspore import Tensor
        >>> from mindspore.common.jit_trace import _jit_trace_begin, _jit_trace_end
        ...
        >>> x = Tensor(np.ones([1, 1, 3, 3]).astype(np.float32))
        >>> y = Tensor(np.ones([1, 1, 3, 3]).astype(np.float32))
        >>> def tensor_add(x, y):
        ...     _jit_trace_begin(x, y)
        ...     z = x + y
        ...     z = _jit_trace_end(z)
        ...     return z
        ...
        >>> out = tensor_add(x, y)
    """
    if _trace_jit_context.compiled:
        output = _trace_jit_context.result
        logger.debug(f'_jit_trace_end, jit output: {output}')
    else:
        logger.debug(f'_jit_trace_end, output_args: {output_args}')
        tr.get_instance().end_graph(*output_args)
        output = output_args[0] if len(output_args) == 1 else output_args
    set_jit_context(None)
    _trace_jit_context.compiled = False
    return output
