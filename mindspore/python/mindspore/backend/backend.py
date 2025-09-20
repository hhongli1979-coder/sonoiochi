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

"""Backend interfaces."""

from mindspore._c_expression import JitExecutor_, dump_kernel_graph, dump_exec_order, GraphFragment_
from mindspore.common.api import _get_args_for_run, _convert_python_data, _handle_func_args

class GraphFragment(GraphFragment_):
    """
    Represents the output by backend graph build.
    """
    def __init__(self, frag):        
        if frag is None or not isinstance(frag, GraphFragment_):
                raise TypeError(f"Expect input `frag` to be a GraphFragment_, but got {type(frag)}")
        GraphFragment_.__init__(self, frag)

    def __call__(self, *args):
        return super().__call__(args)
    
    def __repr__(self):
        return self.__str__()

    def id(self):
        return self.id_()

    def is_graph(self):
        return self.is_graph_()

    def py_key(self):
        return self.py_key_()

    def args_list(self):
        return self.args_list_()


def _graph_split(script_graph):
    """
    Split _ScriptGraph.

    Args:
        _ScriptGraph

    Returns:
    """
    outputs = JitExecutor_.get_instance().split_graph(script_graph.func_graph)
    fragments = []
    for arg in outputs:
        fragments.append(GraphFragment(arg))
    return fragments


class _BackendGraph:
    """
    Represents the output by backend graph build.
    """
    def __init__(self, backend_type, graph_id, func_graph, mutable_flags, phase, enable_tuple_broaden, func,
                 origin_cell):
        self.backend_type = backend_type
        self.graph_id = graph_id
        self.func_graph = func_graph
        self.mutable_flags = mutable_flags
        self.phase = phase
        self.enable_tuple_broaden = enable_tuple_broaden
        self.func = func
        self.origin_cell = origin_cell

    def print(self):
        kernel_graph_str = dump_kernel_graph(self.backend_type, self.graph_id)
        print(kernel_graph_str, flush=True)

    def print_exec_order(self):
        exec_order_str = dump_exec_order(self.backend_type, self.graph_id)
        print(exec_order_str, flush=True)


def _backend_build(script_graph):
    """
    Build backend graph from _ScriptGraph.

    Args:
        _ScriptGraph

    Returns:
        Tuple, return backend build result: backend type and backend graph id.
    """
    ret = JitExecutor_.get_instance().build_backend_graph(script_graph.func_graph)
    func_graph = script_graph.func_graph
    mutable_flags = script_graph.mutable_flags
    phase = script_graph.phase
    enable_tuple_broaden = script_graph.enable_tuple_broaden
    func = script_graph.func
    origin_cell = script_graph.origin_cell
    return _BackendGraph(ret[0], ret[1], func_graph, mutable_flags, phase, enable_tuple_broaden, func, origin_cell)


def _backend_run(backend_graph, *args, **kwargs):
    """
    Run backend graph with input.

    Args:
        _BackendGraph

    Returns:
        The graph running output.
    """
    if backend_graph.origin_cell:
        args = (backend_graph.origin_cell, ) + args
    args, kwargs = _handle_func_args(backend_graph.func, *args, **kwargs)
    args_list = args
    if backend_graph.origin_cell:
        args_list = args_list[1:]
    new_inputs = _get_args_for_run(backend_graph.enable_tuple_broaden, args_list, kwargs, backend_graph.mutable_flags)
    backend_type = backend_graph.backend_type
    graph_id = backend_graph.graph_id
    runner = JitExecutor_.get_instance().run_backend_graph
    ret = runner(backend_type, graph_id, backend_graph.func_graph, tuple(new_inputs), backend_graph.phase)
    return _convert_python_data(ret)

__all__ = ['_graph_split', '_backend_build', '_backend_run']
