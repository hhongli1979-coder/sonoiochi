import pytest, os
import numpy as onp
import mindspore as ms
from mindspore import numpy as np
from mindspore import Tensor, jit, GraphJit, context
from mindspore.nn import Cell


'''
Test_SUMMARY:
    1. create a net, test switch subgraph expansion
    2. run the net
Expected Result:
    1. Pass the network
    2. the network forward and backward result match
'''


def match_array(actual, expected, error=0, err_msg=''):

    if isinstance(actual, int):
        actual = onp.asarray(actual)

    if isinstance(expected, (int, tuple)):
        expected = onp.asarray(expected)

    if error > 0:
        onp.testing.assert_almost_equal(
            actual, expected, decimal=error, err_msg=err_msg)
    else:
        onp.testing.assert_equal(actual, expected, err_msg=err_msg)


class IfWithCalculation(Cell):
    def __init__(self):
        super().__init__()
    
    def construct(self, x, y):
        if x > y:
            out = x + y
        elif x == y:
            out = x * y
        else:
            out = x - y
        return out

class IfElifWithCalculation2(Cell):
    def __init__(self):
        super().__init__()
    
    def construct(self, container, x, y):
        if container[0]:
            return 0
        elif container[1]:
            return 1
        elif container[2]:
            return 2
        elif container[3]:
            return 3
        else:
            return 4
        return out


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_ctrl_if_greater():
    """
    Feature: ALL TO ALL
    Description: test ctrl if with greater operation, compare jit and pijit
    Expectation: the result match
    """
    x = Tensor(1, ms.float32)
    y = Tensor(0, ms.float32)
    network = IfWithCalculation()
    os.environ["MS_JIT"] = '1'
    context.set_context(mode=context.GRAPH_MODE)
    out_jit = network(x, y)
    os.environ["MS_JIT"] = '0'
    context.set_context(mode=context.PYNATIVE_MODE)
    GraphJit(IfWithCalculation.construct)
    out_graphjit = network(x, y)
    match_array(out_jit, out_graphjit)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_ctrl_if_equal():
    """
    Feature: ALL TO ALL
    Description: test ctrl if with equal operation, compare jit and pijit
    Expectation: the result match
    """
    x = Tensor(1, ms.float32)
    y = Tensor(1, ms.float32)
    network = IfWithCalculation()
    os.environ["MS_JIT"] = '1'
    context.set_context(mode=context.GRAPH_MODE)
    out_jit = network(x, y)
    os.environ["MS_JIT"] = '0'
    context.set_context(mode=context.PYNATIVE_MODE)
    GraphJit(IfWithCalculation.construct)
    out_graphjit = network(x, y)
    match_array(out_jit, out_graphjit)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_ctrl_if_lower():
    """
    Feature: ALL TO ALL
    Description: test ctrl if with lower operation, compare jit and pijit
    Expectation: the result match
    """
    x = Tensor(0, ms.float32)
    y = Tensor(1, ms.float32)
    network = IfWithCalculation()
    os.environ["MS_JIT"] = '1'
    context.set_context(mode=context.GRAPH_MODE)
    out_jit = network(x, y)
    os.environ["MS_JIT"] = '0'
    context.set_context(mode=context.PYNATIVE_MODE)
    GraphJit(IfWithCalculation.construct)
    out_graphjit = network(x, y)
    match_array(out_jit, out_graphjit)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def IfElifWithCalculation1():
    """
    Feature: ALL TO ALL
    Description: test ctrl if elif, exit in first fetch , compare jit and pijit
    Expectation: the result match
    """
    x = Tensor([1,0,0,0], ms.float32)
    network = IfElifWithCalculation2()
    os.environ["MS_JIT"] = '1'
    context.set_context(mode=context.GRAPH_MODE)
    out_jit = network(x)
    os.environ["MS_JIT"] = '0'
    context.set_context(mode=context.PYNATIVE_MODE)
    GraphJit(IfElifWithCalculation2.construct)
    out_graphjit = network(x)
    match_array(out_jit, out_graphjit)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def IfElifWithCalculation2():
    """
    Feature: ALL TO ALL
    Description: test ctrl if elif, exit in second fetch , compare jit and pijit
    Expectation: the result match
    """
    x = Tensor([0,2,0,0], ms.float32)
    network = IfElifWithCalculation2()
    os.environ["MS_JIT"] = '1'
    context.set_context(mode=context.GRAPH_MODE)
    out_jit = network(x)
    os.environ["MS_JIT"] = '0'
    context.set_context(mode=context.PYNATIVE_MODE)
    GraphJit(IfElifWithCalculation2.construct)
    out_graphjit = network(x)
    match_array(out_jit, out_graphjit)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def IfElifWithCalculation3():
    """
    Feature: ALL TO ALL
    Description: test ctrl if elif, exit in third fetch , compare jit and pijit
    Expectation: the result match
    """
    x = Tensor([0,0,3,0], ms.float32)
    network = IfElifWithCalculation2()
    os.environ["MS_JIT"] = '1'
    context.set_context(mode=context.GRAPH_MODE)
    out_jit = network(x)
    os.environ["MS_JIT"] = '0'
    context.set_context(mode=context.PYNATIVE_MODE)
    GraphJit(IfElifWithCalculation2.construct)
    out_graphjit = network(x)
    match_array(out_jit, out_graphjit)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def IfElifWithCalculation4():
    """
    Feature: ALL TO ALL
    Description: test ctrl if elif, exit in forth fetch , compare jit and pijit
    Expectation: the result match
    """
    x = Tensor([0,0,0,4], ms.float32)
    network = IfElifWithCalculation2()
    os.environ["MS_JIT"] = '1'
    context.set_context(mode=context.GRAPH_MODE)
    out_jit = network(x)
    os.environ["MS_JIT"] = '0'
    context.set_context(mode=context.PYNATIVE_MODE)
    GraphJit(IfElifWithCalculation2.construct)
    out_graphjit = network(x)
    match_array(out_jit, out_graphjit)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def IfElifWithCalculation5():
    """
    Feature: ALL TO ALL
    Description: test ctrl if elif, exit in last fetch , compare jit and pijit
    Expectation: the result match
    """
    x = Tensor([0,0,0,0], ms.float32)
    network = IfElifWithCalculation2()
    os.environ["MS_JIT"] = '1'
    context.set_context(mode=context.GRAPH_MODE)
    out_jit = network(x)
    os.environ["MS_JIT"] = '0'
    context.set_context(mode=context.PYNATIVE_MODE)
    GraphJit(IfElifWithCalculation2.construct)
    out_graphjit = network(x)
    match_array(out_jit, out_graphjit)
