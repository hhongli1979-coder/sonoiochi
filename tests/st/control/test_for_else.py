import mindspore as ms
from mindspore import nn
from mindspore.nn import Cell
from mindspore import Tensor
import numpy as np
from mindspore._extends.parse import compile_config

ms.set_context(mode=ms.GRAPH_MODE)

def test_for_else_basic_without_half_unroll():
    """
    Feature: test for else statement in for loop.
    Description: test for else statement in for loop without half unroll.
    Expectation: success.
    """
    compile_config.FOR_HALF_UNROLL = ' '
    class ForLoopBasic(Cell):
        def __init__(self):
            super().__init__()
            self.array = (Tensor(np.array(2).astype(np.int32)), Tensor(np.array(3).astype(np.int32)))

        def construct(self, x):
            output = x
            for i in self.array:
                output += i
            else:
                output += Tensor(np.array(4).astype(np.int32))
            return output

    net = ForLoopBasic()
    x = Tensor(np.array(1).astype(np.int32))
    output = net(x)
    assert output.asnumpy() == 1+2+3+4


def test_for_else_basic_with_half_unroll():
    """
    Feature: test for else statement in for loop.
    Description: test for else statement in for loop with half unroll.
    Expectation: success.
    """
    compile_config.FOR_HALF_UNROLL = 1
    class ForLoopBasic(Cell):
        def __init__(self):
            super().__init__()
            self.array = (Tensor(np.array(2).astype(np.int32)), Tensor(np.array(3).astype(np.int32)))

        def construct(self, x):
            output = x
            for i in self.array:
                output += i
            else:
                output += Tensor(np.array(4).astype(np.int32))
            return output

    net = ForLoopBasic()
    x = Tensor(np.array(1).astype(np.int32))
    output = net(x)
    assert output.asnumpy() == 1+2+3+4
    compile_config.FOR_HALF_UNROLL = ' '

def test_for_else_basic_without_half_unroll_with_break():
    """
    Feature: test for else statement in for loop.
    Description: test for else statement in for loop without half unroll with break.
    Expectation: success.
    """
    compile_config.FOR_HALF_UNROLL = ' '
    class ForLoopBasicAndBreak(Cell):
        def __init__(self):
            super().__init__()
            self.array = (Tensor(np.array(2).astype(np.int32)), Tensor(np.array(3).astype(np.int32)))


        def construct(self, x):
            output = x
            for i in self.array:
                if i >= 3:
                    break
                output += i
            else:
                output += Tensor(np.array(4).astype(np.int32))
            return output

    net = ForLoopBasicAndBreak()
    x = Tensor(np.array(1).astype(np.int32))
    output = net(x)
    assert output.asnumpy() == 1+2


def test_for_else_basic_with_half_unroll_with_break():
    """
    Feature: test for else statement in for loop.
    Description: test for else statement in for loop with half unroll with break.
    Expectation: success.
    """
    compile_config.FOR_HALF_UNROLL = 1
    class ForLoopBasicAndBreak(Cell):
        def __init__(self):
            super().__init__()
            self.array = (Tensor(np.array(2).astype(np.int32)), Tensor(np.array(3).astype(np.int32)))
        def construct(self, x):
            output = x
            for i in self.array:
                if i >= 3:
                    break
                output += i
            else:
                output += Tensor(np.array(4).astype(np.int32))
            return output

    net = ForLoopBasicAndBreak()
    x = Tensor(np.array(1).astype(np.int32))
    output = net(x)
    assert output.asnumpy() == 1+2
    compile_config.FOR_HALF_UNROLL = ' '


def test_for_else_basic_without_half_unroll_with_continue():
    """
    Feature: test for else statement in for loop.
    Description: test for else statement in for loop without half unroll with continue.
    Expectation: success.
    """
    compile_config.FOR_HALF_UNROLL = ' '
    class ForLoopBasicAndContinue(Cell):
        def __init__(self):
            super().__init__()
            self.array = (Tensor(np.array(2).astype(np.int32)), Tensor(np.array(3).astype(np.int32)))

        def construct(self, x):
            output = x
            for i in self.array:
                if i >= 3:
                    continue
                output += i
            else:
                output += Tensor(np.array(4).astype(np.int32))
            return output


    net = ForLoopBasicAndContinue()
    x = Tensor(np.array(1).astype(np.int32))
    output = net(x)
    assert output.asnumpy() == 1+2+4


def test_for_else_basic_with_half_unroll_with_continue():
    """
    Feature: test for else statement in for loop.
    Description: test for else statement in for loop with half unroll with continue.
    Expectation: success.
    """
    compile_config.FOR_HALF_UNROLL = 1
    class ForLoopBasicAndContinue(Cell):
        def __init__(self):
            super().__init__()
            self.array = (Tensor(np.array(2).astype(np.int32)), Tensor(np.array(3).astype(np.int32)))


        def construct(self, x):
            output = x
            for i in self.array:
                if i >= 3:
                    continue
                output += i
            else:
                output += Tensor(np.array(4).astype(np.int32))
            return output

    net = ForLoopBasicAndContinue()
    x = Tensor(np.array(1).astype(np.int32))
    output = net(x)
    assert output.asnumpy() == 1+2+4
    compile_config.FOR_HALF_UNROLL = ' '

def test_for_else_basic_without_half_unroll_with_nested_for():
    """
    Feature: test for else statement in for loop.
    Description: test for else statement in for loop without half unroll with nested for.
    Expectation: success.
    """
    compile_config.FOR_HALF_UNROLL = ' '
    class ForLoopBasicAndNestedFor(Cell):
        def __init__(self):
            super().__init__()
            self.array = (Tensor(np.array(2).astype(np.int32)), Tensor(np.array(3).astype(np.int32)))


        def construct(self, x):
            output = x
            for i in self.array:
                for j in self.array:
                    output += i*j
                else:
                    output += Tensor(np.array(4).astype(np.int32))
            else:
                output += Tensor(np.array(4).astype(np.int32))
            return output

    net = ForLoopBasicAndNestedFor()
    x = Tensor(np.array(1).astype(np.int32))
    output = net(x)
    assert output.asnumpy() == 1+2*2+2*3+3*2+3*3+4+4+4

def test_for_else_basic_with_half_unroll_with_nested_for():
    """
    Feature: test for else statement in for loop.
    Description: test for else statement in for loop with half unroll with nested for.
    Expectation: success.
    """
    compile_config.FOR_HALF_UNROLL = 1
    class ForLoopBasicAndNestedFor(Cell):
        def __init__(self):
            super().__init__()
            self.array = (Tensor(np.array(2).astype(np.int32)), Tensor(np.array(3).astype(np.int32)))

        def construct(self, x):
            output = x
            for i in self.array:
                for j in self.array:
                    output += i*j
                else:
                    output += Tensor(np.array(4).astype(np.int32))
            else:
                output += Tensor(np.array(4).astype(np.int32))
            return output

    net = ForLoopBasicAndNestedFor()
    x = Tensor(np.array(1).astype(np.int32))
    output = net(x)
    assert output.asnumpy() == 1+2*2+2*3+3*2+3*3+4+4+4
    compile_config.FOR_HALF_UNROLL = ' '
