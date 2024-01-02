import pytest
import mindspore as ms
import mindspore.nn as nn
from mindspore import Tensor, jit, context
from mindspore import dtype as mstype

context.set_context(mode=context.GRAPH_MODE)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_not_defined_variable_in_if_else():
    """
    Feature: use undefined variables in if.
    Description: local variable referenced before assignment.
    Expectation: Raises UnboundLocalError.
    """
    @jit
    def func(x):
        if x > x * 3:
            y = x * 2  # pylint: disable=W0612
        else:
            z = x * 3
        x = z - 2
        return x
    context.set_context(mode=context.GRAPH_MODE)
    x = Tensor([3], ms.float32)
    out = func(x)
    print("out:", out)
    assert out == 7


@pytest.mark.level0
@pytest.mark.platform_x86_gpu
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_not_defined_variable_in_if_else_2():
    """
    Feature: use undefined variables in if.
    Description: local variable referenced before assignment.
    Expectation: Raises UnboundLocalError.
    """
    @jit
    def func(x):
        if x < x * 3:
            y = x * 2  # pylint: disable=W0612
        else:
            z = x * 3
        x = z - 2
        return x
    with pytest.raises(UnboundLocalError) as info:
        x = Tensor([3], ms.float32)
        out = func(x)
        print("out:", out)
    assert "local variable 'z' referenced before assignment" in str(info.value)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_not_defined_variable_in_for():
    """
    Feature: use undefined variables in if.
    Description: local variable referenced before assignment.
    Expectation: Raises UnboundLocalError.
    """
    @jit
    def func(x):
        for i in range(len(x)):
            if i > 2:
                y = x + 3  # pylint: disable=W0612
            else:
                z = x - 3
        return x, z

    x = Tensor([3], ms.float32)
    out = func(x)
    print("out:", out)
    assert out == (3, 0)


@pytest.mark.skip(reason="Do not support yet")
@pytest.mark.level0
@pytest.mark.platform_x86_gpu
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_not_defined_variable_in_if_and_if():
    """
    Feature: use undefined variables in if.
    Description: local variable referenced before assignment.
    Expectation: Raises UnboundLocalError.
    """
    @jit
    def func(x):
        if x > 2:
            y = x * 2
            z = y + 2
        else:
            z = x - 3
        z = x + z
        if x > 2:
            z = y * 3
        return x, z

    x = Tensor([3], ms.float32)
    out = func(x)
    print("out:", out)
    assert out == (3, 18)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_use_local_variable_in_if_true_branch():
    """
    Feature: use undefined variables in if.
    Description: local variable 'y' referenced before assignment.
    Expectation: Raises UnboundLocalError.
    """
    class Net(nn.Cell):
        def construct(self, x):
            if x < 0:
                y = 0
            return y

    net = Net()
    with pytest.raises(UnboundLocalError) as err:
        net(Tensor([1], mstype.float32))
    assert "local variable 'y' referenced before assignment"in str(err.value)


@pytest.mark.level0
@pytest.mark.platform_x86_gpu
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_use_local_variable_in_if_false_branch():
    """
    Feature: use undefined variables in if.
    Description: local variable 'y' referenced before assignment.
    Expectation: Raises UnboundLocalError.
    """
    class Net(nn.Cell):
        def construct(self, x):
            if x < 0:
                print(x)
            else:
                y = 0
            return y

    net = Net()
    out = net(Tensor([1], mstype.float32))
    assert out == 0
