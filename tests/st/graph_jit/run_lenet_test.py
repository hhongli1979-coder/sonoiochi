"""LeNet."""
import pytest
import numpy as onp
import mindspore.nn as nn
from mindspore.common.initializer import Normal
from mindspore import GraphJit, context, Tensor, jit
from mindspore import numpy as np
from mindspore.ops import operations as P
import os


def match_array(actual, expected, error=0, err_msg=''):
    if isinstance(actual, int):
        actual = onp.asarray(actual)

    if isinstance(expected, (int, tuple)):
        expected = onp.asarray(expected)

    if error > 0:
        onp.testing.assert_almost_equal(actual, expected, decimal=error, err_msg=err_msg)
    else:
        onp.testing.assert_equal(actual, expected, err_msg=err_msg)


cfg = {
    "replace_nncell_by_construct": False,
    "print_after_all": False,
    "print_bb": False,
    "print_last_frame_if_break_graph": False,
    "MAX_INLINE_DEPTH": 10,
    "allowed_inline_modules": ["mindspore"],  # buildsubgraph
}


class LeNet5Org(nn.Cell):
    """
    Lenet network

    Args:
        num_class (int): Number of classes. Default: 10.
        num_channel (int): Number of channels. Default: 1.

    Returns:
        Tensor, output tensor
    Examples:
        >>> LeNet(num_class=10)

    """

    def __init__(self, num_class=10, num_channel=1, include_top=True):
        super(LeNet5Org, self).__init__()
        self.conv1 = nn.Conv2d(num_channel, 6, 5, pad_mode='valid')
        self.conv2 = nn.Conv2d(6, 16, 5, pad_mode='valid')
        self.relu = nn.ReLU()
        self.max_pool2d = nn.MaxPool2d(kernel_size=2, stride=2)
        self.include_top = include_top
        if self.include_top:
            self.flatten = nn.Flatten()
            self.fc1 = nn.Dense(16 * 5 * 5, 120, weight_init=Normal(0.02))
            self.fc2 = nn.Dense(120, 84, weight_init=Normal(0.02))
            self.fc3 = nn.Dense(84, num_class, weight_init=Normal(0.02))

    def construct(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.max_pool2d(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.max_pool2d(x)
        if not self.include_top:
            return x
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class LeNet5(nn.Cell):
    """
    Lenet network

    Args:
        num_class (int): Number of classes. Default: 10.
        num_channel (int): Number of channels. Default: 1.

    Returns:
        Tensor, output tensor
    Examples:
        >>> LeNet(num_class=10)

    """

    def __init__(self, num_class=10, num_channel=1, include_top=True):
        super(LeNet5, self).__init__()
        self.conv1 = nn.Conv2d(num_channel, 6, 5, pad_mode='valid')
        self.conv2 = nn.Conv2d(6, 16, 5, pad_mode='valid')
        self.relu = nn.ReLU()
        self.max_pool2d = nn.MaxPool2d(kernel_size=2, stride=2)
        self.include_top = include_top
        if self.include_top:
            self.flatten = nn.Flatten()
            self.fc1 = nn.Dense(16 * 5 * 5, 120, weight_init=Normal(0.02))
            self.fc2 = nn.Dense(120, 84, weight_init=Normal(0.02))
            self.fc3 = nn.Dense(84, num_class, weight_init=Normal(0.02))

    @jit
    def construct(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.max_pool2d(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.max_pool2d(x)
        if not self.include_top:
            return x
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class LeNet5Jit(nn.Cell):
    """
    Lenet network

    Args:
        num_class (int): Number of classes. Default: 10.
        num_channel (int): Number of channels. Default: 1.

    Returns:
        Tensor, output tensor
    Examples:
        >>> LeNet(num_class=10)

    """

    def __init__(self, num_class=10, num_channel=1, include_top=True):
        super(LeNet5Jit, self).__init__()
        self.conv1 = nn.Conv2d(num_channel, 6, 5, pad_mode='valid')
        self.conv2 = nn.Conv2d(6, 16, 5, pad_mode='valid')
        self.relu = nn.ReLU()
        self.max_pool2d = nn.MaxPool2d(kernel_size=2, stride=2)
        self.include_top = include_top
        if self.include_top:
            self.flatten = nn.Flatten()
            self.fc1 = nn.Dense(16 * 5 * 5, 120, weight_init=Normal(0.02))
            self.fc2 = nn.Dense(120, 84, weight_init=Normal(0.02))
            self.fc3 = nn.Dense(84, num_class, weight_init=Normal(0.02))

    @GraphJit(config=cfg)
    def construct(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.max_pool2d(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.max_pool2d(x)
        if not self.include_top:
            return x
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def method_lenet(x):
    net = LeNet5Jit()
    res = net(x)
    return res


@GraphJit(config=cfg)
def func_lenet(x):
    net = LeNet5Org()
    res = net(x)
    return res


# jit
def ms_method_lenet(x):
    net = LeNet5()
    res = net(x)
    return res


def ms_func_lenet(x):
    num_class = 10
    num_channel = 1
    include_top = True
    conv1 = nn.Conv2d(num_channel, 6, 5, pad_mode='valid')
    conv2 = nn.Conv2d(6, 16, 5, pad_mode='valid')
    relu = nn.ReLU()
    max_pool2d = nn.MaxPool2d(kernel_size=2, stride=2)
    include_top = include_top
    if include_top:
        flatten = nn.Flatten()
        fc1 = nn.Dense(16 * 5 * 5, 120, weight_init=Normal(0.02))
        fc2 = nn.Dense(120, 84, weight_init=Normal(0.02))
        fc3 = nn.Dense(84, num_class, weight_init=Normal(0.02))

    x = conv1(x)
    x = relu(x)
    x = max_pool2d(x)
    x = conv2(x)
    x = relu(x)
    x = max_pool2d(x)
    if not include_top:
        return x
    x = flatten(x)
    x = relu(fc1(x))
    x = relu(fc2(x))
    x = fc3(x)
    return x


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [method_lenet])
@pytest.mark.parametrize('ms_func', [ms_method_lenet])
@pytest.mark.parametrize('x', [Tensor(np.ones((32, 1, 32, 32)).astype(np.float32) * 0.01)])
def test_method_lenet(func, ms_func, x):
    """
    Feature: ALL TO ALL
    Description: test cases for args support in PYNATIVE mode
    Expectation: the result match
    """
    os.environ["MS_JIT"] = '0'
    context.set_context(mode=context.GRAPH_MODE, save_graphs=True, save_graphs_path=("./lenet_method_GraphJit"))
    onp.random.seed(0)
    res = func(x)
    os.environ["MS_JIT"] = '1'
    context.set_context(mode=context.GRAPH_MODE, save_graphs=True, save_graphs_path=("./lenet_method"))
    onp.random.seed(0)
    ms_res = ms_func(x)
    match_array(res.asnumpy(), ms_res.asnumpy(), error=6, err_msg=str(ms_res))


@pytest.mark.level1
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [func_lenet])
@pytest.mark.parametrize('ms_func', [ms_func_lenet])
@pytest.mark.parametrize('x', [Tensor(np.ones((32, 1, 32, 32)).astype(np.float32) * 0.01)])
def test_func_lenet(func, ms_func, x):
    """
    Feature: ALL TO ALL
    Description: test cases for args support in PYNATIVE mode
    Expectation: the result match
    """
    os.environ["MS_JIT"] = '0'
    context.set_context(mode=context.GRAPH_MODE, save_graphs=True, save_graphs_path=("./lenet_function_GraphJit"))
    onp.random.seed(0)
    res = func(x)
    os.environ["MS_JIT"] = '1'
    context.set_context(mode=context.GRAPH_MODE, save_graphs=True, save_graphs_path=("./lenet_function"))
    onp.random.seed(0)
    ms_res = ms_func(x)
    match_array(res.asnumpy(), ms_res.asnumpy(), error=6, err_msg=str(ms_res))

