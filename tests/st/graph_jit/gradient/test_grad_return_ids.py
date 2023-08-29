import os
from copy import deepcopy

import numpy as onp
import pytest
import torch

from mindspore import jit, context, ops
from mindspore.common import Parameter, Tensor, dtype
from mindspore.nn import Cell

from share.compare_base import comparebase


_IR_DUMP_PATH = os.path.join(
    os.path.expanduser("~"), ".cache/mindspore/ir_dump")


def get_ir_dump_path(name):
    p = deepcopy(_IR_DUMP_PATH)
    p = os.path.join(p, name)
    return p


def compare_ms_and_torch(expect, me):
    loss = 0.0001
    for t, m in zip(expect, me):
        npt = t.detach().numpy()
        npm = m.asnumpy()
        comparebase.compare_nparray(npt, npm, loss, loss)


class GradFactory:
    def __init__(self, shape, pos, weight):
        npw = onp.random.randn(*shape)
        npb = onp.random.randn(*shape)
        self.net = Net(npw, npb)
        self.tet = Tet(npw, npb)
        self.npx = onp.random.randn(*shape)
        self.npy = onp.random.randn(*shape)
        self.nps = onp.ones(shape)
        self.pos = pos
        self.weight = weight
        self.loss = 0.0001

    def get_mindspore_grad(self):
        get = []
        if self.pos is None:
            pass
        elif isinstance(self.pos, int):
            get.append(self.pos)
        else:
            get.extend(self.pos)
        real_weights = []
        if self.weight is not None:
            if 'w' in self.weight:
                real_weights.append(self.net.w)
                get.append(self.net.w)
            if 'b' in self.weight:
                real_weights.append(self.net.b)
                get.append(self.net.b)
            self.weight = real_weights

        grad_net = Grad(self.net,
                        self.pos, self.weight, get)
        x = Tensor(self.npx, dtype.float32)
        y = Tensor(self.npy, dtype.float32)
        grads = grad_net(x, y)
        return grads

    def get_pytorch_grad(self):
        x = torch.tensor(self.npx,
                         dtype=torch.float, requires_grad=True)
        y = torch.tensor(self.npy,
                         dtype=torch.float, requires_grad=True)
        inputs = [x, y]
        s = torch.tensor(self.nps,
                         dtype=torch.float, requires_grad=False)
        out = self.tet(x, y)
        out.backward(s)
        grads = []
        if self.pos is None:
            pass
        elif isinstance(self.pos, int):
            grads.append(inputs[self.pos].grad)
        else:
            igrads = [inputs[p].grad for p in self.pos]
            grads.extend(igrads)
        if self.weight is not None:
            if 'w' in self.weight:
                grads.append(self.tet.w.grad)
            if 'b' in self.weight:
                grads.append(self.tet.b.grad)
        return grads

# condition1, network construct


class Net(Cell):
    def __init__(self, w, b):
        super().__init__()
        mw = Tensor(w, dtype.float32)
        mb = Tensor(b, dtype.float32)
        self.w = Parameter(mw, name='w')
        self.b = Parameter(mb, name='b')

    def construct(self, x, y):
        out = self.w * x + self.b + y
        return out


# condition2, grad class construct
class Grad(Cell):
    def __init__(self, net, pos, param, get):
        super().__init__()
        self.net = net
        self.pos = pos
        self.param = param
        self.get = get

    def construct(self, x, y):
        grad_net = ops.grad(self.net, self.pos, self.param, return_ids=True)
        grads = grad_net(x, y)
        out = []
        for i in self.get:
            grad = ops.get_grad(grads, i)
            out.append(grad)
        return out


class Tet(torch.nn.Module):
    def __init__(self, w, b):
        super().__init__()
        tw = torch.tensor(w, dtype=torch.float)
        tb = torch.tensor(b, dtype=torch.float)
        self.w = torch.nn.parameter.Parameter(tw, requires_grad=True)
        self.b = torch.nn.parameter.Parameter(tb, requires_grad=True)

    def forward(self, x, y):
        out = self.w * x + self.b + y
        return out


def grad_return_ids_pos0():
    fact = GradFactory(shape=(3, 4), pos=0, weight=None)
    ms_grad = fact.get_mindspore_grad()
    torch_grad = fact.get_pytorch_grad()
    return torch_grad, ms_grad


def grad_return_ids_pos01():
    fact = GradFactory(shape=(5, 4), pos=(0, 1), weight=None)
    ms_grad = fact.get_mindspore_grad()
    torch_grad = fact.get_pytorch_grad()
    return torch_grad, ms_grad


def grad_return_ids_weight_w():
    fact = GradFactory(shape=(2, 4), pos=None, weight=['w'])
    ms_grad = fact.get_mindspore_grad()
    torch_grad = fact.get_pytorch_grad()
    return torch_grad, ms_grad


def grad_return_ids_weight_wb():
    fact = GradFactory(shape=(2, 5, 3), pos=None, weight=['w', 'b'])
    ms_grad = fact.get_mindspore_grad()
    torch_grad = fact.get_pytorch_grad()
    return torch_grad, ms_grad


def grad_return_ids_pos_weight():
    fact = GradFactory(shape=(2, 3, 4), pos=None, weight=('w', 'b'))
    ms_grad = fact.get_mindspore_grad()
    torch_grad = fact.get_pytorch_grad()
    return torch_grad, ms_grad


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [grad_return_ids_pos0])
def test_grad_return_ids_pos0_graph(func):
    """
    Feature:
        Validate the computation of gradients at position 0 in graph mode.

    Description:
        1. Initialize a neural network with the equation: w * x + y + b.
        2. Compute the gradient at position 0.
        3. Retrieve the calculated gradient at position 0.

    Expectation:
        The neural network should execute without errors.
        The computed gradient should match the reference gradient from PyTorch.
    """

    # condition1
    jit(Net.construct, mode="PIJit")
    context.set_context(mode=context.GRAPH_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_pos0_graph_condition1"))
    torch_grad, ms_grad = func()
    compare_ms_and_torch(torch_grad, ms_grad)
    # condition2
    jit(Grad.construct, mode="PIJit")
    context.set_context(mode=context.GRAPH_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_pos0_graph_condition2"))
    torch_grad_jit, ms_grad_jit = func()
    compare_ms_and_torch(torch_grad_jit, ms_grad_jit)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [grad_return_ids_pos0])
def test_grad_return_ids_pos0_pynative(func):
    """
    Feature:
        Validate the computation of gradients at position 0 in Pynative mode.

    Description:
        1. Initialize a neural network with the equation: w * x + y + b.
        2. Compute the gradient at position 0.
        3. Retrieve the calculated gradient at position 0.

    Expectation:
        The neural network should execute without errors.
        The computed gradient should match the reference gradient from PyTorch.
    """

    # condition1
    jit(Net.construct, mode="PIJit")
    context.set_context(mode=context.PYNATIVE_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_pos0_pynative_condition1"))
    torch_grad, ms_grad = func()
    compare_ms_and_torch(torch_grad, ms_grad)
    # condition2
    jit(Grad.construct, mode="PIJit")
    context.set_context(mode=context.PYNATIVE_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_pos0_pynative_condition2"))
    torch_grad_jit, ms_grad_jit = func()
    compare_ms_and_torch(torch_grad_jit, ms_grad_jit)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [grad_return_ids_pos01])
def test_grad_return_ids_pos01_graph(func):
    """
    Feature:
        Validate the computation of gradients at positions 0 and 1 in graph mode.

    Description:
        1. Initialize a neural network with the equation: w * x + y + b.
        2. Compute the gradient at positions 0 and 1.
        3. Retrieve the calculated gradients at positions 0 and 1.

    Expectation:
        The neural network should execute without errors.
        The computed gradients should match the reference gradients from PyTorch.
    """

    jit(Net.construct, mode="PIJit")
    context.set_context(mode=context.GRAPH_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_pos01_graph_condition1"))
    # function
    torch_grad, ms_grad = func()
    compare_ms_and_torch(torch_grad, ms_grad)
    # method
    jit(Grad.construct, mode="PIJit")
    context.set_context(mode=context.GRAPH_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_pos01_graph_condition2"))
    torch_grad_jit, ms_grad_jit = func()
    compare_ms_and_torch(torch_grad_jit, ms_grad_jit)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [grad_return_ids_pos01])
def test_grad_return_ids_pos01_pynative(func):
    """
    Feature:
        Validate the computation of gradients at positions 0 and 1 in Pynative mode.

    Description:
        1. Initialize a neural network with the equation: w * x + y + b.
        2. Compute the gradient at positions 0 and 1.
        3. Retrieve the calculated gradients at positions 0 and 1.

    Expectation:
        The neural network should execute without errors.
        The computed gradients should match the reference gradients from PyTorch.
    """

    # condition1
    jit(Net.construct, mode="PIJit")
    context.set_context(mode=context.PYNATIVE_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_pos01_pynative_condition1"))
    torch_grad, ms_grad = func()
    compare_ms_and_torch(torch_grad, ms_grad)
    # condition2
    jit(Grad.construct, mode="PIJit")
    context.set_context(mode=context.PYNATIVE_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_pos01_pynative_condition2"))
    torch_grad_jit, ms_grad_jit = func()
    compare_ms_and_torch(torch_grad_jit, ms_grad_jit)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [grad_return_ids_weight_w])
def test_grad_return_ids_weight_w_graph(func):
    """
    Feature:
        Validate the computation of gradients for parameter w in graph mode.

    Description:
        1. Initialize a neural network with the equation: w * x + y + b.
        2. Compute the gradient for weights w.
        3. Retrieve the calculated gradients for parameters w and b.

    Expectation:
        The neural network should execute without errors.
        The computed gradient should match the reference gradient from PyTorch.
    """

    jit(Net.construct, mode="PIJit")
    context.set_context(mode=context.GRAPH_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_weight_w_graph_condition1"))
    # function
    torch_grad, ms_grad = func()
    compare_ms_and_torch(torch_grad, ms_grad)
    # method
    jit(Grad.construct, mode="PIJit")
    context.set_context(mode=context.GRAPH_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_weight_w_graph_condition2"))
    torch_grad_jit, ms_grad_jit = func()
    compare_ms_and_torch(torch_grad_jit, ms_grad_jit)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [grad_return_ids_weight_w])
def test_grad_return_ids_weight_w_pynative(func):
    """
    Feature:
        Validate the computation of gradients for parameter w in Pynative mode.

    Description:
        1. Initialize a neural network with the equation: w * x + y + b.
        2. Compute the gradient for weights w.
        3. Retrieve the calculated gradients for parameters w and b.

    Expectation:
        The neural network should execute without errors.
        The computed gradient should match the reference gradient from PyTorch.
    """
    # function
    jit(Net.construct, mode="PIJit")
    context.set_context(mode=context.PYNATIVE_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_weight_w_pynative_condition1"))
    torch_grad, ms_grad = func()
    compare_ms_and_torch(torch_grad, ms_grad)
    # method
    jit(Grad.construct, mode="PIJit")
    context.set_context(mode=context.PYNATIVE_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_weight_w_pynative_condition2"))
    torch_grad_jit, ms_grad_jit = func()
    compare_ms_and_torch(torch_grad_jit, ms_grad_jit)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [grad_return_ids_weight_wb])
def test_grad_return_ids_weight_wb_graph(func):
    """
    Feature:
        Validate gradient computation for parameter w in graph mode.

    Description:
        1. Create a network: w * x + y + b.
        2. Compute the gradient for weights w.
        3. Retrieve the calculated gradient of parameter w.

    Expectation:
        The network should execute without errors.
        The computed gradient should match the reference gradient from PyTorch.
    """
    # function
    jit(Net.construct, mode="PIJit")
    context.set_context(mode=context.GRAPH_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_weight_wb_graph_condition1"))
    torch_grad, ms_grad = func()
    compare_ms_and_torch(torch_grad, ms_grad)
    # method
    jit(Grad.construct, mode="PIJit")
    context.set_context(mode=context.GRAPH_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_weight_wb_graph_condition2"))
    torch_grad_jit, ms_grad_jit = func()
    compare_ms_and_torch(torch_grad_jit, ms_grad_jit)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [grad_return_ids_weight_wb])
def test_grad_return_ids_weight_wb_pynative(func):
    """
    Feature:
        Validate gradient computation for parameter w in Pynative mode.

    Description:
        1. Create a network: w * x + y + b.
        2. Compute the gradient for weights w.
        3. Retrieve the calculated gradient of parameter w.

    Expectation:
        The network should execute without errors.
        The computed gradient should match the reference gradient from PyTorch.
    """
    # function
    jit(Net.construct, mode="PIJit")
    context.set_context(mode=context.PYNATIVE_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_weight_wb_pynative_condition1"))
    torch_grad, ms_grad = func()
    compare_ms_and_torch(torch_grad, ms_grad)
    # method
    jit(Grad.construct, mode="PIJit")
    context.set_context(mode=context.PYNATIVE_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_weight_wb_pynative_condition2"))
    torch_grad_jit, ms_grad_jit = func()
    compare_ms_and_torch(torch_grad_jit, ms_grad_jit)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [grad_return_ids_pos_weight])
def test_grad_return_ids_pos_weight_graph(func):
    """
    Feature:
        Validate gradient computation for all inputs and weights in graph mode.

    Description:
        1. Create a network: w * x + y + b.
        2. Compute the gradient for all inputs and weights.
        3. Retrieve the calculated gradients of all parameters.

    Expectation:
        The network should execute without errors.
        The computed gradients should match the reference gradients from PyTorch.
    """
    jit(Net.construct, mode="PIJit")
    context.set_context(mode=context.GRAPH_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_pos_weight_graph_condition1"))
    # function
    torch_grad, ms_grad = func()
    compare_ms_and_torch(torch_grad, ms_grad)
    # method
    jit(Grad.construct, mode="PIJit")
    context.set_context(mode=context.GRAPH_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_pos_weight_graph_condition2"))
    torch_grad_jit, ms_grad_jit = func()
    compare_ms_and_torch(torch_grad_jit, ms_grad_jit)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('func', [grad_return_ids_pos_weight])
def test_grad_return_ids_pos_weight_pynative(func):
    """
    Feature:
        Validate gradient computation for all inputs and weights in Pynative mode.

    Description:
        1. Create a network: w * x + y + b.
        2. Compute the gradient for all inputs and weights.
        3. Retrieve the calculated gradients of all parameters.

    Expectation:
        The network should execute without errors.
        The computed gradients should match the reference gradients from PyTorch.
    """
    jit(Net.construct, mode="PIJit")
    context.set_context(mode=context.PYNATIVE_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_pos_weight_pynative_condition1"))
    # function
    torch_grad, ms_grad = func()
    compare_ms_and_torch(torch_grad, ms_grad)
    # method
    jit(Net.construct, mode="PIJit")
    context.set_context(mode=context.PYNATIVE_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_pos_weight_pynative_condition2"))
    torch_grad_jit, ms_grad_jit = func()
    compare_ms_and_torch(torch_grad_jit, ms_grad_jit)
