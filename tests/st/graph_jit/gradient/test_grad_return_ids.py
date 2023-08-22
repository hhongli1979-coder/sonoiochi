import numpy as np
import pytest
from mindspore import jit, context, ops
import torch
import os
from mindspore.nn import Cell
from mindspore.common import Parameter, Tensor, dtype
from share.compare_base import comparebase
from copy import deepcopy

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
        npw = np.random.randn(*shape)
        npb = np.random.randn(*shape)
        self.net = Net(npw, npb)
        self.net_jit = NetJit(npw, npb)
        self.tet = Tet(npw, npb)
        self.npx = np.random.randn(*shape)
        self.npy = np.random.randn(*shape)
        self.nps = np.ones(shape)
        self.pos = pos
        self.weight = weight
        self.loss = 0.0001

    def get_mindspore_grad_condition1(self):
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
                real_weights.append(self.net_jit.w)
                get.append(self.net_jit.w)
            if 'b' in self.weight:
                real_weights.append(self.net_jit.b)
                get.append(self.net_jit.b)
            self.weight = real_weights

        grad_net = Grad(self.net_jit,
                        self.pos, self.weight, get)
        x = Tensor(self.npx, dtype.float32)
        y = Tensor(self.npy, dtype.float32)
        grads = grad_net(x, y)
        return grads

    def get_mindspore_grad_condition2(self):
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

        grad_net = GradJit(self.net,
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

# condition 1


class NetJit(Cell):
    def __init__(self, w, b):
        super().__init__()
        mw = Tensor(w, dtype.float32)
        mb = Tensor(b, dtype.float32)
        self.w = Parameter(mw, name='w')
        self.b = Parameter(mb, name='b')

    @jit(mode="PIJit")
    def construct(self, x, y):
        out = self.w * x + self.b + y
        return out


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


class GradJit(Cell):
    def __init__(self, net, pos, param, get):
        super().__init__()
        self.net = net
        self.pos = pos
        self.param = param
        self.get = get

    # condition 2
    @jit(mode="PIJit")
    def construct(self, x, y):
        # grad_net = self.net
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


def grad_return_ids_pos0_condition1():
    fact = GradFactory(shape=(3, 4), pos=0, weight=None)
    ms_grad = fact.get_mindspore_grad_condition1()
    torch_grad = fact.get_pytorch_grad()
    return torch_grad, ms_grad


def grad_return_ids_pos0_condition2():
    fact = GradFactory(shape=(3, 4), pos=0, weight=None)
    ms_grad = fact.get_mindspore_grad_condition2()
    torch_grad = fact.get_pytorch_grad()
    return torch_grad, ms_grad


def grad_return_ids_pos01_condition1():
    fact = GradFactory(shape=(5, 4), pos=(0, 1), weight=None)
    ms_grad = fact.get_mindspore_grad_condition1()
    torch_grad = fact.get_pytorch_grad()
    return torch_grad, ms_grad


def grad_return_ids_pos01_condition2():
    fact = GradFactory(shape=(5, 4), pos=(0, 1), weight=None)
    ms_grad = fact.get_mindspore_grad_condition2()
    torch_grad = fact.get_pytorch_grad()
    return torch_grad, ms_grad


def grad_return_ids_weight_w_condition1():
    fact = GradFactory(shape=(2, 4), pos=None, weight=['w'])
    ms_grad = fact.get_mindspore_grad_condition1()
    torch_grad = fact.get_pytorch_grad()
    return torch_grad, ms_grad


def grad_return_ids_weight_w_condition2():
    fact = GradFactory(shape=(2, 4), pos=None, weight=['w'])
    ms_grad = fact.get_mindspore_grad_condition2()
    torch_grad = fact.get_pytorch_grad()
    return torch_grad, ms_grad


def grad_return_ids_weight_wb_condition1():
    fact = GradFactory(shape=(2, 5, 3), pos=None, weight=['w', 'b'])
    ms_grad = fact.get_mindspore_grad_condition1()
    torch_grad = fact.get_pytorch_grad()
    return torch_grad, ms_grad


def grad_return_ids_weight_wb_condition2():
    fact = GradFactory(shape=(2, 5, 3), pos=None, weight=['w', 'b'])
    ms_grad = fact.get_mindspore_grad_condition2()
    torch_grad = fact.get_pytorch_grad()
    return torch_grad, ms_grad


def grad_return_ids_pos_weight_condition1():
    fact = GradFactory(shape=(2, 3, 4), pos=None, weight=('w', 'b'))
    ms_grad = fact.get_mindspore_grad_condition1()
    torch_grad = fact.get_pytorch_grad()
    return torch_grad, ms_grad


def grad_return_ids_pos_weight_condition2():
    fact = GradFactory(shape=(2, 3, 4), pos=None, weight=('w', 'b'))
    ms_grad = fact.get_mindspore_grad_condition2()
    torch_grad = fact.get_pytorch_grad()
    return torch_grad, ms_grad


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func_condition1', [grad_return_ids_pos0_condition1])
@pytest.mark.parametrize('ms_func_jit_condition2', [grad_return_ids_pos0_condition2])
def test_grad_return_ids_pos0_graph(ms_func_condition1, ms_func_jit_condition2):
    '''
    TEST_SUMMARY:
    Test Steps:
        1. create a net, w * x + y + b
        2. run grad pos=0
        3. get grad of pos 0
    Expected Result:
        1. the network run ok
        2. the result is the same as torch
    '''

    # condition1
    jit(NetJit.construct, mode="PIJit")
    os.environ["MS_JIT"] = '1'
    context.set_context(mode=context.GRAPH_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_pos0_graph_condition1"))
    torch_grad, ms_grad = ms_func_condition1()
    compare_ms_and_torch(torch_grad, ms_grad)
    # condition2
    jit(GradJit.construct, mode="PIJit")
    os.environ["MS_JIT"] = '1'
    context.set_context(mode=context.GRAPH_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_pos0_graph_condition2"))
    torch_grad_jit, ms_grad_jit = ms_func_jit_condition2()
    compare_ms_and_torch(torch_grad_jit, ms_grad_jit)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func_condition1', [grad_return_ids_pos0_condition1])
@pytest.mark.parametrize('ms_func_condition2', [grad_return_ids_pos0_condition2])
def test_grad_return_ids_pos0_pynative(ms_func_condition1, ms_func_condition2):
    '''
    TEST_SUMMARY:
    Test Steps:
        1. create a net, w * x + y + b
        2. run grad pos=0
        3. get grad of pos 0
    Expected Result:
        1. the network run ok
        2. the result is the same as torch
    '''

    # condition1
    jit(NetJit.construct, mode="PIJit")
    os.environ["MS_JIT"] = '0'
    context.set_context(mode=context.PYNATIVE_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_pos0_pynative_condition1"))
    torch_grad, ms_grad = ms_func_condition1()
    compare_ms_and_torch(torch_grad, ms_grad)
    # condition2
    jit(GradJit.construct, mode="PIJit")
    os.environ["MS_JIT"] = '0'
    context.set_context(mode=context.PYNATIVE_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_pos0_pynative_condition2"))
    torch_grad_jit, ms_grad_jit = ms_func_condition2()
    compare_ms_and_torch(torch_grad_jit, ms_grad_jit)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func_condition1', [grad_return_ids_pos01_condition1])
@pytest.mark.parametrize('ms_func_condition2', [grad_return_ids_pos01_condition2])
def test_grad_return_ids_pos01_graph(ms_func_condition1, ms_func_condition2):
    '''
    TEST_SUMMARY:
    Test Steps:
        1. create a net, w * x + y + b
        2. run grad pos = (0, 1)
        3. get grad of pos 0 and 1
    Expected Result:
        1. the network run ok
        2. the result is the same as torch
    '''

    jit(NetJit.construct, mode="PIJit")
    os.environ["MS_JIT"] = '1'
    context.set_context(mode=context.GRAPH_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_pos01_graph_condition1"))
    # function
    torch_grad, ms_grad = ms_func_condition1()
    compare_ms_and_torch(torch_grad, ms_grad)
    # method
    jit(GradJit.construct, mode="PIJit")
    os.environ["MS_JIT"] = '1'
    context.set_context(mode=context.GRAPH_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_pos01_graph_condition2"))
    torch_grad_jit, ms_grad_jit = ms_func_condition2()
    compare_ms_and_torch(torch_grad_jit, ms_grad_jit)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func_condition1', [grad_return_ids_pos01_condition1])
@pytest.mark.parametrize('ms_func_condition2', [grad_return_ids_pos01_condition2])
def test_grad_return_ids_pos01_pynative(ms_func_condition1, ms_func_condition2):
    '''
    TEST_SUMMARY:
    Test Steps:
        1. create a net, w * x + y + b
        2. run grad pos=0
        3. get grad of pos 0
    Expected Result:
        1. the network run ok
        2. the result is the same as torch
    '''

    # condition1
    jit(NetJit.construct, mode="PIJit")
    os.environ["MS_JIT"] = '0'
    context.set_context(mode=context.PYNATIVE_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_pos01_pynative_condition1"))
    torch_grad, ms_grad = ms_func_condition1()
    compare_ms_and_torch(torch_grad, ms_grad)
    # condition2
    jit(GradJit.construct, mode="PIJit")
    os.environ["MS_JIT"] = '0'
    context.set_context(mode=context.PYNATIVE_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_pos01_pynative_condition2"))
    torch_grad_jit, ms_grad_jit = ms_func_condition2()
    compare_ms_and_torch(torch_grad_jit, ms_grad_jit)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func_condition1', [grad_return_ids_weight_w_condition1])
@pytest.mark.parametrize('ms_func_condition2', [grad_return_ids_weight_w_condition2])
def test_grad_return_ids_weight_w_graph(ms_func_condition1, ms_func_condition2):
    '''
    TEST_SUMMARY:
    Test Steps:
        1. create a net, w * x + y + b
        2. run grad weights = net.w
        3. get grad of param w and b
    Expected Result:
        1. the network run ok
        2. the result is the same as torch
    '''

    jit(NetJit.construct, mode="PIJit")
    os.environ["MS_JIT"] = '1'
    context.set_context(mode=context.GRAPH_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_weight_w_graph_condition1"))
    # function
    torch_grad, ms_grad = ms_func_condition1()
    compare_ms_and_torch(torch_grad, ms_grad)
    # method
    jit(GradJit.construct, mode="PIJit")
    os.environ["MS_JIT"] = '1'
    context.set_context(mode=context.GRAPH_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_weight_w_graph_condition2"))
    torch_grad_jit, ms_grad_jit = ms_func_condition2()
    compare_ms_and_torch(torch_grad_jit, ms_grad_jit)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func', [grad_return_ids_weight_w_condition1])
@pytest.mark.parametrize('ms_func_jit', [grad_return_ids_weight_w_condition2])
def test_grad_return_ids_weight_w_pynative(ms_func, ms_func_jit):
    '''
    TEST_SUMMARY:
    Test Steps:
        1. create a net, w * x + y + b
        2. run grad weights = net.w
        3. get grad of param w and b
    Expected Result:
        1. the network run ok
        2. the result is the same as torch
    '''
    # function
    jit(NetJit.construct, mode="PIJit")
    os.environ["MS_JIT"] = '0'
    context.set_context(mode=context.PYNATIVE_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_weight_w_pynative_condition1"))
    torch_grad, ms_grad = ms_func()
    compare_ms_and_torch(torch_grad, ms_grad)
    # method
    jit(GradJit.construct, mode="PIJit")
    os.environ["MS_JIT"] = '0'
    context.set_context(mode=context.PYNATIVE_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_weight_w_pynative_condition2"))
    torch_grad_jit, ms_grad_jit = ms_func_jit()
    compare_ms_and_torch(torch_grad_jit, ms_grad_jit)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func_condition1', [grad_return_ids_weight_wb_condition1])
@pytest.mark.parametrize('ms_func_condition2', [grad_return_ids_weight_wb_condition2])
def test_grad_return_ids_weight_wb_graph(ms_func_condition1, ms_func_condition2):
    '''
    TEST_SUMMARY:
    Test Steps:
        1. create a net, w * x + y + b
        2. run grad weights = net.w
        3. get grad of param w
    Expected Result:
        1. the network run ok
        2. the result is the same as torch
    '''
    # function
    jit(NetJit.construct, mode="PIJit")
    os.environ["MS_JIT"] = '1'
    context.set_context(mode=context.GRAPH_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_weight_wb_graph_condition1"))
    torch_grad, ms_grad = ms_func_condition1()
    compare_ms_and_torch(torch_grad, ms_grad)
    # method
    jit(GradJit.construct, mode="PIJit")
    os.environ["MS_JIT"] = '1'
    context.set_context(mode=context.GRAPH_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_weight_wb_graph_condition2"))
    torch_grad_jit, ms_grad_jit = ms_func_condition2()
    compare_ms_and_torch(torch_grad_jit, ms_grad_jit)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func_condition1', [grad_return_ids_weight_wb_condition1])
@pytest.mark.parametrize('ms_func_condition2', [grad_return_ids_weight_wb_condition2])
def test_grad_return_ids_weight_wb_pynative(ms_func_condition1, ms_func_condition2):
    '''
    TEST_SUMMARY:
    Test Steps:
        1. create a net, w * x + y + b
        2. run grad weights = net.w
        3. get grad of param w
    Expected Result:
        1. the network run ok
        2. the result is the same as torch
    '''
    # function
    jit(NetJit.construct, mode="PIJit")
    os.environ["MS_JIT"] = '0'
    context.set_context(mode=context.PYNATIVE_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_weight_wb_pynative_condition1"))
    torch_grad, ms_grad = ms_func_condition1()
    compare_ms_and_torch(torch_grad, ms_grad)
    # method
    jit(GradJit.construct, mode="PIJit")
    os.environ["MS_JIT"] = '0'
    context.set_context(mode=context.PYNATIVE_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_weight_wb_pynative_condition2"))
    torch_grad_jit, ms_grad_jit = ms_func_condition2()
    compare_ms_and_torch(torch_grad_jit, ms_grad_jit)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func_condition1', [grad_return_ids_pos_weight_condition1])
@pytest.mark.parametrize('ms_func_condition2', [grad_return_ids_pos_weight_condition2])
def test_grad_return_ids_pos_weight_graph(ms_func_condition1, ms_func_condition2):
    '''
    TEST_SUMMARY:
    Test Steps:
        1. create a net, w * x + y + b
        2. run grad all inputs and all weights
        3. get grad of all
    Expected Result:
        1. the network run ok
        2. the result is the same as torch
    '''
    jit(NetJit.construct, mode="PIJit")
    os.environ["MS_JIT"] = '1'
    context.set_context(mode=context.GRAPH_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_pos_weight_graph_condition1"))
    # function
    torch_grad, ms_grad = ms_func_condition1()
    compare_ms_and_torch(torch_grad, ms_grad)
    # method
    jit(GradJit.construct, mode="PIJit")
    os.environ["MS_JIT"] = '1'
    context.set_context(mode=context.GRAPH_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_pos_weight_graph_condition2"))
    torch_grad_jit, ms_grad_jit = ms_func_condition2()
    compare_ms_and_torch(torch_grad_jit, ms_grad_jit)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('ms_func_condition1', [grad_return_ids_pos_weight_condition1])
@pytest.mark.parametrize('ms_func_condition2', [grad_return_ids_pos_weight_condition2])
def test_grad_return_ids_pos_weight_pynative(ms_func_condition1, ms_func_condition2):
    '''
    TEST_SUMMARY:
    Test Steps:
        1. create a net, w * x + y + b
        2. run grad all inputs and all weights
        3. get grad of all
    Expected Result:
        1. the network run ok
        2. the result is the same as torch
    '''
    jit(NetJit.construct, mode="PIJit")
    os.environ["MS_JIT"] = '0'
    context.set_context(mode=context.PYNATIVE_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_pos_weight_pynative_condition1"))
    # function
    torch_grad, ms_grad = ms_func_condition1()
    compare_ms_and_torch(torch_grad, ms_grad)
    # method
    jit(NetJit.construct, mode="PIJit")
    os.environ["MS_JIT"] = '0'
    context.set_context(mode=context.PYNATIVE_MODE, save_graphs=False, save_graphs_path=get_ir_dump_path(
        "test_grad_return_ids_pos_weight_pynative_condition2"))
    torch_grad_jit, ms_grad_jit = ms_func_condition2()
    compare_ms_and_torch(torch_grad_jit, ms_grad_jit)
