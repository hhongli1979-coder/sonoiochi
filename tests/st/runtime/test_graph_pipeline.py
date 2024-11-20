import numpy as np
import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as P
from mindspore import Tensor
from mindspore.nn.optim import Momentum
from mindspore.common.api import jit
from mindspore import mutable
from mindspore.common import Parameter, ParameterTuple
from mindspore import dtype as mstype
import mindspore.context as context
import mindspore.ops.functional as F
import time
from mindspore._c_expression import _framework_profiler_step_start
from mindspore._c_expression import _framework_profiler_step_end

jit_mode = "PSJit"

class NetJit(nn.Cell):
    def __init__(self, jit_mode="PSJit"):
        super().__init__()
        self.param = Parameter(Tensor(2, ms.float32))
        self.add = P.Add()
        self.mul = P.Mul()
        self.add_n = P.AddN()
        self.len = 10

    @jit(mode = jit_mode)
    def construct(self, x):
        output = []
        for i in range(10):
            x = self.add(x, x)
            x = self.add_n([x, x])
            x = self.mul(x, x)
            x = self.add_n([x, x])
            output.append(x)
        return output
            
class Net(nn.Cell):
    def __init__(self):
        super().__init__()
        self.param = Parameter(Tensor(2, ms.float32))
        self.add = P.Add()
        self.len = 10
    
    def construct(self, x):
        output = []
        for i in range(self.len):
            x = self.add(x, x)
            output.append(x)
        return output

class BaseSeqNet(nn.Cell):
    def __init__(self, jit_mode="PSJIt"):
        super().__init__()
        self.param = Parameter(Tensor(2, ms.float32))
        self.add = P.Add()
        self.len = 10
        self.net_jit = NetJit(jit_mode)
        self.net = Net()
        self.add_n = P.AddN()
    
    def construct():
        pass

class SeqNet(BaseSeqNet):
    def __init__(self, jit_mode="PSJit"):
        super().__init__(jit_mode)
    def construct(self, x):
        outputs = []
        origin_input = x
        out = self.net(x)
        for item in out:
            outputs.append(self.add(item, item))
        out_jit = self.net_jit(origin_input)
        for item in out_jit:
            outputs.append(self.add(item, item))
        for i in range(10):
            x = self.add_n(outputs)
            out_jit = self.net_jit(x)
            item = self.add_n(out_jit)
            outputs.append(self.add(item, item))
        output = self.add_n(outputs)
        return output


@arg_mark(plat_marks=['platform_ascend', 'platform_gpu', 'cpu_linux'],
          level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_grad():
    """
    Feature: graph mode support pipeline
    Description: Test multi_output correct and performance is improved when also multi input.
    Expectation:No exception and cost time is shorter than base time
    """
    input_data = Tensor(np.ones((5, 5)).astype(np.float32))
    context.set_context(mode=context.PYNATIVE_MODE)
    net1 = SeqNet()
    grad = P.GradOperation()
    grad_fn = grad(net1)
    grad_out = grad_fn(input_data)

    start_time = time.time()
    for i in range(20):
        grad_out = grad_fn(input_data)
    grad_out.asnumpy()
    expected_tensor = np.inf
    assert np.allclose(grad_out[0][0].asnumpy(), expected_tensor, 0.0001, 0.0001)
    assert np.allclose(grad_out[0][1].asnumpy(), expected_tensor, 0.0001, 0.0001)
    assert np.allclose(grad_out[2][3].asnumpy(), expected_tensor, 0.0001, 0.0001)
    end_time = time.time()
    print("Finally call grad output: ", grad_out)
    cost_time = end_time - start_time
    print("Total time cost: ", cost_time, flush=True)

