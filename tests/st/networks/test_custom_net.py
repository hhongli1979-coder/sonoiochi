import mindspore.nn as nn
import numpy as np
from mindspore.common.tensor import Tensor
import time
from mindspore.ops import operations as P
import mindspore.context as context
from mindspore import jit
import os
from mindspore import ops

# context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")

SKIP_TEST_NUM = 2

repeat = 0
use_cell = False
start_time = []
end_time = []

class CellReduce(nn.Cell):
    def __init__(self, axis, keep_dims=False):
        """Initialize ReduceLogSumExp."""
        super().__init__()
        self.axis = axis
        self.exp = P.Exp()
        self.sum = P.ReduceSum(keep_dims)
        self.log = P.Log()
        self.max = P.ReduceMax()

    def construct1(self, x):
        x_max = self.max(x)
        return x_max

    def construct2(self, x):
        x_max = self.max(x)
        sub = x - x_max
        return sub

    def construct3(self, x):
        x_max = self.max(x)
        exp = self.exp(x - x_max)
        return exp


    def construct4(self, x):
        x_max = self.max(x)
        exp = self.exp(x - x_max)
        sumexp = self.sum(exp, self.axis)
        return sumexp

    def construct5(self, x):
        x_max = self.max(x)
        exp = self.exp(x - x_max)
        sumexp = self.sum(exp, self.axis)
        logsumexp = self.log(sumexp)
        return logsumexp

    def construct6(self, x):
        x_max = self.max(x)
        exp = self.exp(x - x_max)
        sumexp = self.sum(exp, self.axis)
        logsumexp = self.log(sumexp)
        res = logsumexp + x_max
        return res

    def construct(self, x):
        expand_num = int(os.getenv("EXPAND_NUM", "6"))
        if expand_num == 1:
            func = self.construct1
        elif expand_num == 2:
            func = self.construct2
        elif expand_num == 3:
            func = self.construct3
        elif expand_num == 4:
            func = self.construct4
        elif expand_num == 5:
            func = self.construct5
        else:
            func = self.construct6

        start_time.append(time.time())
        res = func(x)
        end_time.append(time.time())
        return res

class CompReduce(nn.Cell):

    def __init__(self, axis, keep_dims=False):
        """Initialize ReduceLogSumExp."""
        super().__init__()
        self.axis = axis
        self.composite_op = P.ReduceLogSumExp(axis)

    def construct(self, x):
        expand_num = int(os.getenv("EXPAND_NUM", "6"))
        if expand_num == 0:
            args = (x, self.axis, 0)  # forward inline
        else:
            args = (x, 0)  # composite kernel mod
            
        start_time.append(time.time())
        res = self.composite_op(*args) 
        end_time.append(time.time())
        return res
            

def test():
    if use_cell:
        reducelogsumexp = CellReduce(axis=0, keep_dims=True)
    else:
        reducelogsumexp = CompReduce(axis=0, keep_dims=True)

    def forward(input_x):
        reduce = reducelogsumexp(input_x)
        return reduce

    np.random.seed(10001)
    inputx = Tensor(np.random.randn(8).astype(np.float16))
    net_out = forward(inputx)

    if not repeat:
        exit()
    
    def _get_output():
        nonlocal net_out
        
        if isinstance(net_out, tuple):
            return net_out[0]  # index of Composite(ReduceLogSumExp) real output
        else:
            return net_out  # NN cell output is not a tuple

    out = _get_output()

    avg_time = []
    for i in range(repeat + SKIP_TEST_NUM):
        net_out = forward(out)
        out = _get_output()
    for start, end in zip(start_time, end_time):
        ms = (end - start) * 1000
        avg_time.append(ms)

    for i, ms in enumerate(avg_time):
        print("[Round {}]: {}".format(i, ms))
    print("Total Avg ms = ", sum(avg_time[SKIP_TEST_NUM:]) / (len(avg_time) - SKIP_TEST_NUM))


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python test_custom_net.py <comp, cell> 10")
        exit()
        
    if sys.argv[1] == "cell":
       use_cell = True

    repeat = int(sys.argv[2])
    test()

    