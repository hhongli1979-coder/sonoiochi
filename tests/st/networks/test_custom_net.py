import mindspore.nn as nn
import numpy as np
from mindspore.common.tensor import Tensor
import time
from mindspore.ops import operations as P
import mindspore.context as context
# context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
context.set_context(mode=context.PYNATIVE_MODE, device_target="GPU")

class ReduceLogSumExp(nn.Cell):
    def __init__(self, axis, keep_dims, repeat=1):
        super().__init__()
        self.reducelogsumexp = nn.ReduceLogSumExp(axis=axis, keep_dims=keep_dims)
        self.add = P.Add()
        self.axis = axis
        self.repeat = repeat

    def construct(self, inputx):
        x_out = self.reducelogsumexp(inputx)
        x_out = self.add(x_out, inputx)
        return x_out

def test(repeat=1, round=1):
    print("Start Test, Repeat = {}, Round in each repeat = {}".format(repeat, round))
    avg_time = []    
    net = ReduceLogSumExp(0, True)
    np.random.seed(10001)
    inputx = Tensor(np.random.randn(8))
    out = net(inputx)
    for i in range(repeat):
        start = time.time()
        for _ in range(round):
            out = net(out)
            # print(out[0])
        end = time.time()

        ms = (end - start) * 1000
        print("[Round {}]: {}".format(i, ms))
        avg_time.append(ms)

    print("Total Avg ms = ", sum(avg_time[1:]) / (len(avg_time) - 1))
    

if __name__ == "__main__":
    test(11, 10)

    