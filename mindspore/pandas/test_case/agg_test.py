from tools import timer, CreateNumpyData, PrintCostTime
import time
import pandas as pd
import numpy as np

import mindspore.common.dtype as mstype
from mindspore import Tensor, context
from mindspore.ops import operations as P
import mindspore.nn as nn

height = 100000
context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

@timer
def CpuPandasAgg():
    data = CreateNumpyData()
    df = pd.DataFrame(data=data, columns=["one", "two", "three", "four"])

    start = time.time()
    output = df.agg(['count', 'mean', 'std', 'min', 'max'])
    end = time.time()
    print(output)
    PrintCostTime(start, end, "pandas agg")


class MSStd(nn.Cell):
    def __init__(self):
        super(MSStd, self).__init__()

        self.mean = P.ReduceMean(keep_dims=True)
        self.pow = P.Pow()
        self.sum = P.ReduceSum(keep_dims=True)
        self.sqrt = P.Sqrt()

    def construct(self, input):
        mean = self.mean(input)
        sum = self.sum(self.pow(input - mean, 2))
        return self.sqrt(sum / (input.shape[0] - 1))

class MSAgg(nn.Cell):
    def __init__(self):
        super(MSAgg, self).__init__()

        self.expand_dims = P.ExpandDims()
        self.scalar_to_tensor = P.ScalarToTensor()
        self.mean = P.ReduceMean(keep_dims=True)
        self.std = MSStd()
        self.min = P.ReduceMin(keep_dims=True)
        self.max = P.ReduceMax(keep_dims=True)
        self.concat0 = P.Concat(axis=0)

    def construct(self, input):
        one = input[:, 0]
        two = input[:, 1]
        three = input[:, 2]
        four = input[:, 3]

        counts = self.concat0((self.expand_dims(self.scalar_to_tensor(one.shape[0], mstype.float32), 0),
                               self.expand_dims(self.scalar_to_tensor(two.shape[0], mstype.float32), 0),
                               self.expand_dims(self.scalar_to_tensor(three.shape[0], mstype.float32), 0),
                               self.expand_dims(self.scalar_to_tensor(four.shape[0], mstype.float32), 0)))
        means = self.concat0((self.mean(one), self.mean(two), self.mean(three), self.mean(four)))
        stds = self.concat0((self.std(one), self.std(two), self.std(three), self.std(four)))
        mins = self.concat0((self.min(one), self.min(two), self.min(three), self.min(four)))
        maxs = self.concat0((self.max(one), self.max(two), self.max(three), self.max(four)))
        return self.concat0((self.expand_dims(counts, 0), self.expand_dims(means, 0), self.expand_dims(stds, 0),
                             self.expand_dims(mins, 0), self.expand_dims(maxs, 0)))

@timer
def CpuMindsporeAgg():
    data = CreateNumpyData()
    tensor = Tensor(input_data=data, dtype=mstype.float32)

    for i in range(3):
        start = time.time()
        transform = MSAgg()
        output = transform(tensor)
        end = time.time()
        print(output)
        PrintCostTime(start, end, "ms agg")


if __name__ == "__main__":
    CpuPandasAgg()
    CpuMindsporeAgg()
