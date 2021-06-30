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
def CpuPandasTransform():
    data = CreateNumpyData()
    df = pd.DataFrame(data=data, columns=["one", "two", "three", "four"])

    start = time.time()
    output = df.transform({'one': 'abs', 'two': 'sqrt', 'three': 'sin', 'four': 'cos'})
    end = time.time()
    print(output)
    PrintCostTime(start, end, "pandas transform")


class MSTransform(nn.Cell):
    def __init__(self):
        super(MSTransform, self).__init__()

        self.expand_dims = P.ExpandDims()
        self.abs = P.Abs()
        self.sqrt = P.Sqrt()
        self.sin = P.Sin()
        self.cos = P.Cos()
        self.concat1 = P.Concat(axis=1)

    def construct(self, input):
        one = self.expand_dims(input[:, 0], 1)
        two = self.expand_dims(input[:, 1], 1)
        three = self.expand_dims(input[:, 2], 1)
        four = self.expand_dims(input[:, 3], 1)
        return self.concat1((self.abs(one), self.sqrt(two), self.sin(three), self.cos(four)))

@timer
def CpuMindsporeTransform():
    data = CreateNumpyData()
    tensor = Tensor(input_data=data, dtype=mstype.float32)

    for i in range(3):
        start = time.time()
        transform = MSTransform()
        output = transform(tensor)
        end = time.time()
        print(output)
        PrintCostTime(start, end, "ms transform")

if __name__ == "__main__":
    CpuPandasTransform()
    CpuMindsporeTransform()
