from tools import timer, CreateNumpyData, PrintCostTime, PrintResult
import time
import pandas as pd

import mindspore.common.dtype as mstype
from mindspore import Tensor
from mindspore.ops import operations as P


"""
coverage:
pd.iloc
pd.loc
pd.[]
"""

height = 100000


@timer
def CPUPandasiloc():
    data = CreateNumpyData()
    df = pd.DataFrame(data=data, columns=["one", "two", "three", "four"])
    start = time.time()
    temp = df.iloc[:height]
    end = time.time()
    PrintCostTime(start, end, "pandas iloc")
    PrintResult(temp.shape, "iloc shape")


@timer
def CPUPandasLoc():
    data = CreateNumpyData()
    df = pd.DataFrame(data=data, columns=["one", "two", "three", "four"])
    start = time.time()
    temp = df.loc[:height, :]
    end = time.time()
    PrintCostTime(start, end, "pandas loc")
    PrintResult(temp.shape, "loc shape")


@timer
def CPUMindsporeLocSplit():
    """
    operation: Split, Slice, Gather
    """
    data = CreateNumpyData()
    tensor = Tensor(input_data=data)
    print(tensor.shape)
    start = time.time()
    op = P.Split(axis=1, output_num=2)
    out = op(tensor)
    end = time.time()
    PrintCostTime(start, end, "ms split")
    print(type(out))
    print(out[0].shape)


@timer
def CPUMindsporeLocSlice():
    data = CreateNumpyData()
    tensor = Tensor(input_data=data, dtype=mstype.float32)
    print(tensor.shape)
    start = time.time()
    op = P.Slice()
    out = op(tensor, (0, 0), (height, 4))
    end = time.time()
    PrintCostTime(start, end, "ms slice")
    print(out.shape)


if __name__ == "__main__":
    CPUPandasiloc()
    CPUPandasLoc()
    CPUMindsporeLocSplit()
    CPUMindsporeLocSlice()
