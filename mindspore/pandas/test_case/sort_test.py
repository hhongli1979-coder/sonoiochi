from tools import timer, CreateNumpyData, PrintCostTime, PrintResult
import time
import pandas as pd
import numpy as np
import random

from mindspore.ops import operations as P
from mindspore import Tensor
from mindspore import context
import mindspore.common.dtype as mstype


"""
coverage:
sort_index
sort_values
"""


@timer
def CPUPandasSortIndex():
    data = CreateNumpyData()
    data = data[
        :10000000,
    ]
    index = list(range(data.shape[0]))
    random.shuffle(index)
    df = pd.DataFrame(data=data, index=index, columns=["one", "two", "three", "four"],)
    start = time.time()
    df = df.sort_index()
    end = time.time()
    PrintCostTime(start, end, "pandas sort_index")
    print(df.head())


@timer
def CPUPandasSortValue():
    data = CreateNumpyData()
    data = data[
        :10000000,
    ]
    index = list(range(data.shape[0]))
    # random.shuffle(index)
    df = pd.DataFrame(data=data, index=index, columns=["one", "two", "three", "four"],)
    start = time.time()
    df = df.sort_values(by="one")
    # df = df.sort_values(by=["one", "two"], ascending=False)
    end = time.time()
    PrintCostTime(start, end, "pandas sort_value")
    print(df.head())


@timer
def CPUMindsporeSortValue():
    data = CreateNumpyData()
    tensor = Tensor(input_data=data, dtype=mstype.float32)
    op = P.Sort()  # only support Ascend
    op = P.TopK(sorted=True)


if __name__ == "__main__":
    CPUPandasSortIndex()
    CPUPandasSortValue()

    x = Tensor(np.array([[8, 2, 1], [5, 9, 3], [4, 6, 7]]), mstype.float32)
    op = P.TopK(sorted=True)
    output = op(x, 2)
    print(output)
