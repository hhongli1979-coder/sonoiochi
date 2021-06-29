from tools import *
from mindspore import Tensor
import mindspore.ops.functional as F
import time
import pandas as pd
import numpy as np

"""
coverage:
apply
add
pow
abs
"""


def cpu_pandas_add():
    df = pd.DataFrame(data=CreateNumpyData(), columns=range(4))
    start = time.time()
    for col in df:
        df[col] = df[col] + df[col]
    end = time.time()
    PrintCostTime(start, end)
    PrintResult(df)


def cpu_mindspore_add():
    left = Tensor(CreateNumpyData())
    right = Tensor(CreateNumpyData())

    start = time.time()
    left = F.tensor_add(left, right)
    end = time.time()

    PrintCostTime(start, end)
    PrintResult(left)


def cpu_pandas_pow():
    df = pd.DataFrame(data=CreateNumpyData(), columns=range(4))
    start = time.time()
    df.pow(2)
    end = time.time()
    PrintCostTime(start, end)
    PrintResult(df)


def cpu_mindspore_pow():
    left = Tensor(CreateNumpyData())

    start = time.time()
    left = F.tensor_pow(left, 2)
    end = time.time()

    PrintCostTime(start, end)
    PrintResult(left)


if __name__ == "__main__":
    cpu_pandas_add()
    cpu_mindspore_add()

    cpu_pandas_pow()
    cpu_mindspore_pow()
