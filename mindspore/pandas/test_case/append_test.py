from tools import timer, CreateNumpyData, PrintCostTime, PrintResult
import time
import pandas as pd

from mindspore.ops import operations as P
from mindspore import Tensor
from mindspore import context

"""
coverage:
CPUPandasAppend
CPUPandasConcat
CPUMindSporeAppend
CPUMindSporeConcat


"""

@timer
def CPUPandasAppend():
    data1 = CreateNumpyData()
    data2 = CreateNumpyData()
    df1 = pd.DataFrame(data=data1, columns=["one", "two", "three", "four"],)
    df2 = pd.DataFrame(data=data2, columns=["one", "two", "three", "four"],)
    start = time.time()
    df1.append(df2, sort = False)
    end = time.time()
    PrintCostTime(start, end, "pandas append")

@timer
def CPUPandasConcat():
    data1 = CreateNumpyData()
    df1 = pd.DataFrame(data=data1, columns=["one", "two", "three", "four"],)
    data2 = CreateNumpyData()
    df2 = pd.DataFrame(data=data2, columns=["five", "six", "seven", "eight"],)
    #print(df1)
    #print(df2)
    start = time.time()
    frames = pd.concat([df1, df2], axis=1)
    #print(frames)
    end = time.time()
    PrintCostTime(start, end, "pandas concat")


@timer
def CPUMindSporeAppend():
    data1 = CreateNumpyData()
    tensor1 = Tensor(input_data=data1[:, 0:4])
    data2 = CreateNumpyData()
    tensor2 = Tensor(input_data=data2[:, 0:4])
    #print(data1)
    #print(data2)
    op = P.Concat()
    start = time.time()
    frames = op((tensor1, tensor2))
    #print(frames)
    end = time.time()
    PrintCostTime(start, end, "pandas append")


@timer
def CPUMindSporeConcat():
    data1 = CreateNumpyData()
    tensor1 = Tensor(input_data=data1[:, 0:4])
    data2 = CreateNumpyData()
    tensor2 = Tensor(input_data=data2[:, 0:4])
    op = P.Concat(axis=1)
    start = time.time()
    frames = op((tensor1, tensor2))
    #print(frames)
    end = time.time()
    PrintCostTime(start, end, "pandas concat")


if  __name__ == "__main__":    
    CPUPandasAppend()
    CPUPandasConcat()
    CPUMindSporeAppend()
    CPUMindSporeConcat()
