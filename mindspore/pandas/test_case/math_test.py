from tools import timer, CreateNumpyData, PrintCostTime, PrintResult
import time
import pandas as pd

from mindspore.ops import operations as P
from mindspore import Tensor
from mindspore import context

context.set_context(mode=context.GRAPH_MODE)

"""
coverage:
mean
sum
max/min
std
nunique
reference: pd.describe()
"""

path = "/home/user1/gitdir/mypandas/airline_analytics/dataset/2018.csv"


@timer
def CPUPandasReadAndMean():
    df = pd.read_csv(path, nrows=100)
    mean = df["DEP_DELAY"].mean()
    print("mean: {}".format(mean))


@timer
def CPUPandasMean():
    data = CreateNumpyData()
    df = pd.DataFrame(data=data, columns=["one", "two", "three", "four"],)
    one = df.one
    start = time.time()
    mean = one.mean()
    end = time.time()
    PrintCostTime(start, end)
    PrintResult(mean)


@timer
def CPUPandasMax():
    data = CreateNumpyData()
    df = pd.DataFrame(data=data[:, 0], columns=["one"],)
    start = time.time()
    out = df.max()
    end = time.time()
    PrintCostTime(start, end)
    PrintResult(out)


@timer
def GPUModinMean():
    import modin.pandas as pd

    data = CreateNumpyData()
    df = pd.DataFrame(data=data, index=0, columns=["one", "two", "three", "four"],)
    one = df.one
    start = time.time()
    mean = one.mean()
    end = time.time()
    PrintCostTime(start, end)
    PrintResult(mean)


@timer
def CPUMindSporeMean():
    data = CreateNumpyData()
    tensor = Tensor(input_data=data[:, 1])
    start = time.time()
    reduce_mean = P.ReduceMean(keep_dims=False)
    mean = reduce_mean(tensor, axis=0)
    end = time.time()
    PrintCostTime(start, end)
    PrintResult(mean)


@timer
def CPUMindSporeMax():
    data = CreateNumpyData()
    tensor = Tensor(input_data=data[:, 0])
    # print("tensor shape: {}".format(tensor.shape))
    # max = P.Maximum()
    # argmax = P.ArgMaxWithValue()   # Ascend, GPU
    # argmax = P.Argmin()
    max = P.ReduceMax(keep_dims=True)
    start = time.time()
    output = max(tensor, axis=0)
    end = time.time()
    PrintCostTime(start, end)
    PrintResult(output)


@timer
def GPUMindSporeMean():
    context.set_context(device_target="GPU")
    CPUMindSporeMean()


if __name__ == "__main__":
    # mean
    CPUPandasMean()
    CPUMindSporeMean()

    # max
    CPUPandasMax()
    CPUMindSporeMax()
