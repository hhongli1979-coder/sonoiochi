from tools import *
from mindspore import Tensor, context, ms_function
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

context.set_context(mode=context.GRAPH_MODE)


@timer
@ms_function
def mindspore_add_ten_run(tensor: Tensor) -> Tensor:
    for _ in range(10):
        tensor = F.tensor_add(tensor, tensor)
    return tensor


class AddProfiler(Profiler):
    def __init__(self):
        self.array = CreateNumpyData(10000000, 4)
        self.other = CreateNumpyData(10000000, 4)

    @timer(10)
    def pandas_run(self, df, other) -> pd.DataFrame:
        return df.add(other)

    @timer(10)
    def mindspore_run(self, tensor: Tensor, other: Tensor) -> Tensor:
        return F.tensor_add(tensor, other)

    def profile(self):
        df = pd.DataFrame(data=self.array, columns=range(self.array.shape[1]))
        other = pd.DataFrame(data=self.other, columns=range(self.array.shape[1]))
        df = self.pandas_run(df, other)

        tensor = Tensor(self.array)
        other = Tensor(self.other)
        tensor = self.mindspore_run(tensor, other)

        print(f'bias:{np.sum(df.to_numpy() - tensor.asnumpy())}')

        tensor = Tensor(self.array)
        tensor = mindspore_add_ten_run(tensor)
        PrintResult(tensor)


@timer
@ms_function
def mindspore_sub_ten_run(tensor: Tensor) -> Tensor:
    for _ in range(10):
        tensor = F.tensor_sub(tensor, 1)
    return tensor


class SubProfiler(Profiler):
    @timer(10)
    def pandas_run(self, df: pd.DataFrame):
        return df.sub(1)

    @timer(10)
    def mindspore_run(self, tensor: Tensor):
        return F.tensor_sub(tensor, 1)

    def profile(self):
        df = pd.DataFrame(data=self.array, columns=range(self.array.shape[1]))
        df = self.pandas_run(df)

        tensor = Tensor(self.array)
        tensor = self.mindspore_run(tensor)

        tensor = Tensor(self.array)
        tensor = mindspore_sub_ten_run(tensor)
        PrintResult(tensor)

@timer
@ms_function
def mindspore_pow_five_run(tensor: Tensor) -> Tensor:
    for _ in range(5):
        tensor = F.tensor_pow(tensor, 2)
    return tensor


class PowProfiler(Profiler):
    @timer(5)
    def pandas_run(self, df):
        return df.pow(2)

    @timer(5)
    def mindspore_run(self, tensor: Tensor):
        return F.tensor_pow(tensor, 2)

    def profile(self):
        df = pd.DataFrame(data=self.array, columns=range(self.array.shape[1]))
        df = self.pandas_run(df)

        tensor = Tensor(self.array)
        tensor = self.mindspore_run(tensor)

        tensor = Tensor(self.array)
        tensor = mindspore_pow_five_run(tensor)
        PrintResult(tensor)


if __name__ == "__main__":
    print("\n====================AddProfiler====================\n")
    AddProfiler().profile()
    # print("\n====================SubProfiler====================\n")
    # SubProfiler().profile()
    # print("\n====================PowProfiler====================\n")
    # PowProfiler().profile()
