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
        tensor = F.tensor_add(tensor, 1)
    return tensor


class AddProfiler(Profiler):
    def __init__(self) -> None:
        self.array = CreateNumpyData(10000000, 4)
    
    @timer
    def pandas_run(self, df):
        return df.add(1)

    @timer
    def mindspore_run(self, tensor: Tensor):
        return F.tensor_add(tensor, 1)

    def profile(self):
        df = pd.DataFrame(data=self.array, columns=range(self.array.shape[1]))
        for _ in range(10):
            df = self.pandas_run(df)
        PrintResult(df)

        tensor = Tensor(self.array)
        for _ in range(10):
            tensor = self.mindspore_run(tensor)
        PrintResult(tensor)

        tensor = Tensor(self.array)
        tensor = mindspore_add_ten_run(tensor)
        PrintResult(tensor)


@timer
@ms_function
def mindspore_pow_five_run(tensor: Tensor) -> Tensor:
    for _ in range(5):
        tensor = F.tensor_pow(tensor, 2)
    return tensor


class PowProfiler(Profiler):
    def __init__(self) -> None:
        self.array = CreateNumpyData(10000000, 4)
    
    @timer
    def pandas_run(self, df):
        return df.pow(2)

    @timer
    def mindspore_run(self, tensor: Tensor):
        return F.tensor_pow(tensor, 2)

    def profile(self):
        df = pd.DataFrame(data=self.array, columns=range(self.array.shape[1]))
        for _ in range(5):
            df = self.pandas_run(df)
        PrintResult(df)

        tensor = Tensor(self.array)
        for _ in range(5):
            tensor = self.mindspore_run(tensor)
        PrintResult(tensor)

        tensor = Tensor(self.array)
        tensor = mindspore_pow_five_run(tensor)
        PrintResult(tensor)


if __name__ == "__main__":
    print("\n\n====================AddProfiler====================\n\n")
    AddProfiler().profile()
    print("\n\n====================PowProfiler====================\n\n")
    PowProfiler().profile()
