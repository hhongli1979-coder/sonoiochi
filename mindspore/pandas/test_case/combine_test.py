from tools import *
import time
import pandas as pd
import numpy as np

from mindspore.ops import operations as P
from mindspore import Tensor
from mindspore import context
import mindspore.common.dtype as mstype

"""
coverage:
append
merge
join
concat
"""


class MergeProfiler(Profiler):
    def __init__(self):
        super().__init__()
        data = CreateNumpyData()
        data = data[
            :10000000,
        ]
        self.df1 = pd.DataFrame(
            data=data, index=range(0, data.shape[0]), columns=list("abcd")
        )
        self.df2 = pd.DataFrame(
            data=data, index=range(0, data.shape[0]), columns=list("aefg")
        )
        self.tensor1 = Tensor(input_data=data)
        self.tensor2 = Tensor(input_data=data)
        self.output: Tensor

    @timer
    def mindspore_run(self):
        gather = P.Gather()
        indices = Tensor(input_data=[1, 2, 3], dtype=mstype.int32)
        axis = 1
        out = gather(self.tensor2, indices, axis)
        print(f"out shape: {out.shape}")
        print(f"in1 shape: {self.tensor1.shape}")

        op = P.Concat(axis=1)
        self.output = op((self.tensor1, out))

    @timer
    def pandas_run(self):
        self.df1 = self.df1.merge(self.df2, how="left", on="a")

    def profile(self):
        self.pandas_run()
        PrintResult(self.df1.shape, "df1 shape")

        self.mindspore_run()
        PrintResult(self.output.shape, "output tensor shape")


if __name__ == "__main__":
    MergeProfiler().profile()
