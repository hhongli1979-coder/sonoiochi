from tools import timer, CreateNumpyData, PrintCostTime, PrintResult, Profiler
import time
import pandas as pd
import numpy as np
import random

from mindspore.ops import operations as P
from mindspore import Tensor, context
import mindspore.common.dtype as mstype

"""
coverage:
sort_index
sort_values
"""

context.set_context(mode=context.GRAPH_MODE)


class SortProfiler(Profiler):
    def __init__(self):
        super().__init__()
        self.data: np.ndarray = CreateNumpyData()
        self.data = self.data[
                    :10000000,
                    ]
        self.index = list(range(self.data.shape[0]))

    @timer
    def pandas_sort_index(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.sort_index()

    @timer
    def pandas_sort_value(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.sort_values()

    @timer
    def mindspore_sort_value(self, tensor: Tensor) -> Tensor:
        return P.TopK(sorted=True)(tensor, tensor.size)

    def profile(self):
        random.shuffle(self.index)
        df = pd.DataFrame(data=self.data, index=self.index, columns=["one", "two", "three", "four"])
        df = self.pandas_sort_index(df["one"])
        print(df.head())
        del df

        index = list(range(self.data.shape[0]))
        df = pd.DataFrame(data=self.data, index=index, columns=["one", "two", "three", "four"])
        df = self.pandas_sort_value(df["one"])
        print(df.head())
        del df

        tensor = Tensor(input_data=self.data[:, 0], dtype=mstype.float32)
        for _ in range(10):
            values, indices = self.mindspore_sort_value(tensor)

        print(values)


if __name__ == "__main__":
    SortProfiler().profile()
