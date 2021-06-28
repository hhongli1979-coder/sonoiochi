from tools import *
import time
import pandas as pd
import numpy as np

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
        self.df1 = pd.DataFrame(
            data=data, index=range(0, data.shape[0]), columns=list("abcd")
        )
        self.df2 = pd.DataFrame(
            data=data, index=range(0, data.shape[0]), columns=list("abcd")
        )

    @timer
    def mindspore_run(self, df: pd.DataFrame):
        pass

    @timer
    def pandas_run(self):
        self.df1.merge(self.df2, how="left", on="a")

    def profile(self):
        self.pandas_run()
        PrintResult(self.df1.shape, "df1 shape")


if __name__ == "__main__":
    MergeProfiler().profile()
