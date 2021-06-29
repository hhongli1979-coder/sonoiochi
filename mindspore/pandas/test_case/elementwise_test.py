from tools import timer, Profiler, CreateNumpyData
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


class AddProfiler(Profiler):
    def __init__(self):
        super().__init__()
        array = CreateNumpyData()
        self.data = pd.DataFrame(data=array, columns=range(4))

    @timer
    def mindspore_run(self, df: pd.DataFrame):
        pass

    @timer
    def pandas_run(self, df: pd.DataFrame):
        for col in df:
            df[col] = df[col] + df[col]

    def profile(self):
        # self.mindspore_run(self.data)
        self.pandas_run(self.data)


if __name__ == "__main__":
    AddProfiler().profile()
