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
apply
"""

context.set_context(mode=context.GRAPH_MODE)
context.set_context(device_target="CPU")


class ApplyProfiler():
    @timer
    def __init__(self):
        data = CreateNumpyData()
        self.df: pd.DataFrame = pd.DataFrame(
            data=data[:,0], index=range(0, data.shape[0]), columns=list("a")
        )
        self.tensor = Tensor(input_data=data[:,0])

    @timer
    def mindspore_sin(self):
        op = P.Sin()
        op(self.tensor)

    @timer
    def mindspore_pow(self):
        op = P.Pow()
        op(self.tensor, 2)

    @timer
    def mindspore_log(self):
        op = P.Log()
        op(self.tensor)

    @timer
    def pandas_apply_sin(self):
        self.df.apply(np.sin)

    @timer
    def pandas_apply_pow(self):
        self.df.apply(lambda x: x ** 2)

    @timer
    def pandas_apply_log(self):
        self.df.apply(np.log)

    def profile(self):
        # self.pandas_apply_pow()
        # PrintResult(self.df.shape, "df shape")
        # self.mindspore_pow()
        #
        # self.pandas_apply_sin()
        # self.mindspore_sin()

        self.pandas_apply_log()
        self.mindspore_log()


if __name__ == "__main__":
    ApplyProfiler().profile()
