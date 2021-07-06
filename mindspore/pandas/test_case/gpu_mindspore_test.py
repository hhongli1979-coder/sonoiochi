from tools import *
import time
import pandas as pd
import numpy as np
from typing import Tuple

import mindspore.common.dtype as mstype
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore import context

context.set_context(mode=context.GRAPH_MODE)
context.set_context(device_target="GPU")

"""
coverage:
mean
sum
max/min
std
nunique
reference: pd.describe()
"""

height = 100000


class GPUMindSporeProfiler():
    @timer
    def __init__(self):
        data = CreateNumpyData()
        self.tensor = Tensor(input_data=data, dtype=mstype.float32)

    @timer
    def mindspore_mean(self) -> Tensor:
        mean = P.ReduceMean()
        return mean(self.tensor)

    @timer
    def mindspore_max(self) -> Tensor:
        max = P.ReduceMax()
        return max(self.tensor)

    @timer
    def mindspore_sin(self) -> Tensor:
        sin = P.Sin()
        return sin(self.tensor)

    @timer
    def mindspore_cos(self) -> Tensor:
        cos = P.Cos()
        return cos(self.tensor)

    @timer
    def mindspore_pow(self) -> Tensor:
        pow = P.Pow()
        return pow(self.tensor, 2)

    @timer
    def mindspore_log(self) -> Tensor:
        log = P.Log()
        return log(self.tensor)

    @timer
    def mindspore_loc(self) -> Tuple[Tensor]:
        # not equal
        op = P.Split(axis=1, output_num=2)
        return op(self.tensor)

    @timer
    def mindspore_iloc(self) -> Tensor:
        op = P.Slice()
        return op(self.tensor, (0, 0), (height, 4))

    def profile(self):
        out = self.mindspore_mean()
        print(f'mean: {out}, output shape: {out.shape}')
        out = self.mindspore_max()
        print(f'max: {out}, output shape: {out.shape}')
        out = self.mindspore_sin()
        print(f'sin: {out}, output shape: {out.shape}')
        out = self.mindspore_cos()
        print(f'cos: {out}, output shape: {out.shape}')
        out = self.mindspore_pow()
        print(f'pow: {out}, output shape: {out.shape}')
        out = self.mindspore_log()
        print(f'log: {out}, output shape: {out.shape}')
        out = self.mindspore_loc()
        print(f'loc out shape: {out[0].shape}')
        out = self.mindspore_iloc()
        print(f'iloc out shape: {out.shape}')


if __name__ == "__main__":
    start = time.time()
    GPUMindSporeProfiler().profile()
    end = time.time()
    PrintCostTime(start, end, "Total")