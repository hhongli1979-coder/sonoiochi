from tools import timer, CreateNumpyData, PrintCostTime, PrintResult
import time
import pandas as pd
import numpy as np

from mindspore.ops import operations as P
from mindspore import Tensor
import mindspore.common.dtype as mstype
import mindspore.nn as nn

"""
coverage:
graph
"""


@timer
def CPUPandasMathGraph():
    data = CreateNumpyData()
    df = pd.DataFrame(data=data, columns=["one", "two", "three", "four"],)
    theta_1 = df.one
    phi_1 = df.two
    theta_2 = df.three
    phi_2 = df.four
    temp = (
        np.sin((theta_2 - theta_1) / 2 * np.pi / 180) ** 2
        + np.cos(theta_1 * np.pi / 180)
        * np.cos(theta_2 * np.pi / 180)
        * np.sin((phi_2 - phi_1) / 2 * np.pi / 180) ** 2
    )
    ret = 2 * np.arctan2(np.sqrt(temp), np.sqrt(1 - temp))
    print("result shape: {}".format(ret.shape))
    start = time.time()
    out = ret.mean()
    end = time.time()
    PrintCostTime(start, end)
    PrintResult(out)


class MeanComplicated(nn.Cell):
    def __init__(self):
        super(MeanComplicated, self).__init__()

        self.sin = P.Sin()
        self.cos = P.Cos()
        self.arctan2 = P.Atan2()
        self.sqrt = P.Sqrt()
        self.reducemean = P.ReduceMean()

    def construct(self, x):
        theta_1 = x[:, 0]
        print(theta_1.shape)
        phi_1 = x[:, 1]
        theta_2 = x[:, 2]
        phi_2 = x[:, 3]
        temp = (
            self.sin((theta_2 - theta_1) / 2 * np.pi / 180) ** 2
            + self.cos(theta_1 * np.pi / 180)
            * self.cos(theta_2 * np.pi / 180)
            * self.sin((phi_2 - phi_1) / 2 * np.pi / 180) ** 2
        )
        ret = 2 * self.arctan2(self.sqrt(temp), self.sqrt(1 - temp))
        ret = P.Cast()(ret, mstype.float32)
        mean = self.reducemean(ret)
        return mean


@timer
def CPUMindSporeMathGraph():
    data = CreateNumpyData()
    input = Tensor(input_data=data, dtype=mstype.float32)
    model = MeanComplicated()
    start = time.time()
    times = []
    for _ in range(10):
        s = time.time()
        output = model(input)
        times.append(time.time() - s)
    end = time.time()
    print(times)
    PrintCostTime(start, end)
    # PrintResult(output)


if __name__ == "__main__":
    # graph mean
    CPUPandasMathGraph()
    CPUMindSporeMathGraph()
