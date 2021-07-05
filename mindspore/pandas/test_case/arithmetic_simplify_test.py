import numpy as np
import mindspore
import mindspore.ops as P
from mindspore import Tensor, ms_function
import mindspore.nn as nn
import mindspore.common.dtype as mstype
from mindspore import context

import pandas as pd

from tools import *


class ArithmeticSimplify(nn.Cell):
    def __init__(self):
        super(ArithmeticSimplify, self).__init__()
        self.op = P.Pow()

    def construct(self, x, y):
        return self.op(x, y)


def mindspore_simplify_test():
    model = ArithmeticSimplify()
    data = CreateNumpyData()
    tensor = Tensor(input_data=data, dtype=mstype.float32)
    for i in range(5):
        s = time.time()
        output = model(tensor, 0)
        e = time.time()
        print(f'iter[{i}] time: {e - s}')
    # return output


def pandas_simplify_test():
    data = CreateNumpyData()
    df = pd.DataFrame(data=data, index=range(0, data.shape[0]), columns=list("abcd"), dtype=np.float32)
    for i in range(5):
        s = time.time()
        df = df.apply(lambda x: x ** 0)
        e = time.time()
        print(f'iter[{i}] time: {e - s}')
    # return df


if __name__ == '__main__':
    mindspore_simplify_test()
    # pandas_simplify_test()
