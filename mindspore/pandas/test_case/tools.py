import time
import numpy as np
import pandas as pd
from typing import Tuple, List
from mindspore import Tensor

row = 100000000
col = 4


def timer(func):
    def wrapper(*args, **kwargs):
        start = time.time()
        ret = func(*args, **kwargs)
        end = time.time()
        print(
            "function[{}] cost time: {:.5f} ms".format(func.__name__, (end - start)),
            end="\n\n",
        )
        return ret

    return wrapper


def CreateNumpyData(r=row, c=col):
    np.random.seed(0)
    data = np.random.uniform(low=0, high=10, size=(r, c))
    return data


def PrintCostTime(start, end, op_name=""):
    print("{}cost time: [{:.5f} ms]".format(op_name + " ", end - start))


def PrintResult(result, name=""):
    print("{}result: {}".format(name + " ", result))


@timer
def Func():
    print("call ", __name__)


class Profiler:
    def __init__(self):
        pass

    def teardown(self):
        pass

    @timer
    def mindspore_run(self):
        pass

    @timer
    def pandas_run(self):
        pass

    def profile(self):
        pass


def to_tensor(df: pd.DataFrame) -> Tuple[Tensor, Tensor, List[Tensor]]:
    if df.index.dtype == 'O':
        raise ValueError("object type is not supported in data frame index!")
    if df.columns.dtype == 'O':
        raise ValueError("object type is not supported in data frame column!")
    for data_type in df.dtypes:
        if data_type == 'O':
            raise ValueError("object type is not supported in data frame!")
    index_tensor = Tensor(df.index.to_numpy())
    column_tensor = Tensor(df.columns.to_numpy())
    value_tensors = [Tensor(df[series].to_numpy()) for series in df]
    return index_tensor, column_tensor, value_tensors


def from_tensor(index_tensor: Tensor, column_tensor: Tensor, value_tensors: [List[Tensor]]) -> pd.DataFrame:
    if column_tensor.size != len(value_tensors):
        raise ValueError("column and values not match!")
    return pd.DataFrame({
        name: value.asnumpy()
        for name, value in zip(column_tensor.asnumpy(), value_tensors)
    }).set_index(index_tensor.asnumpy())


if __name__ == "__main__":
    Func()
