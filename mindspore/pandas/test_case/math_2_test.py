from tools import *
import time
import pandas as pd

from mindspore.ops import operations as P
from mindspore import Tensor
from mindspore import context
import mindspore.common.dtype as mstype

context.set_context(mode=context.GRAPH_MODE)
context.set_context(device_target="CPU")

"""
coverage:
mean
sum
max/min
std
nunique
reference: pd.describe()
"""

path = "/home/user1/gitdir/mypandas/airline_analytics/dataset/2018.csv"


class MathProfiler(Profiler):
    def __init__(self):
        super().__init__()
        data = CreateNumpyData()
        self.df = pd.DataFrame(
            data=data[:, 0], index=range(0, data.shape[0]), columns=list("a"), dtype=np.float32
        )
        self.tensor = Tensor(input_data=data[:, 0], dtype=mstype.float32)

        import cudf as pd_cudf
        self.df_cu = pd_cudf.from_pandas(self.df)

    @timer
    def mindspore_mean(self):
        mean = P.ReduceMean(keep_dims=False)
        out = mean(self.tensor, axis=0)
        print(out.size)

    @timer
    def mindspore_max(self):
        max = P.ReduceMax(keep_dims=True)
        max(self.tensor, axis=0)

    @timer
    def pandas_mean(self):
        self.df.mean()

    @timer
    def pandas_max(self):
        self.df.max()

    @timer
    def cudf_max(self):
        self.df_cu.max()

    def profile(self):
        self.pandas_mean()
        self.mindspore_mean()

        self.pandas_max()
        self.mindspore_max()


if __name__ == "__main__":
    MathProfiler().profile()
