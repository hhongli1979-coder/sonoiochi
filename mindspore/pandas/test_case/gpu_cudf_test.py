from tools import *
import time
import pandas as pd
import numpy as np
import cudf as pd_cudf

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


class GPUCudfProfiler():
    @timer
    def __init__(self):
        data = CreateNumpyData()
        df = pd.DataFrame(
            data=data, index=range(0, data.shape[0]), columns=list("abcd"), dtype=np.float32
        )
        self.df_cu: pd_cudf.DataFrame = pd_cudf.from_pandas(df)

    @timer
    def cudf_mean(self) -> pd_cudf.DataFrame:
        return self.df_cu.mean()

    @timer
    def cudf_max(self) -> pd_cudf.DataFrame:
        return self.df_cu.max()

    @timer
    def cudf_sin(self) -> pd_cudf.DataFrame:
        return self.df_cu.sin()

    @timer
    def cudf_cos(self) -> pd_cudf.DataFrame:
        return self.df_cu.cos()

    @timer
    def cudf_pow(self) -> pd_cudf.DataFrame:
        return self.df_cu.pow(2)

    @timer
    def cudf_log(self) -> pd_cudf.DataFrame:
        return self.df_cu.log()

    @timer
    def cudf_loc(self) -> pd_cudf.DataFrame:
        return self.df_cu.loc[:height, :]

    @timer
    def cudf_iloc(self) -> pd_cudf.DataFrame:
        return self.df_cu.iloc[:height]

    def profile(self):
        out = self.cudf_mean()
        print(f'mean: {out}, output shape: {out.shape}')
        out = self.cudf_max()
        print(f'max: {out}, output shape: {out.shape}')
        out = self.cudf_sin()
        print(f'sin: {out}, output shape: {out.shape}')
        out = self.cudf_cos()
        print(f'cos: {out}, output shape: {out.shape}')
        out = self.cudf_pow()
        print(f'pow: {out}, output shape: {out.shape}')
        out = self.cudf_log()
        print(f'log: {out}, output shape: {out.shape}')
        out = self.cudf_loc()
        print(f'loc out shape: {out.shape}')
        out = self.cudf_iloc()
        print(f'iloc out shape: {out.shape}')


if __name__ == "__main__":
    start = time.time()
    GPUCudfProfiler().profile()
    end = time.time()
    PrintCostTime(start, end, "Total")
