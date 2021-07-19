# Copyright 2021 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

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


class TopKProfiler(Profiler):
    def __init__(self):
        super().__init__()
        self.data: np.ndarray = CreateNumpyData(10000000, 2)
        self.index = list(range(self.data.shape[0]))

    @timer
    def pandas_TopK(self, series: pd.Series, n=100) -> pd.Series:
        return series.nlargest(n)

    @timer
    def mindspore_TopK(self, tensor: Tensor, n=100) -> Tensor:
        values, indices = P.TopK(sorted=True)(tensor, n)
        return values

    def profile(self, n: int):
        print(f'profiling top {n} elements')
        data = self.data[:, 0]
        # random.shuffle(self.index)
        series = pd.Series(data=data, index=self.index)
        series = self.pandas_TopK(series, n)
        print(series.head())
        pd_result = series.to_numpy()
        del series

        tensor = Tensor(input_data=data, dtype=mstype.float32)
        for _ in range(3):
            result = self.mindspore_TopK(tensor, n)
        print(result[:5])
        mindspore_result = result.asnumpy()
        assert pd_result == mindspore_result


if __name__ == "__main__":
    TopKProfiler().profile(100)
    TopKProfiler().profile(1000)
    TopKProfiler().profile(10000)
    TopKProfiler().profile(100000)
    TopKProfiler().profile(1000000)
    TopKProfiler().profile(9000000)
    TopKProfiler().profile(10000000)
