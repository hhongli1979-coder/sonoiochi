from tools import *
import time
import pandas as pd
import numpy as np

from mindspore.ops import operations as P
from mindspore import Tensor
from mindspore import context
import mindspore.common.dtype as mstype

context.set_context(mode=context.GRAPH_MODE)

# https://www.kaggle.com/yuanyuwendymu/airline-delay-and-cancellation-data-2009-2018/code
# https://www.kaggle.com/bassantgz/flight-delay-prediction-feb-2020
# https://www.kaggle.com/milantomin/airline-delay-and-cancellation-data-2018
'''
1. What day of the week has the most delays?
2. Which origin and destination airports have the most delays?
3. Is flight distance a factor in the delays?
4. Which carrier has the most delays?
'''


class AirlineProfiler():
    @timer
    def __init__(self):
        self.df = pd.read_csv(
            '/home/user1/gitdir/mypandas/airline_analytics/dataset/2018.csv')
        self.delay_time: pd.Series = self.df.DEP_DELAY
        self.delay_time = self.delay_time.dropna()
        print(f'result max: {max(self.delay_time)}')

    @timer
    def PandasProcess(self):
        max = self.delay_time.max()
        print(f'delay_time shape: {self.delay_time.shape}, type: {type(self.delay_time)}, max: {max}')

    @timer
    def MindSporeProcess(self):
        start = time.time()
        data = self.delay_time.to_numpy(dtype=np.float32)
        e = time.time()
        tensor = Tensor(input_data=data)
        end = time.time()
        op = P.ReduceMax()
        max = op(tensor)
        print(f'delay_time shape: {tensor.shape}, type: {type(tensor)}, max: {max}, init time: {e - start}, {end - e}')


if __name__ == '__main__':
    AirlineProfiler().PandasProcess()
    AirlineProfiler().MindSporeProcess()
