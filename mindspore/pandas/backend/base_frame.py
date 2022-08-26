import mindspore.pandas as mpd
from ..compiler.query_plan import PlanOpMixin
from abc import ABC, abstractmethod

class BaseFrame(ABC, PlanOpMixin):
    @classmethod
    def create(cls):
        if mpd.config.mode == 'eager':
            from mindspore.pandas.backend.eager.eager_frame import EagerFrame
            return EagerFrame()
        else:
            ## for now lazy also creates EagerFrame backend...  
            from mindspore.pandas.backend.eager.eager_frame import EagerFrame
            return EagerFrame()

    @abstractmethod
    def map(self, map_func):
        pass

    @abstractmethod
    def map_reduce(self, map_func, reduce_func, axis=0):
        pass

    @abstractmethod
    def repartition(self, output_shape, mblock_size):
        pass

    @abstractmethod
    def to_pandas(self):
        pass

    @abstractmethod
    def to_numpy(self):
        pass

    @abstractmethod
    def to_csv(self, path_or_buf=None, **kwargs):
        pass
