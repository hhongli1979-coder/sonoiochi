import numpy as np
from .partition import Partition
import mindspore.pandas as mpd
from mindspore.pandas.backend.base_frame import BaseFrame

if mpd.config.concurrency == "multithread":
    import mindspore.pandas.backend.eager.multithread_operators as ops
else:
    import mindspore.pandas.backend.eager.partition_operators as ops


class EagerFrame(BaseFrame):
    def __init__(self, partitions=None):
        #create an empty frame
        if partitions is None:
            self.partitions = np.array([Partition(pandas.DataFrame())])
        else:
            self.partitions = partitions

    def map(self, map_func):
        output_partitions = ops.map(self.partitions, map_func)
        return EagerFrame(output_partitions)

    def map_reduce(self, map_func, reduce_func):
        mapped_partitions = ops.map(self.partitions, map_func)
        reduced_partitions = ops.reduce(mapped_partitions, reduce_func)
        return EagerFrame(reduced_partitions)

    def repartition(self, output_shape):
        output_partitions = ops.repartition(self.partitions, output_shape)
        return EagerFrame(output_partitions)

    def to_pandas(self):
        return ops.to_pandas(self.partitions)
