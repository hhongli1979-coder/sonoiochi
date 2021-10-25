import numpy as np
import mindspore.pandas.backend.eager.partition_operators as ops
from .partition import Partition

class EagerFrame(object):
    def __init__(self, partitions=None):
        #create an empty frame
        if partitions is None:
            self.partitions = np.array([Partition(pandas.DataFrame())])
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
