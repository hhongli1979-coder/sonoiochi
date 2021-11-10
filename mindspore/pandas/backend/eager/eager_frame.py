import pandas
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

    def apply(self, func, axis, raw, result_type, *args, **kwargs):
        """Support callable function

        Args:
            func: the function to apply on the dataframe
            axis: the axis to apply the func along
            args: other arguments that are passed to func
            kwargs: other arguments that are passed to func

        Return:
            An EagerFrame or a pandas.Series, depend on whether func is a reduce dimension operation
        """

        func = self._wrap_apply_func(func, axis=axis, *args, **kwargs)
        axis_partitions = ops.axis_partition(self.partitions, axis=axis)
        output_partitions = ops.map(axis_partitions, func)
        if isinstance(output_partitions[0][0].data, pandas.Series):
            return pandas.concat([part.data for part in output_partitions.flatten()])

        result = EagerFrame(output_partitions)
        return result

    def _wrap_apply_func(self, func, axis, *args, **kwargs):
        def wrapper(df):
            return df.apply(func, axis=axis, *args, **kwargs)

        return wrapper


    def to_numpy(self):
        return ops.to_numpy(self.partitions)
