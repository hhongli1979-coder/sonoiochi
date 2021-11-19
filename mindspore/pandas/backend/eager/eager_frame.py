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
        """
        Parameters:
        ----------
        partitions: numpy 2D array
        """
        #create an empty frame
        if partitions is None:
            self.partitions = np.array([Partition(pandas.DataFrame())])
        else:
            self.partitions = partitions

    def index_from_partitions(self):
        index0 = self.partitions[0, 0].index
        if isinstance(index0, pandas.RangeIndex):
            start = self.partitions[0, 0].index.start
            end = self.partitions[-1, 0].index.stop
            return pandas.RangeIndex(start, end)
        elif isinstance(index0, pandas.Index):
            index = index0
            for part in self.partitions[1:, 0]:
                index = index.append(part.index)
            return index
        else:
            error("{} type index is not implemented. ".format(type(index0)))

    def columns_from_partitions(self):
        column0 = self.partitions[0, 0].columns
        if isinstance(column0, pandas.RangeIndex):
            start = self.partitions[0, 0].columns.start
            end = self.partitions[0, -1].columns.stop
            return pandas.RangeIndex(start, end)
        elif isinstance(column0, pandas.Index):
            columns = column0
            for i, part in enumerate(self.partitions[0, 1:]):
                columns = columns.append(part.columns)
            return columns
        else:
            error("{} type column is not implemented. ".format(type(column0)))

    #TODO: need optimization
    def __getitem__(self, axis, key):
        df = ops.to_pandas(self.partitions)
        if axis == 0:
            return df[key]
        else:
            return df.iloc[key]

    def get_columns(self, columns):
        partition_idx = None
        for part_col_idx, part in enumerate(self.partitions[0]):
            if columns in part.columns:
                partition_idx = part_col_idx
                break
        output_partitions = np.array(
            [
                [Partition(part.get()[columns])] for part in self.partitions[:, partition_idx]
            ]
        )
        return EagerFrame(output_partitions)

    def map(self, map_func):
        output_partitions = ops.map(self.partitions, map_func)
        return EagerFrame(output_partitions)

    def map_reduce(self, map_func, reduce_func, axis=0):
        mapped_partitions = ops.map(self.partitions, map_func)
        reduced_partitions = ops.reduce(mapped_partitions, reduce_func, axis=axis)
        return EagerFrame(reduced_partitions)

    def repartition(self, output_shape):
        output_partitions = ops.repartition(self.partitions, output_shape)
        return EagerFrame(output_partitions)

    def to_pandas(self):
        return ops.to_pandas(self.partitions)

    def apply(self, func, axis, raw, result_type, args, **kwargs):
        """Support callable function

        Args:
            func: [callable], the function to apply on the dataframe
            axis: int {0, 1}, the axis to apply the func along
            args: tuple, other arguments that are passed to func
            kwargs: other arguments that are passed to func

        Return:
            An EagerFrame or a pandas.Series, depend on whether func is a reduce dimension operation
        """

        func = self._wrap_apply_func(func, axis=axis, raw=raw, result_type=result_type, args=args, **kwargs)
        axis_partitions = ops.axis_partition(self.partitions, axis=axis)
        output_partitions = ops.map(axis_partitions, func)
        if isinstance(output_partitions[0][0].data, pandas.Series):
            return pandas.concat([part.data for part in output_partitions.flatten()])

        result = EagerFrame(output_partitions)
        return result

    def _wrap_apply_func(self, func, axis, raw, result_type, args, **kwargs):
        def wrapper(df):
            return df.apply(func, axis=axis, raw=raw, result_type=result_type, args=args, **kwargs)
        return wrapper

    def to_numpy(self):
        return ops.to_numpy(self.partitions)

    def mask(self, rows_index, columns_index):
        output_partitions = ops.mask(self.partitions, rows_index, columns_index)
        return EagerFrame(output_partitions)

    def groupby_reduce(self, axis, keys, map_func, reduce_func, new_index=None, new_columns=None):
        mapped_partitions = ops.groupby_map(self.partitions, axis, keys.partitions, map_func)
        output_partitions = ops.groupby_reduce(mapped_partitions, axis, reduce_func)
        return EagerFrame(output_partitions)
