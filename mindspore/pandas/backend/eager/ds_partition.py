import pandas

import mindspore.pandas as mpd
if mpd.config.concurrency == "multiprocess":
    from .datasystem.remote_functions import _remote_apply_func, _remote_groupby_apply_func, _remote_mask
    from .datasystem.scheduler import Scheduler
elif mpd.config.concurrency == "plasma":
    from .plasma.plasma_remote_functions import _remote_apply_func, _remote_groupby_apply_func, _remote_mask
    from .plasma.plasma_scheduler import PlasmaScheduler as Scheduler
elif mpd.config.concurrency == "ray":
    from .ray.ray_remote_functions import _remote_apply_func, _remote_groupby_apply_func, _remote_mask
    from .ray.ray_scheduler import RayScheduler as Scheduler


class DSPartition(object):
    def __init__(self, data_id, coord=None, num_rows=None, num_cols=None):
        self.data_id = data_id
        self.coord = coord
        self.num_rows = num_rows
        self.num_cols = num_cols


    def apply(self, apply_func_id, *args, **kwargs):
        future_id = Scheduler.remote(_remote_apply_func, self.data_id, apply_func_id)
        
        # fill meta data later by calling Scheduler.get()
        # do not call Scheduler.get() now, because it will block
        output_partition = DSPartition(future_id, coord=self.coord)
        return output_partition


    def get(self):
        values = Scheduler.get(self.data_id)
        data = values[0]
        return data


    @classmethod
    def put(cls, data, coord=None, num_rows=None, num_cols=None):
        data_id = Scheduler.put(data)
        if num_rows is None:
            num_rows = len(data)
        if num_cols is None:
            num_cols = len(data.columns)
        return DSPartition(data_id, coord=coord, num_rows=num_rows, num_cols=num_cols)


    def group_apply(self, apply_func_id, keys_data_id):
        future_id = Scheduler.remote(_remote_groupby_apply_func, self.data_id, apply_func_id, keys_data_id)

        # TODO: how to get num_rows and num_cols without waiting for _remote_groupby_apply_func to finish
        #output_data = apply_func(data, keys_data)
        #new_num_rows, new_num_columns = len(output_data.index), len(output_data.columns)
        output_partition = DSPartition(future_id, coord=self.coord)
        return output_partition


    @property
    def index(self):
        return self.get().index


    @property
    def columns(self):
        return self.get().columns


    def mask(self, row_indices, column_indices):
        num_rows, num_cols = self.num_rows, self.num_cols
        if not isinstance(row_indices, slice):
            num_rows = len(row_indices)
        if not isinstance(column_indices, slice):
            num_cols = len(column_indices)
        future_id = Scheduler.remote(_remote_mask, self.data_id, row_indices, column_indices)
        output_partition = DSPartition(future_id, self.coord, num_rows, num_cols)
        return output_partition


