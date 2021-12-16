import pandas
from .scheduler import Scheduler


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


def _remote_apply_func(client, data_id, func_id, *args, **kwargs):
    status, values = client.get([data_id, func_id], 1)
    data = values[0]
    func = values[1]
    output = func(data)
    return output


#TODO: combine _remote_groupby_apply_func and _remote_apply_func by passing key_data_id as args
def _remote_groupby_apply_func(client, data_id, func_id, keys_data_id, *args, **kwargs):
    status, values = client.get([data_id, func_id, keys_data_id], 1)
    data = values[0]
    func = values[1]
    key_data = values[2]
    output = None
    # TODO: Find out why sometime data or key_data is str('')
    if isinstance(data, pandas.DataFrame) and isinstance(key_data, pandas.DataFrame):
        output = func(data, key_data)
    return output


def _remote_mask(client, data_id, row_indices, column_indices):
    print("remote row_indices, column_indices", (row_indices, column_indices))
    status, values = client.get([data_id], 1)
    data = values[0]
    new_data = data.iloc[row_indices, column_indices]
    return new_data
