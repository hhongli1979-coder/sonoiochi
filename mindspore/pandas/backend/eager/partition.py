import copy
import pandas
from numpy import isscalar


class Partition(object):
    def __init__(self, data, coord=None, num_rows=None, num_cols=None, container_type=pandas.DataFrame):
        self.data = data
        self.coord = coord
        self.num_rows = num_rows
        self.num_cols = num_cols
        self.container_type = container_type
        if not isinstance(data, pandas.DataFrame):
            self.container_type = type(data)
        if data is None:
            self.valid =False
        else:
            self.valid = True

    def apply(self, apply_func, *args, **kwargs):
        output_data = apply_func(self.data, *args, **kwargs)
        # inplace operator returns None
        if output_data is None:
            output_partition = Partition.put(self.data, coord=self.coord)
        else:
            output_partition = Partition.put(output_data, coord=self.coord)
        return output_partition

    def group_apply(self, apply_func, keys):
        output_data = apply_func(self.data, keys.data)
        new_num_rows, new_num_columns = len(output_data.index), len(output_data.columns)
        output_partition = Partition(output_data, coord=self.coord, num_rows=new_num_rows, num_cols=new_num_columns, container_type = self.container_type)
        return output_partition

    def get(self):
        return self.data

    @classmethod
    def put(cls, data, coord=None, num_rows=None, num_cols=None, container_type=pandas.DataFrame):
        if isinstance(data, pandas.Series):
            container_type = pandas.Series
            if data.name is None:
                data = data.to_frame('__unsqueeze_series__')
            else:
                data = data.to_frame()

        if isinstance(data, pandas.DataFrame):
            if '__unsqueeze_series__' in data.index:
                data = data.T
            if '__unsqueeze_series__' in data.columns:
                container_type = pandas.Series

        if num_rows is None and not isscalar(data):
            num_rows = len(data)

        if num_cols is None:
            if hasattr(data, "columns"):
                num_cols = len(data.columns)
            else:
                num_cols = 0

        return Partition(data, coord=coord, num_rows=num_rows, num_cols=num_cols, container_type=container_type)

    @property
    def index(self):
        return self.data.index

    @property
    def columns(self):
        if isinstance(self.data, pandas.Series):
            return None
        return self.data.columns

    def mask(self, row_indices, column_indices, is_series=False):
        if row_indices is None:
            new_data = self.data.iloc[:, column_indices]
        elif column_indices is None:
            if isinstance(self.data, pandas.Series):
                new_data = self.data.iloc[row_indices]
            else:
                new_data = self.data.iloc[row_indices, :]
        else:
            if isinstance(self.data, pandas.Series):
                new_data = self.data.iloc[row_indices]
            else:
                new_data = self.data.iloc[row_indices, column_indices]

        new_data_shape = new_data.shape
        if is_series and len(new_data_shape) > 1 and new_data_shape[1] == 1:
            new_data = new_data.squeeze("columns")

        output_partition = Partition.put(data=new_data, coord=self.coord)
        return output_partition

    def squeeze(self, axis=None):
        if axis == None or axis == 1 and self.num_cols == 1:
            data = self.data.squeeze(axis=1)
            return Partition.put(data, coord=self.coord, container_type=type(data))
        elif axis == None or axis == 0 and self.num_rows == 1:
            data = self.data.squeeze(axis=0)
            return Partition.put(data, coord=self.coord, container_type=type(data))
        else:
            return copy.copy(self)

    def set_index(self, labels):
        self.data.index = labels

    def update(self, new_part):
        self.data = new_part.data
        self.coord = new_part.coord
        self.num_rows = new_part.num_rows
        self.num_cols = new_part.num_cols
