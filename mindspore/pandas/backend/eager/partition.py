
class Partition(object):
    def __init__(self, data, coord=None, num_rows=None, num_cols=None):
        self.data = data
        self.coord = coord
        self.num_rows = num_rows
        self.num_cols = num_cols

    def apply(self, apply_func):
        output_data = apply_func(self.data)
        output_partition = Partition(output_data, coord=self.coord)
        return output_partition

    def group_apply(self, apply_func, keys):
        output_data = apply_func(self.data, keys.data)
        new_num_rows, new_num_columns = len(output_data.index), len(output_data.columns)
        output_partition = Partition(output_data, coord=self.coord, num_rows=new_num_rows, num_cols=new_num_columns)
        return output_partition

    def get(self):
        return self.data

    @property
    def index(self):
        return self.data.index

    @property
    def columns(self):
        return self.data.columns

    def mask(self, row_indices, column_indices):
        new_data = self.data.iloc[row_indices, column_indices]
        output_partition = Partition(new_data, self.coord, len(row_indices), len(column_indices))
        return output_partition
