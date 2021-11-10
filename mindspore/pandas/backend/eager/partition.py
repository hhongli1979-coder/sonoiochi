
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
