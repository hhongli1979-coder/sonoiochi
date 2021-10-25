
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
