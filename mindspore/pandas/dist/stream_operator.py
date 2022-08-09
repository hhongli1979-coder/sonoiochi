import pandas
import mindspore.pandas as mpd

class MapOp:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, data):
        output = self.fn(data)
        return output


class ReduceOp:
    def __init__(self, fn):
        self.fn = fn
        self.reduced_data = None

    def __call__(self, data):
        if self.reduced_data is None:
            self.reduced_data = data
        else:
            if isinstance(self.reduced_data, list):
                self.reduced_data = [self.reduced_data, data]
            elif isinstance(self.reduced_data, tuple):
                self.reduced_data = [self.reduced_data, data]
            else: ##pandas
                pd.concat([self.reduced_data, data])
            self.reduced_data = self.fn(self.reduced_data)

        #print('ReduceOp output', self.reduced_data)
        return self.reduced_data


class SourceOp:
    def __init__(self, fn):
        self.fn = fn

    def __iter__(self):
        return self

    def __next__(self):
        data = next(self.fn)
        if isinstance(data, pandas.DataFrame) or isinstance(data, pandas.Series):
            return data
        return [data]
