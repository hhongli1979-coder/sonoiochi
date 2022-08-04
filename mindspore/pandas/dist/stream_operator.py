import pandas
import mindspore.pandas as mpd

class MapOp:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, data):
        #print('MapOp input', data)
        #print('MapOp fn', self.fn)
        output = self.fn(data)
        #print('MapOp output', output)
        return output


class ReduceOp:
    def __init__(self, fn):
        self.fn = fn
        self.reduced_data = None

    def __call__(self, data):
        #print('ReduceOp input', data)
        #print('ReduceOp reduced_data', self.reduced_data)
        if self.reduced_data is None:
            self.reduced_data = data
        else:
            #print('ReduceOp fn', self.fn)
            self.reduced_data = self.fn(self.reduced_data, data)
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
