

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
            self.reduced_data = self.fn(self.reduced_data, data)
        return self.reduced_data


class SourceOp:
    def __init__(self, fn):
        self.fn = fn

    def __iter__(self):
        return self

    def __next__(self):
        return [next(self.fn)]
