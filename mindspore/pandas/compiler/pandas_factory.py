import pandas

class SumCount:
    def __init__(self, **kwargs):
        self.axis = kwargs["axis"]

    def __call__(self, df):
        result = pandas.DataFrame(
                {
                    "sum": df.sum(axis=self.axis),
                    "count": df.count(axis=self.axis),
                 }
                )
        result = result if self.axis else result.T
        return result


class ReduceMean:
    def __init__(self, **kwargs):
        self.axis = kwargs["axis"]

    def __call__(self, df):
        if self.axis:
          sum_val = df["sum"]
          count_val = df["count"]
        else:
          sum_val = df.loc["sum"]
          count_val = df.loc["count"]
        if not isinstance(sum_val, pandas.Series):
          sum_val = sum_val.sum(axis=self.axis)
          count_val = count_val.sum(axis=self.axis)
        return sum_val/count_val


class GroupbyCount:
    def __init__(self, **kwargs):
        self.axis = kwargs["axis"]

    def __call__(self, df, by):
        return pandas.DataFrame(df.groupby(by).count())


class GroupbySum:
    def __init__(self, **kwargs):
        self.axis = kwargs["axis"]

    def __call__(self, df):
        return pandas.DataFrame(df.groupby(df.index).sum())


class Fillna:
    def __init__(self, **kwargs):
        self.value = kwargs["value"]

    def __call__(self, df):
        return pandas.DataFrame(df.fillna(value=self.value))
