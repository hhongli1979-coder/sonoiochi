import mindspore.pandas as mpd

class FunctionFactory:
    ff_ : None
    if mpd.config.functions == "pandas":
        import mindspore.pandas.compiler.pandas_factory as pf
        ff_ = pf
    else:
        print("function factory type not implemented")

    @classmethod
    def sum_count(cls, **kwargs):
        return cls.ff_.SumCount(axis=0)

    @classmethod
    def reduce_mean(cls, **kwargs):
        return cls.ff_.ReduceMean(axis=0)

    @classmethod
    def gb_count(cls, **kwargs):
        return cls.ff_.GroupbyCount(axis=0)

    @classmethod
    def gb_sum(cls, **kwargs):
        return cls.ff_.GroupbySum(axis=0)

    @classmethod
    def fill_na(cls, **kwargs):
        return cls.ff_.Fillna(**kwargs)
