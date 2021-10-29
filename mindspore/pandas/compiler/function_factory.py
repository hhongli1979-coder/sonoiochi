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
