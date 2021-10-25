import pandas

import mindspore.pandas as mpd
import mindspore.pandas.compiler.pandas_factory as pf

def sum_count(**kwargs):
    if mpd.config.functions == "pandas":
        return pf.PandasSumCount(axis=0)
    return None

def reduce_mean(**kwargs):
    if mpd.config.functions == "pandas":
        return pf.PandasReduceMean(axis=0)
    return None