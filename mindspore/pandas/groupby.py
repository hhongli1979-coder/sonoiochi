import time
import numpy as np
# from pandas._libs import lib
from mindspore.pandas.dataframe import *
from mindspore.pandas.series import *
from mindspore.pandas.compiler.query_compiler import QueryCompiler as qc

class DataFrameGroupBy(object):
    def __init__(
        self,
        obj,
        by=None,
        axis=0,
        level=None,
        as_index=True,
        sort=True,
        group_keys=True,
        squeeze=no_default, #Deprecated argument since pandas version 1.1.0.
        observed=False,
        dropna=True,
        by_names=None,
        by_dataframe=None,
        drop=False,
        **kwargs
    ):
        self._df = obj
        self._backend_frame = obj.backend_frame
        self._index = self._backend_frame.index_from_partitions()
        self._columns = self._backend_frame.columns_from_partitions()
        self._axis = axis
        self._by = by
        self._by_names = by_names
        self._by_dataframe = by_dataframe
        self._drop = drop
        # NOTE: Below args are not fully supported yet
        self._kwargs = {
            "level": level,
            "as_index": as_index,
            "sort": sort,
            "group_keys": group_keys,
            "observed": observed,
            "dropna": dropna,
        }
        self._kwargs.update(kwargs)

    _index_grouped_cache = None

    @property
    def _index_grouped(self):
        if self._index_grouped_cache is None:
            by_values = self._backend_frame[self._by]
            if hashable(self._by):
                if self._axis == 0:
                    self._index_grouped_cache = self._index.groupby(by_values)
                else:
                    self._index_grouped_cache = self._columns.groupby(by_values)
            elif isinstance(self._by, list):
                # using the default pandas implementation
                self._index_grouped_cache = self._backend_frame.to_pandas().groupby(self._by).groups
            else:
                error("{} type of by is not implemented yet.".format(type(self._by)))
        return self._index_grouped_cache

    @property
    def ngroups(self):
        return len(self._index_grouped.keys())

    @property
    def groups(self):
        return self._index_grouped

    @property
    def indices(self):
        dict = {}
        for key, item in self._index_grouped.items():
            dict[key] = np.array(item)
        return dict

    @property
    def ndim(self):
        return 2

    def __getitem__(self, key):
        kwargs = {
            **self._kwargs.copy(),
            "by": self._by,
            "axis": self._axis,
            "by_names": self._by_names,
            "by_dataframe": self._by_dataframe,
        }
        # NOTE: currently support single or multi column in the DataFrameGroupBy results
        if isinstance(key, list) and isinstance(self._by, list):
            cols_needed = sorted(key+self._by)
            key = [col for col in self._columns if col in cols_needed]
            new_dataframe = DataFrame(self._backend_frame.get_columns(key))
            return DataFrameGroupBy(
                new_dataframe,
                drop=self._drop,
                **kwargs,
            )
        elif hashable(key):
            new_dataframe = Series(self._backend_frame.get_columns(key))
            return SeriesGroupBy(
                new_dataframe,
                drop=False,
                **kwargs,
            )
        else:
            error("The input key columns are not included in the DataFrameGroupBy results.")

    def count(self, **kwargs):
        if self._drop == True:
            by_list = [self._by] if not isinstance(self._by, list) else self._by
            if self._axis == 0:
                masked_dataframe = qc.groupby_drop(self, columns=by_list)
            else:
                masked_dataframe = qc.groupby_drop(self, index=by_list)
            output_dataframe = qc.groupby_count(self, masked_dataframe, self._axis, self._by_dataframe, self._by_names, **kwargs)
        else:
            output_dataframe = qc.groupby_count(self, None, self._axis, self._by_dataframe, self._by_names, **kwargs)
        return output_dataframe

    def sum(self, **kwargs):
        if self._drop == True:
            by_list = [self._by] if not isinstance(self._by, list) else self._by
            if self._axis == 0:
                masked_dataframe = qc.groupby_drop(self, columns=by_list)
            else:
                masked_dataframe = qc.groupby_drop(self, index=by_list)
            output_dataframe = qc.groupby_sum(self, masked_dataframe, self._axis, self._by_dataframe, self._by_names, **kwargs)
        else:
            output_dataframe = qc.groupby_sum(self, None, self._axis, self._by_dataframe, self._by_names, **kwargs)
        return output_dataframe

    def all(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'all', **kwargs)

    def any(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'any', **kwargs)

    def backfill(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'backfill', **kwargs)

    def bfill(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'bfill', **kwargs)

    def boxplot(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'boxplot', **kwargs)

    def corr(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'corr', **kwargs)

    def corrwith(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'corrwith', **kwargs)

    def cov(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'cov', **kwargs)

    def cumcount(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'cumcount', **kwargs)

    def cummax(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'cummax', **kwargs)

    def cummin(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'cummin', **kwargs)

    def cumprod(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'cumprod', **kwargs)

    def cumsum(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'cumsum', **kwargs)

    def describe(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'describe', **kwargs)

    def diff(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'diff', **kwargs)

    def ffill(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'ffill', **kwargs)

    def fillna(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'fillna', **kwargs)

    def filter(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'filter', **kwargs)

    def first(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'first', **kwargs)

    def head(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'head', **kwargs)

    def hist(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'hist', **kwargs)

    def idxmax(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'idxmax', **kwargs)

    def idxmin(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'idxmin', **kwargs)

    def last(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'last', **kwargs)

    def mad(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'mad', **kwargs)

    def max(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'max', **kwargs)

    def mean(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'mean', **kwargs)

    def min(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'min', **kwargs)

    def median(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'median', **kwargs)

    def ngroup(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'ngroup', **kwargs)

    def nth(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'nth', **kwargs)

    def nunique(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'nunique', **kwargs)

    def ohlc(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'ohlc', **kwargs)

    def pad(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'pad', **kwargs)

    def pct_change(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'pct_change', **kwargs)

    def plot(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'plot', **kwargs)

    def prod(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'prod', **kwargs)

    def quantile(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'quantile', **kwargs)

    def rank(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'rank', **kwargs)

    def resample(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'resample', **kwargs)

    def sample(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'sample', **kwargs)

    def sem(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'sem', **kwargs)

    def shift(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'shift', **kwargs)

    def size(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'size', **kwargs)

    def skew(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'skew', **kwargs)

    def std(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'std', **kwargs)

    def tail(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'tail', **kwargs)

    def take(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'take', **kwargs)

    def tshift(self, **kwargs):
        print("Deprecated function in Pandas API since version 1.1.0. Using shift instead.")
        return qc.groupby_default_to_pandas(self, 'shift', **kwargs)

    def var(self, **kwargs):
        return qc.groupby_default_to_pandas(self, 'var', **kwargs)


class SeriesGroupBy(DataFrameGroupBy):
    @property
    def ndim(self):
        return 1
