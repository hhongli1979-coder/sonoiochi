# Copyright 2021-2022 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
import time
import numpy as np
import pandas
# from pandas._libs import lib

import mindspore.pandas as mpd
from mindspore.pandas.dataframe import *
from mindspore.pandas.series import *
from . import config
from .compiler.query_plan import PlanOpMixin


class DataFrameGroupBy(PlanOpMixin):
    def __init__(
        self,
        dataframe,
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
        super(DataFrameGroupBy, self).__init__()
        self._df = dataframe
        self._axis = axis
        self._by = by
        if config.mode == 'lazy':
            # In lazy mode, these attributes are not yet set
            from .compiler.logicalplan_builder import LogicalPlanBuilder as qc
            self._qc = qc
            self._backend_frame = self._index = self._columns = None
            self._by_names = None
            self._by_dataframe = None
            self._drop = None
        else:
            from .compiler.query_compiler import QueryCompiler as qc
            self._qc = qc
            self._backend_frame = dataframe.backend_frame
            self._index = self._backend_frame.index_from_partitions()
            self._columns = self._backend_frame.columns_from_partitions()
            self._by_names = by_names
            self._by_dataframe = by_dataframe
            self._drop = drop
        
        self._is_series = isinstance(self, SeriesGroupBy)

        if level is not None:
            raise NotImplementedError(f"argument level {level} is not supported yet.")
        if not sort:
            raise NotImplementedError(f"argument sort {sort} is not supported yet.")
        if not group_keys:
            raise NotImplementedError(f"argument group_keys {group_keys} is not supported yet.")
        if observed:
            raise NotImplementedError(f"argument observed {observed} is not supported yet.")
        if not dropna:
            raise NotImplementedError(f"argument dropna {dropna} is not supported yet.")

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
            if config.mode == 'lazy':
                self = mpd.run(self)

            try:
                if isinstance(self._by, (list, pandas.Grouper)) :
                    # using the default pandas implementation
                    self._index_grouped_cache = self._qc.groupby_default_to_pandas(self, 'groups', force_series=self._is_series)
                elif hashable(self._by) and not isinstance(self._by, pandas.Grouper):
                    by_values = self._backend_frame[self._by]
                    if self._axis == 0:
                        self._index_grouped_cache = self._index.groupby(by_values)
                    else:
                        self._index_grouped_cache = self._columns.groupby(by_values)
            except NotImplementedError:
                raise NotImplementedError("{} type of by is not implemented yet.".format(type(self._by)))
        return self._index_grouped_cache

    @property
    def ngroups(self):
        return len(self._index_grouped)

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
        if config.mode == 'lazy':
            self = mpd.run(self)

        # NOTE: currently support single or multi column in the DataFrameGroupBy results
        if any([isinstance(key, list), isinstance(key, tuple), isinstance(key, pandas.Series), isinstance(key, mpd.Series)]):
            if isinstance(key, tuple):
                key = list(key)

            # NOTE: kwargs["by_names"] set the indexes for dataframe,
            if isinstance(self._by, list) and all(hashable(b) for b in self._by):   # list of labels
                if isinstance(key, pandas.Series):
                    key = key.tolist()
                elif isinstance(key, mpd.Series):
                    key = key.to_pandas().to_list()

                cols_needed = sorted(key+self._by, key=lambda x: str(x))    # Sorted by the same type
                key = [col for col in self._columns if col in cols_needed]
            elif hashable(self._by):    # a single labels
                cols_needed = sorted(key+[self._by])
                key = [col for col in self._columns if col in cols_needed]
            else:   # _by is mapping
                pass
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
        elif any([isinstance(key, pandas.DataFrame), isinstance(key, mpd.DataFrame), isinstance(key, dict)]):
            # key is in type[dict, pandas.DataFrame, mindspore.pandas.DataFrame]
            raise TypeError(f"unhashable type: '{key.__class__.__name__}'")
        else:
            raise NotImplementedError(f"Current DataFrame groupby doesn't support {type(key)} type keys.")

    def func_wrapper(self, groupby_method_name, **kwargs):
        if isinstance(self._by, pandas.Grouper):
            output_dataframe = self._qc.groupby_default_to_pandas(self, groupby_method_name, force_series=self._is_series, **kwargs)
        else:
            output_dataframe = self._qc.groupby_reduce(groupby_method_name, self, self._drop, self._by, self._axis,
                                                   self._by_dataframe, self._by_names, **kwargs)
        return output_dataframe

    def all(self, **kwargs):
        return self.func_wrapper('all', **kwargs)

    def any(self, **kwargs):
        return self.func_wrapper('any', **kwargs)

    def backfill(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'backfill', force_series=self._is_series, **kwargs)

    def bfill(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'bfill', force_series=self._is_series, **kwargs)

    def boxplot(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'boxplot', force_series=self._is_series, **kwargs)

    def corr(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'corr', force_series=self._is_series, **kwargs)

    def corrwith(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'corrwith', force_series=self._is_series, **kwargs)

    def cov(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'cov', force_series=self._is_series, **kwargs)

    def count(self, **kwargs):
        return self.func_wrapper('count', **kwargs)

    def cumcount(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'cumcount', force_series=self._is_series, **kwargs)

    def cummax(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'cummax', force_series=self._is_series, **kwargs)

    def cummin(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'cummin', force_series=self._is_series, **kwargs)

    def cumprod(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'cumprod', force_series=self._is_series, **kwargs)

    def cumsum(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'cumsum', force_series=self._is_series, **kwargs)

    def describe(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'describe', force_series=self._is_series, **kwargs)

    def diff(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'diff', force_series=self._is_series, **kwargs)

    def ffill(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'ffill', force_series=self._is_series, **kwargs)

    def fillna(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'fillna', force_series=self._is_series, **kwargs)

    def filter(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'filter', force_series=self._is_series, **kwargs)

    def first(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'first', force_series=self._is_series, **kwargs)

    def head(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'head', force_series=self._is_series, **kwargs)

    def hist(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'hist', force_series=self._is_series, **kwargs)

    def idxmax(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'idxmax', force_series=self._is_series, **kwargs)

    def idxmin(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'idxmin', force_series=self._is_series, **kwargs)

    def last(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'last', force_series=self._is_series, **kwargs)

    def mad(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'mad', force_series=self._is_series, **kwargs)

    def max(self, **kwargs):
        return self.func_wrapper('max', **kwargs)

    def mean(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'mean', force_series=self._is_series, **kwargs)

    def min(self, **kwargs):
        return self.func_wrapper('min', **kwargs)

    def median(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'median', force_series=self._is_series, **kwargs)

    def ngroup(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'ngroup', force_series=self._is_series, **kwargs)

    def nth(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'nth', force_series=self._is_series, **kwargs)

    def nunique(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'nunique', force_series=self._is_series, **kwargs)

    def ohlc(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'ohlc', force_series=self._is_series, **kwargs)

    def pad(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'pad', force_series=self._is_series, **kwargs)

    def pct_change(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'pct_change', force_series=self._is_series, **kwargs)

    def plot(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'plot', force_series=self._is_series, **kwargs)

    def prod(self, **kwargs):
        return self.func_wrapper('prod', **kwargs)

    def quantile(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'quantile', force_series=self._is_series, **kwargs)

    def rank(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'rank', force_series=self._is_series, **kwargs)

    def resample(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'resample', force_series=self._is_series, **kwargs)

    def sample(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'sample', force_series=self._is_series, **kwargs)

    def sem(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'sem', force_series=self._is_series, **kwargs)

    def shift(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'shift', force_series=self._is_series, **kwargs)

    def size(self, **kwargs):
        result = self.func_wrapper('size', **kwargs)
        # #TODO: ADD front-end squeeze and rename API to handle DataFrame output
        # if not isinstance(output_dataframe, Series):
        #     result = result.squeeze(axis=1)
        return result

    def skew(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'skew', force_series=self._is_series, **kwargs)

    def sum(self, **kwargs):
        return self.func_wrapper('sum', **kwargs)

    def std(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'std', force_series=self._is_series, **kwargs)

    def tail(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'tail', force_series=self._is_series, **kwargs)

    def take(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'take', force_series=self._is_series, **kwargs)

    def tshift(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'tshift', force_series=self._is_series, **kwargs)

    def var(self, **kwargs):
        return self._qc.groupby_default_to_pandas(self, 'var', force_series=self._is_series, **kwargs)


class SeriesGroupBy(DataFrameGroupBy):
    def __init__(
        self,
        dataframe,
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
        if not as_index:
            raise RuntimeError(f"argument as_index {as_index} is valid only for DataFrame.")
        super(SeriesGroupBy, self).__init__(dataframe, by, axis, level, as_index, sort, group_keys, squeeze, observed,
                                            dropna, by_names, by_dataframe, drop=as_index, **kwargs)

    @property
    def ndim(self):
        return 1
