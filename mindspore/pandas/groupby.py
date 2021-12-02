import time
import numpy as np
from mindspore.pandas.backend.util import *
from mindspore.pandas.compiler.query_compiler import QueryCompiler as qc

class DataFrameGroupBy(object):
    def __init__(
        self,
        obj,
        by,
        axis,
        level,
        as_index,
        sort,
        group_keys,
        squeeze,
        observed,
        dropna,
        **kwargs
    ):
        self._backend_frame = obj.backend_frame
        self._index = self._backend_frame.index_from_partitions()
        self._columns = self._backend_frame.columns_from_partitions()
        self._axis = axis
        self._by = by

        self._drop = False
        if hashable(by):
            self._drop = by in self._columns
            if self._axis == 0 and by in self._columns:
                self._by_dataframe = self._backend_frame.get_columns(by)
            else:
                error("Current groupby doesn't support the single key not in the columns.")
        elif isinstance(by, list):
            ##implementing all by in the dataframe columns
            if self._axis == 0 and all((hashable(b) and b in self._columns) for b in by):
                self._by_dataframe = self._backend_frame.get_columns(by)
            self._drop = True
        else:
            error("Current groupby doesn't support keys not in the columns.")

    _index_grouped_cache = None

    @property
    def _index_grouped(self):
        if self._index_grouped_cache is None:
            by_values = self._backend_frame.__getitem__(self._axis, self._by)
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

    def count(self, **kwargs):
        if self._drop == True:
            by_list = [self._by] if not isinstance(self._by, list) else self._by
            if self._axis == 0:
                masked_dataframe = qc.groupby_drop(self, columns=by_list)
            else:
                masked_dataframe = qc.groupby_drop(self, index=by_list)
            output_dataframe = qc.groupby_count(self, masked_dataframe, self._axis, self._by_dataframe, **kwargs)
        else:
            output_dataframe = qc.groupby_count(self, None, self._axis, self._by_dataframe, **kwargs)
        return output_dataframe

    def sum(self, **kwargs):
        if self._drop == True:
            by_list = [self._by] if not isinstance(self._by, list) else self._by
            if self._axis == 0:
                masked_dataframe = qc.groupby_drop(self, columns=by_list)
            else:
                masked_dataframe = qc.groupby_drop(self, index=by_list)
            output_dataframe = qc.groupby_sum(self, masked_dataframe, self._axis, self._by_dataframe, **kwargs)
        else:
            output_dataframe = qc.groupby_sum(self, None, self._axis, self._by_dataframe, **kwargs)
        return output_dataframe
