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
        # idx_name,
        drop=False,
        **kwargs
    ):
        self._backend_frame = obj.backend_frame
        self._index = self._backend_frame.index_from_partitions()
        self._columns = self._backend_frame.columns_from_partitions()
        self._axis = axis
        self._by = by
        if self._by in self._columns:
            self._by_dataframe = self._backend_frame.get_columns(self._by)
        else:
            error("by is not in the columns")
        ##TODO1: currently process single columns groupby

        ##TODO2: Add conditions for dropping
        self._drop = True
        by_values = self._backend_frame.__getitem__(self._axis, self._by)
        if self._axis == 0:
            self._index_grouped = self._index.groupby(by_values)
        else:
            self._index_grouped = self._columns.groupby(by_values)

    @property
    def ngroups(self):
        return len(self._index_grouped.keys())

    @property
    def groups(self):
        return self._index_grouped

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
