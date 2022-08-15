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
import numpy as np
import pandas
from pandas.core import algorithms
from pandas.core.common import is_bool_indexer, apply_if_callable
from pandas.core.indexing import check_bool_indexer
from pandas.core.indexes.api import ensure_index_from_sequences
from pandas._libs.lib import no_default, is_list_like, is_scalar, maybe_convert_objects
from pandas.api.types import is_integer_dtype
from pandas.core.dtypes.cast import maybe_downcast_to_dtype
from pandas.core.reshape.pivot import _add_margins
from pandas.core.reshape.util import cartesian_product
from pandas.core.dtypes.generic import ABCDataFrame, ABCSeries
from pandas.core.indexes.api import MultiIndex
from typing import Dict, Iterator

import mindspore.pandas as mpd
from mindspore.pandas.util import *
from mindspore.pandas.compiler.function_factory import FunctionFactory as ff
from mindspore.pandas.backend.base_io import BaseIO
from mindspore.pandas.backend.base_general import BaseGeneral
import mindspore.pandas.compiler.list_factory as list_ff


class QueryCompiler:

    @classmethod
    def read_csv(cls, filepath, **kwargs):
        frame = BaseIO.read_csv(filepath, **kwargs)
        return mpd.DataFrame(data=frame)

    @classmethod
    def read_feather(cls, filepath, **kwargs):
        frame = BaseIO.read_feather(filepath, **kwargs)
        return mpd.DataFrame(data=frame)

    @classmethod
    def groupby(
            cls, input_dataframe,
            by=None,
            axis=0,
            level=None,
            as_index=True,
            sort=True,
            group_keys=True,
            squeeze: bool = no_default,
            observed=False,
            dropna=True
    ):
        by_dataframe = None
        by_names = None
        drop = as_index
        if hashable(by) and not isinstance(by, pandas.Grouper):
            if axis == 0 and by in input_dataframe.columns:
                # TODO: Check for 'by' is function and 'by' is dictionary and create test cases
                if isinstance(by, (list, np.ndarray, pandas.Index, pandas.Series, mpd.Series)):
                    by_dataframe = input_dataframe.backend_frame.get_columns(by, is_series=False)
                else:
                    by_dataframe = input_dataframe.backend_frame.get_columns(by, is_series=True)
                by_names = by
            else:
                raise TypeError(f"'{by.__class__.__name__}' object is not callable")
        elif isinstance(by, list):
            if len(by) == 0:
                raise ValueError("No group keys passed!")
            # Implementing all by in  the dataframe columns
            if axis == 0 and all((hashable(b) and b in input_dataframe.columns) for b in by):   # if by is a List of labels
                if isinstance(by, (list, np.ndarray, pandas.Index, pandas.Series, mpd.Series)):
                    by_dataframe = input_dataframe.backend_frame.get_columns(by, is_series=False)   # Get the columns corresponding to labels
                else:
                    by_dataframe = input_dataframe.backend_frame.get_columns(by, is_series=True)
                by_names = by
            elif all((isinstance(b, dict) or isinstance(b, mpd.Series) or isinstance(b, pandas.Series)) for b in by):   # if by is a List of mapping (map colmnms by orders), we need to transpose the mapping list
                def transpose_list(by):
                    """ Transpose a 2d list without changing elements' type
                        lst = np.array([[y for y in x.values()] for x in by]).T cannot be used since it will auto convert elements' type
                    """
                    lst = [[] for x in range(len(by[0]))]
                    for i in range(len(by)):
                        for j in range(len(by[i])):
                            lst[j].append(by[i][j])
                    return lst
                if isinstance(by[0], dict): # Case: List of Dict
                    """ Dict mapping does not have label name, so dict only pick columns by order
                    """
                    lst = transpose_list(by) # convert dict to lst and Transpose
                    col = input_dataframe.backend_frame.columns[:len(by)]
                if isinstance(by[0], mpd.Series) or isinstance(by[0], pandas.Series):   # Case: List of Series
                    lst = transpose_list(by)
                    by = [x.backend_frame.to_pandas(force_series=True).name for x in by] # by should be a list of labels (will be dropped to speed up)
                    col = by  # same as by

                by_dataframe = cls.create_backend_frame(lst, index=None, columns=col, dtype=None, copy=None)
                by_names = col
            elif all(isinstance(b, int) for b in by):   # numbers mapping
                if len(by) == len(input_dataframe.backend_frame.index):
                    by_dataframe = cls.create_backend_frame(by, index=None, columns=None, dtype=None, copy=None)
                else:
                    raise KeyError(by[0])
            else:
                raise TypeError(f"'{by[0].__class__.__name__}' object is not callable")

        elif isinstance(by, mpd.Series) or isinstance(by, Dict) or isinstance(by, np.ndarray):
            if not isinstance(input_dataframe, mpd.DataFrame):
                raise AttributeError(f"'{input_dataframe.__class__.__name__}' object has no attribute 'columns'")
            # Series, nparray and Dict are only support mapping
            by_dataframe = cls.create_backend_frame(by, index=None, columns=None, dtype=None, copy=None, container_type=pandas.Series)
            if isinstance(by, mpd.Series):
                # NOTE: by is a list of label which used to drop the key column to speed up
                by = [by.backend_frame.to_pandas(force_series=True).name]    # set by to series name
            by_names = by
        elif isinstance(by, pandas.Grouper):
            drop = True
            pass
        else:
            raise TypeError(f"'{by.__class__.__name__}' object is not callable")
        from ..groupby import DataFrameGroupBy, SeriesGroupBy

        if isinstance(input_dataframe, mpd.DataFrame):
            result = DataFrameGroupBy(
                dataframe=input_dataframe,
                by=by,
                axis=axis,
                level=level,
                as_index=as_index,
                sort=sort,
                group_keys=group_keys,
                squeeze=squeeze,
                observed=observed,
                dropna=dropna,
                by_names=by_names,
                by_dataframe=by_dataframe,
                drop=drop
            )
        else:
            result = SeriesGroupBy(
                dataframe=input_dataframe,
                by=by,
                axis=axis,
                level=level,
                as_index=as_index,
                sort=sort,
                group_keys=group_keys,
                squeeze=squeeze,
                observed=observed,
                dropna=dropna,
                by_names=by_names,
                by_dataframe=by_dataframe,
                drop=drop
            )
        return result

    @classmethod
    def rolling(
            cls, input_dataframe,
            window=None,
            min_periods=None,
            center=False,
            win_type=None,
            on=None,
            axis=0,
            closed=None,
            method="single",
    ):

        from ..rolling import DataFrameRolling, SeriesRolling

        if isinstance(input_dataframe, mpd.DataFrame):
            result = DataFrameRolling(
                dataframe=input_dataframe,
                window=window,
                min_periods=min_periods,
                center=center,
                win_type=win_type,
                on=on,
                axis=axis,
                closed=closed,
                method=method
            )
        else:
            result = SeriesRolling(
                dataframe=input_dataframe,
                window=window,
                min_periods=min_periods,
                center=center,
                win_type=win_type,
                on=on,
                axis=axis,
                closed=closed,
                method=method
            )
        return result

    @classmethod
    def mean(cls, input_dataframe, axis=0, skipna=True, numeric_only=False, **kwargs):
        map_func = ff.sum_count(axis=axis, skipna=skipna, numeric_only=numeric_only, **kwargs)
        reduce_func = ff.reduce_mean(axis=axis, skipna=skipna)
        frame = input_dataframe.backend_frame.map_reduce(map_func, reduce_func, axis=axis)
        result = mpd.Series(data=frame)

        if isinstance(input_dataframe, mpd.Series):
            return result[0]
        else:
            return result

    @classmethod
    def max(cls, input_dataframe, axis=None, skipna=True, level=None, numeric_only=None, **kwargs):
        func = ff.max(axis=axis, numeric_only=numeric_only, skipna=skipna, level=level, **kwargs)
        if level is None and numeric_only is not True:
            result = input_dataframe.backend_frame.map_reduce(map_func=func, reduce_func=func, axis=axis,
                                                              concat_axis=axis ^ 1)
        else:
            result = input_dataframe.backend_frame.reduce(func=func, axis=axis)

        if level is None:
            result = mpd.Series(data=result)
            if isinstance(input_dataframe, mpd.Series):
                result = result.squeeze()
        else:
            if isinstance(input_dataframe, mpd.DataFrame):
                result = mpd.DataFrame(data=result)
            else:
                result = mpd.Series(data=result)

        return result

    @classmethod
    def min(cls, input_dataframe, axis=None, skipna=True, level=None, numeric_only=None, **kwargs):
        func = ff.min(axis=axis, numeric_only=numeric_only, skipna=skipna, level=level, **kwargs)
        if level is None and numeric_only is not True:
            result = input_dataframe.backend_frame.map_reduce(map_func=func, reduce_func=func, axis=axis,
                                                              concat_axis=axis ^ 1)
        else:
            result = input_dataframe.backend_frame.reduce(func=func, axis=axis)

        if level is None:
            result = mpd.Series(data=result)
            if isinstance(input_dataframe, mpd.Series):
                result = result.squeeze()
        else:
            if isinstance(input_dataframe, mpd.DataFrame):
                result = mpd.DataFrame(data=result)
            else:
                result = mpd.Series(data=result)

        return result

    @classmethod
    def math_op(cls, df, op, other, axis='columns', level=None, fill_value=None):
        func = ff.math_op(op, axis, level, fill_value)
        if is_scalar(other):
            frame = df.backend_frame.injective_map(None, other, func, is_scalar=True)
        else:
            if isinstance(other, pandas.DataFrame):
                other = mpd.DataFrame(data=other)
            frame = df.backend_frame.injective_map(None, other.backend_frame, func, is_scalar=False)

        return mpd.DataFrame(data=frame)

    @classmethod
    def from_numpy(cls, input_array):
        frame = BaseIO.from_numpy(input_array)
        return mpd.DataFrame(data=frame)

    @classmethod
    def from_pandas(cls, pandas_input):
        frame = BaseIO.from_pandas(pandas_input)
        return mpd.DataFrame(data=frame)

    @classmethod
    def groupby_drop(cls, input_dataframe, index=None, columns=None):
        if index is not None:
            index_numeric_indices = np.sort(input_dataframe._index.get_indexer_for(
                input_dataframe._index[~input_dataframe._index.isin(index)].unique()))
        else:
            index_numeric_indices = None
            # index_numeric_indices = np.sort(input_dataframe._index.get_indexer_for(input_dataframe._index))
        if columns is not None:
            columns_numeric_indices = np.sort(input_dataframe._columns.get_indexer_for(
                input_dataframe._columns[~input_dataframe._columns.isin(columns)].unique()))
        else:
            columns_numeric_indices = None
            # columns_numeric_indices = np.sort(input_dataframe._columns.get_indexer_for(input_dataframe._columns))
        frame = input_dataframe._backend_frame.mask(rows_index=index_numeric_indices,
                                                    columns_index=columns_numeric_indices)
        return frame

    @classmethod
    def rolling_map(cls, rolling_method_name,input_dataframe, inner_kwargs, **kwargs):
        """
        input_dataframe: DataFrameRolling or SeriesRolling type
        """
        map_func = ff.rolling_map(rolling_method_name, **inner_kwargs)
        frame = input_dataframe._backend_frame.rolling_map(map_func, **kwargs)
        if isinstance(input_dataframe, mpd.rolling.SeriesRolling):
            return mpd.Series(data=frame)
        return mpd.DataFrame(data=frame)

    @classmethod
    def groupby_reduce(cls, groupby_method_name, input_dataframe, drop, by, axis, by_dataframe, by_names, **kwargs):
        """
        input_dataframe: DataFrameGroupBy type
        """
        map_func, reduce_func = get_groupby_reduce_functions(groupby_method_name, by_names)
        reset_index_func = ff.reset_index()
        if axis == 0:  # The value in argument `drop` is passed into `groupby_reduce()`.
            by_list = [by] if not isinstance(by, list) else by
            masked_dataframe = cls.groupby_drop(input_dataframe, columns=by_list)
            frame = masked_dataframe.groupby_reduce(axis, by_dataframe, drop, map_func, reduce_func, reset_index_func, **kwargs)
        elif drop:  # and axis == 1 or grouped by column(s)
            by_list = [by] if not isinstance(by, list) else by
            masked_dataframe = cls.groupby_drop(input_dataframe, index=by_list)
            frame = masked_dataframe.groupby_reduce(axis, by_dataframe, drop, map_func, reduce_func, reset_index_func, **kwargs)
        else:
            frame = input_dataframe._backend_frame.groupby_reduce(axis, by_dataframe, drop, map_func, reduce_func, reset_index_func,
                                                                  **kwargs)

        """
        Aggregate function `size()` needs a special handle. The output contains only the column name "size".
        If the `groupby`'s argument as_index is set to False, then the output will include the grouping column.
        For example:
        if the input dataframe is

        df = pd.DataFrame({'c1': [1, 2, 1, 3]})

        The output of `df.groupby(by='c1').size()` is a Series shown below

        c1
        1  2
        2  1
        3  1
        dtype: int64

        The output of `df.groupby(by='c1', as_index=False).size()` is a DataFrame shown below

           c1  size
        0   2     2
        1   4     2
        2   6     2

        """
        squeeze = False
        if groupby_method_name == 'size':
            if drop:
                frame = frame.mask(rows_index=None, columns_index=[0])
                squeeze = True
            else:
                frame = frame.mask(rows_index=None, columns_index=[0, 1])
                map_func = ff.rename(columns={0: 'size'})
                frame = frame.reduce(map_func, axis=1)

        if isinstance(input_dataframe, mpd.groupby.SeriesGroupBy) or squeeze:
                result = mpd.Series(data=frame.squeeze())
        else:
            result = mpd.DataFrame(data=frame)
        return result

    @classmethod
    def fillna(cls, **kwargs):
        input_dataframe = kwargs.pop("input_dataframe", None)
        squeeze_self = kwargs.pop("squeeze_self", False)
        squeeze_value = kwargs.pop("squeeze_value", False)
        axis = kwargs.get("axis", 0)
        value = kwargs.pop("value")
        method = kwargs.get("method", None)
        limit = kwargs.get("limit", None)
        inplace = kwargs.get("inplace", False)
        full_axis = method is not None or limit is not None

        if isinstance(value, dict):
            func_dict = {
                col: val for (col, val) in value.items() if col in input_dataframe.columns
            }
            map_func = ff.fill_na(value=func_dict, **kwargs)
        else:
            map_func = ff.fill_na(value=value, **kwargs)

        if full_axis:
            frame = input_dataframe.backend_frame.reduce(func=map_func, axis=axis)
        else:
            frame = input_dataframe.backend_frame.map(map_func)
        if inplace:
            return None
        if isinstance(input_dataframe, mpd.Series):
            return mpd.Series(data=frame)
        return mpd.DataFrame(data=frame)

    @classmethod
    def sum(cls, input_dataframe, axis=0, skipna=True, numeric_only=False, min_count=0, **kwargs):
        if not isinstance(min_count, int):
            raise TypeError(f"min_count should be an integer")
        if min_count > 0:
            map_func = ff.sum_count(axis=axis, skipna=skipna, numeric_only=numeric_only, **kwargs)
        else:
            map_func = ff.sum(axis=axis, skipna=skipna, numeric_only=numeric_only, **kwargs)

        reduce_func = ff.reduce_sum(axis=axis, skipna=skipna, min_count=min_count)
        frame = input_dataframe.backend_frame.map_reduce(map_func, reduce_func, axis=axis)

        return mpd.Series(data=frame)

    @classmethod
    def count(cls, input_dataframe, axis=0, numeric_only=False, **kwargs):
        func = ff.count(axis=axis, numeric_only=numeric_only, **kwargs)
        reduce_func = ff.sum(axis=axis, skipna=False, numeric_only=numeric_only, min_count=0, **kwargs)

        if numeric_only is not True:
            result = input_dataframe.backend_frame.map_reduce(map_func=func, reduce_func=reduce_func, axis=axis,
                                                              concat_axis=axis ^ 1)
        else:
            result = input_dataframe.backend_frame.reduce(func=func, axis=axis)

        result = mpd.Series(data=result)
        if isinstance(input_dataframe, mpd.Series):
            result = result.squeeze()

        return result

    # Function to calculate the Standard Deviation of a Data Frame
    @classmethod
    def std(cls, input_dataframe, axis, skipna, level, ddof, numeric_only, **kwargs):
        if input_dataframe.backend_frame.partitions[0, 0].container_type is pandas.DataFrame:
            is_series = False
        else:
            is_series = True
        map_func = ff.std(axis=axis, skipna=skipna, level=level,
                          ddof=ddof, numeric_only=numeric_only, is_series=is_series, **kwargs)

        result = input_dataframe.backend_frame.reduce(map_func, axis=axis)

        if is_scalar(result):
            return result
        elif level is None:
            return mpd.Series(data=result)
        else:
            return mpd.DataFrame(data=result)

    @classmethod
    def rename(cls, input_dataframe, mapper=None, *, index=None, columns=None, axis=None,
               copy=True, inplace=False, level=None, errors='ignore'):
        if (columns != None or index != None):
            map_func = ff.rename(mapper=mapper, index=index, columns=columns, axis=axis,
                                 copy=copy, inplace=inplace, level=level, errors=errors)

            if (columns != None):
                frame = input_dataframe.backend_frame.reduce(map_func, axis=1)
            elif (index != None):
                frame = input_dataframe.backend_frame.reduce(map_func, axis=0)

            return mpd.DataFrame(data=frame)

        map_func = ff.rename(mapper=mapper, index=index, columns=columns, axis=axis,
                             copy=copy, level=level, errors=errors)

        frame = input_dataframe.backend_frame.map(map_func)

        if inplace:
            input_dataframe.backend_frame = frame
        else:
            return mpd.DataFrame(data=frame)

    @classmethod
    def isna(cls, **kwargs):
        input_dataframe = kwargs.pop("input_dataframe", None)
        is_series = kwargs.pop("is_series", False)
        func = ff.isna(**kwargs)
        frame = input_dataframe.backend_frame.map(func)
        if is_series:
            return mpd.Series(data=frame)
        else:
            return mpd.DataFrame(data=frame)

    @classmethod
    def dtypes(cls, **kwargs):
        input_dataframe = kwargs.pop("input_dataframe", None)
        func = ff.dtypes(**kwargs)
        frame = input_dataframe.backend_frame.map(func)
        output_frame = frame.reduce(ff.dtypes_post(), 0, 1)
        return mpd.Series(output_frame)

    @classmethod
    def isin(cls, **kwargs):
        input_dataframe = kwargs.pop("input_dataframe", None)
        func = ff.isin(**kwargs)
        frame = input_dataframe.backend_frame.map(func)
        return mpd.DataFrame(data=frame)

    @classmethod
    def dropna(cls, input_dataframe, axis, how, thresh, subset, inplace):
        func = ff.dropna(axis, how, thresh, subset, inplace)
        # Change axis since reduce uses axis of 0 as column
        frame = input_dataframe.backend_frame.reduce(func, axis=axis ^ 1)
        return mpd.DataFrame(data=frame)

    @classmethod
    def drop(cls, input_dataframe, index=None, columns=None, ignore_index=False):
        if index is not None:
            index_numeric_indices = np.sort(input_dataframe.index.get_indexer_for(
                input_dataframe.index[~input_dataframe.index.isin(index)].unique()
            ))
        else:
            index_numeric_indices = np.sort(input_dataframe.index.get_indexer_for(input_dataframe.index))
        if columns is not None:
            columns_numeric_indices = np.sort(input_dataframe.columns.get_indexer_for(
                input_dataframe.columns[~input_dataframe.columns.isin(columns)].unique()
            ))
        else:
            columns_numeric_indices = np.sort(input_dataframe.columns.get_indexer_for(
                input_dataframe.columns
            ))
        frame = input_dataframe.backend_frame.mask(rows_index=index_numeric_indices,
                                                   columns_index=columns_numeric_indices)

        result = mpd.DataFrame(frame)
        if ignore_index:
            result = result.reset_index(drop=True)
        return result

    @classmethod
    def getitem_array(cls, input_dataframe, key):
        if isinstance(key, slice):
            return cls.getitem_row_array(input_dataframe, key)

        if isinstance(key, mpd.Series):
            get_item_fn = ff.get_item(is_scalar=True)
            df_row_split_points = input_dataframe.backend_frame.get_axis_split_points(axis=0)
            key_row_split_points = key.backend_frame.get_axis_split_points(axis=0)
            if not np.array_equal(df_row_split_points, key_row_split_points):
                key = key.backend_frame.axis_repartition(axis=0, by='split_pos', by_data=df_row_split_points)
                frame = input_dataframe.backend_frame.injective_map(key, None, get_item_fn, is_scalar=True)
            else:
                frame = input_dataframe.backend_frame.injective_map(key.backend_frame, None, get_item_fn, is_scalar=True)
            ###delete the empty dataframe if any exists in the output_partitions
            frame = frame.remove_empty_rows()
            return type(input_dataframe)(frame)

        index = input_dataframe.backend_frame.index
        columns = input_dataframe.backend_frame.columns
        if is_bool_indexer(key) or is_boolean_array(key):
            if isinstance(key, pandas.Series) and not key.index.equals(index):
                warning.warn(
                    "Boolean Series key will be reindexed to match DataFrame index.",
                    PendingDeprecationWarning,
                    stacklevel=3)
            elif len(key) != len(index):
                raise ValueError(f"Item wrong length {len(key)} instead of {len(index)}.")
            key = check_bool_indexer(index, key)
            key = pandas.RangeIndex(len(index))[key]
            if len(key):
                return cls.getitem_row_array(input_dataframe, key)
            else:
                # Return an empty DataFrame of all the input columns
                return cls.from_pandas(pandas.DataFrame(columns=columns))
        else:
            if any(k not in columns for k in key):
                # If this code is change, please update the error msg in `project_with_pred`.
                msg = str([k for k in key if k not in columns]).replace(",", "")
                raise KeyError(f"{msg} not in index")
            return cls.getitem_column_array(input_dataframe, key)

    @classmethod
    def project_with_pred(cls, df, columns, lhs: str, op: str, rhs: int):
        df_columns = df.columns
        if isinstance(columns, (list, np.ndarray, pandas.Index, pandas.Series, mpd.Series)):
            output_series = False
            # Flag an error if the projected column(s) are not in the input dataframe
            # This is in line with the error raised in `getitem_array`.
            if any(c not in df_columns for c in columns):
                msg = str([c for c in columns if c not in df_columns]).replace(",", "")
                raise KeyError(f"{msg} not in index")
        else:
            output_series = True
            # Flag an error if the projected column is not in the input dataframe
            # This is in line with the error raised in `getitem_column`.
            if columns not in df.columns:
                raise AttributeError(f"{type(df).__name__} object has no attribute '{columns}'")
            columns = [columns]
        if output_series:
            frame = df.backend_frame.get_columns(columns, lhs, op, rhs, is_series=True)
            return mpd.Series(frame)
        else:
            frame = df.backend_frame.get_columns(columns, lhs, op, rhs, is_series=False)
            return mpd.DataFrame(frame)

    @classmethod
    def getitem_column(cls, input_dataframe, key):
        key = apply_if_callable(key, input_dataframe)
        if key not in input_dataframe.columns or cls.has_multiindex(input_dataframe, axis=1):
            # If this code is change, please update the error msg in `project_with_pred`.
            raise AttributeError(f"{type(input_dataframe).__name__} object has no attribute '{key}'")
        if isinstance(key, str):
            is_series = True
        else:
            is_series = False
        ser = cls.getitem_column_array(input_dataframe, key, is_series)
        # Does the squeeze on the column axis always results in a Series?
        if isinstance(ser, mpd.Series):
            ser._parent = input_dataframe
            ser._parent_axis = 1
            ser._parent_key = key
        return ser

    @classmethod
    def getitem_column_array(cls, input_dataframe, columns=None, is_series=False):
        """
        This function is not called from any external pandas API.
        """
        frame = input_dataframe.backend_frame.get_columns(columns, is_series=is_series)
        if is_series:
            return mpd.Series(frame)
        elif is_scalar(columns) and hasattr(frame, 'columns') and frame.series_like:
            return mpd.Series(frame)
        return mpd.DataFrame(frame)

    @classmethod
    def getitem_row_array(cls, input_dataframe, indexes=None):
        """
        This function is not called from any external pandas API.
        """
        frame = input_dataframe.backend_frame.get_rows(indexes)
        input_type = type(input_dataframe)
        return input_type(frame)

    @classmethod
    def getitem_row_array_with_pred(cls, input_dataframe, columns, lhs: str, op: str, rhs: int):
        if isinstance(columns, list):
            output_series = False
        else:
            output_series = True
            columns = [columns]
        frame = input_dataframe.backend_frame.get_rows_with_pred(columns, lhs, op, rhs)
        if output_series:
            return mpd.Series(frame)
        else:
            return mpd.DataFrame(frame)

    @classmethod
    def append(cls,input_dataframe, other, ignore_index=False, verify_integrity=False, sort=False, **kwargs):
        append_df = input_dataframe.backend_frame.append(other.backend_frame)
        output_df = mpd.DataFrame(append_df)

        if verify_integrity:
            list_input = list(input_dataframe.index)
            list_other = list(other.index)
            for i in range(len(list_input)):
                for j in range(len(list_other)):
                    if list_input[i] == list_other[j]:
                        raise ValueError(f"creating index with duplicates.")

        if ignore_index:
            output_df = cls.reset_index(output_df, drop=True)

        if sort:
            output_df = output_df.sort_index(axis=1)

        return output_df

    @classmethod
    def merge(cls, **kwargs):
        how = kwargs.get('how')
        on = kwargs.get('on')
        left_on = kwargs.get('left_on')
        right_on = kwargs.get('right_on')
        suffixes = kwargs.get('suffixes')
        left = kwargs.pop('left')
        right = kwargs.pop('right')
        sort = kwargs.pop('sort')

        if how in ['left', 'inner']:
            apply_func = ff.merge(right, **kwargs)
            frame = left.backend_frame.reduce(apply_func, axis=1)
        else:
            apply_func = ff.merge(left, **kwargs)
            frame = right.backend_frame.reduce(apply_func, axis=1)

        pandas_frame = frame.to_pandas()
        columns = pandas_frame.columns
        if on:
            if how == 'right':
                by = [o if o in columns else o + suffixes[1] for o in on]
            else:
                by = [o if o in columns else o + suffixes[0] for o in on]
        elif left_on and right_on:
            if how == 'right':
                by = [o if o in columns else o + suffixes[1] for o in right_on]
            else:
                by = [o if o in columns else o + suffixes[0] for o in left_on]
        else:
            by = columns

        if sort:
            pandas_frame.sort_values(
                ignore_index=True,
                kind="mergesort",
                by=by,
                inplace=True
            )
        else:
            if how == 'inner':
                key = left.backend_frame.to_pandas().loc[:, by[0]]
                key.drop_duplicates(inplace=True)
                key.reset_index(inplace=True, drop=True)
                lkey = {v: k for k, v in key.to_dict().items()}
                pandas_frame.sort_values(
                    ignore_index=True,
                    kind="mergesort",
                    by=by,
                    inplace=True,
                    key=lambda x: x.map(lkey)
                )
            else:
                pandas_frame.reset_index(inplace=True, drop=True)

        return mpd.DataFrame(pandas_frame)

    @classmethod
    def create_backend_frame(cls, data, index, columns, dtype, copy, container_type=pandas.DataFrame):
        frame = BaseIO.create_backend_frame(data, index, columns,  dtype, copy, container_type)
        return frame

    @classmethod
    def default_to_pandas(cls, df, df_method, *args, force_series=False, **kwargs):
        """Default the API call to pandas.
        Args:
            df: mindspore.pandas.DataFrame.
            df_method: callable, the API that is called.
            args: tuple, parameters passed to df_method.
            kwargs: dict, keyword parameters passed to df_method.
        Returns:
            result: mindspore.pandas.DataFrame.
        Raises:
            AttributeError: when there is no corresponding API found in pandas.
        """
        pandas_df = df.backend_frame.to_pandas(force_series=force_series)
        func_name = getattr(df_method, "__name__", str(df_method))

        list_args = [args] if not is_list_like(args) else args
        for i, arg in enumerate(list_args):
            if hasattr(arg, "to_pandas"):
                list_args[i] = arg.to_pandas()
        args = tuple(list_args)

        for param_name, param in kwargs.items():
            if hasattr(param, "to_pandas"):
                kwargs[param_name] = param.to_pandas()

        try:
            if func_name in ['loc', 'iloc']:
                assert len(args) == 3
                getattr(pandas_df, func_name)[args[1], args[0]] = args[2]
                df.backend_frame.update(pandas_df)
                return
            else: 
                if func_name == 'agg':
                    args_ = list(args)
                    # Second argument to agg must be axis
                    if 'agg_axis' in kwargs:
                        agg_axis = kwargs['agg_axis']
                        del kwargs['agg_axis']
                    else:
                        agg_axis = 0
                    args_.insert(1, agg_axis)
                    args = tuple(args_)
                result = getattr(pandas_df, func_name)(*args, **kwargs)
        except AttributeError:
            raise RuntimeError(f"{func_name} not supported")

        ## setitem does the inplace changes
        if func_name in ['__setitem__']:
            df.backend_frame.update(pandas_df)
            return

        if isinstance(result, tuple):
            return tuple(cls.try_cast_to_mindspore(data) for data in result)
        else:
            return cls.try_cast_to_mindspore(result)

    @classmethod
    def try_cast_to_mindspore(cls, data):
        if isinstance(data, pandas.DataFrame):
            return mpd.DataFrame(data)
        elif isinstance(data, pandas.Series):
            return mpd.Series(data)
        else:
            return data

    @classmethod
    def groupby_default_to_pandas(cls, input_dataframe, groupby_method_name, force_series=False, **kwargs):
        # Convert all mpd.Series into Original pandas Series in by List
        by = input_dataframe._by
        if isinstance(by, list) and all(isinstance(n, mpd.Series) for n in by):
            by = [x.to_pandas() for x in by]
        elif isinstance(by, mpd.Series):
            by = by.to_pandas()
        pandas_groupbyframe = input_dataframe._backend_frame.to_pandas(force_series=force_series).groupby(by,
                                                                                 as_index=input_dataframe._drop)

        for param_name, param in kwargs.items():
            if hasattr(param, "backend_frame"):
                kwargs[param_name] = param.backend_frame.to_pandas()

        try:
            groupby_attr = getattr(pandas.core.groupby.DataFrameGroupBy, groupby_method_name)
        except AttributeError:
            raise RuntimeError(f"{groupby_method_name} not supported")

        if isinstance(groupby_attr, property):
            property_attr = getattr(pandas_groupbyframe, groupby_method_name)
            result = property_attr(**kwargs) if callable(property_attr) else property_attr
        else:
            result = groupby_attr(pandas_groupbyframe, **kwargs)

        if groupby_method_name == 'resample':
            # By default pandas does not return a grouper for resample op
            # And expects a further reduction operation such as sum()
            return result

        if isinstance(result, pandas.Series):
            return mpd.Series(result)
        elif isinstance(result, pandas.DataFrame):
            return mpd.DataFrame(result)
        else:
            return result

    @classmethod
    def default_to_pandas_general(cls, pandas_method, *args, **kwargs):
        """Default the API call to pandas.
        Args:
            pandas_method: callable, the API that is called.
            args: tuple, parameters passed to df_method.
            kwargs: dict, keyword parameters passed to df_method.
        Returns:
            result: mindspore.pandas.DataFrame or pandas.DatetimeIndex
        Raises:
            AttributeError: when there is no corresponding API found in pandas.
        """
        func_name = getattr(pandas_method, "__name__", str(pandas_method))

        list_args = list(args)
        for i, arg in enumerate(list_args):
            if hasattr(arg, "to_pandas"):
                list_args[i] = arg.to_pandas()
        args = tuple(list_args)

        for param_name, param in kwargs.items():
            if hasattr(param, "to_pandas"):
                kwargs[param_name] = param.to_pandas()

        try:
            result = getattr(pandas, func_name)(*args, **kwargs)
        except AttributeError:
            raise RuntimeError(f"{func_name} not supported")

        if not isinstance(result, (pandas.DataFrame, pandas.Series)):
            return result
        return mpd.DataFrame(result)

    @classmethod
    def combine(cls, input_dataframe, other_dataframe, orig_df_cols, orig_other_cols, df_shapes, func, fill_value=None, overwrite=True, **kwargs):
        fold_func = ff.combine(func=func,
                               fill_value=fill_value,
                               overwrite=overwrite,
                               **kwargs)
        frame = input_dataframe.backend_frame.combine_fold(other_dataframe.backend_frame, orig_df_cols, orig_other_cols, fold_func, df_shapes)
        return mpd.DataFrame(data=frame)

    @classmethod
    def pivot_table(cls,
                    data,
                    values,
                    index,
                    columns,
                    aggfunc,
                    fill_value,
                    margins: bool,
                    dropna: bool,
                    margins_name: str,
                    observed: bool,
                    sort: bool,
                    ):
        '''
        Based on pivot_table from pandas, with modifications:
        (1) Use parallelized groupby,
        (2) Aggregrate grouped columns using only the
            available Mindspore DataFrameGroupBy reduction
            methods,
        (3) Convert to pandas for handling fp accuracy, margins,
            MultiIndex
        '''

        keys = index + columns

        values_passed = values is not None
        if values_passed:
            if is_list_like(values):
                values_multi = True
                values = list(values)
            else:
                values_multi = False
                values = [values]

            # Make sure value labels are in data
            for i in values:
                if i not in data:
                    raise KeyError(i)

            to_filter = []
            for x in keys + values:
                if isinstance(x, pandas.Grouper):
                    x = x.key
                try:
                    if x in data:
                        to_filter.append(x)
                except TypeError:
                    pass
            if len(to_filter) < len(data.columns):
                data = data[to_filter]

        else:
            values = data.columns
            for key in keys:
                try:
                    values = values.drop(key)
                except (TypeError, ValueError, KeyError):
                    pass
            values = list(values)

        if isinstance(aggfunc, dict):
            # Requires DataFrameGroupBy.agg
            data = data.to_pandas()

            grouped = data.groupby(keys, observed=observed, sort=sort)
            agged = grouped.agg(aggfunc)
            agged = mpd.DataFrame(agged)

        else:
            # Use our parallel groupby
            grouped = data.groupby(keys, observed=observed, sort=sort)

            try:
                groupby_attr = getattr(grouped, aggfunc)
            except AttributeError:
                raise RuntimeError(f"{aggfunc} not supported")

            # Apply aggregration function on grouped dataframe
            agged = groupby_attr()

        agged_pandas = None
        if (
                isinstance(agged, mpd.DataFrame)
                and dropna
                and len(agged.columns)
        ):
            agged = agged.dropna(how="all")

            if isinstance(data, mpd.DataFrame):
                data_pandas = data.to_pandas()
            else:
                data_pandas = data

            if isinstance(agged, mpd.DataFrame):
                agged_pandas = agged.to_pandas()
            else:
                agged_pandas = agged

            for v in values:
                if v in data_pandas and v in agged_pandas:
                    if is_integer_dtype(data_pandas[v]) and not is_integer_dtype(agged_pandas[v]):
                        if isinstance(agged_pandas[v], ABCDataFrame):
                            # To match Pandas v1.3.3 output, this
                            # op does the necessary type casting
                            agged_pandas[v] = agged_pandas[v]
                        else:
                            agged_pandas[v] = maybe_downcast_to_dtype(agged_pandas[v], data_pandas[v].dtype)

        if agged_pandas is not None:
            agged = mpd.DataFrame(agged_pandas)

        table = agged

        # Unstack the upper index levels
        if table.index.nlevels > 1 and index:
            index_names = agged.index.names[: len(index)]
            to_unstack = []
            for i in range(len(index), len(keys)):
                name = agged.index.names[i]
                if name is None or name in index_names:
                    to_unstack.append(i)
                else:
                    to_unstack.append(name)
            # Requires assignment to agged to match pandas output
            table = agged.unstack(to_unstack)

        if not dropna:
            if isinstance(table.index, MultiIndex):
                m = MultiIndex.from_arrays(
                    cartesian_product(table.index.levels), names=table.index.names
                )
                if isinstance(table, mpd.DataFrame):
                    # MultiIndex not supported for mpd.DataFrame.reindex
                    table = table.to_pandas()
                table = table.reindex(m, axis=0)

            if isinstance(table.columns, MultiIndex):
                m = MultiIndex.from_arrays(
                    cartesian_product(table.columns.levels), names=table.columns.names
                )
                if isinstance(table, mpd.DataFrame):
                    # MultiIndex not supported for mpd.DataFrame.reindex
                    table = table.to_pandas()
                table = table.reindex(m, axis=1)

            if isinstance(table, ABCDataFrame):
                table = mpd.DataFrame(table)

        if isinstance(table, mpd.DataFrame):
            table = table.sort_index(axis=1)

        if fill_value is not None:
            table = table.fillna(fill_value, downcast="infer")

        if margins:
            if isinstance(data, mpd.DataFrame):
                data = data.to_pandas()
            if isinstance(table, mpd.DataFrame):
                table = table.to_pandas()

            if dropna:
                data = data[data.notna().all(axis=1)]

            table = _add_margins(table,
                                 data,
                                 values,
                                 rows=index,
                                 cols=columns,
                                 aggfunc=aggfunc,
                                 observed=dropna,
                                 margins_name=margins_name,
                                 fill_value=fill_value,
                                 )
            if isinstance(table, ABCDataFrame):
                table = mpd.DataFrame(table)
            elif isinstance(table, ABCSeries):
                table = mpd.Series(table)

        # discard the top level
        if values_passed and not values_multi and table.columns.nlevels > 1:
            table = table.droplevel(0, axis=1)
        if len(index) == 0 and len(columns) > 0:
            table = table.T

        # make sure empty columns are removed if dropna=True
        if isinstance(agged, mpd.DataFrame) and dropna:
            table = table.dropna(how="all", axis=1)

        if isinstance(table, ABCSeries):
            return mpd.Series(table)

        if isinstance(table, ABCDataFrame):
            return mpd.DataFrame(table)

        return table

    @classmethod
    def cumsum(cls, input_dataframe, axis=0, skipna=True, *args, **kwargs):
        reduce_func = ff.cumsum(axis=axis, skipna=skipna, *args, **kwargs)
        frame = input_dataframe.backend_frame.reduce(axis=axis, func=reduce_func)
        return mpd.DataFrame(data=frame)

    @classmethod
    def cummin(cls, input_dataframe, axis=0, skipna=True, *args, **kwargs):
        reduce_func = ff.cummin(axis=axis, skipna=skipna, *args, **kwargs)
        frame = input_dataframe.backend_frame.reduce(axis=axis, func=reduce_func)
        return mpd.DataFrame(data=frame)

    @classmethod
    def cummax(cls, input_dataframe, axis=0, skipna=True, *args, **kwargs):
        reduce_func = ff.cummax(axis=axis, skipna=skipna, *args, **kwargs)
        frame = input_dataframe.backend_frame.reduce(axis=axis, func=reduce_func)
        return mpd.DataFrame(data=frame)

    @classmethod
    def cumprod(cls, input_dataframe, axis=0, skipna=True, *args, **kwargs):
        reduce_func = ff.cumprod(axis=axis, skipna=skipna, *args, **kwargs)
        frame = input_dataframe.backend_frame.reduce(axis=axis, func=reduce_func)
        return mpd.DataFrame(data=frame)

    @classmethod
    def all(cls, input_dataframe, axis=0, bool_only=None, skipna=True, level=None, **kwargs):
        func = ff.all(axis=axis, bool_only=bool_only, skipna=skipna, level=level, **kwargs)
        if level is None and bool_only is not True:
            result = input_dataframe.backend_frame.map_reduce(map_func=func, reduce_func=func, axis=axis,
                                                              concat_axis=axis ^ 1)
        else:
            result = input_dataframe.backend_frame.reduce(func=func, axis=axis)

        if level is None:
            result = mpd.Series(data=result)
            if isinstance(input_dataframe, mpd.Series):
                result = result.squeeze()
        else:
            if isinstance(input_dataframe, mpd.DataFrame):
                result = mpd.DataFrame(data=result)
            else:
                result = mpd.Series(data=result)

        return result

    @classmethod
    def any(cls, input_dataframe, axis=0, bool_only=None, skipna=True, level=None, **kwargs):
        func = ff.any(axis=axis, bool_only=bool_only, skipna=skipna, level=level, **kwargs)
        if level is None and bool_only is not True:
            result = input_dataframe.backend_frame.map_reduce(map_func=func, reduce_func=func, axis=axis,
                                                              concat_axis=axis ^ 1)
        else:
            result = input_dataframe.backend_frame.reduce(func=func, axis=axis)

        if level is None:
            result = mpd.Series(data=result)
            if isinstance(input_dataframe, mpd.Series):
                result = result.squeeze()
        else:
            if isinstance(input_dataframe, mpd.DataFrame):
                result = mpd.DataFrame(data=result)
            else:
                result = mpd.Series(data=result)

        return result

    @classmethod
    def apply(cls, df, **kwargs):
        if type(df) == mpd.Series:
            axis = kwargs.pop('axis')
        else:
            axis = kwargs.get('axis')
        if "apply_from_agg" in kwargs:
            apply_from_agg = kwargs.pop("apply_from_agg")
        else:
            apply_from_agg = 0
        func = kwargs.get('func')
        if isinstance(func, dict):
            return cls.default_to_pandas(df, df_method=cls.apply, **kwargs)

        # Handle a case from df.agg where a list of functions is passed and
        # the result is a series-like dataframe, but Pandas does not squeeze it
        do_not_squeeze = False
        if apply_from_agg and isinstance(func, list) and len(func) > 1:
            do_not_squeeze = True
        kwargs.pop('func')
        validated_func = cls._validate_and_get_func(func)
        wrapped_func = ff.apply(validated_func, **kwargs)
        result = df.backend_frame.reduce(wrapped_func, axis=axis)
        if not do_not_squeeze and (isinstance(df, mpd.Series) or result.series_like):
            return mpd.Series(result)
        else:
            return mpd.DataFrame(result)

    @classmethod
    def _validate_and_get_func(cls, func):
        """Validate func type and get function reference if a string is given.
        Args:
            func: the function passed by the user.
        Returns:
            func: [callable], validated functions.
        Raises:
            TypeError: when the type of func is not valid.
        """
        if isinstance(func, str):
            return cls._validate_string_func(func)
        elif isinstance(func, list):
            return cls._validate_list_func(func)
        elif callable(func):
            return func
        else:
            raise TypeError(f"function type {type(func)} not supported")

    @classmethod
    def _validate_string_func(cls, func):
        # Try get function by name from pandas.DataFrame.
        if not hasattr(pandas.DataFrame, func) and not hasattr(np, func):
            raise AttributeError(f"{func} is not a valid function")

        # Unknown function name.
        return func

    @classmethod
    def _validate_list_func(cls, func):
        for i, fn in enumerate(func):
            if isinstance(fn, str):
                func[i] = cls._validate_string_func(fn)
            elif not callable(fn):
                raise TypeError(f"function type {type(fn)} not supported, should be a str or callable object")
        return func

    @classmethod
    def insert(cls, df, **kwargs):
        loc = kwargs.pop('loc')
        part_loc, internal_loc = df.backend_frame.get_internal_loc(loc, axis=1, allow_append=True)
        insert_func = ff.insert(loc=internal_loc, **kwargs)
        concat_func = ff.concat()
        frame = df.backend_frame.apply_select_indice_axis(insert_func, concat_func, indice=part_loc, axis=0)
        return frame

    @classmethod
    def rank(cls, input_dataframe, **kwargs):
        axis = kwargs.get("axis", 0)
        map_func = ff.rank(**kwargs)
        frame = input_dataframe.backend_frame.reduce(
            map_func,
            axis,
        )
        return mpd.DataFrame(data=frame)

    @classmethod
    def view(cls, indexer, row_ids, col_ids, return_df=False):
        # if len(col_ids) > 1:
        # output is a series if we changed rows or columns to 1
        # if input was already 1, we take type of input
        if return_df:
            return_type = mpd.DataFrame
        elif (len(row_ids) == 1) or (len(col_ids) == 1):
            return_type = mpd.Series
        else:
            return_type = mpd.DataFrame

        frame = indexer._backend_frame.view(rows_index=row_ids, columns_index=col_ids)
        if return_type == mpd.Series and frame.partition_shape[1] != 1:
            frame.transpose()
        return return_type(frame)

    @classmethod
    def to_datetime(cls, input_dataframe, **kwargs):
        reduce_fun = ff.to_datetime(**kwargs)
        frame = input_dataframe.backend_frame.reduce(reduce_fun, axis=1)
        return mpd.Series(data=frame)

    @classmethod
    def reindex(cls, input_dataframe, **kwargs):
        axis = kwargs.get('axis')
        labels = kwargs.get('labels')
        new_index = input_dataframe.index if axis else labels
        new_columns = labels if axis else input_dataframe.columns
        apply_func = ff.reindex(**kwargs)

        frame = input_dataframe.backend_frame.reduce(
            apply_func,
            axis,
        )
        return mpd.DataFrame(data=frame)

    @classmethod
    def sort_values(cls, input_dataframe, by, axis, ascending, inplace, kind, na_position, ignore_index, key):
        sorted_dataframe = cls.default_to_pandas(input_dataframe, df_method=pandas.DataFrame.sort_values, by=by,
                                                 axis=axis, ascending=ascending, inplace=inplace, kind=kind,
                                                 na_position=na_position, ignore_index=ignore_index, key=key)
        return sorted_dataframe

    @classmethod
    def concat(cls, objs, axis=0, **kwargs):
        backend_df_list = []
        for obj in objs:
            backend_df_list.append(obj.backend_frame)
        concated_frame = BaseGeneral.concat(backend_df_list, axis=axis, **kwargs)
        return mpd.DataFrame(data=concated_frame)

    @classmethod
    def set_index(
            cls, input_dataframe, keys: list, drop: bool = True, append: bool = False
    ):
        frame = input_dataframe.backend_frame
        arrays = []
        names = []
        if append:
            names = list(frame.index.names)
            if isinstance(frame.index, pandas.MultiIndex):
                for i in range(frame.index.nlevels):
                    arrays.append(frame.index._get_level_values(i))
            else:
                arrays.append(frame.index)

        to_remove = []
        for col in keys:
            if isinstance(col, pandas.MultiIndex):
                for n in range(col.nlevels):
                    arrays.append(col._get_level_values(n))
                names.extend(col.names)
            elif isinstance(col, (pandas.Index, mpd.Series, pandas.Series)):
                # if Index then not MultiIndex (treated above)
                arrays.append(col)
                names.append(col.name)
            elif isinstance(col, (list, np.ndarray)):
                arrays.append(col)
                names.append(None)
            elif isinstance(col, Iterator):
                arrays.append(list(col))
                names.append(None)
                # from here, col can only be a column label
            else:
                to_remove.append(col)
                continue

            if len(arrays[-1]) != len(frame.index):
                # check newest element against length of calling frame, since
                # ensure_index_from_sequences would not raise for append=False.
                raise ValueError(
                    f"Length mismatch: Expected {len(frame.index)} rows, "
                    f"received array of length {len(arrays[-1])}"
                )

        if to_remove:
            extract_index = input_dataframe.backend_frame.to_labels(to_remove)
            names.extend(extract_index.names)
            if isinstance(extract_index, pandas.MultiIndex):
                for i in range(extract_index.nlevels):
                    arrays.append(extract_index._get_level_values(i))
            else:
                arrays.append(extract_index)

        new_index = ensure_index_from_sequences(arrays, names)

        if drop:
            new_columns_list = [i for i in frame.columns_from_partitions() if i not in to_remove]
            result = frame.get_columns(new_columns_list, is_series=False)
        else:
            result = frame.copy()

        result.set_index(new_index)
        return mpd.DataFrame(data=result)

    @classmethod
    def squeeze(cls, input_dataframe, axis=None):
        squeezed_results = input_dataframe.backend_frame.squeeze(axis=axis)
        input_dataframe_index = input_dataframe.backend_frame.index
        input_dataframe_columns = input_dataframe.backend_frame.columns
        if axis is None and (len(input_dataframe_index) == 1 or len(input_dataframe_columns) == 1):
            return mpd.Series(squeezed_results).squeeze()
        elif (axis == 1 and len(input_dataframe_columns) == 1) or (axis == 0 and len(input_dataframe_index) == 1):
            return mpd.Series(squeezed_results)
        else:
            return input_dataframe

    @classmethod
    def applymap(cls, df, func, na_action, **kwargs):
        map_func = ff.applymap(func=func, na_action=na_action, **kwargs)
        frame = df.backend_frame.map(map_func)
        return mpd.DataFrame(frame)

    @classmethod
    def has_multiindex(cls, input_dataframe, axis=0):
        if axis == 0:
            return isinstance(input_dataframe.backend_frame.index, pandas.MultiIndex)
        assert axis == 1
        return isinstance(input_dataframe.backend_frame.columns, pandas.MultiIndex)

    @classmethod
    def transpose(cls, df, copy):
        map_func = ff.transpose(copy=copy)
        frame = df.backend_frame.map(map_func)
        frame.transpose()
        return mpd.DataFrame(frame)

    @classmethod
    def astype(cls, df, dtype, copy, errors):
        func = ff.astype(dtype=dtype, copy=copy, errors=errors)
        if isinstance(df, mpd.Series):
            frame = df.backend_frame.reduce(func, axis=0)
            return mpd.Series(frame)
        else:
            if dtype == 'category':
                shape = df.shape
                frame = df.backend_frame.reduce(func, axis=0)
                frame = frame.repartition(shape)
            else:
                frame = df.backend_frame.map(func)
            return mpd.DataFrame(frame)

    @classmethod
    def setitem(cls, input_dataframe, axis, key, value):
        if is_scalar(value):
            set_item_fn = ff.set_item(key, value)
            input_dataframe.backend_frame = input_dataframe.backend_frame.map(set_item_fn)
            return
        else:
            set_item_fn = ff.set_item(key)
            if not isinstance(value, mpd.Series):
                value = cls.create_backend_frame(value, None, None, None, None)
                input_dataframe.backend_frame = input_dataframe.backend_frame.injective_map(value, None, set_item_fn, is_scalar=True, need_repartition=True)
            else:
                input_dataframe.backend_frame = input_dataframe.backend_frame.injective_map(value.backend_frame, None, set_item_fn, is_scalar=True, need_repartition=True)
            return

        #fall back to less optimal setitem
        print("Warning, falling back to less optimal setitem implementaion, please report this warning")
        setitem_part_func = ff.setitem_part_func(axis=axis, value=value)
        new_dataframe = input_dataframe.backend_frame.apply_select_indice(
            axis,
            setitem_part_func,
            [key],
            None,
            new_index=input_dataframe.backend_frame.index,
            new_columns=input_dataframe.backend_frame.columns,
            keep_reminding=True)
        return mpd.DataFrame(new_dataframe)

    @classmethod
    def setitem_element(cls, input_dataframe, df_method, *args, **kwargs):
        func_name = getattr(df_method, "__name__", str(df_method))
        set_item_fn = ff.set_item_element(func_name, *args, **kwargs)
        input_dataframe.backend_frame.setitem_element(set_item_fn, *args, **kwargs)
        return

    @classmethod
    def duplicated(cls, input_dataframe, subset=None, keep="first"):
        import hashlib
        df = input_dataframe[subset] if subset is not None else input_dataframe
        if isinstance(df, mpd.DataFrame) and len(df.columns) > 1:
            hashed = df.apply(
                lambda s: hashlib.new("md5", str(tuple(s)).encode()).hexdigest(), axis=1
            )
        else:
            hashed = df
        func = ff.duplicated(keep=keep)
        duplicates = hashed.backend_frame.reduce(func, axis=0)
        return mpd.Series(duplicates)

    @classmethod
    def copy(cls, input_dataframe, deep):
        frame = input_dataframe.backend_frame.copy(deep)
        return type(input_dataframe)(frame)

    @classmethod
    def series_comp_op(cls, input, func, other, scalar_other, level=None, fill_value=None, axis=0):
        map_func = ff.series_comparison(func=func, level=level, fill_value=fill_value, axis=axis)
        if scalar_other:
            frame = input.backend_frame.injective_map(None, other, map_func, scalar_other)
        else:
            frame = input.backend_frame.injective_map(None, other.backend_frame, map_func, scalar_other)
        return mpd.Series(data=frame)

    @classmethod
    def df_comp_op(cls, input, func, other, scalar_other, axis=0, level=None):
        if isinstance(other, mpd.Series):
            series_other = True
        else:
            series_other = False
        map_func = ff.df_comparison(func=func, level=level, axis=axis, series_other=series_other)
        if scalar_other:
            frame = input.backend_frame.injective_map(None, other, map_func, scalar_other)
        else:
            df_row_split_points = input.backend_frame.get_axis_split_points(axis=0)
            other_row_split_points = other.backend_frame.get_axis_split_points(axis=0)
            if not np.array_equal(df_row_split_points, other_row_split_points):
                other_ = other.backend_frame.axis_repartition(axis=0, by='split_pos', by_data=df_row_split_points)
            else:
                other_ = other.backend_frame

            # Special case: if both are dataframes, the backend partitions may also contain column misalignment
            if isinstance(input, mpd.DataFrame) and isinstance(other, mpd.DataFrame):
                df_col_split_points = input.backend_frame.get_axis_split_points(axis=1)
                other_col_split_points = other.backend_frame.get_axis_split_points(axis=1)
                if not np.array_equal(df_col_split_points, other_col_split_points):
                    other_ = other_.axis_repartition(axis=1, by='split_pos', by_data=df_col_split_points)
            frame = input.backend_frame.injective_map(None, other_, map_func, scalar_other)

        return mpd.DataFrame(data=frame)

    @classmethod
    def where(cls, df, cond, other, inplace, axis, level, errors, try_cast):
        df_shape = df.backend_frame.partition_shape
        df_row_split_points = df.backend_frame.get_axis_split_points(axis=0)
        df_col_split_points = df.backend_frame.get_axis_split_points(axis=1)
        cond_row_split_points = cond.backend_frame.get_axis_split_points(axis=0)
        cond_col_split_points = cond.backend_frame.get_axis_split_points(axis=1)
        if not np.array_equal(df_row_split_points, cond_row_split_points):
            cond.backend_frame.axis_repartition(axis=0, by='split_pos', by_data=df_row_split_points)
        if not np.array_equal(df_col_split_points, cond_col_split_points):
            cond.backend_frame.axis_repartition(axis=1, by='split_pos', by_data=df_col_split_points)
        func = ff.where(inplace=inplace,
                        axis=axis,
                        level=level,
                        errors=errors,
                        try_cast=try_cast)
        if is_scalar(other):
            frame = df.backend_frame.injective_map(cond.backend_frame, other, func, is_scalar=True)
        else:
            _, other = df.align(other, join='left')
            other_row_split_points = other.backend_frame.get_axis_split_points(axis=0)
            other_col_split_points = other.backend_frame.get_axis_split_points(axis=1)
            if not np.array_equal(df_row_split_points, other_row_split_points):
                other.backend_frame.axis_repartition(axis=0, by='split_pos', by_data=df_row_split_points)
            if not np.array_equal(df_col_split_points, other_col_split_points):
                other.backend_frame.axis_repartition(axis=1, by='split_pos', by_data=df_col_split_points)
            frame = df.backend_frame.injective_map(cond.backend_frame, other.backend_frame, func)
        if inplace is True:
            df._set_backend_frame(frame=frame)
            return None
        return mpd.DataFrame(frame)

    @classmethod
    def mask(cls, df, cond, other, inplace, axis, level, errors, try_cast):
        df_shape = df.backend_frame.partition_shape
        df_row_split_points = df.backend_frame.get_axis_split_points(axis=0)
        df_col_split_points = df.backend_frame.get_axis_split_points(axis=1)
        cond_row_split_points = cond.backend_frame.get_axis_split_points(axis=0)
        cond_col_split_points = cond.backend_frame.get_axis_split_points(axis=1)
        if not np.array_equal(df_row_split_points, cond_row_split_points):
            cond.backend_frame.axis_repartition(axis=0, by='split_pos', by_data=df_row_split_points)
        if not np.array_equal(df_col_split_points, cond_col_split_points):
            cond.backend_frame.axis_repartition(axis=1, by='split_pos', by_data=df_col_split_points)
        func = ff.mask(inplace=inplace,
                       axis=axis,
                       level=level,
                       errors=errors,
                       try_cast=try_cast)
        if is_scalar(other):
            frame = df.backend_frame.injective_map(cond.backend_frame, other, func, is_scalar=True)
        else:
            _, other = df.align(other, join='left')
            other_row_split_points = other.backend_frame.get_axis_split_points(axis=0)
            other_col_split_points = other.backend_frame.get_axis_split_points(axis=1)
            if not np.array_equal(df_row_split_points, other_row_split_points):
                other.backend_frame.axis_repartition(axis=0, by='split_pos', by_data=df_row_split_points)
            if not np.array_equal(df_col_split_points, other_col_split_points):
                other.backend_frame.axis_repartition(axis=1, by='split_pos', by_data=df_col_split_points)
            frame = df.backend_frame.injective_map(cond.backend_frame, other.backend_frame, func)
        if inplace is True:
            df._set_backend_frame(frame=frame)
            return None
        return mpd.DataFrame(frame)

    @classmethod
    def series_value_counts(cls, data, normalize, sort, ascending, bins, dropna):
        """Currently call default to pandas because it requires groupby to support (by is Series)."""
        return cls.default_to_pandas(data,
                                     data.value_counts,
                                     normalize=normalize,
                                     sort=sort,
                                     ascending=ascending,
                                     bins=bins,
                                     dropna=dropna,
                                     force_series=True)

    @classmethod
    def median(cls, input_dataframe, axis, skipna, level, numeric_only, **kwargs):
        reduce_func = ff.median(axis=axis, skipna=skipna, level=level, numeric_only=numeric_only, **kwargs)
        frame = input_dataframe.backend_frame.reduce(axis=axis, func=reduce_func)
        return mpd.Series(frame)

    @classmethod
    def replace(cls, data, to_replace, value, inplace, limit, regex, method):
        # Series class also have this method, we support DataFrame for the beginning.
        if isinstance(data, mpd.DataFrame):
            func = ff.replace(to_replace=to_replace,
                              value=value,
                              inplace=inplace,
                              limit=limit,
                              regex=regex,
                              method=method)
            frame = data.backend_frame.map(func)
            if inplace is True:
                data._set_backend_frame(frame=frame)
                return None
            return mpd.DataFrame(frame)

    @classmethod
    def to_parallel(cls, input_dataframe):
        fn = ff.to_list()
        frame = input_dataframe.backend_frame.reduce(fn, axis=1)
        return mpd.Parallel(data=frame)

    @classmethod
    def reset_index(cls, input_dataframe, level=None, drop=False, inplace=False, col_level=0, col_fill=''):
        frame = input_dataframe.backend_frame
        if not inplace:
            frame = frame.copy()

        new_index = pandas.RangeIndex(len(frame.index))
        if level is not None:
            if not isinstance(level, (tuple, list)):
                level = [level]
            level = [frame.index._get_level_number(lev) for lev in level]
            if len(level) < frame.index.nlevels:
                new_index = frame.index.droplevel(level)

        if not drop:
            to_insert: Iterable[Tuple[Any, Optional[Any]]]
            if isinstance(frame.index, pandas.MultiIndex):
                names = [
                    (n if n is not None else f"level_{i}")
                    for i, n in enumerate(frame.index.names)
                ]
                to_insert = zip(frame.index.levels, frame.index.codes)
            else:
                default = "index" if "index" not in frame.columns else "level_0"
                names = [default] if frame.index.name is None else [frame.index.name]
                to_insert = ((frame.index, None),)

            multi_col = isinstance(frame.columns, pandas.MultiIndex)
            for i, (lev, lab) in reversed(list(enumerate(to_insert))):
                if not (level is None or i in level):
                    continue
                name = names[i]
                if multi_col:
                    col_name = list(name) if isinstance(name, tuple) else [name]
                    if col_fill is None:
                        if len(col_name) not in (1, frame.columns.nlevels):
                            raise ValueError(
                                "col_fill=None is incompatible "
                                f"with incomplete column name {name}"
                            )
                        col_fill = col_name[0]

                    lev_num = frame.columns._get_level_number(col_level)
                    name_lst = [col_fill] * lev_num + col_name
                    missing = frame.columns.nlevels - len(name_lst)
                    name_lst += [col_fill] * missing
                    name = tuple(name_lst)
                # to ndarray and maybe infer different dtype
                level_values = lev._values
                if level_values.dtype == np.object_:
                    level_values = maybe_convert_objects(level_values)

                if lab is not None:
                    # if we have the codes, extract the values with a mask
                    level_values = algorithms.take(
                        level_values, lab, allow_fill=True, fill_value=lev._na_value
                    )

                part_loc, internal_loc = frame.get_internal_loc(0, axis=1, allow_append=True)
                insert_func = ff.insert(loc=internal_loc, column=name, value=level_values)
                concat_func = ff.concat()
                frame = frame.apply_select_indice_axis(insert_func, concat_func, indice=part_loc, axis=0)

        frame.set_index(new_index)
        if not inplace:
            return mpd.DataFrame(data=frame)

    @classmethod
    def append_column(cls, input_dataframe, key, value):
        if isinstance(value, mpd.DataFrame) or isinstance(value, mpd.Series):
            input_dataframe.backend_frame.append_column(value.backend_frame)
        else:
            key_value = {key:value}
            appending_frame = cls.create_backend_frame(key_value, None, None, None, None)
            input_dataframe.backend_frame.append_column(appending_frame)

    @classmethod
    def invert(cls, input_dataframe):
        fn = ff.invert()
        frame = input_dataframe.backend_frame.map(fn)
        return mpd.DataFrame(data=frame)

    @classmethod
    def map(cls, input_dataframe, fn):
        frame = input_dataframe.backend_frame.map(fn)
        df = type(input_dataframe)(data=frame)
        return df

    @classmethod
    def reduce(cls, input_dataframe, fn, axis=0):
        frame = input_dataframe.backend_frame.reduce(func=fn, axis=axis)
        # Reduce may not be the last op, and want to be consistent with prev type
        if isinstance(input_dataframe, mpd.DataFrame):
            # Temporal cheat solution to convert to Series for aggr fn
            return mpd.Series(data=frame)
        else:
            return type(input_dataframe)(data=frame)

    @classmethod
    def reduceByKey(cls, input_dataframe, keyby_fn, reduce_fn):
        frame = input_dataframe.backend_frame.reduceByKey(keyby_fn, reduce_fn)
        return type(input_dataframe)(data=frame)


def get_groupby_reduce_functions(groupby_method_name, by_names):
    groupby_reduce_functions = {
        "all": (ff.groupby_map('all'), ff.groupby_reduce('all', by_names)),
        "any": (ff.groupby_map('any'), ff.groupby_reduce('any', by_names)),
        "count": (ff.groupby_map('count'), ff.groupby_reduce('sum', by_names)),
        "max": (ff.groupby_map('max'), ff.groupby_reduce('max', by_names)),
        "min": (ff.groupby_map('min'), ff.groupby_reduce('min', by_names)),
        "prod": (ff.groupby_map('prod'), ff.groupby_reduce('prod', by_names)),
        "size": (ff.groupby_map('size'), ff.groupby_reduce('sum', by_names)),
        "sum": (ff.groupby_map('sum'), ff.groupby_reduce('sum', by_names)),
    }
    output = groupby_reduce_functions[groupby_method_name]
    return output
