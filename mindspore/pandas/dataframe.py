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
from pandas.core.common import apply_if_callable
from pandas.core.indexing import convert_to_index_sliceable
from pandas._libs.lib import no_default, is_list_like, is_scalar
from pandas.util._validators import validate_bool_kwarg
from pandas.core.dtypes.common import is_numeric_dtype
import inspect
from typing import Iterator

import mindspore.pandas as mpd
from mindspore.pandas.util import *
from mindspore.pandas.backend.base_frame import BaseFrame
from mindspore.pandas.backend.eager import EagerFrame
from . import config
from .resampling import Resampler
from .compiler.query_plan import PlanOpMixin
from .iterator import DataFrameIterator


class DataFrame():
    def __init__(self, data=None, index=None, columns=None, dtype=None, copy=None):
        super(DataFrame, self).__init__()
        # Materialize the input data into a DataFrame
        if isinstance(data, BaseFrame):
            self.backend_frame = data
        else:
            from .compiler.query_compiler import QueryCompiler as qc
            self.backend_frame = qc.create_backend_frame(data, index=index, columns=columns, dtype=dtype, copy=copy)

        if config.mode == 'lazy':
            from .compiler.logicalplan_builder import LogicalPlanBuilder as qc
            self._qc = qc

            if data is not None:
                # Build a leaf node for this DataFrame object
                self = self._qc.leaf_dataframe(self, self._index, self._columns)
        else:
            from .compiler.query_compiler import QueryCompiler as qc
            self._qc = qc

    @property
    def node_id(self):
        return self.backend_frame.node_id

    @node_id.setter
    def node_id(self, node_id):
        try:
            self.backend_frame.node_id = node_id
        except:
            raise("can't get nodeid", self.backend_frame)

    @property
    def _index(self):
        return self.backend_frame.index_from_partitions()

    @property
    def index(self):
        if config.mode == 'lazy':
            self = mpd.run(self)
        return self._index

    @property
    def _columns(self):
        return self.backend_frame.columns_from_partitions()

    @property
    def columns(self):
        if config.mode == 'lazy':
            self = mpd.run(self)
        return self._columns

    @property
    def values(self):
        return self.to_numpy()

    @property
    def shape(self):
        return self.backend_frame.shape

    @property
    def empty(self):
        num_rows, num_cols = self.backend_frame.shape
        return num_rows == 0 or num_cols == 0

    def mean(self, axis=None, skipna=True, level=None, numeric_only=None, **kwargs):
        if axis is None:
            axis = 0
        axis = self._get_axis_number(axis)

        if level is not None:
            return self._qc.default_to_pandas(df=self, df_method=self.mean, axis=axis, skipna=skipna, level=level,
                                              numeric_only=numeric_only, **kwargs)

        if numeric_only is None:
            numeric_only = True

        output_dataframe = self._qc.mean(self, axis=axis, skipna=skipna, numeric_only=numeric_only, **kwargs)
        return output_dataframe

    def fillna(self,
               value=None,
               method=None,
               axis=None,
               inplace=False,
               limit=None,
               downcast=None):
        if axis is None:
            axis = 0
        axis = self._get_axis_number(axis)
        if isinstance(value, (list, tuple)):
            raise TypeError(
                ' "value" parameter must be a scalar or dict, but '
                'you passed a "{0}"'.format(type(value).__name__)
            )
        if isinstance(value, DataFrame) or isinstance(value, mpd.Series):
            value = value.to_pandas()
        if value is None and method is None:
            raise ValueError("must specify a fill method or value")
        if value is not None and method is not None:
            raise ValueError("cannot specify both a fill method or value")
        if method is not None and method not in ["backfill", "bfill", "pad", "ffill"]:
            expecting = "pad (fill) or backfill (bfill)"
            msg = "Invalid fill method. Expecting {expecting}. Got {method}".format(
                expecting=expecting, method=method
            )
            raise ValueError(msg)
        if limit is not None:
            if not isinstance(limit, int):
                raise ValueError("limit must be an integer")
            elif limit <= 0:
                raise ValueError("limit must be greater than 0")
        output_dataframe = self._qc.fillna(
            self,
            squeeze_self=False,
            squeeze_value=False,
            value=value,
            method=method,
            axis=axis,
            inplace=inplace,
            limit=limit,
            downcast=downcast,
        )
        return output_dataframe

    def __repr__(self):
        # print partitions for debugging
        '''
        for row_parts in self.backend_frame.partitions:
            for part in row_parts:
                print("partition data type: ", type(part.data))
                print('coord = ', part.coord)
                print(part.data)
                print('frame type = ', type(part.data))
                print("index = ", part.index)
                print("columns = ", part.columns)
        '''
        return self.backend_frame.to_pandas().__repr__()

    def __len__(self):
        return self.backend_frame.num_rows

    def to_pandas(self):
        return self.backend_frame.to_pandas()

    def to_parallel(self):
        return self._qc.to_parallel(self)

    def align(self,
              other,
              join='outer',
              axis=None,
              level=None,
              copy=True,
              fill_value=None,
              method=None,
              limit=None,
              fill_axis=0,
              broadcast_axis=None,
    ):
        if isinstance(other, mpd.Series) or isinstance(other, DataFrame):
            other_dataframe = other.to_pandas()
        else:
            other_dataframe = other

        output_dataframe_left, output_dataframe_right = self._qc.default_to_pandas(df=self,
                                                                                   df_method="align",
                                                                                   other=other_dataframe,
                                                                                   join=join,
                                                                                   axis=axis,
                                                                                   level=level,
                                                                                   copy=copy,
                                                                                   fill_value=fill_value,
                                                                                   method=method,
                                                                                   limit=limit,
                                                                                   fill_axis=fill_axis,
                                                                                   broadcast_axis=broadcast_axis)
        return (output_dataframe_left, output_dataframe_right)

    def all(self, axis=0, bool_only=None, skipna=True, level=None, **kwargs):
        if level is not None:
            if bool_only is not None:
                raise NotImplementedError("Option bool_only is not implemented with option level.")
            if not self._qc.has_multiindex(self, axis) and (level > 0 or level < -1) and level != self.index.name:
                raise ValueError("level > 0 or level < -1 only valid with MultiIndex")
        if axis is None:
            # Reduce along one dimension into series
            result = self._qc.all(self, axis=0, bool_only=bool_only, skipna=skipna, level=level, **kwargs)

            # Reduce series to single bool
            return result.to_pandas().all(bool_only=bool_only, skipna=skipna, level=level, **kwargs)
        else:
            axis = self._get_axis_number(axis)
        return self._qc.all(self, axis=axis, bool_only=bool_only, skipna=skipna, level=level, **kwargs)

    def any(self, axis=0, bool_only=None, skipna=True, level=None, **kwargs):
        if level is not None:
            if bool_only is not None:
                raise NotImplementedError("Option bool_only is not implemented with option level.")
            if not self._qc.has_multiindex(self, axis) and (level > 0 or level < -1) and level != self.index.name:
                raise ValueError("level > 0 or level < -1 only valid with MultiIndex")
        if axis is None:
            # Reduce along one dimension into series
            result = self._qc.any(self, axis=0, bool_only=bool_only, skipna=skipna, level=level, **kwargs)

            # Reduce series to single bool
            return result.to_pandas().any(bool_only=bool_only, skipna=skipna, level=level, **kwargs)
        else:
            axis = self._get_axis_number(axis)
        return self._qc.any(self, axis=axis, bool_only=bool_only, skipna=skipna, level=level, **kwargs)

    def apply(self, func, axis=0, raw=False, result_type=None, args=(), **kwargs):
        if axis is None:
            raise ValueError("No axis named None for object type DataFrame")
        axis = self._get_axis_number(axis)
        if result_type not in [None, "reduce", "broadcast", "expand"]:
            raise ValueError(
                "invalid value for result_type, must be one of {None, 'reduce', 'broadcast', 'expand'}"
            )

        if isinstance(func, str) and hasattr(self, func):
            df_method = getattr(self, func)
            params = inspect.signature(df_method).parameters
            if "axis" in params.keys():
                result = df_method(axis=axis, **kwargs)
            else:
                result = df_method(**kwargs)
            return result
        else:
            outer_kwargs = dict()
            outer_kwargs['fn'] = func
            outer_kwargs['axis'] = axis
            outer_kwargs['raw'] = raw
            outer_kwargs['result_type'] = result_type
            outer_kwargs['args'] = args
            outer_kwargs.update(kwargs)

            result = self._qc.apply(self, **outer_kwargs)

            return result

    def _get_axis_number(self, axis):
        return pandas.DataFrame._get_axis_number(axis) if axis is not None else 0

    def to_numpy(self, dtype=None, copy=False, na_value=no_default):
        if na_value is not no_default:
            output_dataframe = self.fillna(value=na_value)
        else:
            output_dataframe = self
        return output_dataframe.backend_frame.to_numpy(dtype, copy, no_default)

    def droplevel(self, level, axis=0):
        output_dataframe = self._qc.default_to_pandas(df=self, df_method=self.droplevel, level=level, axis=axis)
        return output_dataframe

    def to_csv(self,
               path_or_buf=None,
               sep=',',
               na_rep='',
               float_format=None,
               columns=None,
               header=True,
               index=True,
               index_label=None,
               mode='w',
               encoding=None,
               compression='infer',
               quoting=None,
               quotechar='"',
               line_terminator=None,
               chunksize=None,
               date_format=None,
               doublequote=True,
               escapechar=None,
               decimal='.',
               errors='strict',
               storage_options=None):

        if chunksize is not None:
            raise NotImplementedError("mindspore.EagerFrame.to_csv() does not implement chunksize yet")
        if storage_options is not None:
            raise NotImplementedError("mindspore.EagerFrame.to_csv() does not implement storage_options yet")

        compression_type = compression['method'] if isinstance(compression, dict) else compression

        if compression_type == 'zip':
            return self._qc.default_to_pandas(df=self, df_method="to_csv",
                                        path_or_buf=path_or_buf, sep=sep,na_rep=na_rep, float_format=float_format,
                                        columns=columns, header=header, index=index, index_label=index_label,
                                        mode=mode, encoding=encoding, compression=compression, quoting=quoting,
                                        quotechar=quotechar, line_terminator=line_terminator, chunksize=chunksize,
                                        date_format=date_format, doublequote=doublequote, escapechar=escapechar,
                                        decimal=decimal, errors=errors, storage_options=storage_options)

        return self.backend_frame.to_csv(path_or_buf=path_or_buf, sep=sep, na_rep=na_rep, float_format=float_format,
                                         columns=columns, header=header, index=index, index_label=index_label,
                                         mode=mode, encoding=encoding, compression=compression, quoting=quoting,
                                         quotechar=quotechar, line_terminator=line_terminator, chunksize=chunksize,
                                         date_format=date_format, doublequote=doublequote, escapechar=escapechar,
                                         decimal=decimal, errors=errors, storage_options=storage_options)

    def __array__(self):
        return self.to_numpy()

    def __array_wrap__(self, result, context=None):
        return self._qc.from_numpy(result)

    def groupby(
            self,
            by=None,
            axis=0,
            level=None,
            as_index=True,
            sort=True,
            group_keys=True,
            squeeze: bool = no_default,
            observed=False,
            dropna=True,
    ):
        if squeeze is not no_default:
            warnings.warn(
                (
                    "The `squeeze` parameter is deprecated in pandas 1.1.0."
                ),
                FutureWarning,
                stacklevel=2,
            )
        else:
            squeeze = False

        if level is None and by is None:
            raise TypeError("You have to supply one of 'by' and 'level'")

        axis = self._get_axis_number(axis)
        """
        Move this block of code into qc.groupby

        if hashable(by):
            drop = by in self.columns
            if axis == 0 and by in self.columns:
                if not isinstance(self.backend_frame.index, pandas.DatetimeIndex):
                    by_dataframe = self.backend_frame.get_columns(by)
                    by_names = by
                else:
                    #Timestamp index, default to pandas without getting columns
                    by_dataframe = None
                    by_names = by
            else:
                raise NotImplementedError("Current DataFrame groupby doesn't support the single key not in the columns.")
        elif isinstance(by, list):
            ##implementing all by in the dataframe columns
            if axis == 0 and all((hashable(b) and b in self.columns) for b in by):
                by_dataframe = self.backend_frame.get_columns(by)
                by_names = by
            drop = True
        else:
            raise NotImplementedError(f"Current DataFrame groupby doesn't support {type(by)} type keys.")
        """

        return self._qc.groupby(
            input_dataframe=self,
            by=by,
            axis=axis,
            level=level,
            as_index=as_index,
            sort=sort,
            group_keys=group_keys,
            squeeze=squeeze,
            observed=observed,
            dropna=dropna,
        )

    def rolling(
            self,
            window=None,
            min_periods=None,
            center=False,
            win_type=None,
            on=None,
            axis=0,
            closed=None,
            method="single"
            
    ):
        axis = self._get_axis_number(axis)
        return self._qc.rolling(
            input_dataframe=self,
            window=window,
            min_periods=min_periods,
            center=center,
            win_type=win_type,
            on=on,
            axis=axis,
            closed=closed,
            method=method
        )

    def sum(self, axis=None, skipna=True, level=None, numeric_only=None, min_count=0, **kwargs):
        if axis is None:
            axis = 0
        axis = self._get_axis_number(axis)

        if level is not None:
            return self._qc.default_to_pandas(df=self, df_method=self.sum, axis=axis, skipna=skipna, level=level,
                                              numeric_only=numeric_only, **kwargs)

        if numeric_only is None:
            numeric_only = True

        output_dataframe = self._qc.sum(self, axis=axis, skipna=skipna, numeric_only=numeric_only, min_count=min_count,
                                        **kwargs)
        return output_dataframe

    def count(self, axis=None, level=None, numeric_only=None, **kwargs):
        if axis is None:
            axis = 0
        axis = self._get_axis_number(axis)

        if level is not None:
            return self._qc.default_to_pandas(df=self, df_method=self.count, axis=axis, level=level,
                                              numeric_only=numeric_only, **kwargs)

        if numeric_only is None:
            numeric_only = True

        output_dataframe = self._qc.count(self, axis=axis, numeric_only=numeric_only, **kwargs)
        return output_dataframe

    def max(self, axis=None, skipna=True, level=None, numeric_only=None, **kwargs):
        axis = self._get_axis_number(axis) if axis is not None else 0
        if level is not None:
            return self._qc.default_to_pandas(df=self, df_method=self.max, axis=axis, skipna=skipna, level=level,
                                              numeric_only=numeric_only, **kwargs)
        result = self._qc.max(self, axis=axis, skipna=skipna, level=level, numeric_only=numeric_only, **kwargs)
        return result

    def min(self, axis=None, skipna=True, level=None, numeric_only=None, **kwargs):
        axis = self._get_axis_number(axis) if axis is not None else 0
        if level is not None:
            return self._qc.default_to_pandas(df=self, df_method=self.min, axis=axis, skipna=skipna, level=level,
                                              numeric_only=numeric_only, **kwargs)
        result = self._qc.min(self, axis=axis, skipna=skipna, level=level, numeric_only=numeric_only, **kwargs)
        return result

    def std(self, axis=None, skipna=True, level=None, ddof=1, numeric_only=None, **kwargs):
        if axis is None:
            axis = 0
        axis = self._get_axis_number(axis)

        if level is not None:
            return self._qc.default_to_pandas(df=self, df_method=self.std, axis=axis, skipna=skipna, level=level, 
                                                ddof=ddof, numeric_only=numeric_only, **kwargs)
                                                
        output_dataframe = self._qc.std(input_dataframe=self, axis=axis, skipna=skipna, level=level,
                                    ddof=ddof, numeric_only=numeric_only, **kwargs) 
        return output_dataframe

    def add(self, other, axis='columns', level=None, fill_value=None):
        return self._math_op("add", other, axis, level, fill_value)

    def sub(self, other, axis='columns', level=None, fill_value=None):
        return self._math_op("sub", other, axis, level, fill_value)

    def mul(self, other, axis='columns', level=None, fill_value=None):
        return self._math_op("mul", other, axis, level, fill_value)

    def div(self, other, axis='columns', level=None, fill_value=None):
        return self._math_op("div", other, axis, level, fill_value)

    def truediv(self, other, axis='columns', level=None, fill_value=None):
        return self._math_op("truediv", other, axis, level, fill_value)

    def floordiv(self, other, axis='columns', level=None, fill_value=None):
        return self._math_op("floordiv", other, axis, level, fill_value)

    def mod(self, other, axis='columns', level=None, fill_value=None):
        return self._math_op("mod", other, axis, level, fill_value)

    def pow(self, other, axis='columns', level=None, fill_value=None):
        return self._math_op("pow", other, axis, level, fill_value)

    __add__ = add
    __sub__ = sub
    __mul__ = mul
    __truediv__ = truediv
    __floordiv__ = floordiv
    __mod__ = mod
    __pow__ = pow

    def _math_op(self, op, other, axis='columns', level=None, fill_value=None):
        if op not in ["add", "sub", "mul", "div", "truediv", "floordiv", "mod", "pow"]:
            raise NotImplementedError("Operation not supported")

        if level is None:
            if is_scalar(other):
                return self._qc.math_op(self, op, other, axis, level, fill_value)

            if isinstance(other, (mpd.DataFrame, pandas.DataFrame)):
                if self.shape == other.shape and self.index.equals(other.index) and self.columns.equals(other.columns):
                    return self._qc.math_op(self, op, other, axis, level, fill_value)

        # Other situations use pandas for better performance
        return self._qc.default_to_pandas(df=self, df_method=op, other=other, axis=axis, level=level,
                                          fill_value=fill_value)

    def rename(self, mapper=None, *, index=None, columns=None, axis=None, copy=True, inplace=False, level=None, errors='ignore'):
        if (mapper != None and (columns != None or index != None)):
            raise TypeError("Cannot specify both 'mapper' and any of 'index' or 'columns'")

        if (axis != None and (columns != None or index != None)):
            raise TypeError("Cannot specify both 'axis' and any of 'index' or 'columns'")

        if (columns != None or index != None):
            if (columns != None):
                output_dataframe = self._qc.rename(input_dataframe=self, mapper=mapper, index=None, columns=columns, axis=axis,
                                    copy=copy, inplace=inplace, level=level, errors=errors)
                if (index != None):
                    output_dataframe = self._qc.rename(input_dataframe=output_dataframe, mapper=mapper, index=index, columns=None, axis=axis,
                                    copy=copy, inplace=inplace, level=level, errors=errors)
                    return output_dataframe

            if (index != None):
                output_dataframe = self._qc.rename(input_dataframe=self, mapper=mapper, index=index, columns=None, axis=axis,
                                   copy=copy, inplace=inplace, level=level, errors=errors)
        else:
            output_dataframe = self._qc.rename(input_dataframe=self, mapper=mapper, index=index, columns=columns, axis=axis,
                                    copy=copy, inplace=inplace, level=level, errors=errors)
        
        return output_dataframe

    def isna(self):
        output_dataframe = self._qc.isna(input_dataframe=self)
        return output_dataframe

    @property
    def dtypes(self):
        output_dataframe = self._qc.dtypes(input_dataframe=self)
        return output_dataframe

    def isin(self, values):
        if isinstance(values, DataFrame):
            values = values.to_pandas()
        output_dataframe = self._qc.isin(input_dataframe=self, values=values)
        return output_dataframe

    def notna(self):
        output_dataframe = self._qc.default_to_pandas(df=self, df_method=self.notna)
        return output_dataframe

    def dropna(self, axis=0, how='any', thresh=None, subset=None, inplace=False):
        inplace = validate_bool_kwarg(inplace, "inplace")

        if is_list_like(axis):
            raise TypeError("supplying multiple axes to axis is no longer supported.")

        axis = self._get_axis_number(axis)
        if how is None and thresh is None:
            raise TypeError("must specify how or thresh")
        if how is not None and how not in ["any", "all"]:
            raise ValueError("invalid how option: %s" % how)
        if subset is not None:
            if axis == 1:
                indices = self.index.get_indexer_for(subset)
                check = indices == -1
                if check.any():
                    raise KeyError(list(np.compress(check, subset)))
            else:
                indices = self.columns.get_indexer_for(subset)
                check = indices == -1
                if check.any():
                    raise KeyError(list(np.compress(check, subset)))
        output_dataframe = self._qc.dropna(self, axis, how, thresh, subset, inplace)
        return output_dataframe

    def drop(self,
             labels=None,
             axis=0,
             index=None,
             columns=None,
             level=None,
             inplace=False,
             errors="raise"):
        if level is not None:
            return self._qc.default_to_pandas(df=self, df_method=self.drop, labels=labels, axis=axis, index=index,
                                              columns=columns,
                                              level=level, inplace=inplace, errors=errors)
        if level is not None:
            raise TypeError("You have to supply one of by and level")

        if labels is not None:
            if index is not None or columns is not None:
                raise ValueError("Cannot specify both labels and index/columns")
            axis = pandas.DataFrame()._get_axis_name(axis)
            axes = {axis: labels}
        elif index is not None or columns is not None:
            axes, _ = pandas.DataFrame()._construct_axes_from_arguments(
                (index, columns), {}
            )
        else:
            raise ValueError(
                "Need to specify at least one of 'labels', 'index', or 'columns'"
            )

        if "index" not in axes:
            axes["index"] = None
        if axes["index"] is not None:
            if not isinstance(axes["index"], list):
                axes["index"] = [axes["index"]]
            if errors == "raise":
                non_existant = [obj for obj in axes["index"] if obj not in self.index]
                if len(non_existant):
                    raise ValueError(
                        "labels {} not contained in axis".format(non_existant)
                    )
                else:
                    axes["index"] = [obj for obj in axes["index"] if obj in self.index]
                    if not len(axes["index"]):
                        axes["index"] = None

        if "columns" not in axes:
            axes["columns"] = None
        if axes["columns"] is not None:
            if not isinstance(axes["columns"], list):
                axes["columns"] = [axes["columns"]]
            if errors == "raise":
                non_existant = [obj for obj in axes["columns"] if obj not in self.columns]
                if len(non_existant):
                    raise ValueError(
                        "labels {} not contained in axis".format(non_existant)
                    )
            else:
                axes["columns"] = [obj for obj in axes["columns"] if obj in self.columns]
                if not len(axes["columns"]):
                    axes["columns"] = None

        masked_dataframe = self._qc.drop(self, index=axes["index"], columns=axes["columns"])
        return masked_dataframe

    def duplicated(self, subset=None, keep="first"):
        output_dataframe = self._qc.duplicated(self, subset=subset, keep=keep)
        return output_dataframe

    def drop_duplicates(
            self, subset=None, keep="first", inplace=False, ignore_index=False
    ):
        if subset is not None:
            if is_list_like(subset):
                if not isinstance(subset, list):
                    subset = list(subset)
            else:
                subset = [subset]
            duplicates = self.duplicated(keep=keep, subset=subset)
        else:
            duplicates = self.duplicated(keep=keep)

        if not isinstance(ignore_index, bool):
            raise ValueError(f'For argument "ignore_index" expected type bool, received type {type(ignore_index).__name__}.')

        if not isinstance(inplace, bool):
            raise ValueError(f'For argument "inplace" expected type bool, received type {type(inplace).__name__}.')

        indices = duplicates.values.nonzero()[0]
        masked_dataframe = self._qc.drop(self, index=self.index[indices], ignore_index=ignore_index)

        if inplace:
            self._set_backend_frame(masked_dataframe.backend_frame)
        else:
            return masked_dataframe

    def _comp_op(self, func, other, axis, level=None):
        if axis != 0 and axis != 'columns':
            raise NotImplementedError(f"argument axis {axis} is not supported yet.")
        if level is not None:
            raise NotImplementedError(f"argument level {level} is not supported yet.")
        if (
            func == 'eq' or
            func == 'le' or
            func == 'lt' or
            func == 'ge' or
            func == 'gt' or
            func == 'ne'
        ):
            if isinstance(other, np.ndarray):
                if len(other.shape) > 1:
                    _other = mpd.DataFrame(other)
                else:
                    _other = mpd.Series(other)
                return self._qc.df_comp_op(self, func, _other, False, axis, level)
            elif isinstance(other, pandas.Series):
                other_series = mpd.Series(other)
                return self._qc.df_comp_op(self, func, other_series, False, axis, level)
            elif isinstance(other, pandas.DataFrame):
                other_df = DataFrame(other)
                return self._qc.df_comp_op(self, func, other_df, False, axis, level)
            elif isinstance(other, DataFrame) or isinstance(other, mpd.Series):
                return self._qc.df_comp_op(self, func, other, False, axis, level)
            elif is_scalar(other):
                return self._qc.df_comp_op(self, func, other, True, axis, level)
            else:
                raise TypeError(f"argument other of type {type(other)} is not supported.")
        else:
            raise ValueError(f"argument func {func} is not supported.")

    def eq(self, other, axis='columns', level=None):
        return self._comp_op('eq', other, axis, level)

    def __eq__(self, other):
        return self._comp_op('eq', other, 0, None)

    def le(self, other, axis='columns', level=None):
        return self._comp_op('le', other, axis, level)

    def __le__(self, other):
        return self._comp_op('le', other, 0, None)

    def lt(self, other, axis='columns', level=None):
        return self._comp_op('lt', other, axis, level)

    def __lt__(self, other):
        return self._comp_op('lt', other, 0, None)

    def ge(self, other, axis='columns', level=None):
        return self._comp_op('ge', other, axis, level)

    def __ge__(self, other):
        return self._comp_op('ge', other, 0, None)

    def gt(self, other, axis='columns', level=None):
        return self._comp_op('gt', other, axis, level)

    def __gt__(self, other):
        return self._comp_op('gt', other, 0, None)

    def ne(self, other, axis='columns', level=None):
        return self._comp_op('ne', other, axis, level)

    def __ne__(self, other):
        return self._comp_op('ne', other, 0, None)

    def equals(self, other):
        equal = self._comp_op('eq', other, 0, None).all(axis=None)
        # Convert numpy.bool to python bool
        return bool(equal)

    def combine(self, other, func, fill_value=None, overwrite=True):
        '''
        Align the two dataframes' columns first

        Then combine columnwise using func to merge columns
        '''
        if not isinstance(other, DataFrame):
            raise TypeError(f"Can only combine two DataFrames, a {type(other)} was passed")
    
        orig_df_cols = self.columns
        orig_other_cols = other.columns

        df1, df2 = self.align(other=other)
        df_shapes = (df1.shape, df2.shape)

        output_dataframe = self._qc.combine(df1,
                                            df2,
                                            orig_df_cols,
                                            orig_other_cols,
                                            df_shapes,
                                            func,
                                            fill_value=fill_value,
                                            overwrite=overwrite)
        return output_dataframe

    def stack(self, level=-1, dropna=True):
        output_dataframe = self._qc.default_to_pandas(df=self,
                                                      df_method=self.stack,
                                                      level=level,
                                                      dropna=dropna)
        return output_dataframe

    def unstack(self, level=-1, fill_value=None):
        output_dataframe = self._qc.default_to_pandas(df=self,
                                                      df_method=self.unstack,
                                                      level=level,
                                                      fill_value=fill_value)
        return output_dataframe

    def cumsum(self, axis=None, skipna=True, *args, **kwargs):
        axis = self._get_axis_number(axis)
        output_dataframe = self._qc.cumsum(self, axis=axis, skipna=skipna, **kwargs)
        return output_dataframe

    def cummin(self, axis=None, skipna=True, *args, **kwargs):
        axis = self._get_axis_number(axis)
        output_dataframe = self._qc.cummin(self, axis=axis, skipna=skipna, **kwargs)
        return output_dataframe

    def cummax(self, axis=None, skipna=True, *args, **kwargs):
        axis = self._get_axis_number(axis)
        output_dataframe = self._qc.cummax(self, axis=axis, skipna=skipna, **kwargs)
        return output_dataframe

    def cumprod(self, axis=None, skipna=True, *args, **kwargs):
        axis = self._get_axis_number(axis)
        output_dataframe = self._qc.cumprod(self, axis=axis, skipna=skipna, **kwargs)
        return output_dataframe

    def append(
            self,
            other,
            ignore_index=False,
            verify_integrity=False,
            sort=False,
    ):
        if not isinstance(other, DataFrame):
            raise TypeError(f"Can only merge DataFrame objects, a {type(other)} was passed")
        
        if not isinstance(ignore_index, bool):
            raise TypeError(f"ignore_index has to be a boolean value, got {type(ignore_index)}")
        elif ignore_index is None:
            ignore_index = False

        if verify_integrity is None:
            verify_integrity = False

        if not isinstance(sort, bool):
            raise TypeError(f"sort has to be a boolean value, got {type(sort)}")
        elif sort is None:
            sort = False
        
        return self._qc.append(
            input_dataframe=self,
            other=other,
            ignore_index=ignore_index,
            verify_integrity=verify_integrity,
            sort=sort,
        )

    def merge(
            self,
            right,
            how='inner',
            on=None,
            left_on=None,
            right_on=None,
            left_index=False,
            right_index=False,
            sort=False,
            suffixes=('_x', '_y'),
            copy=True,
            indicator=False,
            validate=None
    ):
        if not isinstance(right, DataFrame):
            raise TypeError(f"Can only merge Series or DataFrame objects, a {type(right)} was passed")

        if how not in ['inner', 'left', 'right', 'outer', 'cross']:
            raise TypeError("Unknown type of merge test, should be in {'inner', 'left', 'right', 'outer', 'cross'}")

        # Cases not supported yet
        if left_index or right_index or how in ['outer', 'cross']:
            return self._qc.default_to_pandas(
                self,
                self.merge,
                right=right,
                how=how,
                on=on,
                left_on=left_on,
                right_on=right_on,
                left_index=left_index,
                right_index=right_index,
                sort=sort,
                suffixes=suffixes,
                copy=copy,
                indicator=indicator,
                validate=validate
            )

        if on is None and left_on is None and right_on is None:
            left_cols = self.columns
            right_cols = right.columns
            common_cols = left_cols.intersection(right_cols)
            if len(common_cols) == 0:
                raise pandas.errors.MergeError(
                    "No common columns to perform merge on. "
                    f"Merge options: left_on={left_on}, "
                    f"right_on={right_on}, "
                    f"left_index={left_index}, "
                    f"right_index={right_index}"
                )
            if (
                    not left_cols.join(common_cols, how="inner").is_unique
                    or not right_cols.join(common_cols, how="inner").is_unique
            ):
                raise pandas.errors.MergeError(f"Data columns not unique: {repr(common_cols)}")
            left_on = right_on = common_cols
        elif on is not None:
            if left_on is not None or right_on is not None:
                raise pandas.errors.MergeError(
                    'Can only pass argument "on" OR "left_on" '
                    'and "right_on", not a combination of both.'
                )
            if left_index or right_index:
                raise pandas.errors.MergeError(
                    'Can only pass argument "on" OR "left_index" '
                    'and "right_index", not a combination of both.'
                )
        elif left_on is not None:
            if left_index:
                raise pandas.errors.MergeError(
                    'Can only pass argument "left_on" OR "left_index" not both.'
                )
            if not right_index and right_on is None:
                raise pandas.errors.MergeError('Must pass "right_on" OR "right_index".')
        elif right_on is not None:
            if right_index:
                raise pandas.errors.MergeError(
                    'Can only pass argument "right_on" OR "right_index" not both.'
                )
            if not left_index and left_on is None:
                raise pandas.errors.MergeError('Must pass "left_on" OR "left_index".')

        if on:
            if not is_list_like(on):
                on = [on]
        else:
            if left_on is not None:
                if isinstance(left_on, pandas.Index):
                    left_on = left_on.to_list()
                elif not is_list_like(left_on):
                    left_on = [left_on]
            if right_on is not None:
                if isinstance(right_on, pandas.Index):
                    right_on = right_on.to_list()
                elif not is_list_like(right_on):
                    right_on = [right_on]

        return self._qc.merge(
            left=self,
            right=right,
            how=how,
            on=on,
            left_on=left_on,
            right_on=right_on,
            left_index=left_index,
            right_index=right_index,
            sort=sort,
            suffixes=suffixes,
            copy=copy,
            indicator=indicator,
            validate=validate
        )

    def insert(self, loc, column, value, allow_duplicates=False):
        if not isinstance(loc, int):
            raise TypeError(f"loc has to be an integer, got {type(loc)}")
        if loc < 0 or loc > self.backend_frame.num_cols:
            raise ValueError(f"index out of range")
        if not allow_duplicates and column in self.columns:
            raise ValueError(f"Cannot insert {column}, already exists")
        if isinstance(value, pandas.DataFrame) or isinstance(value, mpd.DataFrame):
            if len(value.columns) != 1:
                raise ValueError(
                    f"Wrong number of items passed {len(value.columns)}, placement implies 1"
                )
            value = value.squeeze(axis=1)

        if is_list_like(value):
            if len(value) != self.backend_frame.num_rows:
                raise ValueError(f"Length of values {len(value)} does not match length of index {self.backend_frame.num_rows}")
            if not isinstance(value, set):
                value = list(value)
        else:
            value = [value] * self.backend_frame.num_rows
        
        backend_frame = self._qc.insert(
            df=self,
            loc=loc,
            column=column,
            value=value,
            allow_duplicates=allow_duplicates,
        )

        self.backend_frame = backend_frame

    def rank(self, axis=0, method="average", numeric_only=None, na_option="keep", ascending=True, pct=False):
        axis = self._get_axis_number(axis)
        if numeric_only and not isinstance(numeric_only, bool):
            raise TypeError(f"numeric_only has to be a boolean value, Got {type(numeric_only)}")
        if not isinstance(ascending, bool):
            raise TypeError(f"ascending has to be a boolean value, Got {type(ascending)}")
        if not isinstance(pct, bool):
            raise TypeError(f"pct has to be a boolean value, Got {type(pct)}")
        output_dataframe = self._qc.rank(self, axis=axis, method=method, numeric_only=numeric_only, na_option=na_option,
                                         ascending=ascending, pct=pct)
        return output_dataframe

    @property
    def loc(self):
        from .index import _Loc
        return _Loc(self)

    @property
    def iloc(self):
        from .index import _ILoc
        return _ILoc(self)

    def head(self, n=5):
        return self.iloc[:n]

    def tail(self, n=5):
        if n == 0:
            return self.iloc[self.backend_frame.num_rows:]
        return self.iloc[-n:]

    def reindex(
            self,
            labels=None,
            index=None,
            columns=None,
            axis=None,
            method=None,
            copy=True,
            level=None,
            fill_value=np.nan,
            limit=None,
            tolerance=None,
    ):
        if axis is None:
            axis = 0
        axis = self._get_axis_number(axis)

        if axis == 0 and labels is not None:
            index = labels
        elif labels is not None:
            columns = labels

        if (
            level is not None
            or (index is not None and isinstance(index, pandas.MultiIndex))
            or (columns is not None and isinstance(columns, pandas.MultiIndex))
        ):
            raise TypeError(f"MultiIndex not supported")
        output_dataframe = None
        if index is not None:
            if not isinstance(index, pandas.Index):
                index = pandas.Index(index)
            if not index.equals(self.index):
                output_dataframe = self._qc.reindex(self, axis=0, labels=index,
                                                    method=method, level=level,
                                                    fill_value=fill_value, limit=limit,
                                                    tolerance=tolerance,)
        if output_dataframe is None:
            output_dataframe = self
        final_output_datafrane = None
        if columns is not None:
            if not isinstance(columns, pandas.Index):
                columns = pandas.Index(columns)
            if not columns.equals(self.columns):
                final_output_datafrane = self._qc.reindex(output_dataframe,
                                                          axis=1, labels=columns,
                                                          method=method, level=level,
                                                          fill_value=fill_value, limit=limit,
                                                          tolerance=tolerance,)
        if final_output_datafrane is None:
            final_output_datafrane = output_dataframe
        return final_output_datafrane

    def sort_values(self, by, axis=0, ascending=True, inplace=False, kind='quicksort', na_position='last', ignore_index=False, key=None):
        sorted_dataframe = self._qc.sort_values(self, by=by, axis=axis, ascending=ascending, inplace=inplace, kind=kind, na_position=na_position, ignore_index=ignore_index, key=key)
        return sorted_dataframe

    def sort_index(self,
                   axis=0,
                   level=None,
                   ascending=True,
                   inplace=False,
                   kind='quicksort',
                   na_position='last',
                   sort_remaining=True,
                   ignore_index=False,
                   key=None,
    ):
        sorted_dataframe = self._qc.default_to_pandas(df=self,
                                                      df_method=self.sort_index,
                                                      axis=axis,
                                                      level=level,
                                                      ascending=ascending,
                                                      inplace=inplace,
                                                      kind=kind,
                                                      na_position=na_position,
                                                      sort_remaining=sort_remaining,
                                                      ignore_index=ignore_index,
                                                      key=key)
        return sorted_dataframe

    def set_index(
            self,
            keys,
            drop=True,
            append=False,
            inplace=False,
            verify_integrity=False
    ):
        inplace = validate_bool_kwarg(inplace, "inplace")
        if not isinstance(keys, list):
            keys = [keys]

        err_msg = (
            'The parameter "keys" may be a column key, one-dimensional '
            "array, or a list containing only valid column keys and "
            "one-dimensional arrays."
        )

        missing = []
        for col in keys:
            if isinstance(col, (pandas.Index, mpd.Series, np.ndarray, list, Iterator)):
                if getattr(col, "ndim", 1) != 1:
                    raise ValueError(err_msg)
            else:
                try:
                    found = col in self.columns
                except TypeError as err:
                    raise TypeError(
                        f"{err_msg}. Received column of type {type(col)}"
                    ) from err
                else:
                    if not found:
                        missing.append(col)

        if missing:
            raise KeyError(f"None of {missing} are in the columns")

        output_dataframe = self._qc.set_index(
            self, keys, drop=drop, append=append
        )

        index = output_dataframe.index
        if verify_integrity and not index.is_unique:
            duplicates = index[index.duplicated()].unique()
            raise ValueError(f"Index has duplicate keys: {duplicates}")

        if inplace:
            self.backend_frame = output_dataframe.backend_frame
        else:
            return output_dataframe

    def squeeze(self, axis=None):
        axis = self._get_axis_number(axis) if axis is not None else None
        output = self._qc.squeeze(self, axis=axis)
        return output

    def reset_index(self, level=None, drop=False, inplace=False, col_level=0, col_fill=''):
        return self._qc.reset_index(self, level, drop, inplace, col_level, col_fill)

    def applymap(self, func, na_action=None, **kwargs):
        """Apply a function to a Dataframe element-wise.

        Args:
            func (callable): a function that accepts and returns a scalar.
            na_action {None, 'ignore'}: If ‘ignore’, propagate NaN values, without passing them to func.
            kwargs: Additional keyword arguments to pass as keywords arguments to func.

        Returns:
            A DataFrame.

        Raises:
            ValueError: When input value for na_action is invalid.
            TypeError: When input value for func is not callable.
        """
        if na_action not in [None, 'ignore']:
            raise ValueError(f"na_action must be 'ignore' or None, Got {na_action}")
        if not callable(func):
            raise TypeError(f"the first argument must be callable")
        return self._qc.applymap(self, fn=func, na_action=na_action, **kwargs)

    def __getattr__(self, item: str):
        return self._qc.getitem_column(self, item)

    def __getstate__(self):
        return self.__dict__

    def __setstate__(self, i):
        self.__dict__ = i

    def __getitem__(self, key):
        try:
            return self._qc.getitem_column(self, key)
        except (KeyError, ValueError, TypeError):
            pass
        if isinstance(key, (slice, list, np.ndarray, pandas.Index, pandas.Series, mpd.Series)):
            return self._qc.getitem_array(self, key)
        # elif isinstance(key, (pandas.DataFrame, mpd.DataFrame)):
        #     return self.where(key) ### will use DataFrame.where() API
        else:
            return self._qc.default_to_pandas(self, pandas.DataFrame.__getitem__, key)

    def agg(self, func=None, axis=0, *args, **kwargs):
        axis = self._get_axis_number(axis)
        result = None

        if axis == 0:
            result = self._aggregate(func, _axis=axis, *args, **kwargs)
        if result is None:
            kwargs.pop("is_transform", None)
            return self.apply(func, axis=axis, args=args, **kwargs)
        return result

    def _aggregate(self, func, *args, **kwargs):
        _axis = kwargs.pop("_axis", 0)
        kwargs.pop("_level", None)

        if isinstance(func, str):
            kwargs.pop("is_transform", None)
            kwargs['agg_axis'] = _axis
            return self._string_function(func, *args, **kwargs)

        elif func is None or isinstance(func, dict):
            return self._qc.default_to_pandas(self, self.agg, func, *args, **kwargs)

        kwargs.pop("is_transform", None)
        kwargs["apply_from_agg"] = 1
        return self.apply(func, axis=_axis, args=args, **kwargs)

    def _string_function(self, func, *args, **kwargs):
        f = self._qc._validate_string_func(func)
        if f is not None:
            return self._qc.default_to_pandas(self, "agg", func, *args, **kwargs)
        raise ValueError("{} is an unknown string function".format(func))

    def transpose(self, copy=False):
        return self._qc.transpose(self, copy=copy)

    T = property(transpose)

    def astype(self, dtype, copy=True, errors='raise'):
        """Cast a pandas object to a specified dtype.

        Args:
            dtype (data type, dict): should be a numpy dtype or a python type.
            copy (bool): return a copy if True.
            errors {'raise', 'ignore'}: control whether to raise or ignore errors.

        Returns:
            Casted: same type as self.

        Raises:
            TypeError: when type of copy is not bool.
            ValueError: when errors got unexpected values.
            KeyError: when column names in dtype not found in self.
        """
        if not isinstance(copy, bool):
            raise TypeError(f"copy should be either True or False, got {copy}")
        if errors not in ['raise', 'ignore']:
            raise ValueError(f"value of errors should be in ['ignore', 'raise'], got {errors}")
        if isinstance(dtype, dict):
            for col_name in dtype.keys():
                if col_name not in self.columns:
                    raise KeyError(
                        "Only a column name can be used for the "
                        "key in a dtype mappings argument. "
                        f"'{col_name}' not found in columns."
                    )

        return self._qc.astype(self, dtype=dtype, copy=copy, errors=errors)

    def _set_item(self, axis, key, value):
        #update the dataframe inplace
        self._qc.setitem(self, axis, key, value)

    def __setitem__(self, key, value):
        key = apply_if_callable(key, self)
        if config.mode == 'lazy':
            if hashable(key):
                #TODO: check for different value types(e.g., Series, List, ...)
                new_node = self._qc.setitem(self, 0, key, value)
                self.node_id = new_node.node_id
                return 

            else:
                raise NotImplementedError
        if hashable(key) and key in self.columns:
            # for simple case of mpd.Series, call quick version before checking complex cases
            if isinstance(value, mpd.Series):
                self._set_item(0, key, value)      
            if is_list_like(value):
                if isinstance(value, (pandas.DataFrame, mpd.DataFrame)):
                    value = value[value.columns[0]].values
                elif isinstance(value, pandas.Series):
                    value = value.values
                elif isinstance(value, np.ndarray):
                    try:
                        assert len(value.shape) < 3
                    except:
                        print("Shape of new values must be compartible with manager shape")
                    value = value.T.reshape(-1)
                    if self.backend_frame.num_rows > 0:
                        value = value[: self.backend_frame.num_rows]
            self._set_item(0, key, value)
            return

        if hashable(key) and key not in self.columns:
            if isinstance(value, (pandas.DataFrame, mpd.DataFrame)) and value.shape[1] != 1:
                raise ValueError(f"Wrong number of items passed {value.shape[1]}, placement implies 1")
            elif isinstance(value, np.ndarray) and len(value.shape) > 1:
                if value.shape[1] == 1:
                    value = value.copy().T[0]
                else:
                    raise ValueError(f"Wrong number of items passed {value.shape[1]}, placement implies 1")
            num_rows = self.backend_frame.num_rows
            if is_scalar(value):
                value = [value]*num_rows
            value_len = len(value)
            if num_rows != value_len:
                raise ValueError(f"Length of values ({value_len}) does not match length of index ({num_rows})")
            self._qc.append_column(self, key, value)
            return

        indexer = convert_to_index_sliceable(self.to_pandas(), key)
        if indexer is not None:
            ### _ILoc object doesn't support getitem
            ### self.iloc[indexer] = value
            self._qc.default_to_pandas(self, pandas.DataFrame.__setitem__, key=key, value=value)
            return

        if not hashable(key):
            ### would use self.mask when key is mpd.DataFrame
            self._qc.default_to_pandas(self, pandas.DataFrame.__setitem__, key=key, value=value)
            return

    def __iter__(self):
        return self.to_pandas().__iter__()

    def copy(self, deep=True):
        return self._qc.copy(self, deep=deep)

    def resample(
        self,
        rule,
        axis=0,
        closed=None,
        label=None,
        convention="start",
        kind=None,
        loffset=None,
        base=None,
        on=None,
        level=None,
        origin="start_day",
        offset=None
    ):
        return Resampler(
            self,
            rule=rule,
            axis=axis,
            closed=closed,
            label=label,
            convention=convention,
            kind=kind,
            loffset=loffset,
            base=base,
            on=on,
            level=level,
            origin=origin,
            offset=offset,
            )

    def where(self, cond, other=np.nan, inplace=False, axis=None, level=None, errors='raise', try_cast=None):
        axis = self._get_axis_number(axis)
        inplace = validate_bool_kwarg(inplace, "inplace")
        try_cast = validate_bool_kwarg(try_cast, "try_cast")
        if level is not None:
            return self._qc.default_to_pandas(self,
                                              self.where,
                                              cond=cond,
                                              other=other,
                                              inplace=inplace,
                                              axis=axis,
                                              level=level,
                                              errors=errors,
                                              try_cast=try_cast)
        if not isinstance(errors, str):
            raise TypeError(f'Argument "errors" expected type str, got {type(errors)}')
        if errors not in ['raise', 'ignore']:
            raise ValueError(f'Argument "errors" should be in ["raise", "ignore"], got {errors}')
        if callable(cond):
            cond = cond(self)
        if callable(other):
            other = other(self)
        if not isinstance(cond, DataFrame):
            if not hasattr(cond, "shape"):
                cond = np.asanyarray(cond)
        if isinstance(other, DataFrame):
            if other.shape != self.shape:
                raise ValueError("Array conditional must be same shape as self")
        if cond.shape != self.shape:
            raise ValueError("Array conditional must be same shape as self")
        # TODO: Support mindspore.pandas.Series
        if not is_scalar(other) and not isinstance(other, DataFrame):
            raise TypeError(f'Argument "other" should be a scalar, DataFrame, '
                            f'or callable that returns a scalar or DataFrame')

        return self._qc.where(self, cond, other, inplace, axis, level, errors, try_cast)

    def mask(self, cond, other=np.nan, inplace=False, axis=None, level=None, errors='raise', try_cast=None):
        axis = self._get_axis_number(axis)
        inplace = validate_bool_kwarg(inplace, "inplace")
        try_cast = validate_bool_kwarg(try_cast, "try_cast")
        if level is not None:
            return self._qc.default_to_pandas(self,
                                              self.mask,
                                              cond=cond,
                                              other=other,
                                              inplace=inplace,
                                              axis=axis,
                                              level=level,
                                              errors=errors,
                                              try_cast=try_cast)
        if not isinstance(errors, str):
            raise TypeError(f'Argument "errors" expected type str, got {type(errors)}')
        if errors not in ['raise', 'ignore']:
            raise ValueError(f'Argument "errors" should be in ["raise", "ignore"], got {errors}')
        if callable(cond):
            cond = cond(self)
        if callable(other):
            other = other(self)
        if not isinstance(cond, DataFrame):
            if not hasattr(cond, "shape"):
                cond = np.asanyarray(cond)
        if isinstance(other, DataFrame):
            if other.shape != self.shape:
                raise ValueError("Array conditional must be same shape as self")
        if cond.shape != self.shape:
            raise ValueError("Array conditional must be same shape as self")
        # TODO: Support mindspore.pandas.Series
        if not is_scalar(other) and not isinstance(other, DataFrame):
            raise TypeError(f'Argument "other" should be a scalar, DataFrame, '
                            f'or callable that returns a scalar or DataFrame')

        return self._qc.mask(self, cond, other, inplace, axis, level, errors, try_cast)

    def _set_backend_frame(self, frame):
        if not isinstance(frame, BaseFrame):
            raise TypeError(f"Can only inplace update a DataFrame with a BaseFrame instance")
        self.backend_frame = frame

    def median(self, axis=None, skipna=True, level=None, numeric_only=None, **kwargs):
        axis = self._get_axis_number(axis)
        if level is not None:
            return self._qc.default_to_pandas(
                self,
                "median",
                axis=axis,
                skipna=skipna,
                level=level,
                numeric_only=numeric_only,
                **kwargs,
            )
        if numeric_only is None:
            numeric_only = True
        if not numeric_only or not isinstance(numeric_only, bool):
            numeric_only = False

        output_dataframe = self._qc.median(self, axis=axis, skipna=skipna, level=level, numeric_only=numeric_only, **kwargs)
        
        return output_dataframe

    def _get_numeric_data(self, axis: int):
        if axis != 0:
            return self
        return self.drop(
            columns=[
                i for i in self.dtypes.index if not is_numeric_dtype(self.dtypes[i])
            ]
        )

    def replace(self, to_replace=None, value=None, inplace=False, limit=None, regex=False, method=None):
        # TODO:Type check for "to_replace" not implemented yet.
        if not isinstance(inplace, bool):
            raise TypeError(f"Parameter 'inplace' should be a bool value, got {type(inplace)}")
        if limit is not None and not isinstance(limit, int):
            raise TypeError(f"Parameter 'limit' should be None or an integer, got {type(limit)}")
        if not isinstance(regex, bool) and type(regex) is not type(to_replace):
            raise TypeError(f"Parameter regex should be a bool value or of the same type as 'to_replace', "
                            f"got {type(regex)}")
        if method not in ['pad', 'ffill', 'bfill', None]:
            raise ValueError(f"Parameter 'method' should be 'pad', 'ffill', 'bfill' or None, got {method}")
        return self._qc.replace(self, to_replace=to_replace, value=value, inplace=inplace, limit=limit, regex=regex, method=method)

    def iterrows(self):
        iterator = DataFrameIterator(self, 0)
        for v in iterator:
            idx, ser = v
            yield (idx, mpd.Series(ser))

    def get_object_id(self):
        """Return object id in list when using shard memory backends."""
        if mpd.config.concurrency not in ['ray', 'yr']:
            print("Warning: Can only call get_object_id when using ray or yuanrong backend.")
            return None

        id_list = []
        for row in self.backend_frame.partitions:
            id_row = []
            for part in row:
                id_row.append(part.data_id)
            id_list.append(id_row)
        return id_list

    def repartition(self, shape):
        if not isinstance(shape, tuple):
            raise TypeError(f"Expected a tuple, got {type(shape)}")
        if len(shape) != 2:
            raise ValueError(f"Expected a tuple of length 2, got {len(shape)}")
        for val in shape:
            if not isinstance(val, int) or val < 1:
                raise ValueError(f"Repartition shape has to be a positive integer, got '{val}'")
        self.backend_frame = self.backend_frame.repartition(shape)

    def __invert__(self):
        output_dataframe = self._qc.invert(self)
        return output_dataframe

    def file_sink(self, filepath, chunksize=1):
        output_dataframe = self._qc.file_sink(self, filepath, chunksize)
        return output_dataframe
