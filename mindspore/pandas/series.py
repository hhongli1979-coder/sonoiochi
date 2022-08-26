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
import copy
import numpy as np
import operator
import pandas
from pandas._libs.lib import no_default, is_scalar

import mindspore.pandas as mpd
from mindspore.pandas.backend.base_frame import BaseFrame
from . import config
from .resampling import Resampler
from .compiler.query_plan import PlanOpMixin
from .backend.base_io import BaseIO


class Series(PlanOpMixin):
    def __init__(self, data=None, index=None, dtype=None, name=None, copy=False):
        super(Series, self).__init__()

        self.name = name
        if data is not None:
            if isinstance(data, BaseFrame):
                self.backend_frame = data
            else:
                if name is None:
                    name = '__unsqueeze_series__'
                self.backend_frame = BaseIO.build_series_backend_frame(
                    data, index, dtype, name, copy)

        if config.mode == 'lazy':
            from .compiler.logicalplan_builder import LogicalPlanBuilder as qc
            self._qc = qc
            if data is not None:
                # Build a leaf node for this DataFrame object
                self = self._qc.leaf_series(self, self._index)
            else:
                self.backend_frame = BaseFrame.create()
        else:
            from .compiler.query_compiler import QueryCompiler as qc
            self._qc = qc
            if data is None:
                self.backend_frame = BaseFrame.create()

        # flag to determine if series is from a dataframe
        self._parent = None
        # if _parent_axis==0: series comes from the row via df.loc[row]
        # if _parent_axis==1: series comes from the column via df[column]
        self._parent_axis = 0
        self._parent_key = None

    def __repr__(self):
        # print partitions for debugging
        '''
        for row_parts in self.backend_frame.partitions:
            for part in row_parts:
                print('coord = ', part.coord)
                print(part.data)
                print('frame type = ', type(part.data))
        '''
        return self.backend_frame.to_pandas(force_series=True).__repr__()

    def __len__(self):
        return len(self.index)

    def to_numpy(self, dtype=None, copy=False, na_value=no_default):
        return self.backend_frame.to_numpy(dtype, copy, na_value).flatten()

    def to_pandas(self):
        return self.backend_frame.to_pandas(force_series=True)

    def to_frame(self, name=None):
        from .dataframe import DataFrame

        self_cp = self.copy()
        if name is not None:
            self_cp.name = name
        elif self.name is not None:
            self_cp.name = self.name

        return DataFrame(self_cp)

    @property
    def _index(self):
        return self.backend_frame.index

    @property
    def index(self):
        if config.mode == 'lazy':
            self = mpd.run(self)
        return self._index

    @property
    def shape(self):
        return len(self.index),

    @property
    def empty(self):
        return len(self.index) == 0

    @property
    def values(self):
        return self.to_numpy()

    @property
    def node_id(self):
        return self.backend_frame._node_id

    @node_id.setter
    def node_id(self, node_id):
        self.backend_frame._node_id = node_id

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

        if not as_index:
            raise TypeError("as_index=False only valid with DataFrame")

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

    def squeeze(self, axis=None):
        axis = self._get_axis_number(axis) if axis is not None else None
        if len(self.index) == 1:
            return self.to_pandas().squeeze()
        else:
            return copy.copy(self)

    def mean(self, axis=None, skipna=True, level=None, numeric_only=None, **kwargs):
        if axis is None:
            axis = 0
        axis = self._get_axis_number(axis)

        if level is not None:
            return self._qc.default_to_pandas(df=self, df_method=self.std, axis=axis, skipna=skipna, level=level,
                                              numeric_only=numeric_only, **kwargs)

        if numeric_only is not None:
            raise NotImplementedError(
                "numeric_only is not implemented for mindspore.Series")

        output_dataframe = self._qc.mean(
            self, axis=axis, skipna=skipna, numeric_only=numeric_only, **kwargs)
        return output_dataframe

    def _get_axis_number(self, axis):
        return pandas.Series._get_axis_number(axis)

    def __iter__(self):
        return self.to_pandas().__iter__()

    def __setitem__(self, key, value):
        if self._parent is not None:
            # optimization: pick up the specific parition and update that partiton only for Dataframe
            self._qc.setitem_element(
                self._parent, 'loc', self._parent_key, key, value, is_series=False)
        else:
            # optimization: pick up the specific parition and update that partiton only for Series
            self._qc.setitem_element(
                self, pandas.Series.__setitem__, key=key, value=value, is_series=True)
        return

    def copy(self, deep=True):
        return self._qc.copy(self, deep=deep)

    def __getitem__(self, key):
        if isinstance(key, (list, np.ndarray, pandas.Index, pandas.Series, mpd.Series)):
            return self._qc.getitem_array(self, key)
        elif isinstance(key, int):
            if 0 <= key < self.shape[0]:
                return self._qc.default_to_pandas(self, pandas.Series.__getitem__, key, force_series=True)
            else:
                raise ValueError(f"{key} is not in range")
        elif isinstance(key, str):
            return self._qc.default_to_pandas(self, pandas.Series.__getitem__, key, force_series=True)
        else:
            raise KeyError(f"{key}")

    def apply(self, func, convert_dtype=True, args=(), **kwargs):
        outer_kwargs = dict()
        outer_kwargs['func'] = func
        outer_kwargs['convert_dtype'] = convert_dtype
        outer_kwargs['args'] = args
        outer_kwargs['axis'] = 1
        outer_kwargs.update(kwargs)

        result = self._qc.apply(self, **outer_kwargs)
        return result

    def _comp_op(self, func, other, level=None, fill_value=None, axis=0):
        """
        Comparison operators, i.e., ==, <, <=, >, >=, and !=
        :param input: Series
        :param func: the input comparison operator
        :param other: Series or DataFrame or scalar value (currently only value is supported.)
        :param level: only None is supported
        :param fill_value: only None is supported
        :param axis: 0 or index (only index axis is supported)
        :return: Series of Boolean type of the same shape as the input
        """
        if level is not None:
            raise NotImplementedError(
                f"argument level {level} is not supported yet.")
        if fill_value is not None:
            raise NotImplementedError(
                f"argument fill_value {fill_value} is not supported yet.")
        if axis != 0 and axis != 'index':
            raise NotImplementedError(
                f"argument axis {axis} is not supported yet.")

        if (
                func == 'eq' or
                func == 'le' or
                func == 'lt' or
                func == 'ge' or
                func == 'gt' or
                func == 'ne'
        ):
            if (
                    isinstance(other, list) or
                    isinstance(other, np.ndarray) or
                    isinstance(other, pandas.Series)
            ):
                other_series = Series(other)
                return self._qc.series_comp_op(self, func, other_series, False, level, fill_value, axis)
            elif isinstance(other, Series):
                return self._qc.series_comp_op(self, func, other, False, level, fill_value, axis)
            elif is_scalar(other):
                return self._qc.series_comp_op(self, func, other, True, level, fill_value, axis)
            else:
                raise TypeError(
                    f"argument other of type {type(other)} is not supported.")
        else:
            raise ValueError(f"argument func {func} is not supported.")

    def eq(self, other, level=None, fill_value=None, axis=0):
        return self._comp_op('eq', other, level, fill_value, axis)

    def __eq__(self, other):
        return self._comp_op('eq', other, None, None, 0)
        # return self.apply(operator.eq, (other,))

    def le(self, other, level=None, fill_value=None, axis=0):
        return self._comp_op('le', other, level, fill_value, axis)

    def __le__(self, other):
        return self._comp_op('le', other, None, None, 0)

    def lt(self, other, level=None, fill_value=None, axis=0):
        return self._comp_op('lt', other, level, fill_value, axis)

    def __lt__(self, other):
        return self._comp_op('lt', other, None, None, 0)

    def ge(self, other, level=None, fill_value=None, axis=0):
        return self._comp_op('ge', other, level, fill_value, axis)

    def __ge__(self, other):
        return self._comp_op('ge', other, None, None, 0)

    def gt(self, other, level=None, fill_value=None, axis=0):
        return self._comp_op('gt', other, level, fill_value, axis)

    def __gt__(self, other):
        return self._comp_op('gt', other, None, None, 0)

    def ne(self, other, level=None, fill_value=None, axis=0):
        return self._comp_op('ne', other, level, fill_value, axis)

    def __ne__(self, other):
        return self._comp_op('ne', other, None, None, 0)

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

    def value_counts(self, normalize=False, sort=True, ascending=False, bins=None, dropna=True):
        counted_values = self._qc.series_value_counts(
            data=self,
            normalize=normalize,
            sort=sort,
            ascending=ascending,
            bins=bins,
            dropna=dropna,
        )
        return counted_values

    def to_list(self):
        return self._qc.default_to_pandas(self, self.to_list, force_series=True)

    def to_dict(self):
        return self._qc.default_to_pandas(self, self.to_dict, force_series=True)

    def __len__(self):
        return len(self.index)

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
        if isinstance(value, Series):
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
            input_dataframe=self,
            squeeze_self=True,
            squeeze_value=isinstance(value, Series),
            value=value,
            method=method,
            axis=axis,
            inplace=inplace,
            limit=limit,
            downcast=downcast,
            is_series=True,
        )
        return output_dataframe

    def isna(self):
        output_series = self._qc.isna(input_dataframe=self, is_series=True)
        return output_series

    def isnull(self):
        return self.isna()

    def max(self, axis=None, skipna=True, level=None, numeric_only=None, **kwargs):
        axis = self._get_axis_number(axis) if axis is not None else 0
        if level is not None:
            return self._qc.default_to_pandas(df=self, df_method=self.max, axis=axis, skipna=skipna, level=level,
                                              numeric_only=numeric_only, **kwargs).squeeze(axis ^ 1)
        result = self._qc.max(self, axis=axis, skipna=skipna,
                              level=level, numeric_only=numeric_only, **kwargs)
        return result

    def min(self, axis=None, skipna=True, level=None, numeric_only=None, **kwargs):
        axis = self._get_axis_number(axis) if axis is not None else 0
        if level is not None:
            return self._qc.default_to_pandas(df=self, df_method=self.min, axis=axis, skipna=skipna, level=level,
                                              numeric_only=numeric_only, **kwargs).squeeze(axis ^ 1)
        result = self._qc.min(self, axis=axis, skipna=skipna,
                              level=level, numeric_only=numeric_only, **kwargs)
        return result

    def std(self, axis=None, skipna=True, level=None, ddof=1, numeric_only=None, **kwargs):
        if axis is None:
            axis = 0
        axis = self._get_axis_number(axis)
        is_series = self.backend_frame.partitions[0,0].container_type is pandas.Series

        if level is not None:
            return self._qc.default_to_pandas(df=self, df_method=self.std, axis=axis, skipna=skipna, level=level,
                                              ddof=ddof, numeric_only=numeric_only, force_series=is_series, **kwargs)

        if numeric_only is not None:
            raise NotImplementedError(
                "Series.std does not implement numeric_only.")

        output_dataframe = self._qc.std(input_dataframe=self, axis=axis, skipna=skipna, level=level,
                                        ddof=ddof, numeric_only=numeric_only, **kwargs)
        return output_dataframe

    def all(self, axis=0, bool_only=None, skipna=True, level=None, **kwargs):
        if axis is not None:
            axis = self._get_axis_number(axis)
        if bool_only is True:
            raise NotImplementedError(
                "Series.all does not implement numeric_only.")
        return self._qc.all(self, axis=axis, bool_only=bool_only, skipna=skipna, level=level, **kwargs)

    def any(self, axis=0, bool_only=None, skipna=True, level=None, **kwargs):
        if axis is not None:
            axis = self._get_axis_number(axis)
        if bool_only is True:
            raise NotImplementedError(
                "Series.any does not implement numeric_only.")
        return self._qc.any(self, axis=axis, bool_only=bool_only, skipna=skipna, level=level, **kwargs)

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
            raise ValueError(
                f"value of errors should be in ['ignore', 'raise'], got {errors}")
        if isinstance(dtype, dict):
            for col_name in dtype.keys():
                if col_name not in self.columns:
                    raise KeyError(
                        "Only a column name can be used for the "
                        "key in a dtype mappings argument. "
                        f"'{col_name}' not found in columns."
                    )

        return self._qc.astype(self, dtype=dtype, copy=copy, errors=errors)
