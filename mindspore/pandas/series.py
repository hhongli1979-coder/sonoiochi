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
from pandas._libs.lib import no_default

import mindspore.pandas as mpd
from mindspore.pandas.backend.base_frame import BaseFrame
from mindspore.pandas.backend.eager.eager_frame import EagerFrame
from . import config
from .resampling import Resampler
from .compiler.query_plan import PlanOpMixin


class Series(PlanOpMixin):
    def __init__(self, backend_frame=None, index=None, name=None):
        self.name = name
        if backend_frame is not None:
            if type(backend_frame) in [BaseFrame, EagerFrame]:
                self.backend_frame = backend_frame
            else:
                from .compiler.query_compiler import QueryCompiler as qc
                self.backend_frame = qc.create_backend_frame(backend_frame, index=index, columns=None,
                                                             container_type=pandas.Series)

        if config.mode == 'lazy':
            from .compiler.query_plan import LogicalPlanBuilder as qc
            self._qc = qc

            if backend_frame is not None:
                # Build a leaf node for this DataFrame object
                self = self._qc.leaf_series(self, self._index)
        else:
            from .compiler.query_compiler import QueryCompiler as qc
            self._qc = qc
            if backend_frame is None:
                self.backend_frame = BaseFrame.create()
        ### flag to determine if series is from a dataframe
        self._parent = None
        ### if _parent_axis==0: series comes from the row via df.loc[row]
        ### if _parent_axis==1: series comes frome the column via df[column]
        self._parent_axis = 0
        self._parent_key = None

    def __repr__(self):
        #print partitions for debugging
        '''
        for row_parts in self.backend_frame.partitions:
            for part in row_parts:
                print('coord = ', part.coord)
                print(part.data)
                print('frame type = ', type(part.data))
        '''
        return self.backend_frame.to_pandas().__repr__()

    def to_numpy(self, dtype=None, copy=False, na_value=no_default):
        return self.backend_frame.to_numpy(dtype, copy, na_value).flatten()

    def to_pandas(self):
        return self.backend_frame.to_pandas()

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

    def squeeze(self, axis=None):
        axis = self._get_axis_number(axis) if axis is not None else None
        if len(self.index) == 1:
            return self.to_pandas().squeeze()
        else:
            return copy.copy(self)

    def _get_axis_number(self, axis):
        return pandas.Series._get_axis_number(axis)

    def __iter__(self):
        return self.to_pandas().__iter__()

    def __setitem__(self, key, value):
        if self._parent is not None:
            self._qc.default_to_pandas(self._parent, 'loc', self._parent_key, key, value)
        else:
            self._qc.default_to_pandas(self, pandas.Series.__setitem__, key=key, value=value)
        return

    def copy(self, deep=True):
        return self._qc.copy(self, deep=deep)

    def __getitem__(self, key):
        if isinstance(key, (list, np.ndarray, pandas.Index, pandas.Series, mpd.Series)):
            return self._qc.getitem_array(self, key)
        elif isinstance(key, int):
            if 0 <= key < self.shape[0]:
                return self._qc.default_to_pandas(self, pandas.Series.__getitem__, key)
            else:
                raise ValueError(f"{key} is not in range")
        else:
            raise KeyError(f"{key}")

    def apply(self, func, args=()):
        outer_kwargs = dict()
        outer_kwargs['func'] = func
        outer_kwargs['axis'] = 1
        outer_kwargs['args'] = args
        outer_kwargs['raw'] = False
        outer_kwargs['result_type'] = None

        result = self._qc.apply(self, **outer_kwargs)
        return result

    def __eq__(self, other):
        return self.apply(operator.eq, (other,))

    def __le__(self, other):
        return self.apply(operator.le, (other,))

    def __lt__(self, other):
        return self.apply(operator.lt, (other,))

    def __ge__(self, other):
        return self.apply(operator.ge, (other,))

    def __gt__(self, other):
        return self.apply(operator.gt, (other,))

    def __ne__(self, other):
        return self.apply(operator.ne, (other,))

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
