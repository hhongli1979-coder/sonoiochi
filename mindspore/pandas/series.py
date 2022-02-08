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
import pandas
from pandas._libs.lib import no_default

import mindspore.pandas as mpd
from mindspore.pandas.backend.base_frame import BaseFrame
from mindspore.pandas.backend.eager.eager_frame import EagerFrame
from . import config
from .compiler.query_plan import PlanOpMixin


class Series(PlanOpMixin):
    def __init__(self, backend_frame=None, index=None):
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

    def to_numpy(self):
        return self.backend_frame.to_pandas().to_numpy().flatten()

    def to_pandas(self):
        return self.backend_frame.to_pandas()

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
        raise NotImplementedError("Series groupby is not supported yet.")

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
