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
from mindspore.pandas.backend.base_frame import BaseFrame
from . import config
from .compiler.graph import LogicalOpMixin


class Series(LogicalOpMixin):
    def __init__(self, backend_frame=None):
        if config.mode == 'lazy':
            # In lazy mode, these attributes are not yet set
            self.backend_frame = None
            from .compiler.logical_plan import LogicalPlan as qc
            self._qc = qc
        else:
            from .compiler.query_compiler import QueryCompiler as qc
            self._qc = qc
            if backend_frame is None:
                self.backend_frame = BaseFrame.create()
            else:
                self.backend_frame = backend_frame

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
