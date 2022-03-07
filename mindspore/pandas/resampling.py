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
import pandas

import mindspore.pandas as mpd
from . import config
from .compiler.query_plan import PlanOpMixin


class Resampler(PlanOpMixin):
    def __init__(
        self,
        dataframe,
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
        offset=None,
    ):
        super(Resampler, self).__init__()
        self._df = dataframe
        if config.mode == 'lazy':
            # In lazy mode, these attributes are not yet set
            from .compiler.logicalplan_builder import LogicalPlanBuilder as qc
            self._qc = qc
        else:
            from .compiler.query_compiler import QueryCompiler as qc
            self._qc = qc

        self._kwargs = {
            "rule": rule,
            "axis": axis,
            "closed": closed,
            "label": label,
            "convention": convention,
            "kind": kind,
            "loffset": loffset,
            "base": base,
            "on": on,
            "level": level,
            "origin": origin,
            "offset": offset,
        }

        self._groups = self._get_groups(**self._kwargs)

    def _get_groups(self, **kwargs):
        axis = kwargs.get("axis")
        on = kwargs.get("on")
        rule = kwargs.get("rule")
        closed = kwargs.get("closed")
        label = kwargs.get("label")
        convention = kwargs.get("convention")
        loffset = kwargs.get("loffset")
        base = kwargs.get("base")
        level = kwargs.get("level")
        origin = kwargs.get("origin")
        offset = kwargs.get("offset")
        if axis == 0:
            df = self._df
        else:
            df = self._df.T
        groups = df.groupby(
            pandas.Grouper(key=on, freq=rule, closed=closed, label=label, convention=convention,
            loffset=loffset, base=base, level=level, origin=origin, offset=offset))
        return groups

    def sum(self, _method='sum', min_count=0, *args, **kwargs):
        if self._kwargs["axis"] == 0:
            result = self._groups.sum(min_count=min_count,*args, **kwargs)
        else:
            result = self._groups.sum(min_count=min_count,*args, **kwargs).T
        return result
