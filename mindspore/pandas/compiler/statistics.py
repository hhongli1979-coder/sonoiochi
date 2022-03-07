# Copyright 2022 Huawei Technologies Co., Ltd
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
from enum import Enum
import math


class StatSource(Enum):
    UNKNOWN = 0
    ACTUAL = 1
    INFERRED = 2
    ESTIMATE = 3

    def __str__(self):
        str_map: dict = {
            StatSource.ESTIMATE: 'estimate',
            StatSource.INFERRED: 'inferred',
            StatSource.ACTUAL: 'actual',
            StatSource.UNKNOWN: 'unknown',
        }
        try:
            str = str_map[self]
        except KeyError:
            return 'unknown'
        else:
            return str


class Statistics:
    """
    Statistics() will set nrows and ncolumns to unknown
    Statistics(nrows, ncolumns) will set nrows and ncolumns according and assume these are actual cardinality
    Statistics(nrows) assumes this is from a Series and will set ncolumns to 1.
    """
    def __init__(self, nrows=None, ncolumns=1):
        if nrows is None:
            self._nrows = (math.nan, StatSource.UNKNOWN)
            self._ncolumns = (math.nan, StatSource.UNKNOWN)
        else:
            self._nrows = (nrows, StatSource.ACTUAL)
            self._ncolumns = (ncolumns, StatSource.ACTUAL)

    def __str__(self):
        out = "nrows({0})= {1}, ncols({2})= {3}".format(str(self._nrows[1]), self._nrows[0],
                                                        str(self._ncolumns[1]), self._ncolumns[0])
        return out

    @property
    def nrows(self):
        return self._nrows

    @nrows.setter
    def nrows(self, nrows):
        self._nrows: tuple = nrows

    @property
    def ncolumns(self):
        return self._ncolumns

    @ncolumns.setter
    def ncolumns(self, ncolumns):
        self._ncolumns: tuple = ncolumns

    def actual(self, nrows=None, ncolumns=None):
        if nrows is not None:
            self._nrows = (nrows, StatSource.ACTUAL)
        if ncolumns is not None:
            self._ncolumns = (ncolumns, StatSource.ACTUAL)

    def estimate(self, nrows=None, ncolumns=None):
        if nrows is not None:
            self._nrows = (nrows, StatSource.ESTIMATE)
        if ncolumns is not None:
            self._ncolumns = (ncolumns, StatSource.ESTIMATE)

    def infer(self, nrows=None, ncolumns=None):
        if nrows is not None:
            self._nrows = (nrows, StatSource.INFERRED)
        if ncolumns is not None:
            self._ncolumns = (ncolumns, StatSource.INFERRED)
