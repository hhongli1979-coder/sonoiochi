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
"""
Pandas-like interfaces in mindspore.

Examples:
    >>> import mindspore.pandas as pd

Note:
    - dataframe.py defines all the dataframe interfaces.
"""

from .config import *
from .command import (explain, explain_detail, run, debug, disable, enable)
from .dataframe import (DataFrame)
from .general import (to_datetime, concat, date_range, pivot_table)
from .groupby import (DataFrameGroupBy, SeriesGroupBy)
from .io import (read_csv, from_numpy, stream_source)
from .series import (Series)
from .resampling import Resampler
from .parallel import Parallel
from .util import NaT

__all__ = ["DataFrame",
           "concat",
           "read_csv",
           "from_numpy",
           "Series",
           "to_datetime",
           "date_range",
           "Resampler",
           "Parallel",
           "NaT",
           "stream_source"]

__all__.sort()
