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
from collections.abc import Iterator
from .series import Series

class DataFrameIterator(Iterator):
    """
    Iterator for a mindspore.pandas.DataFrame object.

    Parameters
    ----------
    df (mindspore.pandas.DataFrame): The dataframe to iterate over.
    axis {0, 1}: Axis to iterate over.
    func (callable): The function to get inner iterables from each partition.
    """

    def __init__(self, df, axis, func):
        self.df = df
        self.axis = axis
        self.axis_iter = iter(range(len(self.df.columns))) if axis else iter(range(len(self.df.index)))
        self.func = func

    def __iter__(self):
        return self

    def __next__(self):
        key = next(self.axis_iter)
        df = self.df.iloc[key]
        df = Series(df.backend_frame.squeeze(axis=0))
        return self.func(df)
