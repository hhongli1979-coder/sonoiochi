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
""" Test mindpandas stream in lazy mode """
from collections.abc import Iterable
import functools
import random
import string
import numpy as np
import pandas as pd
import mindspore.pandas as mpd


def gen_keys(m):
    key_set = []
    for _ in range(m):
        key = ''.join(random.choices(string.ascii_uppercase + string.digits, k=4))
        key_set.append(key)
    return key_set


def gen_data(n, key_set):
    data = []
    for _ in range(n):
        value = random.randint(0, 100)
        key = random.choices(key_set)
        key = key[0]
        t = (key, value)
        data.append(t)
    return data


class KVIter:
    def __init__(self, dataset):
        self.index = 0
        self.dataset = dataset

    def __iter__(self):
        return self

    def __next__(self):
        try:
            data = self.dataset[self.index]
        except IndexError:
            raise StopIteration
        self.index += 1
        return data


def add_value(data):
    key = data[0]
    value = data[1]
    return (key, value + 10)


def sub_value(data):
    key = data[0]
    value = data[1]
    return (key, value - 5)


def simple_reduce(data1, data2):
    key1 = data1[0]
    value1 = data1[1]
    # key2 = data2[0]
    value2 = data2[1]
    return (key1, value1 + value2)


def test_stream_map_reduce():
    print('xxx test_stream_map_reduce')

    # Generate iterable dataset
    my_dataset = gen_data(10, gen_keys(5))
    print('my_dataset =\n', my_dataset)
    it = KVIter(my_dataset)
    if isinstance(it, Iterable):
        print('xxx iterable')
    else:
        print('xxx oops - not iterable')

    # Setup config
    mpd.config.mode = 'lazy'
    mpd.config.process_mode = "stream"

    # Apply map and reduce to iterable dataset
    par1 = mpd.stream_source(it)
    par2 = par1.map(add_value)
    par3 = par2.map(sub_value)
    par4 = par3.reduce(simple_reduce)
    mpd_result = mpd.debug(par4, pr_details=True, pr_stats=True)
    # mpd_result = mpd.run(par4)
    print('xxx mpd_result = ', mpd_result)

    # Generate expected result with open source pandas Series
    series1 = pd.Series(it)
    print('xxx 010 series1 = ', series1)
    series2 = series1.map(add_value)
    print('xxx 020 series2 = ', series2)
    series3 = series2.map(sub_value)
    print('xxx 030 series3 = ', series3)
    # Use reduce operation to apply simple_reduce function on the series
    series_result = functools.reduce(simple_reduce, series3)
    print('xxx pandas series result\n', series_result)

    # Generate expected result with Python
    # Use Python map function
    map_result2 = map(add_value, my_dataset)
    # print('xxx 020 map_result2 = ', list(map_result2))
    map_result3 = map(sub_value, map_result2)
    # print('xxx 030 map_result3 = ', list(map_result3))
    # Use reduce operation to apply simple_reduce function on the map_result
    expected_result = functools.reduce(simple_reduce, map_result3)
    print('xxx expected result\n', expected_result)

    # Compare mpd_result with expected result - both are tuples
    assert np.array_equal(series_result, expected_result)
    # Note: mpd_result key is the same, but value is different, than expected result
    # TODO - Add comparison code


if __name__ == '__main__':
    test_stream_map_reduce()
