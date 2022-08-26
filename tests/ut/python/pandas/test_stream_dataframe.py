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
""" Test mindpandas stream dataframe in lazy mode """
import random
import string
import time
from collections.abc import Iterable
import numpy as np
import mindspore.pandas as mpd


def test_gb():
    df = mpd.read_csv('test_gb.csv', chunksize=1)
    g = df.groupby('a')
    df = g.sum(parallelism=2)
    df = df.file_sink('output_gb.csv', chunksize=1)
    t1 = time.time()
    # NOTE: debug and run "hang", hence commented out for now
    # result = mpd.debug(df, pr_details=True, pr_stats=True)
    t2 = time.time()
    print('total time', t2 - t1)


def test_gb_large():
    df = mpd.read_csv('test_gb_large.csv', chunksize=1000000)
    g = df.groupby('a')
    df = g.sum(parallelism=5)
    df = df.file_sink('output_gb_large2.csv', chunksize=1000)
    t1 = time.time()
    # NOTE: debug and run "hang", hence commented out for now
    # result = mpd.debug(df, pr_details=True, pr_stats=True)
    t2 = time.time()
    print('total time', t2 - t1)


if __name__ == '__main__':
    test_gb()
    test_gb_large()
