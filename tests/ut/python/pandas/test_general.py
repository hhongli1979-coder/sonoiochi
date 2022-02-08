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
# ==============================================================================
import numpy as np
import pandas
import pytest
import mindspore.pandas as ms_pd
import pandas as pd


from util import TESTUTIL, TestUtil

def test_date_range():
    """
    Test data_range
    """
    def create_test_date_range_1(module):
        df = module.date_range(start='1/1/2022', end='1/31/2022')
        return df

    def create_test_date_range_2(module):
        df = module.date_range(start='1/1/2022', periods=64)
        return df

    def create_test_date_range_3(module):
        df = module.date_range(end='1/31/2022', periods=64)
        return df

    def create_test_date_range_4(module):
        df = module.date_range(start='1/1/2022', end='1/31/2022', periods=64)
        return df

    def create_test_date_range_5(module):
        df = module.date_range(start='1/1/2022', periods=32, freq='3M')
        return df

    def create_test_date_range_6(module):
        df = module.date_range(end='1/31/2022', periods=32, freq='3M')
        return df

    def create_test_date_range_7(module):
        df = module.date_range(start='1/1/2022', end='12/31/2022', freq='W')
        return df

    def create_test_date_range_8(module):
        df = module.date_range(start='1/1/2022', periods=32, tz='Asia/Tokyo')
        return df

    def test_data_range_fn(df):
        return df

    TESTUTIL.compare(test_data_range_fn, create_test_date_range_1)
    TESTUTIL.compare(test_data_range_fn, create_test_date_range_2)
    TESTUTIL.compare(test_data_range_fn, create_test_date_range_3)
    TESTUTIL.compare(test_data_range_fn, create_test_date_range_4)
    TESTUTIL.compare(test_data_range_fn, create_test_date_range_5)
    TESTUTIL.compare(test_data_range_fn, create_test_date_range_6)
    TESTUTIL.compare(test_data_range_fn, create_test_date_range_7)
    TESTUTIL.compare(test_data_range_fn, create_test_date_range_8)

if __name__ == "__main__":
    test_date_range()
