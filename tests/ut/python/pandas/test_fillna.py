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
import mindspore.pandas as ms_pd
import pandas as pd

# from util import TESTUTIL, TestUtil   # The original pandas does not support ms_pd.DataFrame as input values


df = pd.DataFrame([[np.nan, 2, np.nan, 0],
                   [3, 4, np.nan, 1],
                   [np.nan, np.nan, np.nan, np.nan],
                   [np.nan, 3, np.nan, 4]],
                  columns=['a', 'b', 'c', 'd'])
ms_df = ms_pd.DataFrame([[np.nan, 2, np.nan, 0],
                   [3, 4, np.nan, 1],
                   [np.nan, np.nan, np.nan, np.nan],
                   [np.nan, 3, np.nan, 4]],
                  columns=['a', 'b', 'c', 'd'])

ser = pd.Series([np.nan, 2, np.nan, 0], index=['a', 'b', 'c', 'd'])
ms_ser = ms_pd.Series([np.nan, 2, np.nan, 0], index=['a', 'b', 'c', 'd'])


def test_df_with_df():
    '''
        Test DataFrame.fillna() with a DataFrame as an input value
    '''
    values_df_zero = pd.DataFrame(np.zeros((4, 4)), columns=['a', 'b', 'c', 'd'])
    ms_values_df_zero = ms_pd.DataFrame(np.zeros((4, 4)), columns=['a', 'b', 'c', 'd'])
    assert df.fillna(values_df_zero).equals(ms_df.fillna(ms_values_df_zero).to_pandas())

def test_ser_with_ser():
    '''
        Test Series.fillna() with a Series as an input value
    '''
    values_ser_zero = pd.Series(np.zeros(4), index=['a', 'b', 'c', 'd'])
    ms_values_ser_zero = ms_pd.Series(np.zeros(4), index=['a', 'b', 'c', 'd'])
    assert ser.fillna(values_ser_zero).equals(ms_ser.fillna(ms_values_ser_zero).to_pandas())

    values_ser_nonzero = pd.Series(np.arange(4), index=['a', 'b', 'c', 'd'])
    ms_values_ser_nonzero = ms_pd.Series(np.arange(4), index=['a', 'b', 'c', 'd'])
    assert ser.fillna(values_ser_nonzero).equals(ms_ser.fillna(ms_values_ser_nonzero).to_pandas())

def test_df_with_ser():
    '''
        Test DataFrame.fillna() with a Series as an input value
    '''
    values_ser_zero = pd.Series(np.zeros(4), index=['a', 'b', 'c', 'd'])
    ms_values_ser_zero = ms_pd.Series(np.zeros(4), index=['a', 'b', 'c', 'd'])
    assert df.fillna(values_ser_zero).equals(ms_df.fillna(ms_values_ser_zero).to_pandas())

    values_ser_nonzero = pd.Series(np.arange(4), index=['a', 'b', 'c', 'd'])
    ms_values_ser_nonzero = ms_pd.Series(np.arange(4), index=['a', 'b', 'c', 'd'])
    assert df.fillna(values_ser_nonzero).equals(ms_df.fillna(ms_values_ser_nonzero).to_pandas())

# Noate: Although in documentation (https://pandas.pydata.org/docs/reference/api/pandas.Series.fillna.html)
#   the series.fillna does support dataframe as an input value, when we do so, the origin pandas will output
#   error "value" parameter must be a scalar, dict or Series, but you passed a "DataFrame".
# def test_ser_with_df():
#     '''
#         Test Series.fillna() with a DataFrame as an input value
#     '''
#     values_df_zero = pd.DataFrame(np.zeros(4), index=['a', 'b', 'c', 'd'])
#     ms_values_df_zero = ms_pd.DataFrame(np.zeros(4), index=['a', 'b', 'c', 'd'])
#     assert ser.fillna(values_df_zero).equals(ms_ser.fillna(ms_values_df_zero).to_pandas())

test_df_with_df()
test_ser_with_ser()
test_df_with_ser()
# test_ser_with_df()