# Copyright 2020 Huawei Technologies Co., Ltd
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
#import mindspore.dataset as ds
import mindspore.pandas as ms_pd
import pandas as pd

from util import TESTUTIL, TestUtil

def test_loc():
    def create_loc_default_to_pandas_test_frame(module):
        pandas_df = pd.DataFrame([[1, 2], [3, 4], [5, 6]],
                                 index=['row_a', 'row_b', 'row_c'],
                                 columns=['col_a', 'col_b'])
        if module == ms_pd:
            return ms_pd.DataFrame(backend_frame=pandas_df)
        elif module == pd:
            return pandas_df

    def test_loc_with_single_label(df):
        print(df.loc['row_b'])
        return df.loc['row_b']

    def test_loc_with_list_of_labels(df):
        print(df.loc[['row_b', 'row_c']])
        return df.loc[['row_b', 'row_c']]

    def test_loc_with_single_label_for_row_and_column(df):
        print(df.loc['row_b', 'col_b'])
        return df.loc['row_b', 'col_b']

    def test_loc_with_row_slice(df):
        print(df.loc['row_a': 'row_b'])
        return df.loc['row_a': 'row_b']

    def test_loc_with_row_slice_1(df):
        print(df.loc['row_b': 'row_c', 'col_b'])
        return df.loc['row_b': 'row_c', 'col_b']

    def test_loc_with_boolean_array(df):
        print(df.loc[[False, False, True]])
        return df.loc[[False, False, True]]

    def test_loc_with_callable_function(df):
        print(df.loc[df['col_b'] > 4])
        return df.loc[df['col_b'] > 4]

    # Fails due to the difference between Series and DataFrame
    # TESTUTIL.compare(test_loc_with_single_label, create_fn=create_loc_default_to_pandas_test_frame)
    TESTUTIL.compare(test_loc_with_list_of_labels, create_fn=create_loc_default_to_pandas_test_frame)
    # Fails due to the difference between Int64 and DataFrame
    # TESTUTIL.compare(test_loc_with_single_label_for_row_and_column, create_fn=create_loc_default_to_pandas_test_frame)
    TESTUTIL.compare(test_loc_with_row_slice, create_fn=create_loc_default_to_pandas_test_frame)
    # Fails due to the difference between Series and DataFrame
    # TESTUTIL.compare(test_loc_with_row_slice_1, create_fn=create_loc_default_to_pandas_test_frame)
    TESTUTIL.compare(test_loc_with_boolean_array, create_fn=create_loc_default_to_pandas_test_frame)
    # Fails due to filter operation (implementing)
    # TESTUTIL.compare(test_loc_with_callable_function, create_fn=create_loc_default_to_pandas_test_frame)


def test_iloc():
    def create_iloc_default_to_pandas_test_frame(module):
        pandas_df = pd.DataFrame([{'a': 1, 'b': 2, 'c': 3, 'd': 4},
                                 {'a': 5, 'b': 6, 'c': 7, 'd': 8},
                                 {'a': 9, 'b': 10, 'c': 11, 'd': 12}])
        if module == ms_pd:
            partition = ms_pd.backend.eager.partition.Partition(pandas_df, (0, 0),
                                                                num_rows=len(pandas_df),
                                                                num_cols=len(pandas_df.columns))
            output_frame = ms_pd.backend.eager.eager_frame.EagerFrame(np.array([[partition]]))
            return ms_pd.DataFrame(backend_frame=output_frame)
        elif module == pd:
            return pandas_df

    def test_iloc_with_single_integer(df):
        print(df.iloc[0])
        return df.iloc[0]

    def test_iloc_with_list_of_integers(df):
        print(df.iloc[[0, 1]])
        return df.iloc[[0, 1]]

    def test_iloc_with_slice(df):
        print(df.iloc[0: 2])
        return df.iloc[0: 2]

    def test_iloc_with_boolean_array(df):
        print(df.iloc[[True, False, True]])
        return df.iloc[[True, False, True]]

    def test_iloc_for_row_and_column(df):
        print(df.iloc[0, 1])
        return df.iloc[0, 1]

    def test_iloc_for_row_and_column_1(df):
        print(df.iloc[[1, 2], [1, 3]])
        return df.iloc[[1, 2], [1, 3]]

    def test_iloc_for_row_and_column_2(df):
        print(df.iloc[1:3, 0:2])
        return df.iloc[1:3, 0:2]

    def test_iloc_default1(df):
        print(df.iloc[:2])
        return df.iloc[:2]

    def test_iloc_default2(df):
        print(df.iloc[-2:])
        return df.iloc[-2:]

    def test_iloc_default3(df):
        print(df.iloc[:])
        return df.iloc[:]

    def test_iloc_default4(df):
        print(df.iloc[::-1])
        return df.iloc[::-1]

    def test_iloc_default5(df):
        print(df.iloc[5:8])
        return df.iloc[5:8]

    def test_iloc_default6(df):
        print(df.iloc[1:8])
        return df.iloc[1:8]

    def test_iloc_default7(df):
        print(df.iloc[-5:])
        return df.iloc[-5:]

    def test_head(df):
        print(df.head())
        return df.head()

    def test_tail(df):
        print(df.tail())
        return df.tail()

    # TESTUTIL.compare(test_iloc_with_single_integer, create_fn=create_iloc_default_to_pandas_test_frame)
    TESTUTIL.compare(test_iloc_with_list_of_integers, create_fn=create_iloc_default_to_pandas_test_frame)
    TESTUTIL.compare(test_iloc_with_slice, create_fn=create_iloc_default_to_pandas_test_frame)
    TESTUTIL.compare(test_iloc_with_boolean_array, create_fn=create_iloc_default_to_pandas_test_frame)
    # TESTUTIL.compare(test_iloc_for_row_and_column, create_fn=create_iloc_default_to_pandas_test_frame)
    TESTUTIL.compare(test_iloc_for_row_and_column_1, create_fn=create_iloc_default_to_pandas_test_frame)
    TESTUTIL.compare(test_iloc_for_row_and_column_2, create_fn=create_iloc_default_to_pandas_test_frame)
    TESTUTIL.compare(test_iloc_default1, create_fn=create_iloc_default_to_pandas_test_frame)
    TESTUTIL.compare(test_iloc_default2, create_fn=create_iloc_default_to_pandas_test_frame)
    TESTUTIL.compare(test_iloc_default3, create_fn=create_iloc_default_to_pandas_test_frame)
    TESTUTIL.compare(test_iloc_default4, create_fn=create_iloc_default_to_pandas_test_frame)
    # TESTUTIL.compare(test_iloc_default5, create_fn=create_iloc_default_to_pandas_test_frame)
    TESTUTIL.compare(test_iloc_default6, create_fn=create_iloc_default_to_pandas_test_frame)
    TESTUTIL.compare(test_iloc_default7, create_fn=create_iloc_default_to_pandas_test_frame)
    TESTUTIL.compare(test_head, create_fn=create_iloc_default_to_pandas_test_frame)
    TESTUTIL.compare(test_tail, create_fn=create_iloc_default_to_pandas_test_frame)


if __name__ == "__main__":
    test_loc()
    test_iloc()
