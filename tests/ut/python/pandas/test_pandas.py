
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
import operator
import pandas
import pytest
#import mindspore.dataset as ds
import mindspore.pandas as ms_pd
import pandas as pd


from util import TESTUTIL, TestUtil

def test_all():
    """
    Test all
    """
    def test_all_fn(df):
        df = df.all()
        return df

    def test_all_axis_none(df):
        df = df.all(axis=None)
        return df

    def test_all_bool_only(df):
        df = df.all(bool_only=True)
        return df

    TESTUTIL.compare(test_all_fn, TESTUTIL.create_df_bool)
    TESTUTIL.compare(test_all_axis_none, TESTUTIL.create_df_bool)
    TESTUTIL.compare(test_all_bool_only, TESTUTIL.create_df_bool_and_str)

def test_df_rolling_mean():
    """
    Test dataframe rolling mean 
    """

    def test_df_rolling_mean_fn(df):
        df = df.rolling(window=3).mean()
        return df

    TESTUTIL.compare(test_df_rolling_mean_fn, TESTUTIL.create_df_duplicates_large)

def test_df_rolling_mean_center():
    """
    Test rolling center=True
    """

    def test_df_rolling_mean_center_fn(df):
        df = df.rolling(window=8,min_periods=2, center=True).mean()
        return df

    TESTUTIL.compare(test_df_rolling_mean_center_fn, TESTUTIL.create_df_duplicates_large)

def test_df_rolling_mean_axis():
    """
    Test rolling axis=1
    """

    def test_df_rolling_mean_axis_fn(df):
        df = df.rolling(axis=1, window=8,min_periods=2, center=True).mean()
        return df

    TESTUTIL.compare(test_df_rolling_mean_axis_fn, TESTUTIL.create_df_large_cols)

def test_df_rolling_mean_win_type():
    """
    Test rolling win_type is not None
    """

    def test_df_rolling_mean_win_type_fn(df):
        df = df.rolling(window=3, win_type='gaussian').mean(std=3)
        return df

    TESTUTIL.compare(test_df_rolling_mean_win_type_fn, TESTUTIL.create_df_gaussian)

def test_ser_rolling_mean():
    """
    Test ser rolling mean
    """

    def test_ser_rolling_fn(ser):
        ser = ser.rolling(2, center=True, win_type='gaussian').mean(std=3)
        return ser

    TESTUTIL.compare(test_ser_rolling_fn, TESTUTIL.create_series_large)

def test_any():
    """
    Test any
    """
    def test_any_fn(df):
        df = df.any()
        return df

    def test_any_axis_none(df):
        df = df.any(axis=None)
        return df

    def test_any_bool_only(df):
        df = df.any(bool_only=True)
        return df

    def test_any_level0(df):
        df = df.any(level=0)
        return df

    def test_any_level1(df):
        df = df.any(level=1)
        return df

    TESTUTIL.compare(test_any_fn, TESTUTIL.create_df_bool)
    TESTUTIL.compare(test_any_axis_none, TESTUTIL.create_df_bool)
    TESTUTIL.compare(test_any_bool_only, TESTUTIL.create_df_bool_and_str)

    TESTUTIL.compare(test_any_fn, TESTUTIL.create_series_bool)
    TESTUTIL.compare(test_any_fn, TESTUTIL.create_series_nan)
    TESTUTIL.compare(test_any_fn, TESTUTIL.create_series_zero)
    TESTUTIL.compare(test_any_level0, TESTUTIL.create_hierarchical_series)
    TESTUTIL.compare(test_any_level1, TESTUTIL.create_hierarchical_series)
    TESTUTIL.compare(test_any_level0, TESTUTIL.create_hierarchical_series_large)
    TESTUTIL.compare(test_any_level1, TESTUTIL.create_hierarchical_series_large)


def test_properties():
    def test_index(df):
        return df.index

    def test_columns(df):
        return df.columns

    def test_empty(df):
        return df.empty

    def test_shape(df):
        return df.shape

    def test_values(df):
        return df.values

    def create_df_0_index(module):
        df = module.DataFrame({'id': []})
        return df

    def create_df_0_column(module):
        df = module.DataFrame({}, index=[0, 1])
        return df

    def create_df_single_value(module):
        df = module.DataFrame({0: [1]}, index=[0])
        return df

    def create_df_empty(module):
        df = module.DataFrame([])
        return df
    def create_df_empty2(module):
        df = module.DataFrame()
        return df

    def create_series_empty(module):
        s = module.Series([])
        return s

    TESTUTIL.compare(test_index, TESTUTIL.create_df_range_float)
    TESTUTIL.compare(test_columns, TESTUTIL.create_df_duplicates)
    TESTUTIL.compare(test_empty, create_df_0_index)
    TESTUTIL.compare(test_empty, create_df_empty)
    TESTUTIL.compare(test_empty, create_df_empty2)
    TESTUTIL.compare(test_empty, create_df_single_value)
    TESTUTIL.compare(test_shape, TESTUTIL.create_df_duplicates)
    # Need to find a way to compare 2 ndarrays
    # TESTUTIL.compare(test_values, TESTUTIL.create_df_applymap)
    TESTUTIL.compare(test_index, TESTUTIL.create_df_range_float)
    TESTUTIL.compare(test_empty, create_series_empty)
    TESTUTIL.compare(test_empty, TESTUTIL.create_series_unique)
    TESTUTIL.compare(test_shape, TESTUTIL.create_series_range)
    TESTUTIL.compare(test_values, TESTUTIL.create_series_unique)
    # Need to find a way to compare 2 ndarrays
    # TESTUTIL.compare(test_values, create_series_empty)
    """
    With 0-column mindspore.pandas.DataFrame, it runs into the following error:
      File "/home/nsyca/anaconda3/envs/py37/lib/python3.7/site-packages/mindspore/pandas/dataframe.py", line 141, in __repr__
        return self.backend_frame.to_pandas().__repr__()
      File "/home/nsyca/anaconda3/envs/py37/lib/python3.7/site-packages/mindspore/pandas/backend/eager/eager_frame.py", line 121, in to_pandas
        return self.ops.to_pandas(self.partitions)
      File "/home/nsyca/anaconda3/envs/py37/lib/python3.7/site-packages/mindspore/pandas/backend/eager/partition_operators.py", line 42, in to_pandas
        if isinstance(partitions[0,0].get(), pandas.Series) and partitions.shape[1] == 1:
    IndexError: index 0 is out of bounds for axis 1 with size 0
    """
    # TESTUTIL.compare(test_empty, create_df_0_column)

def test_fillna():
    """
    Test fillna
    """
    def test_fillna_fn(df):
        df = df.fillna(0)
        return df

    TESTUTIL.compare(test_fillna_fn, TESTUTIL.create_df_range_float)

def test_isna():
    """
    Test fillna
    """
    def test_isna_fn(df):
        df = df.isna()
        return df
    def create_series_range_nan(module):
        ser = TESTUTIL.create_series_range(module) 
        ls1 = [0, 200, 400, 600, 800]
        ls2 = [100, 300, 500, 700, 900]
        for i in ls1:
            ser[i] = None
        for i in ls2:
            ser[i] = np.nan
        return ser
    def create_series_unique_nan(module):
        ser = module.Series([None])
        return ser
    TESTUTIL.compare(test_isna_fn, TESTUTIL.create_df_range_float)
    # test Series.isna
    TESTUTIL.compare(test_isna_fn, TESTUTIL.create_series_range)
    TESTUTIL.compare(test_isna_fn, TESTUTIL.create_series_unique)
    TESTUTIL.compare(test_isna_fn, TESTUTIL.create_series_dup)
    TESTUTIL.compare(test_isna_fn, create_series_range_nan)
    TESTUTIL.compare(test_isna_fn, create_series_unique_nan)

def test_std():
    """
    Test for DataFrame.Std()
    """
    def test_std_fn_axis0(df):
        df = df.std(axis=0)
        return df

    def test_std_fn_axis1(df):
        df = df.std(axis=1)
        return df

    def test_std_fn_level(df):
        df = df.std(level=0)
        return df
    
    def test_std_fn_ddof(df):
        df = df.std(ddof=0)
        return df

    def test_std_fn_ddof_is_none(df):
        df = df.std(ddof=None)
        return df

    TESTUTIL.compare(test_std_fn_axis0, TESTUTIL.create_df_range_float)
    TESTUTIL.compare(test_std_fn_axis1, TESTUTIL.create_df_range_float)
    TESTUTIL.compare(test_std_fn_level, TESTUTIL.create_df_range_float)
    TESTUTIL.compare(test_std_fn_ddof, TESTUTIL.create_df_range_float)
    TESTUTIL.compare(test_std_fn_ddof_is_none, TESTUTIL.create_df_range_float)
    TESTUTIL.compare(test_std_fn_axis0, TESTUTIL.create_series_range)
    TESTUTIL.compare(test_std_fn_level, TESTUTIL.create_series_range)
    TESTUTIL.compare(test_std_fn_ddof, TESTUTIL.create_series_range)

def test_rename():
    """
    Test for DataFrame.Rename()
    """

    def test_rename_fn_axis0(df):
        df = df.rename(lambda x : x + 10, axis=0)
        return df

    def test_rename_fn_axis1(df):
        df = df.rename(str.lower, axis=1)
        return df

    TESTUTIL.compare(test_rename_fn_axis0, TESTUTIL.create_df_range_float)
    TESTUTIL.compare(test_rename_fn_axis1, TESTUTIL.create_df_range_float)

def test_append():

    def test_append_fn(df):
        return df.append(df)
    def test_append_ignore_index(df):
        return df.append(df, ignore_index=True)
    def test_append_verify_integrity(df):
        return df.append(df, verify_integrity=True)
    def test_append_sort(df):
        return df.append(df, sort=True)

    TESTUTIL.compare(test_append_fn, TESTUTIL.create_df_range_float)
    TESTUTIL.compare(test_append_ignore_index, TESTUTIL.create_df_range_float)
    # will report error which is as same as pandas' behavior
    # TESTUTIL.compare(test_append_verify_integrity, TESTUTIL.create_df_range_float)
    TESTUTIL.compare(test_append_sort, TESTUTIL.create_df_range_float)

def test_concat():
    def test_concat_axis0(module):
        df1 = TESTUTIL.default_create_fn(module)
        df2 = TESTUTIL.default_create_fn(module)
        dflist = [df1,df2]
        return module.concat(dflist, axis=0)
    def test_concat_axis1(module):
        df1 = TESTUTIL.default_create_fn(module)
        df2 = TESTUTIL.default_create_fn(module)
        dflist = [df1,df2]
        return module.concat(dflist, axis=1)

    def test_noop(df):
        return df
    TESTUTIL.compare(test_concat_axis0, test_noop)
    TESTUTIL.compare(test_concat_axis1, test_noop)

def test_dropna():
    """
    Test fillna
    """
    def test_dropna_fn(df):
        df = df.dropna()
        return df
    def test_dropna_axis1_fn(df):
        df = df.dropna(axis=1)
        return df
    def test_dropna_how_fn(df):
        df = df.dropna(how='all')
        return df

    TESTUTIL.compare(test_dropna_fn, TESTUTIL.create_df_range_float)
    TESTUTIL.compare(test_dropna_axis1_fn, TESTUTIL.create_df_range_float)
    TESTUTIL.compare(test_dropna_how_fn, TESTUTIL.create_df_range_float)

def test_mean():
    def test_mean_default(df):
        df = df.mean()
        return df

    def test_mean_level_full(df):
        df = df.mean(axis=0, level='Full')
        return df

    def test_mean_level_partial(df):
        df = df.mean(axis=0, level='Partial')
        return df

    def test_mean_level_id(df):
        df = df.mean(axis=0, level='ID')
        return df

    TESTUTIL.compare(test_mean_default, create_fn=TESTUTIL.create_df_range)
    TESTUTIL.compare(test_mean_default, create_fn=TESTUTIL.create_series_range)

    TESTUTIL.compare(test_mean_level_full, create_fn=TESTUTIL.create_hierarchical_df)
    TESTUTIL.compare(test_mean_level_partial, create_fn=TESTUTIL.create_hierarchical_df)
    TESTUTIL.compare(test_mean_level_id, create_fn=TESTUTIL.create_hierarchical_df)

def test_sum():
    def test_sum_default(df):
        df = df.sum()
        return df

    def test_sum_level_full(df):
        df = df.sum(axis=0, level='Full')
        return df

    def test_sum_level_partial(df):
        df = df.sum(axis=0, level='Partial')
        return df

    def test_sum_level_id(df):
        df = df.sum(axis=0, level='ID')
        return df

    TESTUTIL.compare(test_sum_default, create_fn=TESTUTIL.create_df_range)

    TESTUTIL.compare(test_sum_level_full, create_fn=TESTUTIL.create_hierarchical_df)
    TESTUTIL.compare(test_sum_level_partial, create_fn=TESTUTIL.create_hierarchical_df)
    TESTUTIL.compare(test_sum_level_id, create_fn=TESTUTIL.create_hierarchical_df)

def test_max():
    """
    Test max
    """
    def test_max_fn(df):
        df = df.max()
        return df

    def test_max_numeric_only(df):
        df = df.max(numeric_only=True)
        return df

    TESTUTIL.compare(test_max_fn, TESTUTIL.create_df_gaussian)
    TESTUTIL.compare(test_max_numeric_only, TESTUTIL.create_df_int_and_str)

def test_series_max():
    """
    Test series max
    """

    def test_series_max_fn(s):
        s = s.max()
        return s

    TESTUTIL.compare(test_series_max_fn, TESTUTIL.create_series_dup)
    TESTUTIL.compare(test_series_max_fn, TESTUTIL.create_series_range)
    TESTUTIL.compare(test_series_max_fn, TESTUTIL.create_series_unique)
    TESTUTIL.compare(test_series_max_fn, TESTUTIL.create_series_large)

def test_hierarchical_series_max():
    """
    Test hierarchical series max
    """
    def test_hierarchical_series_max_fn(s):
        s = s.max(level='blooded')
        return s
    TESTUTIL.compare(test_hierarchical_series_max_fn, TESTUTIL.create_hierarchical_series)  

def test_min():
    """
    Test min
    """
    def test_min_fn(df):
        df = df.min()
        return df

    def test_min_numeric_only(df):
        df = df.min(numeric_only=True)
        return df

    TESTUTIL.compare(test_min_fn, TESTUTIL.create_df_gaussian)
    TESTUTIL.compare(test_min_numeric_only, TESTUTIL.create_df_int_and_str)

def test_series_min():
    """
    Test series min
    """
    def test_series_min_fn(s):
        s = s.min()
        return s

    TESTUTIL.compare(test_series_min_fn, TESTUTIL.create_series_dup)
    TESTUTIL.compare(test_series_min_fn, TESTUTIL.create_series_range)
    TESTUTIL.compare(test_series_min_fn, TESTUTIL.create_series_unique)
    TESTUTIL.compare(test_series_min_fn, TESTUTIL.create_series_large)

def test_hierarchical_series_min():
    """
    Test hierarchical series min
    """
    def test_hierarchical_series_min_fn(s):
        s = s.min(level='blooded')
        return s
    TESTUTIL.compare(test_hierarchical_series_min_fn, TESTUTIL.create_hierarchical_series)

def test_math_operations():
    def test_math_op_default(dfs):
        df1, df2 = dfs
        return getattr(df1, op)(df2)

    def test_math_op_axis0(dfs):
        df1, df2 = dfs
        return getattr(df1, op)(df2, axis=0)

    def test_math_op_level0(dfs):
        df1, df2 = dfs
        return getattr(df1, op)(df2, level=0)

    def test_math_op_level1(dfs):
        df1, df2 = dfs
        return getattr(df1, op)(df2, level=1)

    def test_math_op_fill_value1(dfs):
        df1, df2 = dfs
        return getattr(df1, op)(df2, fill_value=1)

    for op in ["add", "sub", "mul", "div", "truediv", "floordiv", "mod", "pow"]:
        TESTUTIL.compare(test_math_op_default, TESTUTIL.create_two_dfs)
        TESTUTIL.compare(test_math_op_default, TESTUTIL.create_two_dfs_large)

        TESTUTIL.compare(test_math_op_default, TESTUTIL.create_two_dfs_with_different_shape)
        TESTUTIL.compare(test_math_op_default, TESTUTIL.create_two_dfs_with_different_index)
        TESTUTIL.compare(test_math_op_default, TESTUTIL.create_df_and_series)
        TESTUTIL.compare(test_math_op_default, TESTUTIL.create_df_and_list)
        TESTUTIL.compare(test_math_op_default, TESTUTIL.create_df_and_scalar)

        TESTUTIL.compare(test_math_op_fill_value1, TESTUTIL.create_two_dfs_with_different_shape)
        TESTUTIL.compare(test_math_op_fill_value1, TESTUTIL.create_two_dfs_with_different_index)

        TESTUTIL.compare(test_math_op_axis0, TESTUTIL.create_two_dfs_with_different_shape)
        TESTUTIL.compare(test_math_op_axis0, TESTUTIL.create_two_dfs_with_different_index)
        TESTUTIL.compare(test_math_op_axis0, TESTUTIL.create_df_and_series)
        TESTUTIL.compare(test_math_op_axis0, TESTUTIL.create_df_and_list)

        TESTUTIL.compare(test_math_op_level0, TESTUTIL.create_df_and_hierarchical_df)
        TESTUTIL.compare(test_math_op_level1, TESTUTIL.create_df_and_hierarchical_df)

def test_align():
    """
    Test align(df1, df2, combine_func)
    """
    def create_align_test_1(module):
        np.random.seed(100)
        x = np.random.randint(100, size=(500,100))
        y = np.random.randint(100, size=(500,50))
        df1 = module.DataFrame(x, columns=np.random.shuffle(list(range(x.shape[1]))))
        df2 = module.DataFrame(y, columns=np.random.shuffle(list(range(y.shape[1]))))
        return (df1, df2)

    def create_align_test_2(module):
        np.random.seed(100)
        x = np.random.randint(100, size=(500,100))
        y = np.random.randint(100, size=(100))
        df1 = module.DataFrame(x)
        df2 = module.Series(y)
        return (df1, df2)

    def create_align_test_3(module):
        np.random.seed(100)
        x = np.random.randint(100, size=(500,50))
        y = np.random.randint(100, size=(400,50))
        df1 = module.DataFrame(x, columns=np.random.shuffle(list(range(x.shape[1]))))
        df2 = module.DataFrame(y, columns=np.random.shuffle(list(range(y.shape[1]))))
        return (df1, df2)

    def test_align_fn_1(dfs):
        df1 = dfs[0]
        df2 = dfs[1]
        df1, df2 = df1.align(df2, axis=1)
        return (df1, df2)

    def test_align_fn_2(dfs):
        df1 = dfs[0]
        df2 = dfs[1]
        df1, df2 = df1.align(df2, axis=1, join='inner')
        return (df1, df2)

    def test_align_fn_3(dfs):
        df1 = dfs[0]
        df2 = dfs[1]
        df1, df2 = df1.align(df2,
                             axis=0,
                             join='left',
                             copy=False,
                             fill_value='test',
                             method='bfill',
                             limit=1,
                             broadcast_axis=0)
        return (df1, df2)

    default_compare_fn = TESTUTIL.default_compare_fn
    TESTUTIL.default_compare_fn = TESTUTIL.run_compare_multiple_df
    TESTUTIL.compare(test_align_fn_1, create_fn=create_align_test_1)
    TESTUTIL.compare(test_align_fn_1, create_fn=create_align_test_2)
    TESTUTIL.compare(test_align_fn_2, create_fn=create_align_test_3)
    TESTUTIL.compare(test_align_fn_3, create_fn=create_align_test_3)
    TESTUTIL.default_compare_fn = default_compare_fn

def test_combine():
    """
    Test combine(df1, df2, combine_func)
    """
    def create_combine_test_df1_more_cols(module):
        np.random.seed(100)
        x = np.random.randint(100, size=(500,100))
        y = np.random.randint(100, size=(500,50))
        df1 = module.DataFrame(x, columns=np.random.shuffle(list(range(x.shape[1]))))
        df2 = module.DataFrame(y, columns=np.random.shuffle(list(range(y.shape[1]))))
        return (df1, df2)

    def create_combine_test_df2_more_cols(module):
        np.random.seed(100)
        x = np.random.randint(100, size=(500,50))
        y = np.random.randint(100, size=(500,100))
        df1 = module.DataFrame(x, columns=np.random.shuffle(list(range(x.shape[1]))))
        df2 = module.DataFrame(y, columns=np.random.shuffle(list(range(y.shape[1]))))
        return (df1, df2)

    def create_combine_test_equal_cols(module):
        np.random.seed(100)
        x = np.random.randint(100, size=(500,75))
        y = np.random.randint(100, size=(500,75))
        df1 = module.DataFrame(x, columns=np.random.shuffle(list(range(x.shape[1]))))
        df2 = module.DataFrame(y, columns=np.random.shuffle(list(range(y.shape[1]))))
        return (df1, df2)

    def create_combine_test_nonintersecting_nan(module):
        df1 = module.DataFrame({'J': [-3, np.nan], 'K': [2, -1]})
        df2 = module.DataFrame({'K': [np.nan, -5], 'L': [8, np.nan]})
        return (df1, df2)

    def create_combine_test_typecast(module):
        df1 = module.DataFrame({'J': ['W', 'X'], 'K': ['Y', 'Z']})
        df2 = module.DataFrame({'K': [2, -5], 'L': [8, -4]})
        return (df1, df2)

    def test_combine_fn(dfs):
        df1 = dfs[0]
        df2 = dfs[1]
        take_smaller = lambda s1, s2: s1 if s1.sum() is s2.sum() else s2
        df = df1.combine(df2, take_smaller)
        return df

    def test_combine_fn_fill_overwrite(dfs):
        df1 = dfs[0]
        df2 = dfs[1]
        take_smaller = lambda s1, s2: s1 if s1.sum() < s2.sum() else s2
        df = df1.combine(df2, take_smaller, fill_value=6, overwrite=False)
        return df

    TESTUTIL.compare(test_combine_fn, create_fn=create_combine_test_df1_more_cols)
    TESTUTIL.compare(test_combine_fn, create_fn=create_combine_test_df2_more_cols)
    TESTUTIL.compare(test_combine_fn, create_fn=create_combine_test_equal_cols)
    TESTUTIL.compare(test_combine_fn, create_fn=create_combine_test_typecast)
    TESTUTIL.compare(test_combine_fn_fill_overwrite, create_fn=create_combine_test_nonintersecting_nan)

def test_cumsum():
    """
    Test cumsum
    """
    def test_cumsum(df):
        df = df.cumsum(axis=0)
        return df
    TESTUTIL.compare(test_cumsum)

def test_cummin():
    """
    Test cummin
    """
    def test_cummin(df):
        df = df.cummin(axis=0)
        return df
    TESTUTIL.compare(test_cummin)

def test_cummax():
    """
    Test cummax
    """
    def test_cummax(df):
        df = df.cummax(axis=0)
        return df
    TESTUTIL.compare(test_cummax)

def test_cumprod():
    """
    Test cumprod
    """
    def test_cumprod(df):
        df = df.cumprod(axis=0)
        return df
    TESTUTIL.compare(test_cumprod)

def test_agg():
    """
    Test cummax
    """
    def test_agg(df):
        df = df.agg(['sum', 'min'])
        return df
    TESTUTIL.compare(test_agg)

def test_groupby():

    def test_gb_only(df):
        return df.groupby(by=by_keys)

    def test_gb_count(df):
        return df.groupby(by=by_keys).count()

    def test_gb_size(df):
        return df.groupby(by=by_keys).size()

    def test_gb_min(df):
        return df.groupby(by=by_keys).min()

    def test_gb_max(df):
        return df.groupby(by=by_keys).max()

    def test_gb_sum(df):
        return df.groupby(by=by_keys).sum()

    def test_gb_prod(df):
        return df.groupby(by=by_keys).prod()

    def test_gb_mean(df):
        return df.groupby(by=by_keys).mean()

    def test_gb_cumsum(df):
        return df.groupby(by=by_keys).cumsum()

    def test_gb_median(df):
        return df.groupby(by=by_keys).median()

    def test_gb_size_2(df):
        return df.groupby(by=by_keys, as_index=False).size()

    def test_gb_count_2(df):
        return df.groupby(by=by_keys, as_index=False).count()

    def test_gb_min_2(df):
        return df.groupby(by=by_keys, as_index=False).min()

    def test_gb_sum_2(df):
        return df.groupby(by=by_keys, as_index=False).sum()

    def test_gb_prod_2(df):
        return df.groupby(by=by_keys, as_index=False).prod()

    def test_gb_mean_2(df):
        return df.groupby(by=by_keys, as_index=False).mean()

    def test_gb_cumsum_2(df):
        x = df.groupby(by=by_keys, as_index=False).cumsum()
        return x

    def test_gb_median_2(df):
        x = df.groupby(by=by_keys, as_index=False).median()
        return x

    by_keys = 'A'
    ##error saying DataFrameGroupBy doesn' thave method to_numpy ## TESTUTIL.compare(test_gb_only)
    # TESTUTIL.compare(test_gb_count)
    TESTUTIL.compare(test_gb_size)
    TESTUTIL.compare(test_gb_min)
    TESTUTIL.compare(test_gb_max)
    TESTUTIL.compare(test_gb_sum)
    TESTUTIL.compare(test_gb_prod)
    TESTUTIL.compare(test_gb_mean)
    TESTUTIL.compare(test_gb_cumsum)
    TESTUTIL.compare(test_gb_median)
    TESTUTIL.compare(test_gb_count_2)
    TESTUTIL.compare(test_gb_min_2)
    TESTUTIL.compare(test_gb_sum_2)
    TESTUTIL.compare(test_gb_prod_2)
    by_keys = ['A']
    TESTUTIL.compare(test_gb_size_2)
    TESTUTIL.compare(test_gb_mean_2)
    TESTUTIL.compare(test_gb_cumsum_2)
    TESTUTIL.compare(test_gb_median_2)


def test_groupby_grouper():
    def test_gb_count(df):
        return df.groupby(by=by_keys).count()
    def test_gb_sum(df):
        return df.groupby(by=by_keys).sum()
    by_keys = pandas.Grouper(key='A')
    TESTUTIL.compare(test_gb_count)
    TESTUTIL.compare(test_gb_sum)

def test_groupby_multicol():
    def groupby_multicol_sum(df):
        return df.groupby([0, 1]).sum()
    def groupby_multicol_count(df):
        return df.groupby([1, 0]).count()
    TESTUTIL.compare(groupby_multicol_sum, create_fn=TESTUTIL.create_df_gb_frame)
    TESTUTIL.compare(groupby_multicol_count, create_fn=TESTUTIL.create_df_gb_frame)

def test_groupby_getitem():
    def groupby_getitem_series(df):
        return df.groupby([0, 1])[2].count()
    def groupby_getitem_multicol(df):
        return df.groupby([0, 1])[[2, 3]].count()
    TESTUTIL.compare(groupby_getitem_series, create_fn=TESTUTIL.create_df_gb_frame)
    TESTUTIL.compare(groupby_getitem_multicol, create_fn=TESTUTIL.create_df_gb_frame)


def test_merge():

    def test_merge_left(df):
        left, right = df
        return left.merge(right, how="left", left_on="lkey", right_on="rkey")
    def test_merge_inner(df):
        left, right = df
        return left.merge(right, how="inner", left_on="lkey", right_on="rkey")
    def test_merge_right(df):
        left, right = df
        return left.merge(right, how="right", left_on="lkey", right_on="rkey")
    def test_merge_outer(df):
        left, right = df
        return left.merge(right, how="outer", left_on="lkey", right_on="rkey")
    def test_merge_issue1():
        data1 = {'key1': ['a', 'b', 'c', 'd'], 'key2': ['e', 'f', 'g', 'h'], 'key3': ['i', 'j', 'k', 'l']}
        data2 = {'key1': ['a', 'B', 'c', 'd'], 'key2': ['e', 'f', 'g', 'H'], 'key3': ['i', 'j', 'K', 'L']}
        index1 = ['k', 'l', 'm', 'n']
        index2 = ['p', 'q', 'u', 'v']
        df1 = pd.DataFrame(data1, index=index1)
        df2 = pd.DataFrame(data2, index=index2)
        mdf1 = ms_pd.DataFrame(data1, index=index1)
        mdf2 = ms_pd.DataFrame(data2, index=index2)
        assert df1.merge(df2, how='left').equals(mdf1.merge(mdf2, how='left').to_pandas())

    test_merge_issue1()
    TESTUTIL.compare(test_merge_left, create_fn=TESTUTIL.create_df_merge)
    TESTUTIL.compare(test_merge_inner, create_fn=TESTUTIL.create_df_merge)
    TESTUTIL.compare(test_merge_outer, create_fn=TESTUTIL.create_df_merge)

def test_apply(run_long=True):

    def test_numpy_universal(df):
        return df.apply(np.sqrt)
    def test_numpy_reduce_0(df):
        return df.apply(np.sum, axis=0)
    def test_numpy_reduce_1(df):
        return df.apply(np.sum, axis=1)
    def test_lambda_listlike(df):
        return df.apply(lambda x: [1, 2], axis=1)
    def test_result_type_expand(df):
        return df.apply(lambda x: [1, 2], axis=1, result_type="expand")
    def test_lambda_series_with_index(df):
        return df.apply(lambda x: pd.Series([1, 2], index=['foo', 'bar']), axis=1)
    def test_string_function(df):
        return df.apply("sum", axis=0)
    def test_list_function(df):
        return df.apply(["cumsum", np.sqrt], axis=0)
    def test_dict_function(df):
        return df.apply({'A': ["cumsum", np.sqrt],
                         'B': [np.sin, np.cos]}, axis=0)

    TESTUTIL.compare(test_numpy_universal, create_fn=TESTUTIL.create_df_range)
    TESTUTIL.compare(test_numpy_reduce_0, create_fn=TESTUTIL.create_df_range)
    if run_long:
        TESTUTIL.compare(test_numpy_reduce_1, create_fn=TESTUTIL.create_df_range)
        TESTUTIL.compare(test_lambda_listlike, create_fn=TESTUTIL.create_df_range)
        TESTUTIL.compare(test_result_type_expand, create_fn=TESTUTIL.create_df_range)
        TESTUTIL.compare(test_lambda_series_with_index, create_fn=TESTUTIL.create_df_range)
        ##for some reason dict_functionn fails with large table.. it works for functionaal test though
        TESTUTIL.compare(test_dict_function, create_fn=TESTUTIL.create_df_range)
        TESTUTIL.compare(test_list_function, create_fn=TESTUTIL.create_df_range)
    TESTUTIL.compare(test_string_function, create_fn=TESTUTIL.create_df_range)

def test_insert():

    def test_insert_int(df):
        df.insert(loc=2, column="inserted", value=256)
        return df
    def test_insert_list(df):
        row,col = df.shape
        df.insert(loc=2, column="inserted", value=range(row))
        #df.insert(loc=2, column="inserted", value=[1, 4, 2, 8, 5, 7])
        return df
    def test_insert_series(df):
        row,col = df.shape
        df.insert(loc=2, column="inserted", value=pandas.Series(range(row)))
        return df
    def test_insert_df(df):
        row,col = df.shape
        df.insert(loc=2, column="inserted", value=pandas.DataFrame(range(row)))
        return df
    
    def test_adding_pd_series(df):
        pd_series = pd.Series([i for i in range(10, 16)])
        df.insert(0, 'newcol', pd_series, True)
        return df

    def test_adding_ms_pd_series(df):
        ms_pd_series = ms_pd.Series([i for i in range(10, 16)])
        df.insert(0, 'newcol', ms_pd_series, True)
        return df

    def test_adding_squeezed_dataframe(df):
        ms_pd_dataframe = ms_pd.DataFrame({'col1': [i for i in range(50, 56)]})
        df.insert(0, 'newcol', ms_pd_dataframe, True)
        return df

    def test_repeated_adding_same_location(df):
        for _ in range(10):
            ms_pd_series = ms_pd.Series([i for i in range(10, 16)])
            df.insert(0, f"newcol_{_}", ms_pd_series, True)
        return df

    TESTUTIL.compare(test_insert_int, create_fn=TESTUTIL.create_df_range)
    TESTUTIL.compare(test_insert_list, create_fn=TESTUTIL.create_df_range)
    TESTUTIL.compare(test_insert_series, create_fn=TESTUTIL.create_df_range)
    ## Pandas result looks weird for this and documentation says value should be series, array or scalar)
    ##TESTUTIL.compare(test_insert_df, create_fn=TESTUTIL.create_df_range)

    TESTUTIL.compare(test_adding_pd_series, create_fn=TESTUTIL.create_df_small)
    TESTUTIL.compare(test_adding_ms_pd_series, create_fn=TESTUTIL.create_df_small)
    # TESTUTIL.compare(test_adding_squeezed_dataframe, create_fn=TESTUTIL.create_df_small)
    TESTUTIL.compare(test_repeated_adding_same_location, create_fn=TESTUTIL.create_df_small)

def test_rank():

    def test_rank(df):
        df.rank()
        return df

    TESTUTIL.compare(test_rank, create_fn=TESTUTIL.create_single_column_df)

def test_isin():

    def test_isin_list(df):
        df = df.isin([7,8,9])
        return df

    TESTUTIL.compare(test_isin_list, create_fn=TESTUTIL.create_df_range)

def test_reindex():

    new_index = ['Safari', 'Iceweasel', 'Comodo Dragon', 'IE10']

    def test_reindex_for_new_index(df):
        df = df.reindex(new_index)
        return df

    def test_reindex_for_fill_zero(df):
        df = df.reindex(new_index, fill_value=0)
        return df

    def test_reindex_for_fill_missing(df):
        df = df.reindex(new_index, fill_value='missing')
        return df

    def test_reindex_for_columns(df):
        df = df.reindex(columns=['http_status', 'user_agent'])
        return df

    def test_reindex_for_axis(df):
        df = df.reindex(['http_status', 'user_agent'], axis=1)
        return df

    TESTUTIL.compare(test_reindex_for_new_index, create_fn=TESTUTIL.create_df_reindex)
    TESTUTIL.compare(test_reindex_for_fill_zero, create_fn=TESTUTIL.create_df_reindex)
    TESTUTIL.compare(test_reindex_for_fill_missing, create_fn=TESTUTIL.create_df_reindex)
    TESTUTIL.compare(test_reindex_for_columns, create_fn=TESTUTIL.create_df_reindex)
    TESTUTIL.compare(test_reindex_for_axis, create_fn=TESTUTIL.create_df_reindex)

def test_select():

    def test_select_all_but_one(df):
        rows, cols = df.shape
        arr = np.array(np.ones(rows, dtype=bool))
        arr[0] = False
        df = df[pandas.Series(arr)]
        return df

    def test_select_numpy(df):
        rows, cols = df.shape
        arr = np.array(np.ones(rows, dtype=bool))
        arr[0] = False
        df = df[arr]
        return df

    ##fails in modin
    ##TESTUTIL.compare(test_select_all_but_one)
    TESTUTIL.compare(test_select_numpy)

def test_set_index():

    def test_set_index_from_columns(df):
        df = df.set_index('month')
        return df

    def test_set_index_all_columns(df):
        df = df.set_index(['month', 'year', 'sale'])
        return df

    def test_set_index_inplace(df):
        df.set_index('month', inplace=True)

    def test_set_index_from_unsorted_columns(df):
        df = df.set_index(['year', 'month'])
        return df

    TESTUTIL.compare(test_set_index_from_columns, create_fn=TESTUTIL.create_df_setindex)
    TESTUTIL.compare(test_set_index_all_columns, create_fn=TESTUTIL.create_df_setindex)
    TESTUTIL.compare(test_set_index_inplace, create_fn=TESTUTIL.create_df_setindex)
    TESTUTIL.compare(test_set_index_from_unsorted_columns, create_fn=TESTUTIL.create_df_setindex)
   
def test_sort_values():

    def test_sort_values_default(df):
        df = df.sort_values(by=['A', 'B', 'C'])
        return df

    def test_sort_values_axis(df):
        df = df.sort_values(by=['A', 'B', 'C'], axis=0)
        return df

    def test_sort_values_descending(df):
        df = df.sort_values(by=['A', 'B', 'C'], ascending=False)
        return df

    def test_sort_values_inplace(df):
        df = df.sort_values(by=['A', 'B', 'C'], inplace=True)
        return df

    def test_sort_values_mergesort(df):
        df = df.sort_values(by=['A', 'B', 'C'], kind='mergesort')
        return df

    def test_sort_values_heapsort(df):
        df = df.sort_values(by=['A', 'B', 'C'], kind='heapsort')
        return df

    def test_sort_values_stable(df):
        df = df.sort_values(by=['A', 'B', 'C'], kind='stable')
        return df

    def test_sort_values_na_position(df):
        df = df.sort_values(by=['A', 'B', 'C'], na_position='first')
        return df

    def test_sort_values_na_ignore_index(df):
        df = df.sort_values(by=['A', 'B', 'C'], ignore_index=True)
        return df

    TESTUTIL.compare(test_sort_values_default, create_fn=TESTUTIL.create_df_range)
    TESTUTIL.compare(test_sort_values_axis, create_fn=TESTUTIL.create_df_range)
    TESTUTIL.compare(test_sort_values_descending, create_fn=TESTUTIL.create_df_range)
    TESTUTIL.compare(test_sort_values_inplace, create_fn=TESTUTIL.create_df_range)
    TESTUTIL.compare(test_sort_values_mergesort, create_fn=TESTUTIL.create_df_range)
    TESTUTIL.compare(test_sort_values_heapsort, create_fn=TESTUTIL.create_df_range)
    TESTUTIL.compare(test_sort_values_stable, create_fn=TESTUTIL.create_df_range)
    TESTUTIL.compare(test_sort_values_na_position, create_fn=TESTUTIL.create_df_range)
    TESTUTIL.compare(test_sort_values_na_ignore_index, create_fn=TESTUTIL.create_df_range)

def test_drop_duplicates():

    def test_drop_duplicates_all(df):
        df = df.drop_duplicates()
        return df

    def test_drop_duplicates_one_column_A(df):
        df = df.drop_duplicates(subset=['A'])
        return df

    def test_drop_duplicates_one_column_B(df):
        df = df.drop_duplicates(subset=['B'])
        return df

    def test_drop_duplicates_with_ignore_index(df):
        """See https://e.gitee.com/mind_spore/projects/67813/issues/list?issue=I4RDWF"""
        df = df.drop_duplicates(keep=False, ignore_index=True)
        return df

    def test_drop_duplicates_in_place(df):
        """See https://e.gitee.com/mind_spore/projects/67813/issues/list?issue=I4RDWF"""
        df.drop_duplicates(inplace=True)
        return df

    TESTUTIL.compare(test_drop_duplicates_all, create_fn=TESTUTIL.create_df_duplicates)
    TESTUTIL.compare(test_drop_duplicates_one_column_A, create_fn=TESTUTIL.create_df_duplicates)
    TESTUTIL.compare(test_drop_duplicates_one_column_B, create_fn=TESTUTIL.create_df_duplicates)
    TESTUTIL.compare(test_drop_duplicates_with_ignore_index, create_fn=TESTUTIL.create_df_duplicates)
    TESTUTIL.compare(test_drop_duplicates_in_place, create_fn=TESTUTIL.create_df_duplicates)

def test_squeeze():

    def test_squeeze(df):
        df = df.squeeze()
        return df

    def test_squeeze_rows(df):
        df = df.squeeze('rows')
        return df

    def test_squeeze_columns(df):
        df = df.squeeze('columns')
        return df

    TESTUTIL.compare(test_squeeze, create_fn=TESTUTIL.create_df_small)
    TESTUTIL.compare(test_squeeze_rows, create_fn=TESTUTIL.create_df_small)
    TESTUTIL.compare(test_squeeze_columns, create_fn=TESTUTIL.create_df_small)

    TESTUTIL.compare(test_squeeze, create_fn=TESTUTIL.create_single_column_df)
    TESTUTIL.compare(test_squeeze_rows, create_fn=TESTUTIL.create_single_column_df)
    TESTUTIL.compare(test_squeeze_columns, create_fn=TESTUTIL.create_single_column_df)

    TESTUTIL.compare(test_squeeze, create_fn=TESTUTIL.create_single_row_df)
    TESTUTIL.compare(test_squeeze_rows, create_fn=TESTUTIL.create_single_row_df)
    TESTUTIL.compare(test_squeeze_columns, create_fn=TESTUTIL.create_single_row_df)

    TESTUTIL.compare(test_squeeze, create_fn=TESTUTIL.create_series_range)
    TESTUTIL.compare(test_squeeze_rows, create_fn=TESTUTIL.create_series_range)

    TESTUTIL.compare(test_squeeze, create_fn=TESTUTIL.create_series_unique)
    TESTUTIL.compare(test_squeeze_rows, create_fn=TESTUTIL.create_series_unique)

def test_duplicated():

    def test_duplicated_all(df):
        df = df.duplicated()
        return df

    def test_duplicated_one_column_A(df):
        df = df.duplicated(subset=['A'])
        return df

    def test_duplicated_two_column_BC(df):
        df = df.duplicated(subset=['B', 'C'])
        return df

    TESTUTIL.compare(test_duplicated_all, create_fn=TESTUTIL.create_df_duplicates)
    TESTUTIL.compare(test_duplicated_one_column_A, create_fn=TESTUTIL.create_df_duplicates)
    TESTUTIL.compare(test_duplicated_two_column_BC, create_fn=TESTUTIL.create_df_duplicates)

def test_applymap():
    def test_func(df):
        df = df.applymap(lambda x: len(str(x)))
        return df

    def test_na_ignore(df):
        df = df.applymap(lambda x: len(str(x)), na_action='ignore')
        return df

    def test_square(df):
        df = df.applymap(lambda x: x**2)
        return df

    TESTUTIL.compare(test_func, create_fn=TESTUTIL.create_df_small)
    TESTUTIL.compare(test_na_ignore, create_fn=TESTUTIL.create_df_small)
    TESTUTIL.compare(test_square, create_fn=TESTUTIL.create_df_small)


def test_getitem():

    def test_getitem_by_name(df):
        output = df['A']
        return output

    def test_getitem_by_list(df):
        output = df[['A', 'B']]
        return output

    def test_getitem_by_array(df):
        output = df[np.array(['A', 'B'])]
        return output

    def test_getitem_by_index(df):
        output = df[pandas.Index(['A', 'B'])]
        return output

    def test_getitem_by_series(df):
        output = df[pandas.Series(['A', 'B'])]
        return output

    def test_getitem_by_dataframe(df):
        output = df[pandas.DataFrame(['A', 'B'])]
        return output

    def test_getitem_by_list_boolean(df):
        output = df[[True, False, True, False, True, False]]
        return output

    def test_getitem_by_np_boolean(df):
        output = df[np.array([True, False, True, False, True, False])]
        return output

    def test_getitem_by_series_boolean(df):
        output = df[pandas.Series([True, False, True, False, True, False])]
        return output

    def test_getitem_by_series_boolean_all_false(df):
        output = df[pandas.Series([True, False, True, False, True, False])]
        return output

    def test_getitem_by_slice(df):
        output = df[2:]
        return output

    TESTUTIL.compare(test_getitem_by_name, create_fn=TESTUTIL.create_df_small)
    TESTUTIL.compare(test_getitem_by_list, create_fn=TESTUTIL.create_df_small)
    TESTUTIL.compare(test_getitem_by_array, create_fn=TESTUTIL.create_df_small)
    TESTUTIL.compare(test_getitem_by_index, create_fn=TESTUTIL.create_df_small)
    TESTUTIL.compare(test_getitem_by_series, create_fn=TESTUTIL.create_df_small)
    TESTUTIL.compare(test_getitem_by_dataframe, create_fn=TESTUTIL.create_df_small)
    TESTUTIL.compare(test_getitem_by_list_boolean, create_fn=TESTUTIL.create_df_small)
    TESTUTIL.compare(test_getitem_by_np_boolean, create_fn=TESTUTIL.create_df_small)
    TESTUTIL.compare(test_getitem_by_series_boolean, create_fn=TESTUTIL.create_df_small)
    TESTUTIL.compare(test_getitem_by_series_boolean_all_false, create_fn=TESTUTIL.create_df_small)
    TESTUTIL.compare(test_getitem_by_slice, create_fn=TESTUTIL.create_df_small)


def test_getattr():
    """
    This test covers the usage of `df.<col>` to select a single column out of the input dataframe.
    This is equivalent to the projection operator in SQL.
    """
    def test_get_id(df):
        output = df.id
        return output

    def test_get_docid(df):
        output = df.docid
        return output

    def test_get_column_not_exist(df):
        try:
            output = df.x
        except AttributeError:
            return pd.DataFrame({'test': ['passed']})
        else:
            return pd.DataFrame({'test': ['failed']})

    def create_df(module):
        df = module.DataFrame({'id': [1, 2, 3, 4], 'docid': [101, 102, 110, 123]})
        return df

    TESTUTIL.compare(test_get_id, create_df)
    TESTUTIL.compare(test_get_docid, create_df)
    TESTUTIL.compare(test_get_column_not_exist, create_df)


def test_filter_with_series():
    def result(df):
        return df

    def df_filter(module):
        df = module.DataFrame({'id': [1, 2, 3, 4], 'docid': [101, 102, 110, 123]})
        s = module.Series([True, False, False, True])
        return df[s]

    TESTUTIL.compare(result, df_filter)


def test_series_ops():
    def create_input_series(module):
        s = module.Series([1, 2, 3, 5])
        return s

    def create_other_series(s):
        return [-2, 4, 3, 5]

    def create_other_series_2(s):
        if isinstance(s, pd.Series):
            return pd.Series([2, 2, 1, 6])
        elif isinstance(s, ms_pd.Series):
            return ms_pd.Series([2, 2, 1, 6])

    def test_series_eq(s):
        return s == 5

    def test_series_ne(s):
        return s != 4

    def test_series_gt(s):
        return s > 1

    def test_series_ge(s):
        return s >= 1

    def test_series_lt(s):
        return s < 9

    def test_series_le(s):
        return s <= 5

    def test_series_eq_array(s):
        other = create_other_series(s)
        return s == other

    def test_series_ne_array(s):
        other = create_other_series_2(s)
        return s != other

    def test_series_gt_array(s):
        other = create_other_series_2(s)
        return s > other

    def test_series_ge_array(s):
        other = create_other_series(s)
        return s >= other

    def test_series_lt_array(s):
        other = create_other_series(s)
        return s < other

    def test_series_le_array(s):
        other = create_other_series_2(s)
        return s <= other

    def test_series_apply(s):
        return s.apply(operator.sub, args=(3,))

    def test_series_filter(s):
        return s[[True, False, False, True]]

    def test_series_index(s):
        return s[1]

    def test_series_filter_with_series(module):
        s1 = module.Series([1, 2, 3, 5])
        s2 = module.Series([True, False, False, True])
        return s1[s2]

    def result(df):
        return df

    TESTUTIL.compare(test_series_eq, create_input_series)
    TESTUTIL.compare(test_series_ne, create_input_series)
    TESTUTIL.compare(test_series_gt, create_input_series)
    TESTUTIL.compare(test_series_ge, create_input_series)
    TESTUTIL.compare(test_series_lt, create_input_series)
    TESTUTIL.compare(test_series_le, create_input_series)
    TESTUTIL.compare(test_series_eq_array, create_input_series)
    TESTUTIL.compare(test_series_ne_array, create_input_series)
    TESTUTIL.compare(test_series_gt_array, create_input_series)
    TESTUTIL.compare(test_series_ge_array, create_input_series)
    TESTUTIL.compare(test_series_lt_array, create_input_series)
    TESTUTIL.compare(test_series_le_array, create_input_series)
    TESTUTIL.compare(test_series_apply, create_input_series)
    TESTUTIL.compare(test_series_filter, create_input_series)
    TESTUTIL.compare(test_series_index, create_input_series)
    TESTUTIL.compare(result, test_series_filter_with_series)

def test_series_to_frame():
    def create_input_series_without_name(module):
        s = module.Series(["a", "b", "c", "d"])
        return s

    def create_input_series_with_name(module):
        s = module.Series(["a", "b", "c", "d"], name="value")
        return s

    def test_to_frame_change_name(s):
        df = s.to_frame(name="note")
        return df

    def test_to_frame_default_name(s):
        df = s.to_frame()
        return df

    TESTUTIL.compare(test_to_frame_change_name, create_input_series_without_name)
    TESTUTIL.compare(test_to_frame_change_name, create_input_series_with_name)
    TESTUTIL.compare(test_to_frame_default_name, create_input_series_without_name)
    TESTUTIL.compare(test_to_frame_default_name, create_input_series_with_name)

def test_selection_projection():
    def create_input_dataframe(module):
        df = module.DataFrame({'id': [1, 4, 5, 9], 'docid': [100, 101, 112, 123]})
        return df

    def test_project_select_1(df):
        # Return a Series
        return df.docid[df.id > 1]

    def test_select_project_1(df):
        # Return a Series
        # mindspore.pandas does not support this OR predicate.
        return df[(df.id > 1) & (df.docid < 120)].docid

    def test_project_select_2(df):
        # Return a DataFrame
        return df[['docid']][df['id'] <= 6]

    def test_select_project_2(df):
        # Return a DataFrame
        # mindspore.pandas does not support this OR predicate.
        return df[(df.docid >= 110) | (df.id != 4)][['id']]

    def test_non_exist_columns_1(df):
        # pandas and mindspore.pandas return different error messages.
        return df['x'][df['id'] <= 6]

    def test_non_exist_columns_2(df):
        return df[['x']][df['id'] <= 6]

    def test_non_exist_columns_3(df):
        return df[['x', 'y']][df['id'] <= 6]

    TESTUTIL.compare(test_project_select_1, create_input_dataframe)
    # TESTUTIL.compare(test_select_project_1, create_input_dataframe)
    TESTUTIL.compare(test_project_select_2, create_input_dataframe)
    # TESTUTIL.compare(test_select_project_2, create_input_dataframe)
    # Negative cases
    # TESTUTIL.compare does not support comparing when a test case returns an error.
    # TESTUTIL.compare(test_non_exist_columns_1, create_input_dataframe)
    # TESTUTIL.compare(test_non_exist_columns_2, create_input_dataframe)
    # TESTUTIL.compare(test_non_exist_columns_3, create_input_dataframe)


def test_selection_on_join():
    def create_input_dataframe(module):
        df1 = module.DataFrame({
            'col11': [ 1,  2,  3,  4,  5,  6,  7,  8,  9, 10],
            'col12': [21, 22, 23, 24, 25, 26, 27, 28, 29, 30],
            'col13': [41, 42, 43, 44, 45, 46, 47, 48, 49, 50],
            'col14': [61, 62, 63, 64, 65, 66, 67, 68, 69, 70],
            'col15': [81, 82, 83, 84, 85, 86, 87, 88, 89, 90]
        })
        df2 = module.DataFrame({
            'col21': [ 2,  4,  6,  8, 10],
            'col22': [ 0, 23, 27, 25, 21],
            'col23': [42,  0, 43,  0, 50],
            'col24': [68, 64,  0,  0,  0],
            'col25': [ 0,  0,  0,  0, 89]
        })
        return (df1, df2)

    def test_project_inner_join(df):
        df1 = df[0]
        df2 = df[1]
        r1 = df1.merge(df2, how='inner', left_on='col11', right_on='col21')
        r2 = r1[r1.col12 >= 22][['col13', 'col22']]
        return r2

    def test_project_left_join_1(df):
        df1 = df[0]
        df2 = df[1]
        r1 = df1.merge(df2, how='left', left_on='col11', right_on='col21')
        r2 = r1[r1.col12 >= 22][['col13', 'col22']]
        return r2

    def test_project_left_join_2(df):
        # No rewrite in push_project_under_join
        # Future: convert left join to inner join then push down the pred under the inner join
        df1 = df[0]
        df2 = df[1]
        r1 = df1.merge(df2, how='left', left_on='col11', right_on='col21')
        r2 = r1[r1.col22 >= 22][['col13', 'col22']]
        return r2

    def test_project_right_join(df):
        df1 = df[0]
        df2 = df[1]
        r1 = df2.merge(df1, how='right', left_on='col21', right_on='col11')
        r2 = r1[r1.col12 >= 22][['col13', 'col22']]
        return r2

    def test_project_cross_join(df):
        df1 = df[0]
        df2 = df[1]
        r1 = df2.merge(df1, how='cross')
        r2 = r1[r1.col12 >= 22][['col13', 'col22']]
        return r2

    def test_project_full_outer_join(df):
        # No rewrite in push_project_under_join
        df1 = df[0]
        df2 = df[1]
        r1 = df1.merge(df2, how='outer', left_on='col11', right_on='col21')
        r2 = r1[r1.col12 >= 22][['col13', 'col22']]
        return r2

    TESTUTIL.compare(test_project_inner_join, create_input_dataframe, ignore_index=True)
    TESTUTIL.compare(test_project_left_join_1, create_input_dataframe, ignore_index=True)
    TESTUTIL.compare(test_project_left_join_2, create_input_dataframe, ignore_index=True)
    # TODO: Fix me. Temporarily disable the comparison of pandas and mindspore.pandas
    # The order of the output columns in mindspore.pandas mode does not align with the order of the input statement.
    TESTUTIL.compare(test_project_right_join, create_input_dataframe, ignore_index=True, compare_pd_ms=False)
    # Cross join and full outer join have not been implemented in mindspore.pandas
    # TESTUTIL.compare(test_project_cross_join, create_input_dataframe, ignore_index=True, compare_pd_ms=False)
    # TESTUTIL.compare(test_project_full_outer_join, create_input_dataframe, ignore_index=True, compare_pd_ms=False)


def test_selection_on_groupby():
    def create_input_dataframe(module):
        df1 = module.DataFrame({
            'col1': [ 3,  1,  4,  4,  1,  2,  3,  2,  1,  4],
            'col2': [21, 21, 22, 22, 22, 21, 30, 21, 21, 30],
            'col3': [41, 42, 43, 44, 45, 46, 47, 48, 49, 50],
            'col4': [61, 62, 63, 64, 65, 66, 67, 68, 69, 70],
            'col5': [10, 10, 10, 10, 10, 10, 11, 10, 10, 10]
        })
        return (df1)

    def test_select_on_sum(df):
        r1 = df.groupby(by='col1', as_index=False).sum()
        r2 = r1[r1.col1 < 4]
        return r2

    def test_select_on_count(df):
        r1 = df.groupby(by='col1', as_index=False).count()
        r2 = r1[r1.col1 > 1]['col3']
        return r2

    def test_select_on_size(df):
        r1 = df.groupby(by='col1', as_index=False).size()
        r2 = r1[r1.col1 != 3]
        return r2

    def test_select_on_min(df):
        r1 = df.groupby(by='col2', as_index=False).min()
        r2 = r1[r1.col2 == 30]
        return r2

    def test_select_on_max(df):
        r1 = df.groupby(by='col2', as_index=False).max()
        r2 = r1[r1.col2 >= 21][['col1', 'col3', 'col5']]
        return r2

    TESTUTIL.compare(test_select_on_sum, create_input_dataframe, ignore_index=True)
    TESTUTIL.compare(test_select_on_count, create_input_dataframe, ignore_index=True)
    TESTUTIL.compare(test_select_on_size, create_input_dataframe, ignore_index=True)
    TESTUTIL.compare(test_select_on_min, create_input_dataframe, ignore_index=True)
    TESTUTIL.compare(test_select_on_max, create_input_dataframe, ignore_index=True)


def test_transpose():
    def create_df_square_large(module):
        df = module.DataFrame(np.arange(0, 10000).reshape((100, 100)), columns=[f"col{i}" for i in range(1, 101)])
        return df

    def create_df_nonsquare_large(module):
        df = module.DataFrame(np.arange(0, 10000).reshape((500, 20)), columns=[f"col{i}" for i in range(1, 21)])
        return df

    def test_T(df):
        return df.T

    TESTUTIL.compare(test_T, create_fn=TESTUTIL.create_df_small)
    TESTUTIL.compare(test_T, create_fn=create_df_square_large)
    TESTUTIL.compare(test_T, create_fn=create_df_nonsquare_large)


def test_astype():
    def create_df_astype(module):
        df = module.DataFrame({'col1': [1, 2], 'col2': [3, 4]})
        return df
    def test_cast_to_float(df):
        return df.astype('float32')
    def test_cast_dict(df):
        return df.astype({'col1': 'float32'})
    def test_category(df):
        return df.astype('category')

    TESTUTIL.compare(test_cast_to_float, create_fn=create_df_astype)
    TESTUTIL.compare(test_cast_dict, create_fn=create_df_astype)
    TESTUTIL.compare(test_category, create_fn=create_df_astype)


def test_setitem():

    def test_setitem_column_wise_small(df):
        df['A'] = [0, 0, 0, 0, 0, 0]
        return df

    def test_setitem_column_wise_ndarray(df):
        df[0] = np.random.rand(100, 1)
        return df

    def test_setitem_column_wise_series(df):
        df[0] = pandas.Series(np.random.rand(100))
        return df

    def test_setitem_column_wise_series_ms(df):
        df[0] = ms_pd.Series(np.random.rand(100))
        return df


    def test_setitem_column_wise_dataframe(df):
        df[0] = pandas.DataFrame(np.random.rand(100, 1))
        return df
    
    def test_setitem_column_wise_dataframe_ms(df):
        df[0] = ms_pd.DataFrame(np.random.rand(100, 1))
        return df

    def test_setitem_new_column(df):
        df['new'] = np.random.rand(100, 1)
        return df

    def test_setitem_series(ser):
        ser[0] = 0
        return ser

    def test_setitem_element_wise(df):
        df[0][0] = 0
        return df

    def test_setitem_to_series(df):
        df["A"] = df["B"]
        return df

    def test_setitem_to_const(df):
        df["C"] = 1
        return df
    
    def test_setitem_to_const_new_column(df):
        df['new'] = 1
        return df

    TESTUTIL.compare(test_setitem_column_wise_small, create_fn=TESTUTIL.create_df_small)
    TESTUTIL.compare(test_setitem_column_wise_ndarray, create_fn=TESTUTIL.create_df_array)
    TESTUTIL.compare(test_setitem_column_wise_series, create_fn=TESTUTIL.create_df_array)
    TESTUTIL.compare(test_setitem_column_wise_series_ms, create_fn=TESTUTIL.create_df_array)
    TESTUTIL.compare(test_setitem_column_wise_dataframe, create_fn=TESTUTIL.create_df_array)
    TESTUTIL.compare(test_setitem_column_wise_dataframe_ms, create_fn=TESTUTIL.create_df_array)
    TESTUTIL.compare(test_setitem_new_column, create_fn=TESTUTIL.create_df_array)
    TESTUTIL.compare(test_setitem_series, create_fn=TESTUTIL.create_series_range)
    TESTUTIL.compare(test_setitem_series, create_fn=TESTUTIL.create_series_unique)
    TESTUTIL.compare(test_setitem_element_wise, create_fn=TESTUTIL.create_df_array)
    TESTUTIL.compare(test_setitem_to_series)
    TESTUTIL.compare(test_setitem_to_const)
    TESTUTIL.compare(test_setitem_to_const_new_column)


def test_copy():
    def test_copy_deep(df):
        df_copy = df.copy()
        df_copy[0][0] = 0
        return df

    def test_copy_shallow(df):
        df_copy = df.copy(False)
        df_copy[0][0] = 0
        return df

    def test_copy_series_deep(ser):
        ser_copy = ser.copy()
        ser_copy[0] = 0
        return ser

    def test_copy_series_shallow(ser):
        ser_copy = ser.copy(False)
        ser_copy[0] = 0
        return ser

    TESTUTIL.compare(test_copy_deep, create_fn=TESTUTIL.create_df_array)
    TESTUTIL.compare(test_copy_shallow, create_fn=TESTUTIL.create_df_array)
    TESTUTIL.compare(test_copy_series_deep, create_fn=TESTUTIL.create_series_range)
    TESTUTIL.compare(test_copy_series_shallow, create_fn=TESTUTIL.create_series_range)

def test_to_numpy():

    def test_to_numpy_default(input):
        return input.to_numpy()

    def test_to_numpy_dtype(input):
        return input.to_numpy(dtype=object)

    TESTUTIL.compare(test_to_numpy_default, create_fn=TESTUTIL.create_df_array)
    TESTUTIL.compare(test_to_numpy_dtype, create_fn=TESTUTIL.create_df_array)
    TESTUTIL.compare(test_to_numpy_default, create_fn=TESTUTIL.create_series_range)
    TESTUTIL.compare(test_to_numpy_dtype, create_fn=TESTUTIL.create_series_range)

def test_resample():

    def create_test_date_range(module):
        df = module.DataFrame({'price': [10, 11, 9, 13, 14, 18, 17, 19],
         'volume': [50, 60, 40, 100, 50, 100, 40, 50]})
        df['week_starting'] = module.date_range('01/01/2018', periods=8, freq='W')
        return df

    def create_test_series(module):
        index = module.date_range('1/1/2000', periods=9, freq='T')
        series = module.Series(range(9), index=index)
        return series

    def test_resample_df_sum(df):
        return df.resample('M', on='week_starting').sum()

    def test_resample_ser_sum(ser):
        return ser.resample('3T').sum()


    TESTUTIL.compare(test_resample_df_sum, create_fn=create_test_date_range)
    TESTUTIL.compare(test_resample_ser_sum, create_fn=create_test_series)


def test_dtype():
    def test_dtypes(df):
        return df.dtypes

    TESTUTIL.compare(test_dtypes)
    TESTUTIL.compare(test_dtypes, create_fn=TESTUTIL.create_df_range_float)


def test_where():
    def create_df_other_is_scalar():
        df = pandas.DataFrame(np.arange(100).reshape(10, 10), columns=list('ABCDEFGHIJ'))
        cond = df % 3 == 0
        other = np.nan
        return df, cond, other

    def create_df_other_is_df():
        df = pandas.DataFrame(np.arange(100).reshape(10, 10), columns=list('ABCDEFGHIJ'))
        cond = df % 3 == 0
        other = pandas.DataFrame(np.full((10, 10), -1), columns=list('ABCDEFGHIJ'))
        return df, cond, other

    def test_1():
        df, cond, other = create_df_other_is_scalar()
        mdf = ms_pd.DataFrame(df)
        mcond = ms_pd.DataFrame(cond)
        mw = mdf.where(mcond, other)
        pw = df.where(cond, other)
        assert pw.equals(mw.to_pandas())

    def test_2():
        df, cond, other = create_df_other_is_df()
        mdf = ms_pd.DataFrame(df)
        mcond = ms_pd.DataFrame(cond)
        mo = ms_pd.DataFrame(other)
        mw = mdf.where(mcond, mo)
        pw = df.where(cond, other)
        assert pw.equals(mw.to_pandas())

    test_1()
    test_2()


def test_mask():
    def create_df_other_is_scalar():
        df = pandas.DataFrame(np.arange(100).reshape(10, 10), columns=list('ABCDEFGHIJ'))
        cond = df % 3 == 0
        other = np.nan
        return df, cond, other

    def create_df_other_is_df():
        df = pandas.DataFrame(np.arange(100).reshape(10, 10), columns=list('ABCDEFGHIJ'))
        cond = df % 3 == 0
        other = pandas.DataFrame(np.full((10, 10), -1), columns=list('ABCDEFGHIJ'))
        return df, cond, other

    def test_1():
        df, cond, other = create_df_other_is_scalar()
        mdf = ms_pd.DataFrame(df)
        mcond = ms_pd.DataFrame(cond)
        mw = mdf.mask(mcond, other)
        pw = df.mask(cond, other)
        assert pw.equals(mw.to_pandas())

    def test_2():
        df, cond, other = create_df_other_is_df()
        mdf = ms_pd.DataFrame(df)
        mcond = ms_pd.DataFrame(cond)
        mo = ms_pd.DataFrame(other)
        mw = mdf.mask(mcond, mo)
        pw = df.mask(cond, other)
        assert pw.equals(mw.to_pandas())

    test_1()
    test_2()


def test_series_value_counts():
    def test_sort_is_false(ser):
        return ser.value_counts(sort=False)
    def test_default_param(ser):
        return ser.value_counts()
    def test_normalize(ser):
        return ser.value_counts(normalize=True)

    TESTUTIL.compare(test_sort_is_false, create_fn=TESTUTIL.create_series_dup)
    TESTUTIL.compare(test_default_param, create_fn=TESTUTIL.create_series_dup)
    TESTUTIL.compare(test_normalize, create_fn=TESTUTIL.create_series_dup)

def test_median():
    def test_median(df):
        return df.median()

    TESTUTIL.compare(test_median)

def test_todict():
    def test_todict(df):
        return df.to_dict()

    TESTUTIL.compare(test_todict, create_fn=TESTUTIL.create_series_range)

def test_tolist():
    def test_tolist(df):
        return df.to_list()

    TESTUTIL.compare(test_tolist, create_fn=TESTUTIL.create_series_range)

def test_replace():
    def test_replace_with_scalar(df):
        return df.replace(4, pandas.NaT)

    TESTUTIL.compare(test_replace_with_scalar, create_fn=TESTUTIL.create_df_small)

def test_iterrows():
    def create_df():
        pdf = pd.DataFrame([[2, 4, 6, 8],
                            [3, 6, 9, 12],
                            [4, 8, 12, 16],
                            [5, 10, 15, 20],
                            [6, 12, 18, 24]], columns=['A', 'B', 'C', 'D'])
        mdf = ms_pd.DataFrame(pdf)
        return pdf, mdf

    def test_iterrows_1():
        pdf, mdf = create_df()
        p_iterator = pdf.iterrows()
        m_iterator = mdf.iterrows()
        assert next(p_iterator)[1].equals(next(m_iterator)[1].to_pandas())

    test_iterrows_1()

def test_reset_index():
    def test_reset_index_default(df):
        return df.reset_index()

    def test_reset_index_drop_false(df):
        return df.reset_index(drop=True)

    TESTUTIL.compare(test_reset_index_default, create_fn=TESTUTIL.create_df_small)
    TESTUTIL.compare(test_reset_index_drop_false, create_fn=TESTUTIL.create_df_small)

def test_dataframe_comp_ops():
    def create_input_df(module):
        np.random.seed(100)
        return module.DataFrame(np.random.randint(10, size=(100,100)))

    def create_other_df():
        np.random.seed(200)
        return np.random.randint(10, size=(100,100))

    def create_other_df_2(df):
        np.random.seed(200)
        if isinstance(df, pd.DataFrame):
            return pd.DataFrame(np.random.randint(10, size=(100,100)))
        elif isinstance(df, ms_pd.DataFrame):
            return ms_pd.DataFrame(np.random.randint(10, size=(100,100)))

    def create_other_series():
        np.random.seed(200)
        return np.random.randint(10, size=(100,))

    def create_other_series_2(df):
        np.random.seed(200)
        if isinstance(df, pd.DataFrame):
            return pd.Series(np.random.randint(10, size=(100)))
        elif isinstance(df, ms_pd.DataFrame):
            return ms_pd.Series(np.random.randint(10, size=(100)))

    def test_df_eq(df):
        return df == 5

    def test_df_ne(df):
        return df != 4

    def test_df_gt(df):
        return df > 1

    def test_df_ge(df):
        return df >= 1

    def test_df_lt(df):
        return df < 9

    def test_df_le(df):
        return df <= 5

    def test_df_eq_array(df):
        other = create_other_df()
        return df == other

    def test_df_ne_array(df):
        other = create_other_df_2(df)
        return df != other

    def test_df_gt_array(df):
        other = create_other_series()
        return df > other

    def test_df_ge_array(df):
        other = create_other_df()
        return df >= other

    def test_df_lt_array(df):
        other = create_other_series_2(df)
        return df < other

    def test_df_le_array(df):
        other = create_other_df_2(df)
        return df <= other

    def test_df_equal(df):
        other = create_other_df()
        return df.equals(other)

    def test_df_equal_2(df):
        return df.equals(df)

    def test_df_equal_series(df):
        other = create_other_series()
        return df.equals(other)

    TESTUTIL.compare(test_df_eq, create_input_df)
    TESTUTIL.compare(test_df_ne, create_input_df)
    TESTUTIL.compare(test_df_gt, create_input_df)
    TESTUTIL.compare(test_df_ge, create_input_df)
    TESTUTIL.compare(test_df_lt, create_input_df)
    TESTUTIL.compare(test_df_le, create_input_df)
    TESTUTIL.compare(test_df_eq_array, create_input_df)
    TESTUTIL.compare(test_df_ne_array, create_input_df)
    TESTUTIL.compare(test_df_gt_array, create_input_df)
    TESTUTIL.compare(test_df_ge_array, create_input_df)
    TESTUTIL.compare(test_df_lt_array, create_input_df)
    TESTUTIL.compare(test_df_le_array, create_input_df)
    TESTUTIL.compare(test_df_equal, create_input_df)
    TESTUTIL.compare(test_df_equal_2, create_input_df)
    TESTUTIL.compare(test_df_equal_series, create_input_df)

def test_groupby_key():
    ''' Test the type support for the input parameter 'by' of groupby
    '''
    def create_input_dataframe(module):
        df = module.DataFrame({'Animal': ['Falcon', 'Falcon',
                              'Parrot', 'Parrot'],
                   'Color': ['black', 'white', 'black', 'white'],
                   'Height': [3, 2, 2, 3],
                   'Max Speed': [380., 370., 24., 26.]})
        return df

    def create_input_series(module):
        df = module.Series(['Color', 'Max Speed'])
        return df

    def test_list(df):
        return df.groupby([1, 2, 3, 4]).sum()

    def test_list_of_series(df):
        return df.groupby([df['Animal'], df['Color']]).sum()

    def test_list_of_labels(df):
        ''' This is syntactic sugar of test_list_of_series '''
        return df.groupby(['Animal', 'Color']).sum()

    def test_list_of_dict(df):
        return df.groupby([{0: 'Falcon', 1: 'Falcon', 2: 'Parrot', 3: 'Parrot'}, {0: 'black', 1: 'white', 2: 'black', 3: 'white'}]).sum()

    def test_series_mapping(df):
        return df.groupby(df['Animal']).sum()

    def test_dict_mapping(df):
        return df.groupby({0: 'Falcon', 1: 'Falcon', 2: 'Parrot', 3: 'Parrot'}).sum()

    def test_nparray_mapping(df):
        ''' nparray only support mapping, not support labels
        '''
        return df.groupby(np.array(['Falcon', 'Falcon', 'Falcon', 4])).sum()

    def test_udf(df):
        return df.groupby(lambda x: 'isFalcon' if x<3  else 'notFalcon').sum()

    def test_getitem_by_str_from_label_groupby(df):
        ''' test getitem by a str label of a datagrame.groupby created by a label
        '''
        return df.groupby('Animal')['Max Speed'].sum()

    def test_getitem_by_list_from_label_groupby(df):
        return df.groupby('Animal')[['Color', 'Max Speed']].all()

    def test_getitem_by_list_from_lstofindex_groupby(df):
        return df.groupby([1, 2, 3, 4])[['Color', 'Max Speed']].all()

    def test_getitem_by_str_from_lstoflabels_groupby(df):
        return df.groupby(['Animal', 'Height'])['Max Speed'].sum()

    def test_getitem_by_list_from_lstoflabels_groupby(df):
        return df.groupby(['Animal', 'Height'])[['Color', 'Max Speed']].all()

    def test_getitem_by_str_from_mapping_groupby(df):
        return df.groupby([df['Animal'], df['Height']])['Max Speed'].sum()

    def test_getitem_by_list_from_mapping_groupby(df):
        return df.groupby([df['Animal'], df['Height']])[['Color', 'Max Speed']].sum()

    def test_getitem_by_tuple(df):
        return df.groupby([df['Animal'], df['Height']])[('Color', 'Max Speed')].all()

    def test_getitem_by_pd_series(df):
        ser = pd.Series(['Color', 'Max Speed'])
        return df.groupby([df['Animal'], df['Height']])[ser].all()

    def test_getitem_by_mpd_series(df):
        ser = pd.Series(['Color', 'Max Speed']) if isinstance(df, pd.DataFrame) else ms_pd.Series(['Color', 'Max Speed'])
        return df.groupby([df['Animal'], df['Height']])[ser].all()

    def test_err_func(err_fn, err_type, create_fn):
        """ General test function for test the correct error output
        """
        df = create_fn(pd)
        with pytest.raises(err_type):
            err_fn(df)
        ms_df = create_fn(ms_pd)
        with pytest.raises(err_type):
            err_fn(ms_df)

    def test_err_groupby_getitem_by_df(df):
        df_key = pd.DataFrame(['Color', 'Max Speed'])
        df.groupby([df['Animal'], df['Height']])[df_key].all()

    def test_err_groupby_getitem_by_dict(df):
        dct = {0: 'Color', 1: 'Max Speed'}
        df.groupby([df['Animal'], df['Height']])[dct].all()

    def test_err_groupby_by_class(df):
        class A:
            def __init__(self):
                self.a = 0
        a = A()
        df.groupby(a)[['Color', 'Max Speed']].all()

    def test_err_groupby_by_lst_of_class(df):
        class A:
            def __init__(self):
                self.a = 0
        a = A()
        df.groupby([a])[['Color', 'Max Speed']].all()

    def test_err_groupby_by_empty_list(df):
        df.groupby([])[['Color', 'Max Speed']].all()

    def test_err_input_not_df_by_list(df):
        """ input_dataframe not mpd.DataFrame, by list
            df should put series here
        """
        df.groupby(['Animal', 'Color'])[['Color', 'Max Speed']].all()

    def test_err_input_not_df_by_ser(df):
        """ input_dataframe not mpd.DataFrame, by ser
            df should put series here
        """
        df.groupby({0: 'Falcon', 1: 'Falcon', 2: 'Parrot', 3: 'Parrot'})[['Color', 'Max Speed']].all()

    def test_err_mapping_with_unaligned_number_of_elements(df):
        df.groupby([3, 2])[['Color', 'Max Speed']].all()

    TESTUTIL.compare(test_list, create_input_dataframe)
    TESTUTIL.compare(test_list_of_labels, create_input_dataframe)
    TESTUTIL.compare(test_list_of_dict, create_input_dataframe)
    TESTUTIL.compare(test_list_of_series, create_input_dataframe)
    TESTUTIL.compare(test_series_mapping, create_input_dataframe)
    TESTUTIL.compare(test_dict_mapping, create_input_dataframe)
    TESTUTIL.compare(test_nparray_mapping, create_input_dataframe)
    # !Note: UDF does not support yet
    # TESTUTIL.compare(test_udf, create_input_dataframe)
    TESTUTIL.compare(test_getitem_by_str_from_label_groupby, create_input_dataframe)
    TESTUTIL.compare(test_getitem_by_list_from_label_groupby, create_input_dataframe)
    TESTUTIL.compare(test_getitem_by_list_from_lstofindex_groupby, create_input_dataframe)
    TESTUTIL.compare(test_getitem_by_str_from_lstoflabels_groupby, create_input_dataframe)
    TESTUTIL.compare(test_getitem_by_list_from_lstoflabels_groupby, create_input_dataframe)
    TESTUTIL.compare(test_getitem_by_str_from_mapping_groupby, create_input_dataframe)
    TESTUTIL.compare(test_getitem_by_list_from_mapping_groupby, create_input_dataframe)
    TESTUTIL.compare(test_getitem_by_tuple, create_input_dataframe)
    TESTUTIL.compare(test_getitem_by_pd_series, create_input_dataframe)
    TESTUTIL.compare(test_getitem_by_mpd_series, create_input_dataframe)
    test_err_func(test_err_groupby_getitem_by_df, TypeError, create_input_dataframe)
    test_err_func(test_err_groupby_getitem_by_dict, TypeError, create_input_dataframe)
    test_err_func(test_err_groupby_by_class, TypeError, create_input_dataframe)
    test_err_func(test_err_groupby_by_lst_of_class, TypeError, create_input_dataframe)
    test_err_func(test_err_groupby_by_empty_list, ValueError, create_input_dataframe)
    test_err_func(test_err_input_not_df_by_list, AttributeError, create_input_series)
    test_err_func(test_err_input_not_df_by_ser, AttributeError, create_input_series)
    test_err_func(test_err_mapping_with_unaligned_number_of_elements, KeyError, create_input_dataframe)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--use_csv", default=False, type=bool)
    #parser.add_argument("--use_csv", default=True, type=bool)
    parser.add_argument("--performance", default=False, type=bool)
    parser.add_argument("--rows", default=-1, type=int)
    parser.add_argument("--partitions", default=-1, type=int)
    parser.add_argument("--by_keys", type=str)
    parser.add_argument("--materialize", default=False, type=bool)
    parser.add_argument("--partition_row_size", default=16, type=int)
    parser.add_argument("--partition_column_size", default=16, type=int)

    args = parser.parse_args()

    if args.use_csv:
        print("when runing manual read from csv by default.  in pytest this is false")
        TESTUTIL.set_use_csv()
    if args.performance == True:
        print("Running in performance mode with larger table and from csv")
        TESTUTIL.set_perf_mode(args.materialize, args.partition_row_size, args.partition_column_size)
        #TESTUTIL.set_use_csv()
        if args.rows == -1:
            TESTUTIL.set_size(rows=10000000, cols=50, unique=5000)

    if args.rows != -1:
        TESTUTIL.set_size(rows=args.rows, cols=50, unique=5000)
    if args.partitions != -1:
        ms_pd.config.partition_shape = (args.partitions, args.partitions)

    test_properties()
    test_mean()
    test_fillna()
    test_append()
    test_concat()
    test_isna()
    test_std()
    test_rename()
    test_dropna()
    test_groupby()
    test_merge()
    test_cumsum()
    test_any()
    test_all()
    test_min()
    test_max()
    test_sum()
    if args.performance == True:
       test_apply(run_long=False)
    else:
       test_apply(run_long=True)
    test_insert()
    #multicol is too slow to run on large dataset
    if args.performance != True:
       test_groupby_grouper()
       test_groupby_multicol()
       test_groupby_getitem()
    test_reindex()
    test_select()
    test_set_index()
    test_drop_duplicates()
    test_squeeze()
    test_duplicated()
    test_applymap()
    test_getitem()
    test_getattr()
    test_filter_with_series()
    test_series_ops()
    test_selection_projection()
    test_transpose()
    test_astype()
    test_setitem()
    test_align()
    test_combine()
    test_copy()
    test_dtype()
    test_resample()
    test_where()
    test_mask()
    test_series_value_counts()
    test_series_max()
    test_series_min()
    test_median()
    test_todict()
    test_tolist()
    test_replace()
    test_reset_index()
    test_iterrows()
    test_math_operations()
    test_dataframe_comp_ops()
    test_groupby_key()
