# Copyright 2021 Huawei Technologies Co., Ltd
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

def test_groupby_default_to_pandas_boolean_ops():
    def create_groupby_default_to_pandas_test_frame_boolean(module):
        pandas_df = pd.DataFrame({'A': ['a', 'b', 'c', 'a', 'b', 'c'],
                                  'B': [1, 1, 0, 1, 0, 0]})
        if module == ms_pd:
            partition = ms_pd.backend.eager.partition.Partition(pandas_df, (0, 0),
                                                                num_rows=len(pandas_df),
                                                                num_cols=len(pandas_df.columns))
            output_frame = ms_pd.backend.eager.eager_frame.EagerFrame(np.array([[partition]]))
            return ms_pd.DataFrame(backend_frame=output_frame)
        elif module == pd:
            return pandas_df

    def groupby_all(df):
        return df.groupby(by='A').all()

    def groupby_any(df):
        return df.groupby(by='B').any()

    TESTUTIL.compare(groupby_all, create_fn=create_groupby_default_to_pandas_test_frame_boolean)
    TESTUTIL.compare(groupby_any, create_fn=create_groupby_default_to_pandas_test_frame_boolean)

def test_groupby_default_to_pandas_nunique_op():
    def create_groupby_default_to_pandas_test_frame_nunique(module):
        pandas_df = pd.DataFrame({'id': ['spam', 'egg', 'egg', 'spam',
                                         'ham', 'ham'],
                                  'value1': [1, 5, 5, 2, 5, 5],
                                  'value2': list('abbaxy')})
        if module == ms_pd:
            partition = ms_pd.backend.eager.partition.Partition(pandas_df, (0, 0),
                                                                num_rows=len(pandas_df),
                                                                num_cols=len(pandas_df.columns))
            output_frame = ms_pd.backend.eager.eager_frame.EagerFrame(np.array([[partition]]))
            return ms_pd.DataFrame(backend_frame=output_frame)
        elif module == pd:
            return pandas_df

    def groupby_nunique(df):
        return df.groupby(by='id').nunique()

    TESTUTIL.compare(groupby_nunique, create_fn=create_groupby_default_to_pandas_test_frame_nunique)

def test_groupby_default_to_pandas_nan_ops():
    def create_groupby_default_to_pandas_test_frame_nan(module):
        pandas_df = pd.DataFrame({'A': ['a', 'a', 'a', 'a', 'a', 'a', 'b', 'b', 'b', 'b', 'b'],
                                  'B': [np.nan, np.nan, 1, np.nan, 2, np.nan, 3, np.nan, np.nan, np.nan, 4]})
        if module == ms_pd:
            partition = ms_pd.backend.eager.partition.Partition(pandas_df, (0, 0),
                                                                num_rows=len(pandas_df),
                                                                num_cols=len(pandas_df.columns))
            output_frame = ms_pd.backend.eager.eager_frame.EagerFrame(np.array([[partition]]))
            return ms_pd.DataFrame(backend_frame=output_frame)
        elif module == pd:
            return pandas_df

    def groupby_fillna(df):
        return df.groupby(by='A').fillna(value=0)

    def groupby_bfill(df):
        return df.groupby(by='A').bfill()

    def groupby_backfill(df):
        return df.groupby(by='A').backfill(limit=2)

    def groupby_ffill(df):
        return df.groupby(by='A').ffill()

    def groupby_pad(df):
        return df.groupby(by='A').pad(limit=1)

    TESTUTIL.compare(groupby_fillna, create_fn=create_groupby_default_to_pandas_test_frame_nan)
    TESTUTIL.compare(groupby_bfill, create_fn=create_groupby_default_to_pandas_test_frame_nan)
    TESTUTIL.compare(groupby_backfill, create_fn=create_groupby_default_to_pandas_test_frame_nan)
    TESTUTIL.compare(groupby_ffill, create_fn=create_groupby_default_to_pandas_test_frame_nan)
    TESTUTIL.compare(groupby_pad, create_fn=create_groupby_default_to_pandas_test_frame_nan)

def test_groupby_default_to_pandas_corrwith_filter_ops():
    def create_groupby_default_to_pandas_test_frame_two_dfs(module):
        pandas_df = pd.DataFrame({'A' : ['a', 'b', 'a', 'b', 'a', 'b'],
                                  'B' : [4, 8, 2, 6, 1, 3],
                                  'C' : [7.0, 5., 2., 2., 0., 9.]})
        pandas_df_2 = pd.DataFrame({'A' : ['a', 'b', 'a', 'b', 'a', 'b'],
                                    'B' : [5, 7, 3, 5, 2, 4],
                                    'C' : [3.6, 2.6, 7.5, 4.9, 8.8, 0.9]})
        if module == ms_pd:
            partition = ms_pd.backend.eager.partition.Partition(pandas_df, (0, 0),
                                                                num_rows=len(pandas_df),
                                                                num_cols=len(pandas_df.columns))
            output_frame = ms_pd.backend.eager.eager_frame.EagerFrame(np.array([[partition]]))
            partition_2 = ms_pd.backend.eager.partition.Partition(pandas_df_2, (0, 0),
                                                                  num_rows=len(pandas_df_2),
                                                                  num_cols=len(pandas_df_2.columns))
            output_frame_2 = ms_pd.backend.eager.eager_frame.EagerFrame(np.array([[partition_2]]))
            return (ms_pd.DataFrame(backend_frame=output_frame), ms_pd.DataFrame(backend_frame=output_frame_2))
        elif module == pd:
            return (pandas_df, pandas_df_2)

    def groupby_corrwith(dfs):
        return dfs[0].groupby(by='A').corrwith(other=dfs[1])

    def groupby_filter(dfs):
        return dfs[0].groupby(by='A').filter(func=lambda x: x['B'].mean() > 3.)

    TESTUTIL.compare(groupby_corrwith, create_fn=create_groupby_default_to_pandas_test_frame_two_dfs)
    TESTUTIL.compare(groupby_filter, create_fn=create_groupby_default_to_pandas_test_frame_two_dfs)

def skip_test_groupby_default_to_pandas_periodic_ops():
    def create_groupby_default_to_pandas_test_frame_periodic(module):
        idx = pd.date_range('1/1/2000', periods=4, freq='T')
        pandas_df = pd.DataFrame(data=4 * [range(2)],
                                 index=idx,
                                 columns=['a', 'b'])
        pandas_df.iloc[2, 0] = 5
        if module == ms_pd:
            partition = ms_pd.backend.eager.partition.Partition(pandas_df, (0, 0),
                                                                num_rows=len(pandas_df),
                                                                num_cols=len(pandas_df.columns))
            output_frame = ms_pd.backend.eager.eager_frame.EagerFrame(np.array([[partition]]))
            return ms_pd.DataFrame(backend_frame=output_frame)
        elif module == pd:
            return pandas_df

    def groupby_resample(df):
        return df.groupby(by='a').resample(rule='3T').sum()

    def groupby_shift(df):
        return df.groupby(by='a').shift(periods=1)

    def groupby_tshift(df):
        return df.groupby(by='a').tshift(periods=1, freq=None)

    def groupby_pct_change(df):
        return df.groupby(by='a').pct_change()

    TESTUTIL.compare(groupby_resample, create_fn=create_groupby_default_to_pandas_test_frame_periodic)
    TESTUTIL.compare(groupby_shift, create_fn=create_groupby_default_to_pandas_test_frame_periodic)
    TESTUTIL.compare(groupby_tshift, create_fn=create_groupby_default_to_pandas_test_frame_periodic)
    TESTUTIL.compare(groupby_pct_change, create_fn=create_groupby_default_to_pandas_test_frame_periodic)

def test_groupby_default_to_pandas_sample_op():
    def create_groupby_default_to_pandas_test_frame_sample(module):
        pandas_df = pd.DataFrame({"a": ["red"] * 2 + ["blue"] * 2 + ["black"] * 2, "b": range(6)})
        if module == ms_pd:
            partition = ms_pd.backend.eager.partition.Partition(pandas_df, (0, 0),
                                                                num_rows=len(pandas_df),
                                                                num_cols=len(pandas_df.columns))
            output_frame = ms_pd.backend.eager.eager_frame.EagerFrame(np.array([[partition]]))
            return ms_pd.DataFrame(backend_frame=output_frame)
        elif module == pd:
            return pandas_df

    def groupby_sample(df):
        return df.groupby(by="a").sample(n=1, random_state=1)

    TESTUTIL.compare(groupby_sample, create_fn=create_groupby_default_to_pandas_test_frame_sample)

def test_groupby_default_to_pandas_take_op():
    def create_groupby_default_to_pandas_test_frame_take(module):
        pandas_df = pd.DataFrame([('falcon', 'bird', 389.0),
                                  ('parrot', 'bird', 24.0),
                                  ('lion', 'mammal', 80.5),
                                  ('monkey', 'mammal', 25.0)],
                                 columns=['name', 'class', 'max_speed'],
                                 index=[0, 2, 3, 1])
        if module == ms_pd:
            partition = ms_pd.backend.eager.partition.Partition(pandas_df, (0, 0),
                                                                num_rows=len(pandas_df),
                                                                num_cols=len(pandas_df.columns))
            output_frame = ms_pd.backend.eager.eager_frame.EagerFrame(np.array([[partition]]))
            return ms_pd.DataFrame(backend_frame=output_frame)
        elif module == pd:
            return pandas_df

    def groupby_take(df):
        return df.groupby(by='name').take(indices=[0])

    TESTUTIL.compare(groupby_take, create_fn=create_groupby_default_to_pandas_test_frame_take)

#Mark function with skip as it cannot be run with pytest without a by_key and csv_file
def skip_test_groupby_default_to_pandas_ohlc_prod_diff_rank_cumprod_ops(by_key, csv_file):
    def create_groupby_default_to_pandas_test_frame_simple_csv(module):
        if module == ms_pd:
            return ms_pd.read_csv(csv_file)
        elif module == pd:
            return pd.read_csv(csv_file)

    def groupby_ohlc(df):
        return df.groupby(by=by_key).ohlc()

    def groupby_prod(df):
        return df.groupby(by=by_key).prod(numeric_only=False)

    def groupby_diff(df):
        return df.groupby(by=by_key).diff()

    def groupby_rank(df):
        return df.groupby(by=by_key).rank()

    def groupby_cumprod(df):
        return df.groupby(by=by_key).cumprod()

    TESTUTIL.compare(groupby_ohlc, create_fn=create_groupby_default_to_pandas_test_frame_simple_csv)
    TESTUTIL.compare(groupby_prod, create_fn=create_groupby_default_to_pandas_test_frame_simple_csv)
    TESTUTIL.compare(groupby_rank, create_fn=create_groupby_default_to_pandas_test_frame_simple_csv)
    TESTUTIL.compare(groupby_cumprod, create_fn=create_groupby_default_to_pandas_test_frame_simple_csv)
    ##Currently fails because nan cannot equal nan
    '''
    TESTUTIL.compare(groupby_diff, create_fn=create_groupby_default_to_pandas_test_frame_simple_csv)
    '''

#Mark function with skip as it cannot be run with pytest without a by_key and csv_file
def skip_test_groupby_default_to_pandas_major_ops(by_key, csv_file):
    def create_groupby_default_to_pandas_test_frame_csv(module):
        if module == ms_pd:
            return ms_pd.read_csv(csv_file)
        elif module == pd:
            return pd.read_csv(csv_file)
    
    def groupby_boxplot(df):
        return df.groupby(by=by_key).boxplot()

    def groupby_cumcount(df):
        return df.groupby(by=by_key).cumcount()

    def groupby_cummax(df):
        return df.groupby(by=by_key).cummax()

    def groupby_cummin(df):
        return df.groupby(by=by_key).cummin()

    def groupby_cumsum(df):
        return df.groupby(by=by_key).cumsum()

    def groupby_first(df):
        return df.groupby(by=by_key).first(numeric_only=False, min_count=50)

    def groupby_head(df):
        return df.groupby(by=by_key).head(n=5)

    def groupby_last(df):
        return df.groupby(by=by_key).last(numeric_only=False, min_count=50)

    def groupby_max(df):
        return df.groupby(by=by_key).max()

    def groupby_mean(df):
        return df.groupby(by=by_key).mean()

    def groupby_median(df):
        return df.groupby(by=by_key).median()

    def groupby_min(df):
        return df.groupby(by=by_key).min()

    def groupby_ngroup(df):
        return df.groupby(by=by_key).ngroup()

    def groupby_nth(df):
        return df.groupby(by=by_key).nth(n=[12, 6, 2, 11, 5, 10, 1, 8])

    def groupby_sem(df):
        return df.groupby(by=by_key).sem()

    def groupby_size(df):
        return df.groupby(by=by_key).size()

    def groupby_std(df):
        return df.groupby(by=by_key).std()

    def groupby_var(df):
        return df.groupby(by=by_key).var()

    def groupby_tail(df):
        return df.groupby(by=by_key).tail()

    def groupby_corr(df):
        return df.groupby(by=by_key).corr(method='pearson')

    def groupby_cov(df):
        return df.groupby(by=by_key).cov()

    def groupby_describe(df):
        return df.groupby(by=by_key).describe()

    def groupby_hist(df):
        return df.groupby(by=by_key).hist()

    def groupby_idxmax(df):
        return df.groupby(by=by_key).idxmax()

    def groupby_idxmin(df):
        return df.groupby(by=by_key).idxmin()

    def groupby_mad(df):
        return df.groupby(by=by_key).mad(axis=0)

    def groupby_plot(df):
        return df.groupby(by=by_key).plot()

    def groupby_quantile(df):
        return df.groupby(by=by_key).quantile(q=0.5, interpolation='linear')

    def groupby_skew(df):
        return df.groupby(by=by_key).skew(axis=0)

    TESTUTIL.compare(groupby_cumcount, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    TESTUTIL.compare(groupby_first, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    TESTUTIL.compare(groupby_last, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    TESTUTIL.compare(groupby_max, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    TESTUTIL.compare(groupby_mean, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    TESTUTIL.compare(groupby_median, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    TESTUTIL.compare(groupby_min, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    TESTUTIL.compare(groupby_ngroup, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    TESTUTIL.compare(groupby_sem, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    TESTUTIL.compare(groupby_size, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    TESTUTIL.compare(groupby_std, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    TESTUTIL.compare(groupby_var, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    TESTUTIL.compare(groupby_cov, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    TESTUTIL.compare(groupby_describe, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    TESTUTIL.compare(groupby_idxmax, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    TESTUTIL.compare(groupby_idxmin, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    TESTUTIL.compare(groupby_mad, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    TESTUTIL.compare(groupby_quantile, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    TESTUTIL.compare(groupby_skew, create_fn=create_groupby_default_to_pandas_test_frame_csv)

    ##Currently fails because nan cannot equal nan
    '''
    TESTUTIL.compare(groupby_cummax, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    TESTUTIL.compare(groupby_cummin, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    TESTUTIL.compare(groupby_cumsum, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    TESTUTIL.compare(groupby_head, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    TESTUTIL.compare(groupby_nth, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    TESTUTIL.compare(groupby_tail, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    TESTUTIL.compare(groupby_corr, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    '''

    ##Currently fails because the output is a plot and cannot be compared via numpy arrays
    '''
    TESTUTIL.compare(groupby_boxplot, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    TESTUTIL.compare(groupby_plot, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    TESTUTIL.compare(groupby_hist, create_fn=create_groupby_default_to_pandas_test_frame_csv)
    '''

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--performance", default=True, type=bool)
    parser.add_argument("--csv_file_list", nargs='+', action='append', default=None)
    parser.add_argument("--by_keys_list", nargs='+', action='append', default=None)
    args = parser.parse_args()
    if args.performance == True:
        TESTUTIL.set_perf_mode()

    TESTUTIL.set_groupby_mode()

    test_groupby_default_to_pandas_boolean_ops()
    test_groupby_default_to_pandas_nunique_op()
    test_groupby_default_to_pandas_corrwith_filter_ops()
    test_groupby_default_to_pandas_sample_op()
    test_groupby_default_to_pandas_take_op()
    if args.csv_file_list != None:
        print(args.by_keys_list)
        print(args.csv_file_list)
        skip_test_groupby_default_to_pandas_ohlc_prod_diff_rank_cumprod_ops(args.by_keys_list[0][0],
                                                                       args.csv_file_list[0][0])
        skip_test_groupby_default_to_pandas_major_ops(args.by_keys_list[1][0],
                                                 args.csv_file_list[1][0])
