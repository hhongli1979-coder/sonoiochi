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
import io


from util import TESTUTIL, TestUtil

## Always use csv mode for testcases

def test_read_csv_basic():
    ##Run all the build-in create modules
    def create_module(module):
        return module
    TESTUTIL.set_use_csv()
    TESTUTIL.compare(TESTUTIL.create_single_column_df, create_fn = create_module)
    TESTUTIL.compare(TESTUTIL.create_df_range, create_fn = create_module)
    TESTUTIL.compare(TESTUTIL.create_df_range_float, create_fn = create_module)
    TESTUTIL.unset_use_csv()

def test_read_csv_edgecases():
    def create_module(module):
        return module
    def read_csv_string(module):
        data = "a b c\n1 2 3"
        df = module.read_csv(io.StringIO(data))
        return df
    def read_csv_compress(module):
        df = module.read_csv("../../data/dataset/pandas/compress.csv.gz")
        return df
    def read_csv_empty(module):
        df = module.read_csv("../../data/dataset/pandas/empty.csv")
        return df
    def read_csv_invalid(module):
        df = module.read_csv("../../data/dataset/pandas/test_invalid.csv")
        return df
    def read_csv_type(module):
        df = module.read_csv("../../data/dataset/pandas/test_simple.csv", header=None)
        return df
    def read_csv_symbol(module):
        df = module.read_csv("../../data/dataset/pandas/test_symbol.csv")
        return df

    TESTUTIL.compare(read_csv_string, create_fn = create_module)
    TESTUTIL.compare(read_csv_compress, create_fn = create_module)
    TESTUTIL.compare(read_csv_empty, create_fn = create_module)
    TESTUTIL.compare(read_csv_invalid, create_fn = create_module)
    # This testcase needs more changes... currently there is a string on line1 so all dtypes will be string
    # When we split the file, we don't have this first row and the system assumes they are ints
    TESTUTIL.compare(read_csv_type, create_fn = create_module)
    TESTUTIL.compare(read_csv_symbol, create_fn = create_module)

def create_module_df(module):
    df = TESTUTIL.create_df_range_float(module)
    return (module, df)

def test_to_csv_compression():
    def to_csv_no_compression(df_mod):
        module, df = df_mod
        df.to_csv('to_csv.csv')
        df = module.read_csv('to_csv.csv')
        return df

    def to_csv_gzip(df_mod):
        module, df = df_mod
        df.to_csv('to_csv.gz', compression='gzip')
        df = module.read_csv('to_csv.gz')
        return df

    def to_csv_bz2(df_mod):
        module, df = df_mod
        df.to_csv('to_csv.bz2', compression='bz2')
        df = module.read_csv('to_csv.bz2')
        return df

    def to_csv_xz(df_mod):
        module, df = df_mod
        df.to_csv('to_csv.xz', compression='xz')
        df = module.read_csv('to_csv.xz')
        return df

    def to_csv_zip(df_mod):
        module, df = df_mod
        df.to_csv('to_csv.zip', compression='zip')
        df = module.read_csv('to_csv.zip')
        return df

    def to_csv_zip_archive_name(df_mod):
        module, df = df_mod
        df.to_csv('to_csv.zip', compression=dict(method='zip', archive_name='csv'))
        df = module.read_csv('to_csv.zip')
        return df

    TESTUTIL.compare(to_csv_no_compression, create_fn=create_module_df)
    TESTUTIL.compare(to_csv_gzip, create_fn=create_module_df)
    TESTUTIL.compare(to_csv_bz2, create_fn=create_module_df)
    TESTUTIL.compare(to_csv_xz, create_fn=create_module_df)
    TESTUTIL.compare(to_csv_zip, create_fn=create_module_df)
    TESTUTIL.compare(to_csv_zip_archive_name, create_fn=create_module_df)
    # Todo: remove files after compltes.  Also ensure they are unique in case tests run in parallel

def test_read_csv_index_col():
    def read_csv_index_col(df_mod):
        module, df = df_mod
        df.to_csv("tmp.csv")
        df = module.read_csv("tmp.csv", index_col='A')
        return df

    TESTUTIL.compare(read_csv_index_col, create_fn=create_module_df)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--performance", default=False, type=bool)
    parser.add_argument("--rows", default=-1, type=int)
    parser.add_argument("--partitions", default=-1, type=int)

    args = parser.parse_args()
    if args.performance == True:
        print("Running in performance mode with larger table")
        TESTUTIL.set_perf_mode()
        if args.rows == -1:
            TESTUTIL.set_size(rows=10000000, cols=50, unique=5000)

    if args.rows != -1:
        TESTUTIL.set_size(rows=args.rows, cols=50, unique=5000)
    if args.partitions != -1:
        ms_pd.config.partition_shape = (args.partitions, args.partitions)

    test_read_csv_edgecases()
    test_read_csv_basic()
    test_to_csv_compression()
    test_read_csv_index_col()
