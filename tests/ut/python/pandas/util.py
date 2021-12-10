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
import pytest
# import mindspore.dataset as ds
import mindspore.pandas as ms_pd
import pandas as pd


class TestUtil:
    def __init__(self):
        self.filename = "../data/dataset/testCSV/basic.csv"
        self.default_create_fn = self.create_df_readcsv
        self.default_compare_fn = self.run_compare

    ## This is main function the user should call to test their function
    def compare(self, function, create_fn=None, prep_fn=None):
        self.default_compare_fn(function, create_fn, prep_fn)

    ##high level options to set
    def set_perf_mode(self):
        self.default_compare_fn = self.run_all_compare_time

    def set_groupby_mode(self):
        self.default_compare_fn = self.run_all_compare_time_groupby

    def set_filename(self, filename):
        self.filename = filename

    def set_default_create_fn(self, create_fn):
        self.default_create_fn = create_fn

    ##built-in empty fn
    def noop(self, df):
        return df

    ##built-in create functions that can be used
    def create_df_readcsv(self, module):
        df = module.read_csv(self.filename)
        print("in create df readcsv", df)
        return df

    def create_df_readcsv_nan(self, module):
        df = module.read_csv("../data/dataset/testCSV/2.csv")
        print("in create df readcsv_nan", df)
        return df

    def create_df_array(self, module, rows=100000000, columns=100):
        min_val = 0
        max_val = 5000
        data = np.random.randint(min_val, max_val, size=(rows, columns))
        df = module.DataFrame(data)
        return df

    def create_df_merge(self, module, rows=96, seed=921):
        import random
        random.seed(seed)
        index = [f"row{i}" for i in range(50)] * 3
        lkey = random.sample(index, k=rows)
        rkey = random.sample(index, k=rows)
        pdf1 = pd.DataFrame({'lkey': lkey,
                             'value': range(rows)})
        pdf2 = pd.DataFrame({'rkey': rkey,
                             'value': range(rows)})
        df = (module.DataFrame(pdf1), module.DataFrame(pdf2))
        return df

    def create_df_small(self, module):
        df = module.DataFrame([[1, 2, 3, 4],
                               [2, 4, 6, 8],
                               [3, 6, 9, 12],
                               [4, 8, 12, 16],
                               [5, 10, 15, 20],
                               [6, 12, 18, 24]], columns=['A', 'B', 'C', 'D'])
        return df

    def create_single_column_df(self, module):
        df = module.DataFrame([1, 3, 5, 4])
        return df
    
    def create_df_gb_frame(self, module):
        np_data = np.array([[1, 2, 1, 2, 1, 2], [3, 3, 4, 4, 5, 5], [6, 3, 7, 8, 9, 10]])
        df = module.DataFrame(np_data)
        return df

    ##built in function and performance compare functions
    def run_compare(self, function, create_fn=None, prep_fn=None):
        if create_fn == None:
            create_fn = self.default_create_fn

        module = pd
        df = create_fn(module)
        if prep_fn != None:
            df = prep_fn(df)
        df = function(df)

        module = ms_pd
        df = create_fn(module)
        if prep_fn != None:
            df = prep_fn(df)
        df_ms = function(df)

        module = pd
        df = create_fn(module)
        if prep_fn != None:
            df = prep_fn(df)
        df = function(df)
        #print("df_ms -----",df_ms)
        #print("df pandas ---- ",df)
        #print(df.compare(df_ms.to_pandas()))
        assert df.equals(df_ms.to_pandas())

    def run_all_compare_time(self, function, create_fn=None, prep_fn=None):
        import time
        if create_fn == None:
            create_fn = self.default_create_fn
        module = ms_pd
        module_name = "mindspore.pandas"
        modules = [(pd, "original_pandas"), (ms_pd, "mindspore.pandas")]
        print("TESTING FN: ", function.__name__)
        print("create function is", create_fn.__name__)
        print("function_name, module, create_time, function_time, prep_time,total_time")
        have_orig_df = False
        for module, name in modules:
            t1 = time.time()
            df = create_fn(module)
            t2 = time.time()
            if prep_fn != None:
                df = prep_fn(df)
            t3 = time.time()
            df = function(df)
            t4 = time.time()
            create_time = t2 - t1
            prep_time = t3 - t2
            function_time = t4 - t3
            total_time = t4 - t1
            print("##",function.__name__, ",", name, ",", create_time, ",", function_time, ",", prep_time, ",", total_time)
            if have_orig_df:
                assert df_orig.equals(df.to_pandas())
            else:
                have_orig_df = True
                df_orig = df

    def run_all_compare_time_groupby(self, function, create_fn=None, prep_fn=None):
        import time
        if create_fn == None:
            create_fn = self.default_create_fn
        module = ms_pd
        module_name = "mindspore.pandas"
        modules = [(pd, "original_pandas"), (ms_pd, "mindspore.pandas")]
        print("TESTING FN: ", function.__name__)
        print("create function is", create_fn.__name__)
        print("function_name, module, create_time, function_time, prep_time,total_time")
        have_orig_df = False
        for module, name in modules:
            t1 = time.time()
            df = create_fn(module)
            t2 = time.time()
            if prep_fn != None:
                df = prep_fn(df)
            t3 = time.time()
            df = function(df)
            t4 = time.time()
            create_time = t2 - t1
            prep_time = t3 - t2
            function_time = t4 - t3
            total_time = t4 - t1
            print("##",function.__name__, ",", name, ",", create_time, ",", function_time, ",", prep_time, ",", total_time)
            if have_orig_df:
                df_np = df.to_numpy()
                df_orig_np = df_orig.to_numpy()
                if isinstance(df_orig, pd.Series):
                    df_np = np.squeeze(df_np)
                assert (np.all(df_np == df_orig_np))
            else:
                have_orig_df = True
                df_orig = df


TESTUTIL = TestUtil()
