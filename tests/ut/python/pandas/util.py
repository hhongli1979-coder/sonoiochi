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
import os
# import mindspore.dataset as ds
import mindspore.pandas as ms_pd
import pandas as pd
import string


class TestUtil:
    def __init__(self):
        self.filename = "../data/dataset/testCSV/basic.csv"
        self.default_create_fn = self.create_df_range
        self.default_compare_fn = self.run_compare
        self.rows = 100
        self.columns = 4
        self.unique = 5
        self.use_csv = False
        self.perf_materialize = False
        self.partition_row_size = 16
        self.partition_column_size = 16
        self.ray_init = False

    ## This is main function the user should call to test their function
    def compare(self, function, create_fn=None, prep_fn=None, ignore_index=False, compare_pd_ms=True):
        self.default_compare_fn(function, create_fn, prep_fn, ignore_index, compare_pd_ms)

    ##high level options to set
    def set_perf_mode(self, materialize=False, partition_row_size=16, partition_column_size=16):
        self.perf_materialize = materialize
        self.partition_row_size = partition_row_size
        self.partition_column_size = partition_column_size
        self.default_compare_fn = self.run_all_compare_time

    def set_use_csv(self):
        self.use_csv = True
        self.init_csv_cache()

    def unset_use_csv(self):
        self.use_csv = False

    def set_size(self, rows=None, cols=None, unique=None):
        if rows != None:
            self.rows = rows
        if cols != None:
            self.columns = cols
        if unique != None:
            self.unique = unique
        print("setting rows ", self.rows, " columns ", self.columns, " unique ", self.unique)
        self.init_csv_cache()

    def set_filename(self, filename):
        self.filename = filename

    def set_default_create_fn(self, create_fn):
        self.default_create_fn = create_fn

    def init_csv_cache(self):
        if self.use_csv:
            print("Creating temp csv files, this make take some time")
            module = pd
            self.create_df_range(module, create_cache=True)
            self.create_df_range_float(module, create_cache=True)
            self.create_single_column_df(module, create_cache=True)
            self.create_df_gb_frame(module, create_cache=True)
            print("Done creating temp csv files, this make take some time")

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

    def create_df_array(self, module):
        min_val = 0
        max_val = self.unique
        np.random.seed(100)
        data = np.random.randint(min_val, max_val, size=(self.rows, self.columns))
        df = module.DataFrame(data)
        return df

    def create_df_bool(self, module):
        np.random.seed(100)
        bools = np.random.randint(2, size=(self.rows, self.columns))
        bools[0] = np.zeros(self.columns)
        bools[-1] = np.ones(self.columns)
        df = module.DataFrame(bools.T)
        return df

    def create_df_bool_and_str(self, module):
        df = module.DataFrame({"A": ["A", "A", True, False],
                               "B": ["B", "B", "B", "B"],
                               "C": [True, "C", False, "C"],
                               "D": [True, True, True, True]})
        return df

    def create_df_int_and_str(self, module):
        df = module.DataFrame({"A": ["1", "2", 3, 4],
                               "B": ["1", "2", "3", "4"],
                               "C": [1, "2", 3, "4"],
                               "D": [1, 2, 3, 4]})
        return df

    def create_df_gaussian(self, module, mean=0, var=1):
        np.random.seed(100)
        guassian_sampling = mean + var * np.random.randn(self.rows, self.columns)
        df = module.DataFrame(guassian_sampling)
        return df

    def create_df_large_cols(self, module):
        np.random.seed(100)
        sampling = np.random.randint(1, 10, size=(4,100))
        df = module.DataFrame(sampling)
        return df

    def create_df_range(self, module, create_cache=False):
        name = "create_df_range.csv"
        if self.use_csv and not create_cache:
            df = module.read_csv(name)
        else:
            data = np.arange(self.rows*self.columns,0,-1).reshape(self.rows, self.columns)
            data = data * 3
            ##create duplicate row
            data[1] = data[3]
            columns = [ chr(i) for i in range(65,65+self.columns)]
            df = module.DataFrame(data, columns=columns)
            if create_cache:
                df.to_csv(name)
        return df

    def create_df_range_float(self, module, create_cache=False):
        name = "create_df_range_float.csv"
        if self.use_csv and not create_cache:
            df = module.read_csv(name)
        else:
            data = np.arange(self.rows*self.columns,0,-1, np.float64).reshape(self.rows, self.columns)
            data = data * 3
            ##create duplicate row and nan
            data[1] = data[3]
            data[4][1] = np.nan
            data[5][3] = np.nan
            columns = [ chr(i) for i in range(65,65+self.columns)]
            df = module.DataFrame(data, columns=columns)
            if create_cache:
                df.to_csv(name)
        return df

    def create_df_merge(self, module, rows=96, seed=921):
        '''
        import random
        random.seed(seed)
        index = [f"row{i}" for i in range(50)] * 3
        lkey = random.sample(index, k=rows)
        rkey = random.sample(index, k=rows)
        pdf1 = pd.DataFrame({'lkey': lkey,
                             'value': range(rows)})
        pdf2 = pd.DataFrame({'rkey': rkey,
                             'value': range(rows)})
        '''
        ##have keys in differen order in each table
        lkey = np.arange(0, self.rows, 1)
        rkey = np.arange(self.rows,0, -1)
        ##create a couple of duplicate keys to check functionality
        lkey[1] = lkey[5]
        rkey[1] = rkey[4]
        pdf1 = pd.DataFrame({'lkey': lkey,
                             'value': range(self.rows)})
        pdf2 = pd.DataFrame({'rkey': rkey,
                             'value': range(self.rows)})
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

    def create_hierarchical_df(self, module):
        index_names = pd.MultiIndex.from_tuples([('Level1', 'Lev1', 'L1'),
                                                 ('Level2', 'Lev2', 'L2'),
                                                 ('Level3', 'Lev3', 'L3'),
                                                 ('Level4', 'Lev4', 'L4'),
                                                 ('Level5', 'Lev5', 'L5'),
                                                 ('Level6', 'Lev6', 'L6'),
                                                 ('Level7', 'Lev7', 'L7'),
                                                 ('Level8', 'Lev8', 'L8'),
                                                 ('Level9', 'Lev9', 'L9')], names=['Full', 'Partial', 'ID'])
        data = {'Store': ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I'],
                'Sales': [12, 44, 29, 35, 18, 27, 36, np.nan, 48],
                'Num': [1, 2, 3, 4, 5, 6, 7, 8, 9]}
        df = module.DataFrame(data, columns=['Store', 'Sales', 'Num'], index=index_names)
        return df

    def create_single_column_df(self, module, create_cache=False):
        name = "single_column_df.csv"
        if self.use_csv and not create_cache:
            df = module.read_csv(name)
        else:
            data = np.arange(self.rows,0,-1)
            data = data * 3
            df = module.DataFrame(data)
            if create_cache:
                df.to_csv(name)
        return df

    def create_single_row_df(self, module, create_cache=False):
        name = "single_row_df.csv"
        if self.use_csv and not create_cache:
            df = module.read_csv(name)
        else:
            data = np.arange(self.rows, 0, -1)
            data = np.array([data*3]).T
            df = module.DataFrame(data)
            if create_cache:
                df.to_csv(name)
        return df

    def create_df_gb_frame(self, module, create_cache=False):
        ##column 0 has all unique values, column 1 has num_gb_rows unique values
        name = "gb_frame.csv"
        if self.use_csv and not create_cache:
            df = module.read_csv(name)
        else:
            data = np.arange(self.rows*self.columns,0,-1).reshape(self.rows, self.columns)
            data = data * 3
            num_gb_rows = 5
            for i in range(num_gb_rows):
                data[i::num_gb_rows,1] = 1000 + i
            #data = np.array([[1, 2, 1, 2, 1, 2], [3, 3, 4, 4, 5, 5], [6, 3, 7, 8, 9, 10]])
            df = module.DataFrame(data)
            if create_cache:
               df.to_csv(name)
        return df

    def create_df_reindex(self, module):
        index = ['Firefox', 'Chrome', 'Safari', 'IE10', 'Konqueror']
        df = module.DataFrame({'http_status': [200, 200, 404, 404, 301],
                               'response_time': [0.04, 0.02, 0.07, 0.08, 1.0]},
                               index=index)
        return df

    def create_df_setindex(self, module):
        df = module.DataFrame({'month': [1, 4, 7, 10],
                               'year': [2012, 2014, 2013, 2014],
                               'sale': [55, 40, 84, 31]})
        return df

    def create_df_duplicates(self, module):
        df = module.DataFrame({'A': [2, 2, 2, 3, 3],
                               'B': [2, 2, 3, 2, 2],
                               'C': [2, 2, 1, 3, 3],
                               'D': [1, 1, 1, 3, 3]})
        return df

    def create_df_duplicates_large(self, module):
        df = module.DataFrame({'A': [2, 2, 2, 3, 3]*100,
                               'B': [2, 2, 3, 2, 2]*100,
                               'C': [2, 2, 1, 3, 3]*100,
                               'D': [1, 1, 1, 3, 3]*100})
        return df
    def create_two_dfs(self, module):
        df1 = module.DataFrame({'A': [1, 2, 3, 4],
                                'B': [5, 6, 7, 8],
                                'C': [9, 10, 11, 12],
                                'D': [13, 14, 15, 16]})
        df2 = module.DataFrame({'A': [1, 2, 3, 4],
                                'B': [5, 6, 7, 8],
                                'C': [9, 10, 11, 12],
                                'D': [13, 14, 15, 16]})
        return df1, df2

    def create_two_dfs_with_different_shape(self,module):
        df1 = module.DataFrame({'A': [1, 2, 3, 4],
                                'B': [5, 6, 7, 8],
                                'C': [9, 10, 11, 12]})
        df2 = module.DataFrame({'A': [1, 2, 3],
                                'B': [4, 5, 6],
                                'C': [7, 8, 9],
                                'D': [10, 11, 12]})
        return df1, df2

    def create_two_dfs_with_different_index(self, module):
        df1 = module.DataFrame({'A': [1, 2, 3, 4],
                                'B': [5, 6, 7, 8],
                                'C': [9, 10, 11, 12],
                                'D': [13, 14, 15, 16]}, index=[0, 1, 2, 3])
        df2 = module.DataFrame({'E': [1, 2, 3, 4],
                                'F': [5, 6, 7, 8],
                                'G': [9, 10, 11, 12],
                                'H': [13, 14, 15, 16]}, index=[4, 5, 6, 7])
        return df1, df2

    def create_two_dfs_large(self, module):
        np.random.seed(100)
        df1 = module.DataFrame(np.random.randint(1000, size=(1000, 1000)))
        np.random.seed(200)
        df2 = module.DataFrame(np.random.randint(1000, size=(1000, 1000)))
        return df1, df2

    def create_df_and_series(self, module):
        df = module.DataFrame({'A': [1, 2, 3, 4],
                               'B': [5, 6, 7, 8]})
        series = module.Series([1, 2, 3, 4], name='A')
        return df, series

    def create_df_and_list(self, module):
        df = module.DataFrame({'A': [1, 2, 3, 4],
                               'B': [5, 6, 7, 8],
                               'C': [9, 10, 11, 12],
                               'D': [13, 14, 15, 16]})
        l = [1, 2, 3, 4]
        return df, l

    def create_df_and_scalar(self, module):
        df = module.DataFrame({'A': [1, 2, 3, 4],
                               'B': [5, 6, 7, 8],
                               'C': [9, 10, 11, 12],
                               'D': [13, 14, 15, 16]})
        scalar = 10
        return df, scalar

    def create_df_and_hierarchical_df(self, module):
        df = module.DataFrame({'angles': [0, 3, 4],
                               'degrees': [360, 180, 360]},
                              index=['circle', 'triangle', 'rectangle'])
        df_multindex = module.DataFrame({'angles': [0, 3, 4, 4, 5, 6],
                                         'degrees': [360, 180, 360, 360, 540, 720]},
                                        index=[['A', 'A', 'A', 'B', 'B', 'B'],
                                               ['circle', 'triangle', 'rectangle',
                                                'square', 'pentagon', 'hexagon']])

        return df, df_multindex

    def create_series_range(self, module):
        ser = module.Series(range(1000))
        return ser

    def create_hierarchical_series(self, module):
        idx = pd.MultiIndex.from_arrays([['warm', 'warm', 'cold', 'cold'], ['fox', 'lion', 'snake', 'spider']], names=['blooded', 'animal'])
        ser = module.Series([4,4,0,8], name="legs", index=idx)
        return ser

    def create_hierarchical_series_large(self, module):
        idx = pd.MultiIndex.from_arrays([sorted(['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j'] * 5),
                                         ['A', 'B', 'C', 'D', 'E'] * 10], names=['first', 'second'])
        ser = module.Series([0, 0, 0, 1, 1] * 10, index=idx)
        return ser

    def create_series_large(self, module):
        np.random.seed(100)
        ser = module.Series(np.random.randint(0, 100, size = 100000))
        return ser

    def create_series_unique(self, module):
        ser = module.Series([1])
        return ser

    def create_series_dup(self, module):
        ser = module.Series([3, 1, 2, 3, 4, np.nan])
        return ser

    def create_series_bool(self, module):
        np.random.seed(100)
        bools = np.random.randint(2, size=1000)
        ser = module.Series(bools)
        return ser

    def create_series_nan(self, module):
        ser = module.Series([np.nan] * self.rows)
        return ser

    def create_series_zero(self, module):
        ser = module.Series([0] * self.rows)
        return ser

    ##built in function and performance compare functions
    def run_compare(self, function, create_fn=None, prep_fn=None, ignore_index=False, compare_pd_ms=True):
        if create_fn == None:
            create_fn = self.default_create_fn

        module = pd
        df = create_fn(module)
        if prep_fn is not None:
            df = prep_fn(df)
        df = function(df)

        module = ms_pd
        df_ms = create_fn(module)
        if prep_fn is not None:
            df_ms = prep_fn(df_ms)
        df_ms = function(df_ms)

        module = ms_pd
        ms_pd.config.mode = 'lazy'
        lazy_result = None
        try:
            input_df = create_fn(module)
            if prep_fn is not None:
                input_df = prep_fn(input_df)
            input_plan = function(input_df)
            lazy_result = ms_pd.run(input_plan)
        except (RuntimeError, AttributeError, KeyError, TypeError):
            lazy_result = None
        finally:
            ms_pd.config.mode = 'eager'


        # print("df_ms -----",df_ms)
        # print("df pandas ---- ",df)
        # print(df.compare(df_ms.to_pandas()))
        if hasattr(df, 'equals'):
            if compare_pd_ms:
                if hasattr(df_ms, 'to_pandas'):
                    assert df.equals(df_ms.to_pandas())
                elif type(df) == type(df_ms):
                    # print(type(df))
                    assert df.equals(df_ms)
                else:
                    # Need to add logic to handle this case
                    assert False

            if lazy_result is not None:
                if hasattr(df_ms, 'to_pandas') and hasattr(lazy_result, 'to_pandas'):
                    if not lazy_result.to_pandas().equals(df_ms.to_pandas()):
                        print("\nThe result from lazy mode is not equal to the one from eager mode:")
                        print(f"lazy_result=\n{lazy_result.to_pandas()}")
                        print(f"\neager_result=\n{df_ms.to_pandas()}")
                    if ignore_index:
                        assert lazy_result.to_pandas().reset_index(drop=True).equals(
                            df_ms.to_pandas().reset_index(drop=True))
                    else:
                        assert lazy_result.to_pandas().equals(df_ms.to_pandas())
                elif type(lazy_result) == type(df_ms):
                    # print(type(lazy_result))
                    assert lazy_result.equals(df_ms)
                else:
                    # Need to add logic to handle this case
                    assert False
        elif isinstance(df, np.ndarray):
            assert np.array_equal(df, df_ms)
            if lazy_result is not None:
                assert np.array_equal(lazy_result, df_ms)
        else:
            ## compare scalar
            if lazy_result is not None:
                df = lazy_result
            if type(df) == type(df_ms):
                assert df==df_ms
            else:
                assert False
            


    def run_all_compare_time(self, function, create_fn=None, prep_fn=None, ignore_index=False, compare_pd_ms=True):
        import time
        if create_fn == None:
            create_fn = self.default_create_fn
        ray_engine = "python"
        ray_engine = "ray"
        os.environ["MODIN_ENGINE"] = ray_engine
        os.environ["MODIN_BENCHMARK_MODE"] = "True"
        import modin
        import modin.pandas as modin_pd
        if ray_engine == "ray" and self.ray_init == False:
            import ray
            ray.shutdown()
            ray.init()
            self.ray_init = True
        modules = [
                      (pd, "original_pandas", "", ""),
                      #(ms_pd, "mindspore.pandas","multithread", (16,16) ),
                      #(ms_pd, "mindspore.pandas","multithread", (4,4) ),
                      #(ms_pd, "mindspore.pandas","multithread", (16,1) ),
                      #(ms_pd, "mindspore.pandas","singlethread",(1,1) ),
                      (ms_pd, "mindspore.pandas", "ray", (self.partition_row_size, self.partition_column_size)),
                      #(ms_pd, "mindspore.pandas", "plasma", (8, 4)),
                      #(ms_pd, "mindspore.pandas", "multiprocess", (8, 4)),
                      (modin_pd, "modin pandas", ray_engine, "")
                  ]
        print("TESTING FN: ", function.__name__)
        print("create function is", create_fn.__name__)
        #modin only supports shape partition_row_size==partition_column_size
        modin.config.NPartitions.put(self.partition_row_size)
        if self.perf_materialize:
            print('{:>22} {:>22} {:>22} {:>22} {:>25} {:>25} {:>22}'.format("module", "create_time", "function_time", "prep_time", "materialize_time", "function_execution_time", "total_time"))
        else:
            print('{:>22} {:>22} {:>22} {:>22} {:>22}'.format( "module", "create_time", "function_time", "prep_time", "total_time"))
        have_orig_df = False
        for module, name, extra, part_size in modules:
            if name == "mindspore.pandas":
                module.config.concurrency = extra
                module.config.partition_shape = part_size
                part_size = str(part_size[0]) + " " + str(part_size[1])
            t1 = time.time()
            df = create_fn(module)
            t2 = time.time()
            if prep_fn != None:
                df = prep_fn(df)
            t3 = time.time()
            df = function(df)
            t4 = time.time()
            if self.perf_materialize:
                if module == ms_pd and hasattr(df, 'backend_frame'):
                    a = df.backend_frame.flush()
                    t5 = time.time()
                    materialize_time = t5 - t4
                    function_execution_time = t5 - t3
                    total_time = t5 - t1
                else:
                    materialize_time = 0
                    function_execution_time = t4 - t3
                    total_time = t4 - t1
            create_time = t2 - t1
            prep_time = t3 - t2
            function_time = t4 - t3
            if self.perf_materialize:
                print('{:>22} {:>22} {:>22} {:>22} {:>25} {:>25} {:>22}'.format(name, create_time, function_time, prep_time, materialize_time, function_execution_time, total_time))
            else:
                total_time = t4 - t1
                print('{:>22} {:>22} {:>22} {:>22} {:>22}'.format(name, create_time, function_time, prep_time, total_time))
            if have_orig_df:
                if name != "modin pandas":
                    if hasattr(df_orig, 'equals') and hasattr(df, 'to_pandas'):
                        assert df_orig.equals(df.to_pandas())
                    elif isinstance(df_orig, np.ndarray):
                        assert np.array_equal(df_orig, df)
                    else: 
                        print("not checking accuracy of test", function.__name__)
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
            if not ('plot' in function.__name__ or 'hist' in function.__name__):
                if have_orig_df:
                    if function.__name__ == 'groupby_resample':
                        assert(df_orig.equals(df))
                    elif isinstance(df_orig, pd.Series):
                        assert(np.all(np.equal(df_orig.to_numpy(), df.to_numpy())))
                        ##assert(df_orig.equals(df.backend_frame))
                    else:
                        assert df_orig.equals(df.to_pandas())
                else:
                    have_orig_df = True
                    df_orig = df

    def run_compare_multiple_df(self, function, create_fn=None, prep_fn=None, ignore_index=False, compare_pd_ms=True):
        if create_fn == None:
            create_fn = self.default_create_fn

        module = pd
        df = create_fn(module)
        if prep_fn != None:
            df = prep_fn(df)
        df_list = function(df)

        module = ms_pd
        df_ms = create_fn(module)
        if prep_fn != None:
            df_ms = prep_fn(df_ms)
        df_ms_list = function(df_ms)

        for i in range(len(df_list)):
            df = df_list[i]
            df_ms = df_ms_list[i]
            assert df.equals(df_ms.to_pandas())

TESTUTIL = TestUtil()
