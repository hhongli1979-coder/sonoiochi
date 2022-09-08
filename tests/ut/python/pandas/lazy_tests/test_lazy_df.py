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
""" Test mindpandas lazy mode """
from itertools import product
from mindspore import log as logger
import mindspore.pandas as mpd
import numpy as np
import pandas as pd

list_of_partition_shapes = [(1, 1), (2, 2), (4, 1), (1, 4), (16, 16)]
testing_mode = 'quick'  # Option is 'quick' or 'full'


def helper_testing_mode_manager(process_mode, concurrency, runtime, helper_op, enable_debug=False):
    if testing_mode == 'full':
        helper_config_test_setting(process_mode, concurrency, runtime, helper_op, helper_op_mode='basic',
                                   enable_debug=enable_debug)
        helper_config_test_setting(process_mode, concurrency, runtime, helper_op, helper_op_mode='naexists',
                                   enable_debug=enable_debug)
        helper_config_test_setting(process_mode, concurrency, runtime, helper_op, helper_op_mode='nonnumeric',
                                   enable_debug=enable_debug)
    else:
        helper_quick_test(process_mode, concurrency, runtime, helper_op, enable_debug=enable_debug)


def helper_config_test_setting(process_mode, concurrency, runtime, helper_op, helper_op_mode='basic',
                               enable_debug=False):
    """
    Help set configs for each function to be tested.
    In the future, ops that are being tested should be added in alphabetical order.
    """
    dict_helper_ops = {
        'apply': helper_apply,
        'applymap': helper_applymap,
        'count': helper_count,
        'fillna': helper_fillna,
        'max': helper_max,
        'mean': helper_mean,
        'median': helper_median,
        'min': helper_min,
        'sum': helper_sum
    }

    mpd.config.mode = 'lazy'
    mpd.config.process_mode = process_mode
    if process_mode == 'stream':
        mpd.config.stream_parallelism = 3
    mpd.config.concurrency = concurrency
    mpd.config.runtime = runtime

    for part_shape in list_of_partition_shapes:
        mpd.config.partition_shape = part_shape
        dict_helper_ops[helper_op](helper_op_mode, enable_debug)


def compare_df(pd_res, mpd_res):
    if isinstance(pd_res, pd.DataFrame) and isinstance(mpd_res, mpd.DataFrame):
        mpd_res = mpd_res.to_pandas()
        pd.testing.assert_frame_equal(mpd_res, pd_res, check_names=False)
    elif isinstance(pd_res, pd.Series) and isinstance(mpd_res, mpd.Series):
        mpd_res = mpd_res.to_pandas()
        pd.testing.assert_series_equal(mpd_res, pd_res, check_names=False)
    else:
        raise AssertionError("Mismatched type")


def helper_op_pd_testing(data, op_name, kwargs, enable_debug):
    """
    Help test using data and op_name as op, based on the arguments in kwargs given.
    """
    if isinstance(data, pd.DataFrame):
        new_data = data.copy(deep=True)
    else: # numpy array
        new_data = data.copy()

    mpd_df = mpd.DataFrame(new_data)
    pd_df = pd.DataFrame(new_data)

    mpd_func = getattr(mpd.DataFrame, op_name)
    pd_func = getattr(pd.DataFrame, op_name)

    mpd_res = mpd_func(mpd_df, **kwargs)
    if 'inplace' in kwargs and kwargs['inplace']:
        pd_func(pd_df, **kwargs)
        pd_res = pd_df
    else:
        pd_res = pd_func(pd_df, **kwargs)

    if enable_debug:
        mpd.explain(mpd_res)
        print('xxx mpd_res before mpd.debug:\n', mpd_res)
        mpd_res = mpd.debug(mpd_res, pr_details=True)
        print('xxx mpd_res after mpd.debug:\n', mpd_res)
    else:
        mpd_res = mpd.run(mpd_res)

    compare_df(pd_res, mpd_res)


def helper_data_with_nan_generator(shape, nas_coords):
    """
    Generate NaNs specified on nas_coords
    """
    data = np.arange(shape[0] * shape[1],
                     dtype=float).reshape(shape[0], shape[1])
    for nas_coord in nas_coords:
        data[nas_coord[0], nas_coord[1]] = np.NaN
    return data


def helper_data_add_nonnumeric(data):
    """
    Add non-numeric data along axis on data (every 2 diagonal distance from center)
    """
    list_result_df = []
    for datum in data:
        result_df = pd.DataFrame(datum)
        num_row, num_col = result_df.shape
        i = num_row // 2
        j = num_col // 2
        while (i < num_row and j < num_col):
            result_df.iloc[i, j] = "a"
            i += 2
            j += 2

        i = num_row // 2
        j = num_col // 2
        while (i >= 0 and j >= 0):
            result_df.iloc[i, j] = "a"
            i -= 2
            j -= 2

        list_result_df.append(result_df)

    return list_result_df


def helper_naexists_data_gen():
    """
    Generate NaN data for testing
    """
    # Want to test with datasets where skipna and min_count threshold values will play a role
    # Recall: if fewer than min_count non-NaN values are present the result will be NaN.
    # numpy_data with NaN
    # data1 and data2 should test basic case with NaN values
    data1 = helper_data_with_nan_generator(
        (3, 3), [(0, 0), (0, 1), (0, 2), (1, 0), (2, 2)])
    data2 = helper_data_with_nan_generator(
        (4, 5), [(0, 2), (0, 3), (0, 4), (1, 1), (1, 4), (2, 0), (2, 4), (3, 0), (3, 3)])
    # data3 and data4 should test cases where
    # 1. each partition may have fewer min_count non-NaN values
    # 2. all row/column are NaN
    # 3. a partition full of NaNs
    first_row = [(0, n) for n in list(range(0, 20))]
    first_column = [(n, 0) for n in list(range(0, 20))]
    only_one_non_nan_per5_row = [(1, n) for n in list(range(0, 20))]
    only_one_non_nan_per5_row = [
        elem for elem in only_one_non_nan_per5_row if elem[1] not in [4, 9, 14, 19]]
    only_one_non_nan_per5_col = [(n, 1) for n in list(range(0, 20))]
    only_one_non_nan_per5_col = [
        elem for elem in only_one_non_nan_per5_col if elem[0] not in [4, 9, 14, 19]]
    all_part_nan_row = [(9, n) for n in list(range(10, 20))]
    all_part_nan_col = [(n, 9) for n in list(range(10, 20))]
    data3 = helper_data_with_nan_generator((20, 20), first_row + first_column + only_one_non_nan_per5_row +
                                           only_one_non_nan_per5_col + all_part_nan_row + all_part_nan_col)

    first_row = [(0, n) for n in list(range(0, 20))]
    first_column = [(n, 0) for n in list(range(0, 25))]
    only_one_non_nan_per5_row = [(1, n) for n in list(range(0, 20))]
    only_one_non_nan_per5_row = [
        elem for elem in only_one_non_nan_per5_row if elem[1] not in [4, 9, 14, 19]]
    only_one_non_nan_per5_col = [(n, 1) for n in list(range(0, 25))]
    only_one_non_nan_per5_col = [
        elem for elem in only_one_non_nan_per5_col if elem[0] not in [4, 9, 14, 19, 24]]
    all_part_nan_row = [(14, n) for n in list(range(10, 20))]
    all_part_nan_col = [(n, 9) for n in list(range(14, 25))]
    data4 = helper_data_with_nan_generator((25, 20), first_row + first_column + only_one_non_nan_per5_row +
                                           only_one_non_nan_per5_col + all_part_nan_row + all_part_nan_col)

    numpy_data = [data1, data2, data3, data4]

    return numpy_data


# ========= QUICK TEST ==========


def helper_quick_test(process_mode, concurrency, runtime, op_name, enable_debug):
    """
    Help perform quick regression test
    """

    def _create_dataframe():
        return pd.DataFrame({'C1': [23, 41, 9, np.NaN, np.NaN, np.NaN, 13, 73, 142, 90, 3],
                             'C2': [65, 32, np.NaN, np.NaN, np.NaN, np.NaN, 54, np.NaN, 50, np.NaN, np.NaN],
                             'C3': [13, 412, 235, np.NaN, 4231, 35, "0", 15, 31, "97", 757],
                             'C4': [54, 53, 64, 98, 9, 45, "76", 44, 33, "32", "311"],
                             'C5': [1, 3.0, 4.0, True, 6.3, 7, False, 33, 15, 0, 39],
                             'C6': [6, 2.0, 3.0, 5.03, 7.13, 9.01, 8, 4543, 21, 4, 689],
                             'C7': [np.NaN, 3, 1, 43, 65, 78, 74, 88, 77, 66, 68.98]},
                            index=["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10", "R11"])

    # Note this quick test will generate 1 dataset for all, doesn't cover levels yet
    mpd.config.mode = 'lazy'
    mpd.config.process_mode = process_mode
    mpd.config.concurrency = concurrency
    mpd.config.runtime = runtime
    mpd.config.partition_shape = (3, 4)  # uneven partition shape
    # data shape is (11, 7) with NaNs, strings, floats, and ints
    data = _create_dataframe()

    list_axis = [0, 1]
    for axis in list_axis:
        if op_name == 'apply':
            kwargs = {'func': (lambda x: pd.Series(["1X"] * int(x.count()))), 'axis': axis, 'raw': False, 'result_type': 'expand', 'args': ()}
        elif op_name == 'applymap':
            kwargs = {'func': (lambda x: x * 3), 'na_action': 'ignore'}
        elif op_name == 'count':
            kwargs = {'axis': axis, 'numeric_only': False}
        elif op_name == 'fillna':
            kwargs = {'value': None, 'method': "ffill", 'axis': 0, 'inplace': True, 'limit': 2, 'downcast': 'infer'}
        elif op_name == 'max':
            kwargs = {'axis': axis, 'skipna': True, 'numeric_only': True}
        elif op_name == 'mean':
            kwargs = {'axis': axis, 'skipna': True, 'numeric_only': True}
        elif op_name == 'median':
            kwargs = {'axis': axis, 'skipna': True, 'numeric_only': True}
        elif op_name == 'min':
            kwargs = {'axis': axis, 'skipna': True, 'numeric_only': True}
        elif op_name == 'sum':
            kwargs = {'axis': axis, 'skipna': True, 'numeric_only': True, 'min_count': 5}
        else:
            logger.warning(
                "{} as op name is invalid or not yet implemented in quick test with axis={}".format(op_name, axis))
            continue

        helper_op_pd_testing(data, op_name, kwargs, enable_debug)


# ========= TEST APPLYMAP ==========


def helper_apply(test_mode='basic', enable_debug=False):
    """
    Help test op apply according to test_mode
    """
    def _helper_pd_test_apply_arg_pass(data, is_non_numeric, enable_debug):
        # Helper function for which argument combination can or cannot be passed
        list_raw = [False, True]
        list_result_type = [None, 'expand', 'reduce', 'broadcast'] # Only act when axis=1
        
        # First function (lambda returning list)
        func = lambda x: ["U43N4"] * len(x)
        args = ()
        for prod in product(data, list_raw):
            # For axis = 0
            helper_op_pd_testing(prod[0], 'apply', {
                'func': func, 'axis': 0, 'raw': prod[1], 'result_type': None, 'args': args}, enable_debug)

            # For axis = 1
            for result_type in list_result_type[:-1]: # Broadcast cannot have non-integer character
                helper_op_pd_testing(prod[0], 'apply', {
                    'func': func, 'axis': 1, 'raw': prod[1], 'result_type': result_type, 'args': args}, enable_debug)
        
        if not is_non_numeric:
            # Second function (pd aggr func)
            func = pd.DataFrame.sum
            args = (None, False, None, None, 2)
            for datum in data:
                # For axis = 0
                helper_op_pd_testing(datum, 'apply', {
                    'func': func, 'axis': 0, 'raw': False, 'result_type': None, 'args': args}, enable_debug)

                # For axis = 1
                for result_type in list_result_type:
                    helper_op_pd_testing(datum, 'apply', {
                        'func': func, 'axis': 1, 'raw': False, 'result_type': result_type, 'args': args}, enable_debug)
            # Third function (numpy func)
            func = np.sort
            args = (-1, 'mergesort')
            for prod in product(data, list_raw):
                # For axis = 0
                helper_op_pd_testing(prod[0], 'apply', {
                    'func': func, 'axis': 0, 'raw': prod[1], 'result_type': None, 'args': args}, enable_debug)

                # For axis = 1
                for result_type in list_result_type:
                    helper_op_pd_testing(prod[0], 'apply', {
                        'func': func, 'axis': 1, 'raw': prod[1], 'result_type': result_type, 'args': args}, enable_debug)

     
    if test_mode == 'naexists':
        numpy_data = helper_naexists_data_gen()
        _helper_pd_test_apply_arg_pass(numpy_data , False, enable_debug)

    elif test_mode == 'nonnumeric':
        # numpy_data with non-numeric data
        numpy_data = helper_naexists_data_gen()
        df_nonnumeric_data = helper_data_add_nonnumeric(numpy_data)
        _helper_pd_test_apply_arg_pass(df_nonnumeric_data , True, enable_debug)
    else:
        # Basic numpy_data
        numpy_data = [np.arange(9).reshape(3, 3), np.arange(20).reshape(
            4, 5), np.arange(400).reshape(20, 20), np.arange(500).reshape(25, 20)]
        _helper_pd_test_apply_arg_pass(numpy_data , False, enable_debug)


def test_batch_multithread_notdist_apply():
    helper_testing_mode_manager(process_mode='batch', concurrency='multithread', runtime='notdist', helper_op='apply')


def test_batch_multiprocess_notdist_apply():
    helper_testing_mode_manager(process_mode='batch', concurrency='multiprocess', runtime='notdist', helper_op='apply')


def test_batch_ray_notdist_apply():
    helper_testing_mode_manager(process_mode='batch', concurrency='ray', runtime='notdist', helper_op='apply')


def skip_test_batch_ray_dist_apply():
    helper_testing_mode_manager(process_mode='batch', concurrency='ray', runtime='dist', helper_op='apply')


def test_stream_ray_notdist_apply():
    helper_testing_mode_manager(process_mode='stream', concurrency='ray', runtime='notdist', helper_op='apply')


def skip_test_stream_ray_dist_apply():
    helper_testing_mode_manager(process_mode='stream', concurrency='ray', runtime='dist', helper_op='apply')


# ========= TEST APPLYMAP ==========


def helper_applymap(test_mode='basic', enable_debug=False):
    """
    Help test op applymap according to test_mode
    """
    list_na_action = [None, 'ignore']

    if test_mode == 'naexists':
        numpy_data = helper_naexists_data_gen()
        for prod in product(numpy_data, list_na_action):
            helper_op_pd_testing(prod[0], 'applymap', {
                'func': (lambda x: x ** 2), 'na_action': prod[1]}, enable_debug)
    elif test_mode == 'nonnumeric':
        # numpy_data with non-numeric data
        numpy_data = helper_naexists_data_gen()
        df_nonnumeric_data = helper_data_add_nonnumeric(numpy_data)
        for prod in product(df_nonnumeric_data, list_na_action):
            helper_op_pd_testing(prod[0], 'applymap', {
                'func': (lambda x: x * 3), 'na_action': prod[1]}, enable_debug)
    else:
        # Basic numpy_data
        numpy_data = [np.arange(9).reshape(3, 3), np.arange(20).reshape(
            4, 5), np.arange(400).reshape(20, 20), np.arange(500).reshape(25, 20)]
        for prod in product(numpy_data, list_na_action):
            helper_op_pd_testing(prod[0], 'applymap', {
                'func': (lambda x: x ** 2), 'na_action': prod[1]}, enable_debug)


def test_batch_multithread_notdist_applymap():
    helper_testing_mode_manager(process_mode='batch', concurrency='multithread', runtime='notdist', helper_op='applymap')


def test_batch_multiprocess_notdist_applymap():
    helper_testing_mode_manager(process_mode='batch', concurrency='multiprocess', runtime='notdist', helper_op='applymap')


def test_batch_ray_notdist_applymap():
    helper_testing_mode_manager(process_mode='batch', concurrency='ray', runtime='notdist', helper_op='applymap')


def skip_test_batch_ray_dist_applymap():
    helper_testing_mode_manager(process_mode='batch', concurrency='ray', runtime='dist', helper_op='applymap')


def test_stream_ray_notdist_applymap():
    helper_testing_mode_manager(process_mode='stream', concurrency='ray', runtime='notdist', helper_op='applymap')


def skip_test_stream_ray_dist_applymap():
    helper_testing_mode_manager(process_mode='stream', concurrency='ray', runtime='dist', helper_op='applymap')


# ========= TEST COUNT ==========


def helper_count(test_mode='basic', enable_debug=False):
    """
    Help test op count according to test_mode
    """
    list_axis = [0, 1]
    list_numeric_only = [False, True]

    if test_mode == 'naexists':
        numpy_data = helper_naexists_data_gen()
        for prod in product(numpy_data, list_axis, list_numeric_only):
            helper_op_pd_testing(prod[0], 'count', {
                'axis': prod[1], 'numeric_only': prod[2]}, enable_debug)
    elif test_mode == 'nonnumeric':
        # numpy_data with non-numeric data
        numpy_data = helper_naexists_data_gen()
        df_nonnumeric_data = helper_data_add_nonnumeric(numpy_data)
        for prod in product(df_nonnumeric_data, list_axis, list_numeric_only[0:1]):
            helper_op_pd_testing(prod[0], 'count', {
                'axis': prod[1], 'numeric_only': prod[2]}, enable_debug)
    else:
        # Basic numpy_data
        numpy_data = [np.arange(9).reshape(3, 3), np.arange(20).reshape(
            4, 5), np.arange(400).reshape(20, 20), np.arange(500).reshape(25, 20)]
        for prod in product(numpy_data, list_axis, list_numeric_only):
            helper_op_pd_testing(prod[0], 'count', {
                'axis': prod[1], 'numeric_only': prod[2]}, enable_debug)


def test_batch_multithread_notdist_count():
    helper_testing_mode_manager(process_mode='batch', concurrency='multithread', runtime='notdist', helper_op='count')


def test_batch_multiprocess_notdist_count():
    helper_testing_mode_manager(process_mode='batch', concurrency='multiprocess', runtime='notdist', helper_op='count')


def test_batch_ray_notdist_count():
    helper_testing_mode_manager(process_mode='batch', concurrency='ray', runtime='notdist', helper_op='count')


def skip_test_batch_ray_dist_count():
    helper_testing_mode_manager(process_mode='batch', concurrency='ray', runtime='dist', helper_op='count')


def test_stream_ray_notdist_count():
    helper_testing_mode_manager(process_mode='stream', concurrency='ray', runtime='notdist', helper_op='count')


def skip_test_stream_ray_dist_count():
    helper_testing_mode_manager(process_mode='stream', concurrency='ray', runtime='dist', helper_op='count')


def test_batch_multithread_notdist_debug_count():
    helper_testing_mode_manager(process_mode='batch', concurrency='multithread', runtime='notdist', helper_op='count',
                                enable_debug=True)


# ========= TEST FILLNA ==========


def helper_fillna(test_mode='basic', enable_debug=False):
    """
    Help test op fillna according to test_mode
    """
    # IMPORTANT NOTE: Skipped all tests since bug is found in original pandas (fixed for pandas 1.5.0... which we don't have)
    # Personal note, maybe delete later if not helpful to pandas beginner
    # test_fillna mentions something unable to do with DataFrame, but using original pandas work
    # value and method have XOR relationship, using dict/series must provide axis to be 0 (support columns only)

    def _helper_value_gen_fillna():
        res_list_value = [1605]

        # Append a large DataFrame (applies for all datum)
        value_df = pd.DataFrame(np.arange(1000, 1400).reshape(20, 20), dtype=pd.Int64Dtype())
        for i in range(20):
            value_df.iloc[i, i] = np.NaN
        res_list_value.append(value_df)

        value_dict = {i: i ** 2 for i in range(25)}
        value_dict.pop(2)
        value_dict.pop(11)
        value_dict.pop(19)
        res_list_value.append(value_dict)

        value_series = pd.Series([str(4 * i) for i in range(25)])
        value_series.drop(labels=[2, 11, 19], inplace=True)
        res_list_value.append(value_series)

        return res_list_value

    #list_value = [0, pd.DataFrame(), {}, pd.Series()] # scalar, dict, Series, or DataFrame
    list_method = ["bfill", "ffill"] # bfill == backfill and pad == ffill
    list_inplace = [False, True] 
    list_limit = [None, 1, 5] #int
    list_downcast = [None, 'infer']

    # No point of basic, fillna is to fill NaN
    if test_mode == 'basic':
        pass
    elif test_mode == 'naexists':
        numpy_data = helper_naexists_data_gen()
        list_value = _helper_value_gen_fillna()  # scalar, DataFrame, dict, Series
        for prod in product(numpy_data, list_inplace, list_limit, list_downcast):
            # For axis = 0
            for value in list_value:
                helper_op_pd_testing(
                    prod[0], 'fillna', {'value': value, 'method': None, 'axis': 0, 'inplace': prod[1], 'limit': prod[2], 'downcast': prod[3]}, enable_debug)

            # For axis = 1
            for value in list_value[:2]:
                helper_op_pd_testing(
                    prod[0], 'fillna', {'value': value, 'method': None, 'axis': 1, 'inplace': prod[1], 'limit': prod[2], 'downcast': prod[3]}, enable_debug)
            
            for method in list_method:
                helper_op_pd_testing(
                    prod[0], 'fillna', {'value': None, 'method': method, 'axis': 0, 'inplace': prod[1], 'limit': prod[2], 'downcast': prod[3]}, enable_debug)
                helper_op_pd_testing(
                    prod[0], 'fillna', {'value': None, 'method': method, 'axis': 1, 'inplace': prod[1], 'limit': prod[2], 'downcast': prod[3]}, enable_debug)

    else:
        # numpy_data with non-numeric data
        numpy_data = helper_naexists_data_gen()
        df_nonnumeric_data = helper_data_add_nonnumeric(numpy_data)
        list_value = _helper_value_gen_fillna()
        for prod in product(df_nonnumeric_data, list_inplace, list_limit, list_downcast):
            # For axis = 0
            for value in list_value:
                helper_op_pd_testing(
                    prod[0], 'fillna', {'value': value, 'method': None, 'axis': 0, 'inplace': prod[1], 'limit': prod[2], 'downcast': prod[3]}, enable_debug)

            # For axis = 1
            for value in list_value[:2]:
                helper_op_pd_testing(
                    prod[0], 'fillna', {'value': value, 'method': None, 'axis': 1, 'inplace': prod[1], 'limit': prod[2], 'downcast': prod[3]}, enable_debug)
            
            for method in list_method:
                helper_op_pd_testing(
                    prod[0], 'fillna', {'value': None, 'method': method, 'axis': 0, 'inplace': prod[1], 'limit': prod[2], 'downcast': prod[3]}, enable_debug)
                helper_op_pd_testing(
                    prod[0], 'fillna', {'value': None, 'method': method, 'axis': 1, 'inplace': prod[1], 'limit': prod[2], 'downcast': prod[3]}, enable_debug)



def skip_test_batch_multithread_notdist_fillna():
    helper_testing_mode_manager(process_mode='batch', concurrency='multithread', runtime='notdist', helper_op='fillna')


def skip_test_batch_multiprocess_notdist_fillna():
    helper_testing_mode_manager(process_mode='batch', concurrency='multiprocess', runtime='notdist', helper_op='fillna')


def skip_test_batch_ray_notdist_fillna():
    helper_testing_mode_manager(process_mode='batch', concurrency='ray', runtime='notdist', helper_op='fillna')


def skip_test_batch_ray_dist_fillna():
    helper_testing_mode_manager(process_mode='batch', concurrency='ray', runtime='dist', helper_op='fillna')


def skip_test_stream_ray_notdist_fillna():
    helper_testing_mode_manager(process_mode='stream', concurrency='ray', runtime='notdist', helper_op='fillna')


def skip_test_stream_ray_dist_fillna():
    helper_testing_mode_manager(process_mode='stream', concurrency='ray', runtime='dist', helper_op='fillna')


# ========= TEST MAX ==========


def helper_max(test_mode='basic', enable_debug=False):
    """
    Help test op max according to test_mode
    """
    list_axis = [0, 1]
    list_skipna = [False, True]
    list_numeric_only = [False, True]

    if test_mode == 'naexists':
        numpy_data = helper_naexists_data_gen()
        for prod in product(numpy_data, list_axis, list_skipna, list_numeric_only):
            helper_op_pd_testing(
                prod[0], 'max', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': prod[3]}, enable_debug)
    elif test_mode == 'nonnumeric':
        logger.warning("Nonnumeric in max has been disabled due to bug (mindpandas has defaulted to pandas)")
        # numpy_data with non-numeric data, only max for numeric_only=True (doesn't make sense to max non-numeric ones)
        # numpy_data = helper_naexists_data_gen()
        # df_nonnumeric_data = helper_data_add_nonnumeric(numpy_data)
        # for prod in product(df_nonnumeric_data, list_axis, list_skipna):
        #     helper_op_pd_testing(
        #         prod[0], 'max', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': True}, enable_debug)
    else:
        # Basic numpy_data
        numpy_data = [np.arange(9).reshape(3, 3), np.arange(20).reshape(
            4, 5), np.arange(400).reshape(20, 20), np.arange(500).reshape(25, 20)]
        for prod in product(numpy_data, list_axis, list_skipna, list_numeric_only):
            helper_op_pd_testing(
                prod[0], 'max', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': prod[3]}, enable_debug)


def test_batch_multithread_notdist_max():
    helper_testing_mode_manager(process_mode='batch', concurrency='multithread', runtime='notdist', helper_op='max')


def test_batch_multiprocess_notdist_max():
    helper_testing_mode_manager(process_mode='batch', concurrency='multiprocess', runtime='notdist', helper_op='max')


def test_batch_ray_notdist_max():
    helper_testing_mode_manager(process_mode='batch', concurrency='ray', runtime='notdist', helper_op='max')


def skip_test_batch_ray_dist_max():
    helper_testing_mode_manager(process_mode='batch', concurrency='ray', runtime='dist', helper_op='max')


def test_stream_ray_notdist_max():
    helper_testing_mode_manager(process_mode='stream', concurrency='ray', runtime='notdist', helper_op='max')


def skip_test_stream_ray_dist_max():
    helper_testing_mode_manager(process_mode='stream', concurrency='ray', runtime='dist', helper_op='max')


def test_stream_ray_notdist_debug_max():
    helper_testing_mode_manager(process_mode='stream', concurrency='ray', runtime='notdist', helper_op='max',
                                enable_debug=True)


# ========== TEST MEAN ==========


def helper_mean(test_mode='basic', enable_debug=False):
    """
    Help test op mean according to test_mode
    """
    list_axis = [0, 1]
    list_skipna = [False, True]
    list_numeric_only = [False, True]

    if test_mode == 'naexists':
        numpy_data = helper_naexists_data_gen()
        for prod in product(numpy_data, list_axis, list_skipna, list_numeric_only):
            helper_op_pd_testing(
                prod[0], 'mean', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': prod[3]}, enable_debug)
    elif test_mode == 'nonnumeric':
        # numpy_data with non-numeric data, only mean for numeric_only=True (doesn't make sense to mean non-numeric ones)
        numpy_data = helper_naexists_data_gen()
        df_nonnumeric_data = helper_data_add_nonnumeric(numpy_data)
        for prod in product(df_nonnumeric_data, list_axis, list_skipna):
            helper_op_pd_testing(
                prod[0], 'mean', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': True}, enable_debug)
    else:
        # Basic numpy_data
        numpy_data = [np.arange(9).reshape(3, 3), np.arange(20).reshape(
            4, 5), np.arange(400).reshape(20, 20), np.arange(500).reshape(25, 20)]
        for prod in product(numpy_data, list_axis, list_skipna, list_numeric_only):
            helper_op_pd_testing(
                prod[0], 'mean', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': prod[3]}, enable_debug)


def test_batch_multithread_notdist_mean():
    helper_testing_mode_manager(process_mode='batch', concurrency='multithread', runtime='notdist', helper_op='mean')


def test_batch_multiprocess_notdist_mean():
    helper_testing_mode_manager(process_mode='batch', concurrency='multiprocess', runtime='notdist', helper_op='mean')


def test_batch_ray_notdist_mean():
    helper_testing_mode_manager(process_mode='batch', concurrency='ray', runtime='notdist', helper_op='mean')


def skip_test_batch_ray_dist_mean():
    helper_testing_mode_manager(process_mode='batch', concurrency='ray', runtime='dist', helper_op='mean')


def test_stream_ray_notdist_mean():
    helper_testing_mode_manager(process_mode='stream', concurrency='ray', runtime='notdist', helper_op='mean')


def skip_test_stream_ray_dist_mean():
    helper_testing_mode_manager(process_mode='stream', concurrency='ray', runtime='dist', helper_op='mean')


# ========== TEST MEDIAN ==========


def helper_median(test_mode='basic', enable_debug=False):
    """
    Help test op median according to test_mode
    """
    list_axis = [0, 1]
    list_skipna = [False, True]
    list_numeric_only = [False, True]

    if test_mode == 'naexists':
        numpy_data = helper_naexists_data_gen()
        for prod in product(numpy_data, list_axis, list_skipna, list_numeric_only):
            helper_op_pd_testing(prod[0], 'median', {
                'axis': prod[1], 'skipna': prod[2], 'numeric_only': prod[3]}, enable_debug)
    elif test_mode == 'nonnumeric':
        # numpy_data with non-numeric data, only mean for numeric_only=True (doesn't make sense to median non-numeric ones)
        numpy_data = helper_naexists_data_gen()
        df_nonnumeric_data = helper_data_add_nonnumeric(numpy_data)
        for prod in product(df_nonnumeric_data, list_axis, list_skipna):
            helper_op_pd_testing(prod[0], 'median', {
                'axis': prod[1], 'skipna': prod[2], 'numeric_only': True}, enable_debug)
    else:
        # Basic numpy_data
        numpy_data = [np.arange(9).reshape(3, 3), np.arange(20).reshape(
            4, 5), np.arange(400).reshape(20, 20), np.arange(500).reshape(25, 20)]
        for prod in product(numpy_data, list_axis, list_skipna, list_numeric_only):
            helper_op_pd_testing(prod[0], 'median', {
                'axis': prod[1], 'skipna': prod[2], 'numeric_only': prod[3]}, enable_debug)


def test_batch_multithread_notdist_median():
    helper_testing_mode_manager(process_mode='batch', concurrency='multithread', runtime='notdist', helper_op='median')


def test_batch_multiprocess_notdist_median():
    helper_testing_mode_manager(process_mode='batch', concurrency='multiprocess', runtime='notdist', helper_op='median')


def test_batch_ray_notdist_median():
    helper_testing_mode_manager(process_mode='batch', concurrency='ray', runtime='notdist', helper_op='median')


def skip_test_batch_ray_dist_median():
    helper_testing_mode_manager(process_mode='batch', concurrency='ray', runtime='dist', helper_op='median')


def test_stream_ray_notdist_median():
    helper_testing_mode_manager(process_mode='stream', concurrency='ray', runtime='notdist', helper_op='median')


def skip_test_stream_ray_dist_median():
    helper_testing_mode_manager(process_mode='stream', concurrency='ray', runtime='dist', helper_op='median')


# ========= TEST MIN ==========


def helper_min(test_mode='basic', enable_debug=False):
    """
    Help test op min according to test_mode
    """
    list_axis = [0, 1]
    list_skipna = [False, True]
    list_numeric_only = [False, True]

    if test_mode == 'naexists':
        numpy_data = helper_naexists_data_gen()
        for prod in product(numpy_data, list_axis, list_skipna, list_numeric_only):
            helper_op_pd_testing(
                prod[0], 'min', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': prod[3]}, enable_debug)
    elif test_mode == 'nonnumeric':
        logger.warning("Nonnumeric in min has been disabled due to bug (mindpandas has defaulted to pandas)")
        # numpy_data with non-numeric data, only min for numeric_only=True (doesn't make sense to min non-numeric ones)
        # numpy_data = helper_naexists_data_gen()
        # df_nonnumeric_data = helper_data_add_nonnumeric(numpy_data)
        # for prod in product(df_nonnumeric_data, list_axis, list_skipna):
        #     helper_op_pd_testing(
        #         prod[0], 'min', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': True}, enable_debug)
    else:
        # Basic numpy_data
        numpy_data = [np.arange(9).reshape(3, 3), np.arange(20).reshape(
            4, 5), np.arange(400).reshape(20, 20), np.arange(500).reshape(25, 20)]
        for prod in product(numpy_data, list_axis, list_skipna, list_numeric_only):
            helper_op_pd_testing(
                prod[0], 'min', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': prod[3]}, enable_debug)


def test_batch_multithread_notdist_min():
    helper_testing_mode_manager(process_mode='batch', concurrency='multithread', runtime='notdist', helper_op='min')


def test_batch_multiprocess_notdist_min():
    helper_testing_mode_manager(process_mode='batch', concurrency='multiprocess', runtime='notdist', helper_op='min')


def test_batch_ray_notdist_min():
    helper_testing_mode_manager(process_mode='batch', concurrency='ray', runtime='notdist', helper_op='min')


def skip_test_batch_ray_dist_min():
    helper_testing_mode_manager(process_mode='batch', concurrency='ray', runtime='dist', helper_op='min')


def test_stream_ray_notdist_min():
    helper_testing_mode_manager(process_mode='stream', concurrency='ray', runtime='notdist', helper_op='min')


def skip_test_stream_ray_dist_min():
    helper_testing_mode_manager(process_mode='stream', concurrency='ray', runtime='dist', helper_op='min')


# ========= TEST SUM ==========


def helper_sum(test_mode='basic', enable_debug=False):
    """
    Help test op sum according to test_mode
    """
    list_axis = [0, 1]
    list_skipna = [False, True]
    list_numeric_only = [False, True]
    list_min_count = [0, 2, 5, 10]

    if test_mode == 'naexists':
        numpy_data = helper_naexists_data_gen()
        for prod in product(numpy_data, list_axis, list_skipna, list_numeric_only, list_min_count):
            helper_op_pd_testing(prod[0], 'sum', {
                'axis': prod[1], 'skipna': prod[2], 'numeric_only': prod[3], 'min_count': prod[4]}, enable_debug)
    elif test_mode == 'nonnumeric':
        logger.warning("Nonnumeric in sum has been disabled due to bug including in mindpandas")
        # numpy_data with non-numeric data, only sum for numeric_only=True (doesn't make sense to sum non-numeric ones)
        # numpy_data = helper_naexists_data_gen()
        # df_nonnumeric_data = helper_data_add_nonnumeric(numpy_data)
        # for prod in product(df_nonnumeric_data, list_axis, list_skipna, list_min_count):
        #     helper_op_pd_testing(prod[0], 'sum', {
        #         'axis': prod[1], 'skipna': prod[2], 'numeric_only': True, 'min_count': prod[3]}, enable_debug)
    else:
        # Basic numpy_data
        numpy_data = [np.arange(9).reshape(3, 3), np.arange(20).reshape(
            4, 5), np.arange(400).reshape(20, 20), np.arange(500).reshape(25, 20)]
        for prod in product(numpy_data, list_axis, list_skipna, list_numeric_only):
            helper_op_pd_testing(prod[0], 'sum', {
                'axis': prod[1], 'skipna': prod[2], 'numeric_only': prod[3], 'min_count': 0}, enable_debug)


def test_batch_multithread_notdist_sum():
    helper_testing_mode_manager(process_mode='batch', concurrency='multithread', runtime='notdist', helper_op='sum')


def test_batch_multiprocess_notdist_sum():
    helper_testing_mode_manager(process_mode='batch', concurrency='multiprocess', runtime='notdist', helper_op='sum')


def test_batch_ray_notdist_sum():
    helper_testing_mode_manager(process_mode='batch', concurrency='ray', runtime='notdist', helper_op='sum')


def skip_test_batch_ray_dist_sum():
    helper_testing_mode_manager(process_mode='batch', concurrency='ray', runtime='dist', helper_op='sum')


def test_stream_ray_notdist_sum():
    helper_testing_mode_manager(process_mode='stream', concurrency='ray', runtime='notdist', helper_op='sum')


def skip_test_stream_ray_dist_sum():
    helper_testing_mode_manager(process_mode='stream', concurrency='ray', runtime='dist', helper_op='sum')


def skip_test_batch_multithread_notdist_debug_sum():
    helper_testing_mode_manager(process_mode='batch', concurrency='multithread', runtime='notdist', helper_op='sum',
                                enable_debug=True)


if __name__ == '__main__':
    test_batch_multithread_notdist_apply()
    test_batch_multiprocess_notdist_apply()
    test_batch_ray_notdist_apply()
    # skip_test_batch_ray_dist_apply()
    test_stream_ray_notdist_apply()
    # skip_test_stream_ray_dist_apply()

    test_batch_multithread_notdist_applymap()
    test_batch_multiprocess_notdist_applymap()
    test_batch_ray_notdist_applymap()
    # skip_test_batch_ray_dist_applymap()
    test_stream_ray_notdist_applymap()
    # skip_test_stream_ray_dist_applymap()

    test_batch_multithread_notdist_count()
    test_batch_multiprocess_notdist_count()
    test_batch_ray_notdist_count()
    # skip_test_batch_ray_dist_count()
    test_stream_ray_notdist_count()
    # skip_test_stream_ray_dist_count()
    test_batch_multithread_notdist_debug_count()

    # skip_test_batch_multithread_notdist_fillna()
    # skip_test_batch_multiprocess_notdist_fillna()
    # skip_test_batch_ray_notdist_fillna()
    # skip_test_batch_ray_dist_fillna()
    # skip_test_stream_ray_notdist_fillna()
    # skip_test_stream_ray_dist_fillna()

    test_batch_multithread_notdist_max()
    test_batch_multiprocess_notdist_max()
    test_batch_ray_notdist_max()
    # skip_test_batch_ray_dist_max()
    test_stream_ray_notdist_max()
    # skip_test_stream_ray_dist_max()
    test_stream_ray_notdist_debug_max()

    test_batch_multithread_notdist_mean()
    test_batch_multiprocess_notdist_mean()
    test_batch_ray_notdist_mean()
    # skip_test_batch_ray_dist_mean()
    test_stream_ray_notdist_mean()
    # skip_test_stream_ray_dist_mean()

    test_batch_multithread_notdist_median()
    test_batch_multiprocess_notdist_median()
    test_batch_ray_notdist_median()
    # skip_test_batch_ray_dist_median()
    test_stream_ray_notdist_median()
    # skip_test_stream_ray_dist_median()

    test_batch_multithread_notdist_min()
    test_batch_multiprocess_notdist_min()
    test_batch_ray_notdist_min()
    # skip_test_batch_ray_dist_min()
    test_stream_ray_notdist_min()
    # skip_test_stream_ray_dist_min()

    test_batch_multithread_notdist_sum()
    test_batch_multiprocess_notdist_sum()
    test_batch_ray_notdist_sum()
    # skip_test_batch_ray_dist_sum()
    test_stream_ray_notdist_sum()
    # skip_test_stream_ray_dist_sum()
    # skip_test_batch_multithread_notdist_debug_sum()

