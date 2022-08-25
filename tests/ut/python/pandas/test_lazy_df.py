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
        'count': helper_count,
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
        assert False  # Mismatched type


def helper_op_pd_testing(data, op_name, kwargs, enable_debug):
    """
    Help test using data and op_name as op, based on the arguments in kwargs given.
    In the future, ops that are being tested should be added in alphabetical order.
    """
    dict_ops = {
        'count': (mpd.DataFrame.count, pd.DataFrame.count),
        'max': (mpd.DataFrame.max, pd.DataFrame.max),
        'mean': (mpd.DataFrame.mean, pd.DataFrame.mean),
        'median': (mpd.DataFrame.median, pd.DataFrame.median),
        'min': (mpd.DataFrame.min, pd.DataFrame.min),
        'sum': (mpd.DataFrame.sum, pd.DataFrame.sum)
    }

    mpd_df = mpd.DataFrame(data)
    pd_df = pd.DataFrame(data)

    mpd_func = dict_ops[op_name][0]
    pd_func = dict_ops[op_name][1]

    mpd_res = mpd_func(mpd_df, **kwargs)
    if enable_debug:
        mpd.explain(mpd_res)
        print('xxx mpd_res before mpd.debug:\n', mpd_res)
        mpd_res = mpd.debug(mpd_res, pr_details=True)
        print('xxx mpd_res after mpd.debug:\n', mpd_res)
    else:
        mpd_res = mpd.run(mpd_res)

    pd_res = pd_func(pd_df, **kwargs)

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


def helper_data_concat_nonnumeric(data, axis):
    """
    Concat non-numeric data along axis on data
    """
    list_result_df = []
    for datum in data:
        result_df = pd.DataFrame(datum)
        if axis == 0:
            generate_dummy_df = pd.DataFrame([['a'] * datum.shape[1]])
            result_df = pd.concat([result_df, generate_dummy_df], axis=axis)
            result_df = result_df.reset_index(drop=True)
        else:
            generate_dummy_df = pd.DataFrame([['a']] * datum.shape[0])
            result_df = pd.concat([result_df, generate_dummy_df], axis=axis)
            result_df = result_df.T.reset_index(drop=True).T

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

    numpy_datas = [data1, data2, data3, data4]

    return numpy_datas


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
        if op_name == 'count':
            kwargs = {'axis': axis, 'numeric_only': False}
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


# ========= TEST COUNT ==========


def helper_count(test_mode='basic', enable_debug=False):
    """
    Help test op count according to test_mode
    """
    list_axis = [0, 1]
    list_numeric_only = [False, True]

    if test_mode == 'naexists':
        numpy_datas = helper_naexists_data_gen()
        for prod in product(numpy_datas, list_axis, list_numeric_only):
            helper_op_pd_testing(prod[0], 'count', {
                'axis': prod[1], 'numeric_only': prod[2]}, enable_debug)
    elif test_mode == 'nonnumeric':
        # numpy_data with non-numeric data
        numpy_datas = helper_naexists_data_gen()
        # stack new non-numeric column
        df_datas_col = helper_data_concat_nonnumeric(numpy_datas, 1)
        for prod in product(df_datas_col, list_axis, list_numeric_only[0:1]):
            helper_op_pd_testing(prod[0], 'count', {
                'axis': prod[1], 'numeric_only': prod[2]}, enable_debug)
        # stack new non-numeric row
        df_datas_row = helper_data_concat_nonnumeric(numpy_datas, 0)
        for prod in product(df_datas_row, list_axis, list_numeric_only[0:1]):
            helper_op_pd_testing(prod[0], 'count', {
                'axis': prod[1], 'numeric_only': prod[2]}, enable_debug)
    else:
        # Basic numpy_datas
        numpy_datas = [np.arange(9).reshape(3, 3), np.arange(20).reshape(
            4, 5), np.arange(400).reshape(20, 20), np.arange(500).reshape(25, 20)]
        for prod in product(numpy_datas, list_axis, list_numeric_only):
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


# ========= TEST MAX ==========


def helper_max(test_mode='basic', enable_debug=False):
    """
    Help test op max according to test_mode
    """
    list_axis = [0, 1]
    list_skipna = [False, True]
    list_numeric_only = [False, True]

    if test_mode == 'naexists':
        numpy_datas = helper_naexists_data_gen()
        for prod in product(numpy_datas, list_axis, list_skipna, list_numeric_only):
            helper_op_pd_testing(
                prod[0], 'max', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': prod[3]}, enable_debug)
    elif test_mode == 'nonnumeric':
        # numpy_data with non-numeric data
        numpy_datas = helper_naexists_data_gen()
        # stack new non-numeric column, only max for numeric_only=True (doesn't make sense to max non-numeric ones)
        df_datas_col = helper_data_concat_nonnumeric(numpy_datas, 1)
        for prod in product(df_datas_col, list_axis, list_skipna):
            helper_op_pd_testing(
                prod[0], 'max', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': True}, enable_debug)
        # stack new non-numeric row, only max for numeric_only=True (doesn't make sense to max non-numeric ones)
        df_datas_row = helper_data_concat_nonnumeric(numpy_datas, 0)
        for prod in product(df_datas_row, list_axis, list_skipna):
            helper_op_pd_testing(
                prod[0], 'max', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': True}, enable_debug)
    else:
        # Basic numpy_datas
        numpy_datas = [np.arange(9).reshape(3, 3), np.arange(20).reshape(
            4, 5), np.arange(400).reshape(20, 20), np.arange(500).reshape(25, 20)]
        for prod in product(numpy_datas, list_axis, list_skipna, list_numeric_only):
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
        numpy_datas = helper_naexists_data_gen()
        for prod in product(numpy_datas, list_axis, list_skipna, list_numeric_only):
            helper_op_pd_testing(
                prod[0], 'mean', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': prod[3]}, enable_debug)
    elif test_mode == 'nonnumeric':
        # numpy_data with non-numeric data
        numpy_datas = helper_naexists_data_gen()
        # stack new non-numeric column, only mean for numeric_only=True (doesn't make sense to mean non-numeric ones)
        df_datas_col = helper_data_concat_nonnumeric(numpy_datas, 1)
        for prod in product(df_datas_col, list_axis, list_skipna):
            helper_op_pd_testing(
                prod[0], 'mean', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': True}, enable_debug)
        # stack new non-numeric row, only mean for numeric_only=True (doesn't make sense to mean non-numeric ones)
        df_datas_row = helper_data_concat_nonnumeric(numpy_datas, 0)
        for prod in product(df_datas_row, list_axis, list_skipna):
            helper_op_pd_testing(
                prod[0], 'mean', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': True}, enable_debug)
    else:
        # Basic numpy_datas
        numpy_datas = [np.arange(9).reshape(3, 3), np.arange(20).reshape(
            4, 5), np.arange(400).reshape(20, 20), np.arange(500).reshape(25, 20)]
        for prod in product(numpy_datas, list_axis, list_skipna, list_numeric_only):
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
        numpy_datas = helper_naexists_data_gen()
        for prod in product(numpy_datas, list_axis, list_skipna, list_numeric_only):
            helper_op_pd_testing(prod[0], 'median', {
                'axis': prod[1], 'skipna': prod[2], 'numeric_only': prod[3]}, enable_debug)
    elif test_mode == 'nonnumeric':
        # numpy_data with non-numeric data
        numpy_datas = helper_naexists_data_gen()
        # stack new non-numeric column, only mean for numeric_only=True (doesn't make sense to median non-numeric ones)
        df_datas_col = helper_data_concat_nonnumeric(numpy_datas, 1)
        for prod in product(df_datas_col, list_axis, list_skipna):
            helper_op_pd_testing(prod[0], 'median', {
                'axis': prod[1], 'skipna': prod[2], 'numeric_only': True}, enable_debug)
        # stack new non-numeric row, only mean for numeric_only=True (doesn't make sense to median non-numeric ones)
        df_datas_row = helper_data_concat_nonnumeric(numpy_datas, 0)
        for prod in product(df_datas_row, list_axis, list_skipna):
            helper_op_pd_testing(prod[0], 'median', {
                'axis': prod[1], 'skipna': prod[2], 'numeric_only': True}, enable_debug)
    else:
        # Basic numpy_datas
        numpy_datas = [np.arange(9).reshape(3, 3), np.arange(20).reshape(
            4, 5), np.arange(400).reshape(20, 20), np.arange(500).reshape(25, 20)]
        for prod in product(numpy_datas, list_axis, list_skipna, list_numeric_only):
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
        numpy_datas = helper_naexists_data_gen()
        for prod in product(numpy_datas, list_axis, list_skipna, list_numeric_only):
            helper_op_pd_testing(
                prod[0], 'min', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': prod[3]}, enable_debug)
    elif test_mode == 'nonnumeric':
        # numpy_data with non-numeric data
        numpy_datas = helper_naexists_data_gen()
        # stack new non-numeric column, only min for numeric_only=True (doesn't make sense to min non-numeric ones)
        df_datas_col = helper_data_concat_nonnumeric(numpy_datas, 1)
        for prod in product(df_datas_col, list_axis, list_skipna):
            helper_op_pd_testing(
                prod[0], 'min', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': True}, enable_debug)
        # stack new non-numeric row, only min for numeric_only=True (doesn't make sense to min non-numeric ones)
        df_datas_row = helper_data_concat_nonnumeric(numpy_datas, 0)
        for prod in product(df_datas_row, list_axis, list_skipna):
            helper_op_pd_testing(
                prod[0], 'min', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': True}, enable_debug)
    else:
        # Basic numpy_datas
        numpy_datas = [np.arange(9).reshape(3, 3), np.arange(20).reshape(
            4, 5), np.arange(400).reshape(20, 20), np.arange(500).reshape(25, 20)]
        for prod in product(numpy_datas, list_axis, list_skipna, list_numeric_only):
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
        numpy_datas = helper_naexists_data_gen()
        for prod in product(numpy_datas, list_axis, list_skipna, list_numeric_only, list_min_count):
            helper_op_pd_testing(prod[0], 'sum', {
                'axis': prod[1], 'skipna': prod[2], 'numeric_only': prod[3], 'min_count': prod[4]}, enable_debug)
    elif test_mode == 'nonnumeric':
        # numpy_data with non-numeric data
        numpy_datas = helper_naexists_data_gen()
        # stack new non-numeric column, only sum for numeric_only=True (doesn't make sense to sum non-numeric ones)
        df_datas_col = helper_data_concat_nonnumeric(numpy_datas, 1)
        for prod in product(df_datas_col, list_axis, list_skipna, list_min_count):
            helper_op_pd_testing(prod[0], 'sum', {
                'axis': prod[1], 'skipna': prod[2], 'numeric_only': True, 'min_count': prod[3]}, enable_debug)
        # stack new non-numeric row, only sum for numeric_only=True (doesn't make sense to sum non-numeric ones)
        df_datas_row = helper_data_concat_nonnumeric(numpy_datas, 0)
        for prod in product(df_datas_row, list_axis, list_skipna, list_min_count):
            helper_op_pd_testing(prod[0], 'sum', {
                'axis': prod[1], 'skipna': prod[2], 'numeric_only': True, 'min_count': prod[3]}, enable_debug)
    else:
        # Basic numpy_datas
        numpy_datas = [np.arange(9).reshape(3, 3), np.arange(20).reshape(
            4, 5), np.arange(400).reshape(20, 20), np.arange(500).reshape(25, 20)]
        for prod in product(numpy_datas, list_axis, list_skipna, list_numeric_only):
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
    test_batch_multithread_notdist_count()
    test_batch_multiprocess_notdist_count()
    test_batch_ray_notdist_count()
    # skip_test_batch_ray_dist_count()
    test_stream_ray_notdist_count()
    # skip_test_stream_ray_dist_count()
    test_batch_multithread_notdist_debug_count()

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
