import mindspore.pandas as mpd
import pandas as pd
import numpy as np
from mindspore import log as logger
from itertools import product

list_of_partition_shapes = [(1, 1), (2, 2), (4, 1), (1, 4), (16, 16)]


def helper_config_test_setting(mode, concurrency, runtime, helper_op, helper_op_mode):
    """
    Help set configs 
    """
    dict_helper_ops = {
        'sum': helper_sum,
        'min': helper_min,
        'max': helper_max,
        'count': helper_count,
        'mean': helper_mean,
        'median': helper_median,
    }

    mpd.config.mode = mode
    mpd.config.concurrency = concurrency
    mpd.config.runtime = runtime

    for part_shape in list_of_partition_shapes:
        mpd.config.partition_shape = part_shape
        dict_helper_ops[helper_op](helper_op_mode)


def helper_op_pd_testing(data, op_name, kwargs):
    """
    Help test using data and op_name as op, based on the arguments in kwargs given
    """
    dict_ops = {
        'sum': (mpd.DataFrame.sum, pd.DataFrame.sum),
        'min': (mpd.DataFrame.min, pd.DataFrame.min),
        'max': (mpd.DataFrame.max, pd.DataFrame.max),
        'count': (mpd.DataFrame.count, pd.DataFrame.count),
        'mean': (mpd.DataFrame.mean, pd.DataFrame.mean),
        'median': (mpd.DataFrame.median, pd.DataFrame.median),
    }

    mpd_df = mpd.DataFrame(data)
    pd_df = pd.DataFrame(data)

    mpd_func = dict_ops[op_name][0]
    pd_func = dict_ops[op_name][1]

    mpd_res = mpd_func(mpd_df, **kwargs)
    mpd_res = mpd.run(mpd_res)

    pd_res = pd_func(pd_df, **kwargs)

    if isinstance(pd_res, pd.DataFrame) and isinstance(mpd_res, mpd.DataFrame):
        mpd_res = mpd_res.to_pandas()
        pd.testing.assert_frame_equal(mpd_res, pd_res, check_names=False)
    elif isinstance(pd_res, pd.Series) and isinstance(mpd_res, mpd.Series):
        mpd_res = mpd_res.to_pandas()
        pd.testing.assert_series_equal(mpd_res, pd_res, check_names=False)
    else:
        assert(False)  # Mismatch type


def helper_data_with_na_generator(shape, nas_coords):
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
    # Want to capture skipna=True-False, and min_count threshold activated or not
    # Recall: if fewer than min_count non-NA values are present the result will be NA.
    # numpy_data with NaN
    # data1 and data2 should test basic case with NaN values
    data1 = helper_data_with_na_generator(
        (3, 3), [(0, 0), (0, 1), (0, 2), (1, 0), (2, 2)])
    data2 = helper_data_with_na_generator(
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
    data3 = helper_data_with_na_generator((20, 20), first_row + first_column + only_one_non_nan_per5_row +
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
    data4 = helper_data_with_na_generator((25, 20), first_row + first_column + only_one_non_nan_per5_row +
                                          only_one_non_nan_per5_col + all_part_nan_row + all_part_nan_col)

    numpy_datas = [data1, data2, data3, data4]

    return numpy_datas

# ========= TEST SUM ==========


def helper_sum(mode='basic'):
    list_axis = [0, 1]
    list_skipna = [False, True]
    list_numeric_only = [False, True]
    list_min_count = [0, 2, 5, 10]

    if mode == 'naexists':
        numpy_datas = helper_naexists_data_gen()
        for prod in product(numpy_datas, list_axis, list_skipna, list_numeric_only, list_min_count):
            helper_op_pd_testing(prod[0], 'sum', {
                                 'axis': prod[1], 'skipna': prod[2], 'numeric_only': prod[3], 'min_count': prod[4]})
    elif mode == 'nonnumeric':
        # numpy_data with non-numeric data
        numpy_datas = helper_naexists_data_gen()
        # stack new non-numeric column, only sum for numeric_only=True (doesn't make sense to sum non-numeric ones)
        df_datas_col = helper_data_concat_nonnumeric(numpy_datas, 1)
        for prod in product(df_datas_col, list_axis, list_skipna, list_min_count):
            helper_op_pd_testing(prod[0], 'sum', {
                                 'axis': prod[1], 'skipna': prod[2], 'numeric_only': True, 'min_count': prod[3]})
        # stack new non-numeric row, only sum for numeric_only=True (doesn't make sense to sum non-numeric ones)
        df_datas_row = helper_data_concat_nonnumeric(numpy_datas, 0)
        for prod in product(df_datas_row, list_axis, list_skipna, list_min_count):
            helper_op_pd_testing(prod[0], 'sum', {
                                 'axis': prod[1], 'skipna': prod[2], 'numeric_only': True, 'min_count': prod[3]})
    else:
        # Basic numpy_datas
        numpy_datas = [np.arange(9).reshape(3, 3), np.arange(20).reshape(
            4, 5), np.arange(400).reshape(20, 20), np.arange(500).reshape(25, 20)]
        for prod in product(numpy_datas, list_axis, list_skipna, list_numeric_only):
            helper_op_pd_testing(prod[0], 'sum', {
                                 'axis': prod[1], 'skipna': prod[2], 'numeric_only': prod[3], 'min_count': 0})


def test_multithread_notdist_sum():
    helper_config_test_setting(mode='lazy', concurrency='multithread',
                               runtime='notdist', helper_op='sum', helper_op_mode='basic')
    helper_config_test_setting(mode='lazy', concurrency='multithread',
                               runtime='notdist', helper_op='sum', helper_op_mode='naexists')
    helper_config_test_setting(mode='lazy', concurrency='multithread',
                               runtime='notdist', helper_op='sum', helper_op_mode='nonnumeric')


def test_multiprocess_notdist_sum():
    helper_config_test_setting(mode='lazy', concurrency='multiprocess',
                               runtime='notdist', helper_op='sum', helper_op_mode='basic')
    helper_config_test_setting(mode='lazy', concurrency='multiprocess',
                               runtime='notdist', helper_op='sum', helper_op_mode='naexists')
    helper_config_test_setting(mode='lazy', concurrency='multiprocess',
                               runtime='notdist', helper_op='sum', helper_op_mode='nonnumeric')


def test_ray_notdist_sum():
    helper_config_test_setting(mode='lazy', concurrency='ray',
                               runtime='notdist', helper_op='sum', helper_op_mode='basic')
    helper_config_test_setting(mode='lazy', concurrency='ray',
                               runtime='notdist', helper_op='sum', helper_op_mode='naexists')
    helper_config_test_setting(mode='lazy', concurrency='ray',
                               runtime='notdist', helper_op='sum', helper_op_mode='nonnumeric')

# ========= TEST MIN ==========


def helper_min(mode='basic'):
    list_axis = [0, 1]
    list_skipna = [False, True]
    list_numeric_only = [False, True]

    if mode == 'naexists':
        numpy_datas = helper_naexists_data_gen()
        for prod in product(numpy_datas, list_axis, list_skipna, list_numeric_only):
            helper_op_pd_testing(
                prod[0], 'min', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': prod[3]})
    elif mode == 'nonnumeric':
        # numpy_data with non-numeric data
        numpy_datas = helper_naexists_data_gen()
        # stack new non-numeric column, only min for numeric_only=True (doesn't make sense to min non-numeric ones)
        df_datas_col = helper_data_concat_nonnumeric(numpy_datas, 1)
        for prod in product(df_datas_col, list_axis, list_skipna):
            helper_op_pd_testing(
                prod[0], 'min', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': True})
        # stack new non-numeric row, only min for numeric_only=True (doesn't make sense to min non-numeric ones)
        df_datas_row = helper_data_concat_nonnumeric(numpy_datas, 0)
        for prod in product(df_datas_row, list_axis, list_skipna):
            helper_op_pd_testing(
                prod[0], 'min', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': True})
    else:
        # Basic numpy_datas
        numpy_datas = [np.arange(9).reshape(3, 3), np.arange(20).reshape(
            4, 5), np.arange(400).reshape(20, 20), np.arange(500).reshape(25, 20)]
        for prod in product(numpy_datas, list_axis, list_skipna, list_numeric_only):
            helper_op_pd_testing(
                prod[0], 'min', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': prod[3]})


def test_multithread_notdist_min():
    helper_config_test_setting(mode='lazy', concurrency='multithread',
                               runtime='notdist', helper_op='min', helper_op_mode='basic')
    helper_config_test_setting(mode='lazy', concurrency='multithread',
                               runtime='notdist', helper_op='min', helper_op_mode='naexists')
    helper_config_test_setting(mode='lazy', concurrency='multithread',
                               runtime='notdist', helper_op='min', helper_op_mode='nonnumeric')


def test_multiprocess_notdist_min():
    helper_config_test_setting(mode='lazy', concurrency='multiprocess',
                               runtime='notdist', helper_op='min', helper_op_mode='basic')
    helper_config_test_setting(mode='lazy', concurrency='multiprocess',
                               runtime='notdist', helper_op='min', helper_op_mode='naexists')
    helper_config_test_setting(mode='lazy', concurrency='multiprocess',
                               runtime='notdist', helper_op='min', helper_op_mode='nonnumeric')


def test_ray_notdist_min():
    helper_config_test_setting(mode='lazy', concurrency='ray',
                               runtime='notdist', helper_op='min', helper_op_mode='basic')
    helper_config_test_setting(mode='lazy', concurrency='ray',
                               runtime='notdist', helper_op='min', helper_op_mode='naexists')
    helper_config_test_setting(mode='lazy', concurrency='ray',
                               runtime='notdist', helper_op='min', helper_op_mode='nonnumeric')

# ========= TEST MAX ==========


def helper_max(mode='basic'):
    list_axis = [0, 1]
    list_skipna = [False, True]
    list_numeric_only = [False, True]

    if mode == 'naexists':
        numpy_datas = helper_naexists_data_gen()
        for prod in product(numpy_datas, list_axis, list_skipna, list_numeric_only):
            helper_op_pd_testing(
                prod[0], 'max', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': prod[3]})
    elif mode == 'nonnumeric':
        # numpy_data with non-numeric data
        numpy_datas = helper_naexists_data_gen()
        # stack new non-numeric column, only max for numeric_only=True (doesn't make sense to max non-numeric ones)
        df_datas_col = helper_data_concat_nonnumeric(numpy_datas, 1)
        for prod in product(df_datas_col, list_axis, list_skipna):
            helper_op_pd_testing(
                prod[0], 'max', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': True})
        # stack new non-numeric row, only max for numeric_only=True (doesn't make sense to max non-numeric ones)
        df_datas_row = helper_data_concat_nonnumeric(numpy_datas, 0)
        for prod in product(df_datas_row, list_axis, list_skipna):
            helper_op_pd_testing(
                prod[0], 'max', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': True})
    else:
        # Basic numpy_datas
        numpy_datas = [np.arange(9).reshape(3, 3), np.arange(20).reshape(
            4, 5), np.arange(400).reshape(20, 20), np.arange(500).reshape(25, 20)]
        for prod in product(numpy_datas, list_axis, list_skipna, list_numeric_only):
            helper_op_pd_testing(
                prod[0], 'max', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': prod[3]})


def test_multithread_notdist_max():
    helper_config_test_setting(mode='lazy', concurrency='multithread',
                               runtime='notdist', helper_op='max', helper_op_mode='basic')
    helper_config_test_setting(mode='lazy', concurrency='multithread',
                               runtime='notdist', helper_op='max', helper_op_mode='naexists')
    helper_config_test_setting(mode='lazy', concurrency='multithread',
                               runtime='notdist', helper_op='max', helper_op_mode='nonnumeric')


def test_multiprocess_notdist_max():
    helper_config_test_setting(mode='lazy', concurrency='multiprocess',
                               runtime='notdist', helper_op='max', helper_op_mode='basic')
    helper_config_test_setting(mode='lazy', concurrency='multiprocess',
                               runtime='notdist', helper_op='max', helper_op_mode='naexists')
    helper_config_test_setting(mode='lazy', concurrency='multiprocess',
                               runtime='notdist', helper_op='max', helper_op_mode='nonnumeric')


def test_ray_notdist_max():
    helper_config_test_setting(mode='lazy', concurrency='ray',
                               runtime='notdist', helper_op='max', helper_op_mode='basic')
    helper_config_test_setting(mode='lazy', concurrency='ray',
                               runtime='notdist', helper_op='max', helper_op_mode='naexists')
    helper_config_test_setting(mode='lazy', concurrency='ray',
                               runtime='notdist', helper_op='max', helper_op_mode='nonnumeric')

# ========= TEST COUNT ==========


def helper_count(mode='basic'):
    list_axis = [0, 1]
    list_numeric_only = [False, True]

    if mode == 'naexists':
        numpy_datas = helper_naexists_data_gen()
        for prod in product(numpy_datas, list_axis, list_numeric_only):
            helper_op_pd_testing(prod[0], 'count', {
                                 'axis': prod[1], 'numeric_only': prod[2]})
    elif mode == 'nonnumeric':
        # numpy_data with non-numeric data
        numpy_datas = helper_naexists_data_gen()
        # stack new non-numeric column
        df_datas_col = helper_data_concat_nonnumeric(numpy_datas, 1)
        for prod in product(df_datas_col, list_axis, list_numeric_only[0:1]):
            helper_op_pd_testing(prod[0], 'count', {
                                 'axis': prod[1], 'numeric_only': prod[2]})
        # stack new non-numeric row
        df_datas_row = helper_data_concat_nonnumeric(numpy_datas, 0)
        for prod in product(df_datas_row, list_axis, list_numeric_only[0:1]):
            helper_op_pd_testing(prod[0], 'count', {
                                 'axis': prod[1], 'numeric_only': prod[2]})
    else:
        # Basic numpy_datas
        numpy_datas = [np.arange(9).reshape(3, 3), np.arange(20).reshape(
            4, 5), np.arange(400).reshape(20, 20), np.arange(500).reshape(25, 20)]
        for prod in product(numpy_datas, list_axis, list_numeric_only):
            helper_op_pd_testing(prod[0], 'count', {
                                 'axis': prod[1], 'numeric_only': prod[2]})


def test_multithread_notdist_count():
    helper_config_test_setting(mode='lazy', concurrency='multithread',
                               runtime='notdist', helper_op='count', helper_op_mode='basic')
    helper_config_test_setting(mode='lazy', concurrency='multithread',
                               runtime='notdist', helper_op='count', helper_op_mode='naexists')
    helper_config_test_setting(mode='lazy', concurrency='multithread',
                               runtime='notdist', helper_op='count', helper_op_mode='nonnumeric')


def test_multiprocess_notdist_count():
    helper_config_test_setting(mode='lazy', concurrency='multiprocess',
                               runtime='notdist', helper_op='count', helper_op_mode='basic')
    helper_config_test_setting(mode='lazy', concurrency='multiprocess',
                               runtime='notdist', helper_op='count', helper_op_mode='naexists')
    helper_config_test_setting(mode='lazy', concurrency='multiprocess',
                               runtime='notdist', helper_op='count', helper_op_mode='nonnumeric')


def test_ray_notdist_count():
    helper_config_test_setting(mode='lazy', concurrency='ray',
                               runtime='notdist', helper_op='count', helper_op_mode='basic')
    helper_config_test_setting(mode='lazy', concurrency='ray',
                               runtime='notdist', helper_op='count', helper_op_mode='naexists')
    helper_config_test_setting(mode='lazy', concurrency='ray',
                               runtime='notdist', helper_op='count', helper_op_mode='nonnumeric')


# ========== TEST MEAN ==========


def helper_mean(mode='basic'):
    list_axis = [0, 1]
    list_skipna = [False, True]
    list_numeric_only = [False, True]

    if mode == 'naexists':
        numpy_datas = helper_naexists_data_gen()
        for prod in product(numpy_datas, list_axis, list_skipna, list_numeric_only):
            helper_op_pd_testing(
                prod[0], 'mean', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': prod[3]})
    elif mode == 'nonnumeric':
        # numpy_data with non-numeric data
        numpy_datas = helper_naexists_data_gen()
        # stack new non-numeric column, only mean for numeric_only=True (doesn't make sense to mean non-numeric ones)
        df_datas_col = helper_data_concat_nonnumeric(numpy_datas, 1)
        for prod in product(df_datas_col, list_axis, list_skipna):
            helper_op_pd_testing(
                prod[0], 'mean', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': True})
        # stack new non-numeric row, only mean for numeric_only=True (doesn't make sense to mean non-numeric ones)
        df_datas_row = helper_data_concat_nonnumeric(numpy_datas, 0)
        for prod in product(df_datas_row, list_axis, list_skipna):
            helper_op_pd_testing(
                prod[0], 'mean', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': True})
    else:
        # Basic numpy_datas
        numpy_datas = [np.arange(9).reshape(3, 3), np.arange(20).reshape(
            4, 5), np.arange(400).reshape(20, 20), np.arange(500).reshape(25, 20)]
        for prod in product(numpy_datas, list_axis, list_skipna, list_numeric_only):
            helper_op_pd_testing(
                prod[0], 'mean', {'axis': prod[1], 'skipna': prod[2], 'numeric_only': prod[3]})


def test_multithread_notdist_mean():
    helper_config_test_setting(mode='lazy', concurrency='multithread',
                               runtime='notdist', helper_op='mean', helper_op_mode='basic')
    helper_config_test_setting(mode='lazy', concurrency='multithread',
                               runtime='notdist', helper_op='mean', helper_op_mode='naexists')
    helper_config_test_setting(mode='lazy', concurrency='multithread',
                               runtime='notdist', helper_op='mean', helper_op_mode='nonnumeric')


def test_multiprocess_notdist_mean():
    helper_config_test_setting(mode='lazy', concurrency='multitprocess',
                               runtime='notdist', helper_op='mean', helper_op_mode='basic')
    helper_config_test_setting(mode='lazy', concurrency='multitprocess',
                               runtime='notdist', helper_op='mean', helper_op_mode='naexists')
    helper_config_test_setting(mode='lazy', concurrency='multitprocess',
                               runtime='notdist', helper_op='mean', helper_op_mode='nonnumeric')


def test_ray_notdist_mean():
    helper_config_test_setting(mode='lazy', concurrency='ray',
                               runtime='notdist', helper_op='mean', helper_op_mode='basic')
    helper_config_test_setting(mode='lazy', concurrency='ray',
                               runtime='notdist', helper_op='mean', helper_op_mode='naexists')
    helper_config_test_setting(mode='lazy', concurrency='ray',
                               runtime='notdist', helper_op='mean', helper_op_mode='nonnumeric')

# ========== TEST MEDIAN ==========


def helper_median(mode='basic'):
    list_axis = [0, 1]
    list_skipna = [False, True]
    list_numeric_only = [False, True]

    if mode == 'naexists':
        numpy_datas = helper_naexists_data_gen()
        for prod in product(numpy_datas, list_axis, list_skipna, list_numeric_only):
            helper_op_pd_testing(prod[0], 'median', {
                                 'axis': prod[1], 'skipna': prod[2], 'numeric_only': prod[3]})
    elif mode == 'nonnumeric':
        # numpy_data with non-numeric data
        numpy_datas = helper_naexists_data_gen()
        # stack new non-numeric column, only mean for numeric_only=True (doesn't make sense to median non-numeric ones)
        df_datas_col = helper_data_concat_nonnumeric(numpy_datas, 1)
        for prod in product(df_datas_col, list_axis, list_skipna):
            helper_op_pd_testing(prod[0], 'median', {
                                 'axis': prod[1], 'skipna': prod[2], 'numeric_only': True})
        # stack new non-numeric row, only mean for numeric_only=True (doesn't make sense to median non-numeric ones)
        df_datas_row = helper_data_concat_nonnumeric(numpy_datas, 0)
        for prod in product(df_datas_row, list_axis, list_skipna):
            helper_op_pd_testing(prod[0], 'median', {
                                 'axis': prod[1], 'skipna': prod[2], 'numeric_only': True})
    else:
        # Basic numpy_datas
        numpy_datas = [np.arange(9).reshape(3, 3), np.arange(20).reshape(
            4, 5), np.arange(400).reshape(20, 20), np.arange(500).reshape(25, 20)]
        for prod in product(numpy_datas, list_axis, list_skipna, list_numeric_only):
            helper_op_pd_testing(prod[0], 'median', {
                                 'axis': prod[1], 'skipna': prod[2], 'numeric_only': prod[3]})


def test_multithread_notdist_median():
    helper_config_test_setting(mode='lazy', concurrency='multithread',
                               runtime='notdist', helper_op='median', helper_op_mode='basic')
    helper_config_test_setting(mode='lazy', concurrency='multithread',
                               runtime='notdist', helper_op='median', helper_op_mode='naexists')
    helper_config_test_setting(mode='lazy', concurrency='multithread',
                               runtime='notdist', helper_op='median', helper_op_mode='nonnumeric')


def test_multiprocess_notdist_median():
    helper_config_test_setting(mode='lazy', concurrency='multiprocess',
                               runtime='notdist', helper_op='median', helper_op_mode='basic')
    helper_config_test_setting(mode='lazy', concurrency='multiprocess',
                               runtime='notdist', helper_op='median', helper_op_mode='naexists')
    helper_config_test_setting(mode='lazy', concurrency='multiprocess',
                               runtime='notdist', helper_op='median', helper_op_mode='nonnumeric')


def test_ray_notdist_median():
    helper_config_test_setting(mode='lazy', concurrency='ray',
                               runtime='notdist', helper_op='median', helper_op_mode='basic')
    helper_config_test_setting(mode='lazy', concurrency='ray',
                               runtime='notdist', helper_op='median', helper_op_mode='naexists')
    helper_config_test_setting(mode='lazy', concurrency='ray',
                               runtime='notdist', helper_op='median', helper_op_mode='nonnumeric')
