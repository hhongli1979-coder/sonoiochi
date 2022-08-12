import mindspore.pandas as mpd
from mindspore.pandas.compiler.query_plan import Operator
import pandas as pd
import numpy as np
from mindspore import log as logger
from itertools import product

def helper_op_pd_testing(data, op_name, kwargs):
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
        assert(False) # Mismatch type


def helper_sum(mode='basic'):
    list_axis = [0, 1]
    list_skipna = [False, True]
    list_numeric_only = [False, True]
    list_min_count = [0, 2, 5]

    if mode == 'naexists':
        # numpy_data with NaN
        numpy_datas = [np.arange(9).reshape(3,3), np.arange(20).reshape(4,5), np.arange(400).reshape(20,20), np.arange(500).reshape(25,20)]
        # TODO: Want to capture skipna=True-False, and min_count threshold activated or not
    elif mode == 'nonnumeric':
        # numpy_data with non-numeric data
        numpy_datas = [np.arange(9).reshape(3,3), np.arange(20).reshape(4,5), np.arange(400).reshape(20,20), np.arange(500).reshape(25,20)]
        # TODO: Non-numeric for whole column when axis=0, row when axis=1
    else:
        # Basic numpy_datas
        numpy_datas = [np.arange(9).reshape(3,3), np.arange(20).reshape(4,5), np.arange(400).reshape(20,20), np.arange(500).reshape(25,20)]
    
    for prod in product(numpy_datas, list_axis, list_skipna, list_numeric_only, list_min_count):
        helper_op_pd_testing(prod[0], 'sum', {'axis':prod[1], 'skipna':prod[2], 'numeric_only':prod[3], 'min_count':prod[4]})

    




def test_multithread_notdist_sum_basic():
    mpd.config.mode = 'lazy'
    mpd.config.concurrency = 'multithread'
    mpd.config.runtime = 'notdist'

    list_of_partition_shapes = [(1, 1), (2, 2), (4, 1), (1, 4), (16, 16)]
    for part_shape in list_of_partition_shapes:
        mpd.config.partition_shape = part_shape
        helper_sum('basic')

def test_multithread_notdist_sum_naexists():
    mpd.config.mode = 'lazy'
    mpd.config.concurrency = 'multithread'
    mpd.config.runtime = 'notdist'

    list_of_partition_shapes = [(1, 1), (2, 2), (4, 1), (1, 4), (16, 16)]
    for part_shape in list_of_partition_shapes:
        mpd.config.partition_shape = part_shape
        helper_sum('naexists')

def test_multithread_notdist_sum_nonnumeric():
    mpd.config.mode = 'lazy'
    mpd.config.concurrency = 'multithread'
    mpd.config.runtime = 'notdist'

    list_of_partition_shapes = [(1, 1), (2, 2), (4, 1), (1, 4), (16, 16)]
    for part_shape in list_of_partition_shapes:
        mpd.config.partition_shape = part_shape
        helper_sum('nonnumeric')

def test_multiprocess_notdist_sum_basic():
    mpd.config.mode = 'lazy'
    mpd.config.concurrency = 'multiprocess'
    mpd.config.runtime = 'notdist'

    list_of_partition_shapes = [(1, 1), (2, 2), (4, 1), (1, 4), (16, 16)]
    for part_shape in list_of_partition_shapes:
        mpd.config.partition_shape = part_shape
        helper_sum('basic')

def test_multiprocess_notdist_sum_naexists():
    mpd.config.mode = 'lazy'
    mpd.config.concurrency = 'multiprocess'
    mpd.config.runtime = 'notdist'

    list_of_partition_shapes = [(1, 1), (2, 2), (4, 1), (1, 4), (16, 16)]
    for part_shape in list_of_partition_shapes:
        mpd.config.partition_shape = part_shape
        helper_sum('naexists')

def test_multiprocess_notdist_sum_nonnumeric():
    mpd.config.mode = 'lazy'
    mpd.config.concurrency = 'multiprocess'
    mpd.config.runtime = 'notdist'

    list_of_partition_shapes = [(1, 1), (2, 2), (4, 1), (1, 4), (16, 16)]
    for part_shape in list_of_partition_shapes:
        mpd.config.partition_shape = part_shape
        helper_sum('nonnumeric')

def test_ray_notdist_sum_basic():
    mpd.config.mode = 'lazy'
    mpd.config.concurrency = 'ray'
    mpd.config.runtime = 'notdist'

    list_of_partition_shapes = [(1, 1), (2, 2), (4, 1), (1, 4), (16, 16)]
    for part_shape in list_of_partition_shapes:
        mpd.config.partition_shape = part_shape
        helper_sum('basic')

def test_ray_notdist_sum_naexists():
    mpd.config.mode = 'lazy'
    mpd.config.concurrency = 'ray'
    mpd.config.runtime = 'notdist'

    list_of_partition_shapes = [(1, 1), (2, 2), (4, 1), (1, 4), (16, 16)]
    for part_shape in list_of_partition_shapes:
        mpd.config.partition_shape = part_shape
        helper_sum('naexists')

def test_ray_notdist_sum_nonnumeric():
    mpd.config.mode = 'lazy'
    mpd.config.concurrency = 'ray'
    mpd.config.runtime = 'notdist'

    list_of_partition_shapes = [(1, 1), (2, 2), (4, 1), (1, 4), (16, 16)]
    for part_shape in list_of_partition_shapes:
        mpd.config.partition_shape = part_shape
        helper_sum('nonnumeric')
