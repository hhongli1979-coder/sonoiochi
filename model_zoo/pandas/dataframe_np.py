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
# ============================================================================
"""
create train or eval dataset.
"""
import os
import mindspore.common.dtype as mstype
import mindspore.dataset as ds
import mindspore.dataset.vision.c_transforms as C
import mindspore.dataset.transforms.c_transforms as C2
import pandas as pd
import numpy as np


def create_dataframe(num_parallel_workers=12):
    """
    create a train or eval imagenet2012 dataset for resnet50

    Args:
        dataset_path(string): the path of dataset.
        do_train(bool): whether dataset is used for train or eval.
        repeat_num(int): the repeat times of dataset. Default: 1
        batch_size(int): the batch size of dataset. Default: 32
        target(str): the device target. Default: Ascend
        distribute(bool): data for distribute or not. Default: False
        enable_cache(bool): whether tensor caching service is used for eval. Default: False
        cache_session_id(int): If enable_cache, cache session_id need to be provided. Default: None

    Returns:
        dataset
    """
    ds.config.set_factory_type("numpy_factory")
    print(ds.config.get_factory_type())
    ds.config.set_num_parallel_workers(2)
    df = ds.read_csv(["test.csv", "test2.csv"])
    df = df.mean(0)
    de_result =df.compute()
    print("DE two file mean result is ", de_result)
    df = pd.read_csv("test1a2.csv")
    df = df.mean(0)
    print("pandas two file mean result is ", df)
    df = pd.read_csv("test.csv")
    df = df.mean()
    print("pandas axis0 result is", df)
    df = ds.read_csv(["test.csv"])
    df = df.mean()
    de_result = df.compute()
    print("DE axis0 result is ", de_result)

    df = pd.read_csv("test.csv")
    df = df.mean(1)
    print("pandas axis1 result is", df)
    df = ds.read_csv(["test.csv"])
    df = df.mean(axis=1)
    de_result =df.compute()
    print("DE axis1 result is ", de_result)

    df = pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})
    df = df.mean()
    print("pandas dataframe mean: ", df)
    df = ds.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6]})
    df = df.mean()
    de_result = df.compute()
    print("DE dataframe mean: ", de_result)

    arr = np.random.rand(3, 5)
    df = pd.DataFrame(arr)
    df = df.mean()
    print("pandas dataframe mean: ", df)
    df = ds.DataFrame(arr)
    df = df.mean()
    de_result = df.compute()
    print("DE dataframe mean: ", de_result)

    df = pd.DataFrame([1,2,3,4,5,6,7,8])
    df = df.mean()
    print("pandas dataframe mean: ", df)
    df = ds.DataFrame([1,2,3,4,5,6,7,8])
    df = df.mean()
    de_result = df.compute()
    print("DE dataframe mean: ", de_result)


create_dataframe()
