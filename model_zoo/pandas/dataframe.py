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
    ds.config.set_num_parallel_workers(2)
    #df = ds.read_csv(["test.csv"])
    df = ds.read_csv(["test.csv", "test2.csv"])
    #df = ds.read_csv(["test.csv", "test2.csv", "test3.csv", "test4.csv"])
    #df = df.mean()
    de_result =df.compute()
    #print("DE Result1 is ", de_result)
    df = pd.read_csv("test.csv")
    df = df.mean(axis=0)
    print("pandas result1 is", df)

    df = ds.read_csv(["test2.csv"])
    #df = ds.read_csv(["test.csv", "test2.csv"])
    df = df.mean()
    de_result =df.compute()
    print("DE Result2 is ", de_result)
    df = pd.read_csv("test2.csv")
    df = df.mean(axis=0)
    print("pandas result2 is", df)


create_dataframe()
