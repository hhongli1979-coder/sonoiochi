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
# ==============================================================================
"""
Test Kinetics700 dataset operators
"""
import pytest

import mindspore.dataset as ds
import mindspore.dataset.vision.c_transforms as vision
from mindspore import log as logger

DATA_DIR = "../data/dataset/testKinetics700Data"


def test_kinetics700_basic():
    """
    Feature: Kinetics700
    Description: test basic usage of Kinetics700
    Expectation: the dataset is as expected
    """
    logger.info("Test Case basic")
    # define parameters
    repeat_count = 1

    # apply dataset operations
    data1 = ds.Kinetics700Dataset(DATA_DIR, frames_per_clip=5, step_between_clips=3)
    data1 = data1.repeat(repeat_count)

    num_iter = 0
    # each data is a dictionary
    for _ in data1.create_dict_iterator(num_epochs=1, output_numpy=True):
        # in this example, each dictionary has keys "video", "audio" and "label"
        num_iter += 1

    logger.info("Number of data in data1: {}".format(num_iter))
    assert num_iter == 28


def test_kinetics700_extensions():
    """
    Feature: Kinetics700
    Description: test basic usage of Kinetics700
    Expectation: the dataset is as expected
    """
    logger.info("Test Case basic")

    data2 = ds.Kinetics700Dataset(DATA_DIR, frames_per_clip=5, step_between_clips=3, extensions=['.mp4'])
    num_iter = 0
    video_shape = []
    # each data is a dictionary
    for item in data2.create_dict_iterator(num_epochs=1, output_numpy=True):
        video_shape.append(item["video"].shape)
        num_iter += 1
    logger.info("Number of data in data2: {}".format(num_iter))
    assert num_iter == 28
    for i in range(num_iter):
        assert video_shape[i][0] == 5
        assert video_shape[i][3] == 3


def test_kinetics700_usage():
    """
    Feature: Kinetics700
    Description: test usage of Kinetics700
    Expectation: the dataset is as expected
    """
    logger.info("Test Case usage")

    data1 = ds.Kinetics700Dataset(DATA_DIR, frames_per_clip=5, step_between_clips=3, usage='train')
    num_iter = 0
    for _ in data1.create_dict_iterator(num_epochs=1, output_numpy=True):
        num_iter += 1
    logger.info("Number of data in data1: {}".format(num_iter))
    assert num_iter == 14

    data2 = ds.Kinetics700Dataset(DATA_DIR, frames_per_clip=5, step_between_clips=3, usage='valid')
    num_iter = 0
    for _ in data2.create_dict_iterator(num_epochs=1, output_numpy=True):
        num_iter += 1
    logger.info("Number of data in data2: {}".format(num_iter))
    assert num_iter == 7

    data3 = ds.Kinetics700Dataset(DATA_DIR, frames_per_clip=5, step_between_clips=3, usage='test')
    num_iter = 0
    for _ in data3.create_dict_iterator(num_epochs=1, output_numpy=True):
        num_iter += 1
    logger.info("Number of data in data3: {}".format(num_iter))
    assert num_iter == 7


def test_kinetics700_step_between_clips():
    """
    Feature: Kinetics700
    Description: test step_between_clips usage of Kinetics700
    Expectation: the dataset is as expected
    """
    logger.info("Test Case step_between_clips")
    # define parameters
    repeat_count = 1

    # apply dataset operations
    data1 = ds.Kinetics700Dataset(DATA_DIR, frames_per_clip=5, step_between_clips=3)
    data1 = data1.repeat(repeat_count)

    num_iter = 0
    # each data is a dictionary
    for _ in data1.create_dict_iterator(num_epochs=1, output_numpy=True):
        # in this example, each dictionary has keys "video", "audio" and "label"
        num_iter += 1

    logger.info("Number of data in data1: {}".format(num_iter))
    assert num_iter == 28


def test_kinetics700_num_samples():
    """
    Feature: Kinetics700
    Description: test basic usage of Kinetics700
    Expectation: the dataset is as expected
    """
    logger.info("Test Case num_samples")
    # define parameters
    repeat_count = 1

    # apply dataset operations
    data1 = ds.Kinetics700Dataset(DATA_DIR,
                                  frames_per_clip=5,
                                  frame_rate=20,
                                  step_between_clips=2,
                                  num_samples=10,
                                  num_parallel_workers=2)
    data1 = data1.repeat(repeat_count)

    num_iter = 0
    # each data is a dictionary
    for _ in data1.create_dict_iterator(num_epochs=1, output_numpy=True):
        # in this example, each dictionary has keys "video", "audio" and "label"
        num_iter += 1

    logger.info("Number of data in data1: {}".format(num_iter))
    assert num_iter == 10

    random_sampler = ds.RandomSampler(num_samples=3, replacement=True)
    data2 = ds.Kinetics700Dataset(DATA_DIR,
                                  frames_per_clip=5,
                                  frame_rate=20,
                                  step_between_clips=2,
                                  num_parallel_workers=2,
                                  sampler=random_sampler)

    num_iter = 0
    for _ in data2.create_dict_iterator(num_epochs=1, output_numpy=True):
        num_iter += 1

    assert num_iter == 3

    random_sampler = ds.RandomSampler(num_samples=3, replacement=False)
    data3 = ds.Kinetics700Dataset(DATA_DIR,
                                  frames_per_clip=5,
                                  frame_rate=20,
                                  step_between_clips=2,
                                  num_parallel_workers=2,
                                  sampler=random_sampler)

    num_iter = 0
    for _ in data3.create_dict_iterator(num_epochs=1, output_numpy=True):
        num_iter += 1

    assert num_iter == 3


def test_kinetics700_num_shards():
    """
    Feature: Kinetics700
    Description: test basic usage of Kinetics700
    Expectation: the dataset is as expected
    """
    logger.info("Test Case numShards")
    # define parameters
    repeat_count = 1

    # apply dataset operations
    data1 = ds.Kinetics700Dataset(DATA_DIR,
                                  frames_per_clip=5,
                                  frame_rate=20,
                                  step_between_clips=3,
                                  num_shards=2,
                                  shard_id=1)
    data1 = data1.repeat(repeat_count)

    num_iter = 0
    # each data is a dictionary
    for _ in data1.create_dict_iterator(num_epochs=1, output_numpy=True):
        # in this example, each dictionary has keys "video", "audio" and "label"
        num_iter += 1
    logger.info("Number of data in data1: {}".format(num_iter))
    assert num_iter == 8


def test_kinetics700_shard_id():
    """
    Feature: Kinetics700
    Description: test basic usage of Kinetics700
    Expectation: the dataset is as expected
    """
    logger.info("Test Case withShardID")
    # define parameters
    repeat_count = 1

    # apply dataset operations
    data1 = ds.Kinetics700Dataset(DATA_DIR,
                                  frames_per_clip=5,
                                  frame_rate=20,
                                  step_between_clips=3,
                                  num_shards=2,
                                  shard_id=0)
    data1 = data1.repeat(repeat_count)

    num_iter = 0
    # each data is a dictionary
    for _ in data1.create_dict_iterator(num_epochs=1, output_numpy=True):
        # in this example, each dictionary has keys "video", "audio" and "label"
        num_iter += 1
    logger.info("Number of data in data1: {}".format(num_iter))
    assert num_iter == 8


def test_kinetics700_no_shuffle():
    """
    Feature: Kinetics700
    Description: test basic usage of Kinetics700
    Expectation: the dataset is as expected
    """
    logger.info("Test Case noShuffle")
    # define parameters
    repeat_count = 1

    # apply dataset operations
    data1 = ds.Kinetics700Dataset(DATA_DIR, frames_per_clip=5, frame_rate=20, step_between_clips=3, shuffle=False)
    data1 = data1.repeat(repeat_count)

    num_iter = 0
    # each data is a dictionary
    for _ in data1.create_dict_iterator(num_epochs=1, output_numpy=True):
        # in this example, each dictionary has keys "video", "audio" and "label"
        num_iter += 1

    logger.info("Number of data in data1: {}".format(num_iter))
    assert num_iter == 16


def test_kinetics700_extra_shuffle():
    """
    Feature: Kinetics700
    Description: test basic usage of Kinetics700
    Expectation: the dataset is as expected
    """
    logger.info("Test Case extra_shuffle")
    # define parameters
    repeat_count = 2

    # apply dataset operations
    data1 = ds.Kinetics700Dataset(DATA_DIR, frames_per_clip=5, frame_rate=20, step_between_clips=3, shuffle=True)
    data1 = data1.shuffle(buffer_size=5)
    data1 = data1.repeat(repeat_count)

    num_iter = 0
    # each data is a dictionary
    for _ in data1.create_dict_iterator(num_epochs=1, output_numpy=True):
        # in this example, each dictionary has keys "video", "audio" and "label"
        num_iter += 1
    logger.info("Number of data in data1: {}".format(num_iter))
    assert num_iter == 32


def test_sequential_sampler():
    """
    Feature: Kinetics700
    Description: test basic usage of Kinetics700
    Expectation: the dataset is as expected
    """
    logger.info("Test Case SequentialSampler")
    # define parameters
    repeat_count = 1
    # apply dataset operations
    sampler = ds.SequentialSampler(num_samples=10)
    data1 = ds.Kinetics700Dataset(DATA_DIR, frames_per_clip=5, frame_rate=20, step_between_clips=3, sampler=sampler)
    data1 = data1.repeat(repeat_count)
    result = []
    num_iter = 0
    # each data is a dictionary
    for item in data1.create_dict_iterator(num_epochs=1, output_numpy=True):
        # in this example, each dictionary has keys "video", "audio" and "label"
        result.append(item["label"])
        num_iter += 1

    assert num_iter == 10
    logger.info("Result: {}".format(result))


def test_random_sampler():
    """
    Feature: Kinetics700
    Description: test basic usage of Kinetics700
    Expectation: the dataset is as expected
    """
    logger.info("Test Case RandomSampler")
    # define parameters
    repeat_count = 1

    # apply dataset operations
    sampler = ds.RandomSampler()
    data1 = ds.Kinetics700Dataset(DATA_DIR, frames_per_clip=5, frame_rate=20, step_between_clips=3, sampler=sampler)
    data1 = data1.repeat(repeat_count)

    num_iter = 0
    # each data is a dictionary
    for _ in data1.create_dict_iterator(num_epochs=1, output_numpy=True):
        # in this example, each dictionary has keys "video", "audio" and "label"
        num_iter += 1
    logger.info("Number of data in data1: {}".format(num_iter))
    assert num_iter == 16


def test_distributed_sampler():
    """
    Feature: Kinetics700
    Description: test basic usage of Kinetics700
    Expectation: the dataset is as expected
    """
    logger.info("Test Case DistributedSampler")
    # define parameters
    repeat_count = 1

    # apply dataset operations
    sampler = ds.DistributedSampler(2, 1)
    data1 = ds.Kinetics700Dataset(DATA_DIR, frames_per_clip=5, frame_rate=20, step_between_clips=3, sampler=sampler)
    data1 = data1.repeat(repeat_count)

    num_iter = 0
    # each data is a dictionary
    for _ in data1.create_dict_iterator(num_epochs=1, output_numpy=True):
        # in this example, each dictionary has keys "video", "audio" and "label"
        num_iter += 1
    logger.info("Number of data in data1: {}".format(num_iter))
    assert num_iter == 8


def test_pk_sampler():
    """
    Feature: Kinetics700
    Description: test basic usage of Kinetics700
    Expectation: the dataset is as expected
    """
    logger.info("Test Case PKSampler")
    # define parameters
    repeat_count = 1

    # apply dataset operations
    sampler = ds.PKSampler(1)
    data1 = ds.Kinetics700Dataset(DATA_DIR, frames_per_clip=5, frame_rate=20, step_between_clips=2, sampler=sampler)
    data1 = data1.repeat(repeat_count)

    num_iter = 0
    # each data is a dictionary
    for _ in data1.create_dict_iterator(num_epochs=1, output_numpy=True):
        # in this example, each dictionary has keys "video", "audio" and "label"
        num_iter += 1
    logger.info("Number of data in data1: {}".format(num_iter))
    assert num_iter == 4


def test_kinetics700_zip():
    """
    Feature: Kinetics700
    Description: test basic usage of Kinetics700
    Expectation: the dataset is as expected
    """
    logger.info("Test Case zip")
    # define parameters
    repeat_count = 2

    # apply dataset operations
    data1 = ds.Kinetics700Dataset(DATA_DIR, frames_per_clip=5, frame_rate=20, step_between_clips=2, num_samples=10)
    data2 = ds.Kinetics700Dataset(DATA_DIR, frames_per_clip=5, frame_rate=20, step_between_clips=2, num_samples=10)

    data1 = data1.repeat(repeat_count)
    # rename dataset2 for no conflict
    data2 = data2.rename(input_columns=["video", "audio", "label"], output_columns=["video1", "audio1", "label1"])
    data3 = ds.zip((data1, data2))

    num_iter = 0
    # each data is a dictionary
    for _ in data3.create_dict_iterator(num_epochs=1, output_numpy=True):
        # in this example, each dictionary has keys "video", "audio" and "label"
        num_iter += 1

    logger.info("Number of data in data1: {}".format(num_iter))
    assert num_iter == 10


def test_kinetics700_exception():
    """
    Feature: Kinetics700
    Description:  test error cases for Kinetics700
    Expectation: throw exception correctly
    """
    logger.info("Test kinetics700 exception")

    error_msg_1 = "sampler and shuffle cannot be specified at the same time"
    with pytest.raises(RuntimeError, match=error_msg_1):
        ds.Kinetics700Dataset(DATA_DIR, frames_per_clip=5, shuffle=False, sampler=ds.PKSampler(3))

    error_msg_2 = "sampler and sharding cannot be specified at the same time"
    with pytest.raises(RuntimeError, match=error_msg_2):
        ds.Kinetics700Dataset(DATA_DIR, frames_per_clip=5, sampler=ds.PKSampler(3), num_shards=2, shard_id=0)

    error_msg_3 = "num_shards is specified and currently requires shard_id as well"
    with pytest.raises(RuntimeError, match=error_msg_3):
        ds.Kinetics700Dataset(DATA_DIR, frames_per_clip=5, num_shards=10)

    error_msg_4 = "shard_id is specified but num_shards is not"
    with pytest.raises(RuntimeError, match=error_msg_4):
        ds.Kinetics700Dataset(DATA_DIR, frames_per_clip=5, shard_id=0)

    error_msg_5 = "Input shard_id is not within the required interval"
    with pytest.raises(ValueError, match=error_msg_5):
        ds.Kinetics700Dataset(DATA_DIR, frames_per_clip=5, num_shards=5, shard_id=-1)
    with pytest.raises(ValueError, match=error_msg_5):
        ds.Kinetics700Dataset(DATA_DIR, frames_per_clip=5, num_shards=5, shard_id=5)
    with pytest.raises(ValueError, match=error_msg_5):
        ds.Kinetics700Dataset(DATA_DIR, frames_per_clip=5, num_shards=2, shard_id=5)

    error_msg_6 = "num_parallel_workers exceeds"
    with pytest.raises(ValueError, match=error_msg_6):
        ds.Kinetics700Dataset(DATA_DIR, frames_per_clip=5, shuffle=False, num_parallel_workers=0)
    with pytest.raises(ValueError, match=error_msg_6):
        ds.Kinetics700Dataset(DATA_DIR, frames_per_clip=5, shuffle=False, num_parallel_workers=256)
    with pytest.raises(ValueError, match=error_msg_6):
        ds.Kinetics700Dataset(DATA_DIR, frames_per_clip=5, shuffle=False, num_parallel_workers=-2)

    error_msg_7 = "Argument shard_id"
    with pytest.raises(TypeError, match=error_msg_7):
        ds.Kinetics700Dataset(DATA_DIR, frames_per_clip=5, num_shards=2, shard_id="0")

    error_msg_8 = "Argument frames_per_clip"
    with pytest.raises(TypeError):
        ds.Kinetics700Dataset(DATA_DIR, match=error_msg_8)

    def exception_func(item):
        raise Exception("Error occur!")

    error_msg_9 = "The corresponding data files"
    with pytest.raises(RuntimeError, match=error_msg_9):
        data = ds.Kinetics700Dataset(DATA_DIR, frames_per_clip=5)
        data = data.map(operations=vision.Decode(), input_columns=["video"], num_parallel_workers=1)
        data = data.map(operations=exception_func, input_columns=["video"], num_parallel_workers=1)
        for _ in data.__iter__():
            pass


if __name__ == '__main__':
    test_kinetics700_basic()
    test_kinetics700_usage()
    test_kinetics700_extensions()
    test_kinetics700_step_between_clips()
    test_kinetics700_num_samples()
    test_sequential_sampler()
    test_random_sampler()
    test_distributed_sampler()
    test_pk_sampler()
    test_kinetics700_num_shards()
    test_kinetics700_shard_id()
    test_kinetics700_no_shuffle()
    test_kinetics700_extra_shuffle()
    test_kinetics700_zip()
    test_kinetics700_exception()
