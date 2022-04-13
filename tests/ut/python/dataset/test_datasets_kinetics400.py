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
import numpy as np

import mindspore.dataset as ds
from mindspore import log as logger

DATA_DIR = "../data/dataset/testKinetics400"


def test_kinetics400_basic():
    """
    Feature: test_kinetics400_basic.
    Description: test basic usage of Kinetics400Dataset.
    Expectation: get correct data.
    """
    logger.info("Test basic usage of Kinetics400Dataset")
    data1 = ds.Kinetics400Dataset(DATA_DIR, frames_per_clip=5, step_between_clips=3, extensions=['.mp4'])
    num_iter = 0
    video_shape = []
    for data in data1.create_dict_iterator(num_epochs=1, output_numpy=True):
        video_shape.append(data["video"].shape)
        num_iter += 1
    assert num_iter == 14
    for i in range(num_iter):
        assert video_shape[i][0] == 5
        assert video_shape[i][3] == 3


def test_kinetics400_basic_func():
    """
    Feature: test_kinetics400_basic.
    Description: Test basic func usage of Kinetics400Dataset.
    Expectation: get correct data.
    """
    logger.info("Test basic func usage of Kinetics400Dataset.")
    # case 1: test num_samples
    frames_per_clip = 7
    frame_rate = 25
    step_between_clips = 1
    data1 = ds.Kinetics400Dataset(DATA_DIR,
                                  frames_per_clip=frames_per_clip,
                                  step_between_clips=step_between_clips,
                                  frame_rate=frame_rate,
                                  num_samples=4)
    num_iter1 = 0
    for _ in data1.create_dict_iterator(num_epochs=1):
        num_iter1 += 1
    assert num_iter1 == 4

    # case 2: test repeat
    data2 = ds.Kinetics400Dataset(DATA_DIR, frames_per_clip=frames_per_clip, num_samples=5)
    data2 = data2.repeat(5)
    num_iter2 = 0
    for _ in data2.create_dict_iterator(num_epochs=1):
        num_iter2 += 1
    assert num_iter2 == 25

    # case 3: test get_col_names
    data3 = ds.Kinetics400Dataset(DATA_DIR, frames_per_clip=frames_per_clip)
    assert data3.get_col_names() == ["video", "audio", "label"]


def test_kinetics400_sequential_sampler():
    """
    Feature: test_kinetics400_dataset_size.
    Description: test Kinetics400Dataset with SequentialSampler.
    Expectation: get correct data.
    """
    logger.info("Test Kinetics400Dataset with SequentialSampler")

    num_samples = 5
    sampler = ds.SequentialSampler(num_samples=num_samples)
    data1 = ds.Kinetics400Dataset(DATA_DIR,
                                  frames_per_clip=3,
                                  step_between_clips=2,
                                  extensions=['.mp4'],
                                  sampler=sampler)
    data2 = ds.Kinetics400Dataset(DATA_DIR,
                                  frames_per_clip=3,
                                  step_between_clips=2,
                                  extensions=['.mp4'],
                                  shuffle=False,
                                  num_samples=num_samples)
    num_iter = 0
    for item1, item2 in zip(data1.create_dict_iterator(num_epochs=1, output_numpy=True),
                            data2.create_dict_iterator(num_epochs=1, output_numpy=True)):
        np.testing.assert_array_equal(item1["video"], item2["video"])
        num_iter += 1
    assert num_iter == num_samples


def test_kinetics400_exception():
    """
    Feature: test_kinetics400_exception.
    Description: test error cases for Kinetics400Dataset.
    Expectation: raise exception.
    """
    logger.info("Test error cases for Kinetics400Dataset")
    try:
        ds.Kinetics400Dataset(DATA_DIR, frames_per_clip=1, shuffle=False, sampler=ds.PKSampler(3))
    except RuntimeError as e:
        assert "sampler and shuffle cannot be specified at the same time" in str(e)

    try:
        ds.Kinetics400Dataset(DATA_DIR, frames_per_clip=0)
    except ValueError as e:
        assert "Input frames_per_clip is not within the required interval of" in str(e)

    try:
        ds.Kinetics400Dataset(DATA_DIR, frames_per_clip=2, step_between_clips=-1)
    except ValueError as e:
        assert "Input step_between_clips is not within the required interval of" in str(e)

    try:
        ds.Kinetics400Dataset(DATA_DIR, frames_per_clip=2, frame_rate=-1)
    except ValueError as e:
        assert "Input frame_rate is not within the required interval of" in str(e)


def test_kinetics400_getter():
    """
    Feature: test_kinetics400_getter.
    Description: test getter method of Kinetics400Dataset.
    Expectation: get correct data.
    """
    logger.info("Test getter method of Kinetics400Dataset")
    # case 1: test get_col_names
    data1 = ds.Kinetics400Dataset(DATA_DIR, frames_per_clip=4)
    assert data1.get_col_names() == ["video", "audio", "label"]

    # case 2: test get_dataset_size
    data2 = ds.Kinetics400Dataset(DATA_DIR, frames_per_clip=6, step_between_clips=2, frame_rate=18)
    assert data2.get_dataset_size() == 10

    # case 3: test type
    data3 = ds.Kinetics400Dataset(DATA_DIR, frames_per_clip=2)
    for data in data3.create_dict_iterator(num_epochs=1, output_numpy=True):
        video = data["video"]
        audio = data["audio"]
        label = data["label"]
        assert video.dtype == np.uint8
        assert audio.dtype == np.float32
        assert label.dtype == np.uint32


if __name__ == "__main__":
    test_kinetics400_basic()
    test_kinetics400_basic_func()
    test_kinetics400_sequential_sampler()
    test_kinetics400_exception()
    test_kinetics400_getter()
