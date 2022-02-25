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
Test HMDB51 dataset operators
"""
import os
import pytest

import mindspore.dataset as ds
from mindspore import log as logger

DATA_DIR = "../data/dataset/testHMDB51Data"
SPLITS_DIR = os.path.join(DATA_DIR, 'splits')
VIDEOS_DIR = os.path.join(DATA_DIR, 'videos')

FRAMES = {
    'class_a_0': 78,
    'class_a_1': 85,
    'class_a_2': 99,
    'class_b_0': 46,
    'class_b_1': 55,
    'class_c_0': 57,
    'class_c_1': 116
}


def test_hmdb51_shape():
    """
    Feature: test_hmdb51_shape.
    Description: test hmdb51 data temporal dimension under fold 1 (default), step_between_clips=1.
    Expectation: temporal size matches equation t_sz=sum{frames} - num_of_videos * frame_per_clip.
    Fold Info:
    fold 1
    | Filename      | Not used(0)  | Train(1)  | Test(2) | frames |
    | ------------- | ---------------------------------- | ------ |
    | class_a_0.avi | 1                                  | 78     |
    | class_a_1.avi | 0                                  | 85     |
    | class_a_2.avi | 2                                  | 99     |
    | class_b_0.avi | 1                                  | 46     |
    | class_b_1.avi | 2                                  | 55     |
    | class_c_0.avi | 2                                  | 57     |
    | class_c_1.avi | 1                                  | 116    |
    """
    logger.info("Test HMDB51Dataset Op")
    # case 1: test fold 1, train mode. frame_per_clip: 10
    frame_per_clip = 10
    data = ds.HMDB51Dataset(VIDEOS_DIR, SPLITS_DIR, frame_per_clip, usage='train')
    num_iter = 0
    for d in data.create_dict_iterator(num_epochs=1):
        num_iter += 1
        assert d['video'].shape[0] == frame_per_clip
    assert num_iter == FRAMES.get("class_a_0") + FRAMES.get("class_b_0") + FRAMES.get("class_c_1") - 3 * frame_per_clip

    # case 2: test fold 1, train mode. frame_per_clip: 5
    frame_per_clip = 5
    data = ds.HMDB51Dataset(VIDEOS_DIR, SPLITS_DIR, frame_per_clip, usage='train')
    num_iter = 0
    for d in data.create_dict_iterator(num_epochs=1):
        num_iter += 1
        assert d['video'].shape[0] == frame_per_clip
    assert num_iter == FRAMES.get("class_a_0") + FRAMES.get("class_b_0") + FRAMES.get("class_c_1") - 3 * frame_per_clip


def test_hmdb51_basic():
    """
    Feature: test_hmdb51_basic.
    Description: validate HMDB51 Dataset, test under fold 1 (default).
    Expectation: get correct data.
    Fold Info:
    fold 1
    | Filename      | Not used(0)  | Train(1)  | Test(2) | frames |
    | ------------- | ---------------------------------- | ------ |
    | class_a_0.avi | 1                                  | 78     |
    | class_a_1.avi | 0                                  | 85     |
    | class_a_2.avi | 2                                  | 99     |
    | class_b_0.avi | 1                                  | 46     |
    | class_b_1.avi | 2                                  | 55     |
    | class_c_0.avi | 2                                  | 57     |
    | class_c_1.avi | 1                                  | 116    |
    """
    logger.info("Test HMDB51Dataset Op")

    # case 1: test fold 1, train mode
    data1 = ds.HMDB51Dataset(VIDEOS_DIR, SPLITS_DIR, 10, usage='train')
    num_iter1 = 0
    for _ in data1.create_dict_iterator(num_epochs=1):
        num_iter1 += 1
    assert num_iter1 == data1.get_dataset_size()

    # case 2: test repeat, train mode
    data2 = ds.HMDB51Dataset(VIDEOS_DIR, SPLITS_DIR, 10, usage='train')
    rep_data2 = data2.repeat(5)
    num_iter2 = 0
    for _ in rep_data2.create_dict_iterator(num_epochs=1):
        num_iter2 += 1
    assert num_iter2 == data2.get_dataset_size() * 5

    # case 3: test fold 1, test mode
    data3 = ds.HMDB51Dataset(VIDEOS_DIR, SPLITS_DIR, 10, usage='test')
    num_iter3 = 0
    for _ in data3.create_dict_iterator(num_epochs=1):
        num_iter3 += 1
    assert num_iter3 == data3.get_dataset_size()

    # case 4: test repeat, test mode
    data4 = ds.HMDB51Dataset(VIDEOS_DIR, SPLITS_DIR, 10, usage='test')
    rep_data4 = data4.repeat(5)
    num_iter4 = 0
    for _ in rep_data4.create_dict_iterator(num_epochs=1):
        num_iter4 += 1
    assert num_iter4 == data4.get_dataset_size() * 5


def test_hmdb51_split():
    """
    Feature: test_hmdb51_split.
    Description: Validate parameter 'fold' in HMDB51.
    Expectation: get correct data.
    Fold Info:
    fold 2
    | Filename      | Not used(0)  | Train(1)  | Test(2) | frames |
    | ------------- | ---------------------------------- | ------ |
    | class_a_0.avi | 2                                  | 78     |
    | class_a_1.avi | 1                                  | 85     |
    | class_a_2.avi | 0                                  | 99     |
    | class_b_0.avi | 2                                  | 46     |
    | class_b_1.avi | 1                                  | 55     |
    | class_c_0.avi | 1                                  | 57     |
    | class_c_1.avi | 2                                  | 116    |

    fold 3
    | Filename      | Not used(0)  | Train(1)  | Test(2) | frames |
    | ------------- | ---------------------------------- | ------ |
    | class_a_0.avi | 2                                  | 78     |
    | class_a_1.avi | 1                                  | 85     |
    | class_a_2.avi | 1                                  | 99     |
    | class_b_0.avi | 1                                  | 46     |
    | class_b_1.avi | 2                                  | 55     |
    | class_c_0.avi | 2                                  | 57     |
    | class_c_1.avi | 1                                  | 116    |
    """
    logger.info("Test HMDB51Dataset split")

    # case 1: test fold 1, train mode
    data1 = ds.HMDB51Dataset(VIDEOS_DIR, SPLITS_DIR, 10, fold=2, usage='train')
    num_iter1 = 0
    for _ in data1.create_dict_iterator(num_epochs=1):
        num_iter1 += 1
    fold2_train_size = data1.get_dataset_size()

    # case 2: test fold 1, test mode
    data2 = ds.HMDB51Dataset(VIDEOS_DIR, SPLITS_DIR, 10, fold=2, usage='test')
    num_iter2 = 0
    for _ in data2.create_dict_iterator(num_epochs=1):
        num_iter2 += 1
    fold2_test_size = data2.get_dataset_size()

    # case 3: test fold 3, train mode
    data3 = ds.HMDB51Dataset(VIDEOS_DIR, SPLITS_DIR, 10, fold=3, usage='train')
    num_iter3 = 0
    for _ in data3.create_dict_iterator(num_epochs=1):
        num_iter3 += 1
    fold3_train_size = data3.get_dataset_size()

    # case 4: test fold 3, test mode
    data4 = ds.HMDB51Dataset(VIDEOS_DIR, SPLITS_DIR, 10, fold=3, usage='test')
    num_iter4 = 0
    for _ in data4.create_dict_iterator(num_epochs=1):
        num_iter4 += 1
    fold3_test_size = data4.get_dataset_size()

    assert fold2_test_size != fold2_train_size
    assert fold2_test_size != fold3_test_size
    assert fold3_test_size != fold3_train_size


def test_hmdb51_pk_sampler_get_dataset_size():
    """
    Feature: test_hmdb51_pk_sampler_get_dataset_size.
    Description: Test HMDB51Dataset with PKSampler and get_dataset_size.
    Expectation: get correct data.
    """
    sampler = ds.PKSampler(3)
    data = ds.HMDB51Dataset(VIDEOS_DIR, SPLITS_DIR, 10, sampler=sampler)
    num_iter = 0
    ds_sz = data.get_dataset_size()
    for _ in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        num_iter += 1
    assert ds_sz == num_iter


def test_hmdb51_with_chained_sampler_get_dataset_size():
    """
    Feature: test_hmdb51_with_chained_sampler_get_dataset_size.
    Description: Test HMDB51Dataset with PKSampler chained with a SequentialSampler and get_dataset_size.
    Expectation: get correct data.
    """
    sampler = ds.SequentialSampler(start_index=0, num_samples=5)
    child_sampler = ds.PKSampler(4)
    sampler.add_child(child_sampler)
    data = ds.HMDB51Dataset(VIDEOS_DIR, SPLITS_DIR, 10, sampler=sampler)
    num_iter = 0
    ds_sz = data.get_dataset_size()
    for _ in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        num_iter += 1
    assert ds_sz == num_iter == 5


def test_hmdb51_exception_file_path():
    """
    Feature: test_hmdb51_exception_file_path.
    Description: Test HMDB51Dataset with invalid path.
    Expectation: Raise ValueError if path invalid.
    """
    def exception_func(item):
        raise Exception("Error occur!")

    try:
        data = ds.HMDB51Dataset("", SPLITS_DIR, 10, fold=1, usage='test')
        data = data.map(operations=exception_func, input_columns=["video"], num_parallel_workers=1)
        num_rows = 0
        for _ in data.create_dict_iterator(num_epochs=1):
            num_rows += 1
        assert False
    except ValueError as e:
        assert "folder" in str(e) and ("not exist" in str(e) or "permission denied" in str(e))

    try:
        data = ds.HMDB51Dataset(VIDEOS_DIR, "", 10, fold=1, usage='test')
        data = data.map(operations=exception_func, input_columns=["video"], num_parallel_workers=1)
        num_rows = 0
        for _ in data.create_dict_iterator(num_epochs=1):
            num_rows += 1
        assert False
    except ValueError as e:
        assert "folder" in str(e) and ("not exist" in str(e) or "permission denied" in str(e))


def test_hmdb51_exception():
    """
    Feature: test_hmdb51_exception.
    Description: Test error cases for HMDB51Dataset.
    Expectation: Raise corresponding error on invalid parameters.
    """
    logger.info("Test error cases for HMDB51Dataset")

    # Test fold not an element in {1, 2, 3}
    error_msg_3 = "Input fold is not within the required interval"
    with pytest.raises(ValueError, match=error_msg_3):
        ds.HMDB51Dataset(VIDEOS_DIR, SPLITS_DIR, 10, fold=4, usage='test')
    with pytest.raises(ValueError, match=error_msg_3):
        ds.HMDB51Dataset(VIDEOS_DIR, SPLITS_DIR, 10, fold=-1, usage='test')

    # Test frame_rate < 0
    error_msg_4 = "Input frame_rate is not within the required interval"
    with pytest.raises(ValueError, match=error_msg_4):
        ds.HMDB51Dataset(VIDEOS_DIR, SPLITS_DIR, 10, frame_rate=-1)

    # Test usage not an element in {'test', 'train', 'all'}
    error_msg_5 = r"Input usage is not within the valid set of \['train', 'test', 'all'\]\."
    with pytest.raises(ValueError, match=error_msg_5):
        ds.HMDB51Dataset(VIDEOS_DIR, SPLITS_DIR, 10, usage='any')


if __name__ == '__main__':
    test_hmdb51_basic()
    test_hmdb51_shape()
    test_hmdb51_split()
    test_hmdb51_pk_sampler_get_dataset_size()
    test_hmdb51_with_chained_sampler_get_dataset_size()
    test_hmdb51_exception()
    test_hmdb51_exception_file_path()
