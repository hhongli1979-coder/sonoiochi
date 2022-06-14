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
Test UCF101 dataset operators
"""
import pytest

import mindspore.dataset as ds
from mindspore import log as logger

DATA_DIR = "../data/dataset/testUCF101/data"
ANNOTATION_DIR = "../data/dataset/testUCF101/annotations"

FRAMES = {
    'video1': 27,
    'video2': 37,
    'video3': 31,
    'video4': 39,
}


def test_ucf101_shape():
    """
    Feature: test_UCF101_shape.
    Description: test UCF101 data temporal dimension under fold 1 (default), step_between_clips=1.
    Expectation: temporal size matches equation t_sz=sum{frames} - num_of_videos * (frame_per_clip - 1).
    Fold Info:
    fold 1
    | Filename       | Not used(0)  | Train(1)  | Test(2) | frames |
    | -------------- | ---------------------------------- | ------ |
    | class_1/27.avi | 1                                  | 27     |
    | class_1/31.avi | 2                                  | 31     |
    | class_2/37.avi | 1                                  | 37     |
    | class_2/39.avi | 2                                  | 39     |
    """
    logger.info("Test UCF101Dataset Op")
    # case 1: test fold 1, train mode. frame_per_clip: 10
    frame_per_clip = 10
    data = ds.UCF101Dataset(DATA_DIR, ANNOTATION_DIR, frame_per_clip, usage='train')
    num_iter = 0
    for d in data.create_dict_iterator(num_epochs=1):
        num_iter += 1
        assert d['video'].shape[0] == frame_per_clip
    assert num_iter == FRAMES.get("video1") + FRAMES.get("video2") - 2 * (frame_per_clip - 1)

    # case 2: test fold 1, train mode. frame_per_clip: 5
    frame_per_clip = 5
    data = ds.UCF101Dataset(DATA_DIR, ANNOTATION_DIR, frame_per_clip, usage='train')
    num_iter = 0
    for d in data.create_dict_iterator(num_epochs=1):
        num_iter += 1
        assert d['video'].shape[0] == frame_per_clip
    assert num_iter == FRAMES.get("video1") + FRAMES.get("video2") - 2 * (frame_per_clip - 1)


def test_ucf101_basic():
    """
    Feature: test_UCF101_basic.
    Description: validate UCF101 Dataset, test under fold 1 (default).
    Expectation: get correct data.
    Fold Info:
    fold 1
    | Filename       | Not used(0)  | Train(1)  | Test(2) | frames |
    | -------------- | ---------------------------------- | ------ |
    | class_1/27.avi | 1                                  | 27     |
    | class_1/31.avi | 2                                  | 31     |
    | class_2/37.avi | 1                                  | 37     |
    | class_2/39.avi | 2                                  | 39     |
    """
    logger.info("Test UCF101Dataset Op")

    # case 1: test fold 1, train mode
    data1 = ds.UCF101Dataset(DATA_DIR, ANNOTATION_DIR, 10, usage='train')
    num_iter1 = 0
    for _ in data1.create_dict_iterator(num_epochs=1):
        num_iter1 += 1
    assert num_iter1 == data1.get_dataset_size()

    # case 2: test repeat, train mode
    data2 = ds.UCF101Dataset(DATA_DIR, ANNOTATION_DIR, 10, usage='train')
    rep_data2 = data2.repeat(5)
    num_iter2 = 0
    for _ in rep_data2.create_dict_iterator(num_epochs=1):
        num_iter2 += 1
    assert num_iter2 == data2.get_dataset_size() * 5

    # case 3: test fold 1, test mode
    data3 = ds.UCF101Dataset(DATA_DIR, ANNOTATION_DIR, 10, usage='test')
    num_iter3 = 0
    for _ in data3.create_dict_iterator(num_epochs=1):
        num_iter3 += 1
    assert num_iter3 == data3.get_dataset_size()

    # case 4: test repeat, test mode
    data4 = ds.UCF101Dataset(DATA_DIR, ANNOTATION_DIR, 10, usage='test')
    rep_data4 = data4.repeat(5)
    num_iter4 = 0
    for _ in rep_data4.create_dict_iterator(num_epochs=1):
        num_iter4 += 1
    assert num_iter4 == data4.get_dataset_size() * 5


def test_ucf101_split():
    """
    Feature: test_UCF101_split.
    Description: Validate parameter 'fold' in UCF101.
    Expectation: get correct data.
    Fold Info:
    fold 2
    | Filename       | Not used(0)  | Train(1)  | Test(2) | frames |
    | -------------- | ---------------------------------- | ------ |
    | class_1/27.avi | 1                                  | 27     |
    | class_1/31.avi | 1                                  | 31     |
    | class_2/37.avi | 2                                  | 37     |
    | class_2/39.avi | 2                                  | 39     |

    Fold Info:
    fold 3
    | Filename       | Not used(0)  | Train(1)  | Test(2) | frames |
    | -------------- | ---------------------------------- | ------ |
    | class_1/27.avi | 1                                  | 27     |
    | class_1/31.avi | 0                                  | 31     |
    | class_2/37.avi | 2                                  | 37     |
    | class_2/39.avi | 1                                  | 39     |
    """
    logger.info("Test UCF101Dataset split")

    # case 1: test fold 1, train mode
    data1 = ds.UCF101Dataset(DATA_DIR, ANNOTATION_DIR, 10, fold=2, usage='train')
    num_iter1 = 0
    for _ in data1.create_dict_iterator(num_epochs=1):
        num_iter1 += 1
    fold2_train_size = data1.get_dataset_size()

    # case 2: test fold 1, test mode
    data2 = ds.UCF101Dataset(DATA_DIR, ANNOTATION_DIR, 10, fold=2, usage='test')
    num_iter2 = 0
    for _ in data2.create_dict_iterator(num_epochs=1):
        num_iter2 += 1
    fold2_test_size = data2.get_dataset_size()

    # case 3: test fold 3, train mode
    data3 = ds.UCF101Dataset(DATA_DIR, ANNOTATION_DIR, 10, fold=3, usage='train')
    num_iter3 = 0
    for _ in data3.create_dict_iterator(num_epochs=1):
        num_iter3 += 1
    fold3_train_size = data3.get_dataset_size()

    # case 4: test fold 3, test mode
    data4 = ds.UCF101Dataset(DATA_DIR, ANNOTATION_DIR, 10, fold=3, usage='test')
    num_iter4 = 0
    for _ in data4.create_dict_iterator(num_epochs=1):
        num_iter4 += 1
    fold3_test_size = data4.get_dataset_size()

    assert fold2_test_size != fold2_train_size
    assert fold2_test_size != fold3_test_size
    assert fold3_test_size != fold3_train_size


def test_ucf101_pk_sampler_get_dataset_size():
    """
    Feature: test_UCF101_pk_sampler_get_dataset_size.
    Description: Test UCF101Dataset with PKSampler and get_dataset_size.
    Expectation: get correct data.
    """
    sampler = ds.PKSampler(3)
    data = ds.UCF101Dataset(DATA_DIR, ANNOTATION_DIR, 10, sampler=sampler)
    num_iter = 0
    ds_sz = data.get_dataset_size()
    for _ in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        num_iter += 1
    assert ds_sz == num_iter


def test_ucf101_with_chained_sampler_get_dataset_size():
    """
    Feature: test_UCF101_with_chained_sampler_get_dataset_size.
    Description: Test UCF101Dataset with PKSampler chained with a SequentialSampler and get_dataset_size.
    Expectation: get correct data.
    """
    sampler = ds.SequentialSampler(start_index=0, num_samples=5)
    child_sampler = ds.PKSampler(4)
    sampler.add_child(child_sampler)
    data = ds.UCF101Dataset(DATA_DIR, ANNOTATION_DIR, 10, sampler=sampler)
    num_iter = 0
    ds_sz = data.get_dataset_size()
    for _ in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        num_iter += 1
    assert ds_sz == num_iter == 5


def test_ucf101_exception_file_path():
    """
    Feature: test_UCF101_exception_file_path.
    Description: Test UCF101Dataset with invalid path.
    Expectation: Raise ValueError if path invalid.
    """
    def exception_func(item):
        raise Exception("Error occur!")

    try:
        data = ds.UCF101Dataset("", ANNOTATION_DIR, 10, fold=1, usage='test')
        data = data.map(operations=exception_func, input_columns=["video"], num_parallel_workers=1)
        num_rows = 0
        for _ in data.create_dict_iterator(num_epochs=1):
            num_rows += 1
        assert False
    except ValueError as e:
        assert "folder" in str(e) and ("not exist" in str(e) or "permission denied" in str(e))

    try:
        data = ds.UCF101Dataset(DATA_DIR, "", 10, fold=1, usage='test')
        data = data.map(operations=exception_func, input_columns=["video"], num_parallel_workers=1)
        num_rows = 0
        for _ in data.create_dict_iterator(num_epochs=1):
            num_rows += 1
        assert False
    except ValueError as e:
        assert "folder" in str(e) and ("not exist" in str(e) or "permission denied" in str(e))


def test_ucf101_exception():
    """
    Feature: test_UCF101_exception.
    Description: Test error cases for UCF101Dataset.
    Expectation: Raise corresponding error on invalid parameters.
    """
    logger.info("Test error cases for UCF101Dataset")

    # Test fold not an element in {1, 2, 3}
    error_msg_3 = "Input fold is not within the required interval"
    with pytest.raises(ValueError, match=error_msg_3):
        ds.UCF101Dataset(DATA_DIR, ANNOTATION_DIR, 10, fold=4, usage='test')
    with pytest.raises(ValueError, match=error_msg_3):
        ds.UCF101Dataset(DATA_DIR, ANNOTATION_DIR, 10, fold=-1, usage='test')

    # Test frame_rate < 0
    error_msg_4 = "Input frame_rate is not within the required interval"
    with pytest.raises(ValueError, match=error_msg_4):
        ds.UCF101Dataset(DATA_DIR, ANNOTATION_DIR, 10, frame_rate=-1)

    # Test usage not an element in {'test', 'train', 'all'}
    error_msg_5 = r"Input usage is not within the valid set of \['train', 'test', 'all'\]\."
    with pytest.raises(ValueError, match=error_msg_5):
        ds.UCF101Dataset(DATA_DIR, ANNOTATION_DIR, 10, usage='any')


if __name__ == '__main__':
    test_ucf101_basic()
    test_ucf101_shape()
    test_ucf101_split()
    test_ucf101_pk_sampler_get_dataset_size()
    test_ucf101_with_chained_sampler_get_dataset_size()
    test_ucf101_exception()
    test_ucf101_exception_file_path()
