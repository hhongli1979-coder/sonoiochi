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
# ==============================================================================
"""
Test phototour dataset operators
"""
import os
import pytest
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import mindspore.dataset as ds
import mindspore.dataset.vision.c_transforms as vision
from mindspore import log as logger

DATA_DIR = "/root/dataset/phototour"
NAME = 'liberty'
LEN = 450092


def load_phototour_dataset(path, name):
    """
    load phototour data
    """

    def PIL2array(_img: Image.Image):
        """Convert PIL image type to numpy 2D array
        """
        return np.array(_img.getdata(), dtype=np.uint8).reshape(64, 64, 1)

    def find_files(data_dir: str, _image_ext: str):
        """Return a list with the file names of the images containing the patches
        """
        files = []
        # find those files with the specified extension
        for file_dir in os.listdir(data_dir):
            if file_dir.endswith(_image_ext):
                files.append(os.path.join(data_dir, file_dir))
        return sorted(files)  # sort files in ascend order to keep relations

    patches = []
    list_files = find_files(os.path.join(path, name), 'bmp')
    idx = 0
    for fpath in list_files:
        img = Image.open(fpath)
        for y in range(0, 1024, 64):
            for x in range(0, 1024, 64):
                patch = img.crop((x, y, x + 64, y + 64))
                patches.append(PIL2array(patch))
                idx += 1
                if idx > LEN:
                    break
            if idx > LEN:
                break
    
    label_path = os.path.join(os.path.join(path, name), 'm50_100000_100000_0.txt')
    matches = []
    with open(label_path, 'r') as f:
        for line in f.readlines():
            line_split = line.split()
            matches.append([int(line_split[0]), int(line_split[3]),
                            int(line_split[1] == line_split[4])])
    
    return patches, matches


def visualize_dataset(images1, images2, labels):
    """
    Helper function to visualize the dataset samples
    """
    num_samples = len(images1)
    for i in range(num_samples):
        plt.subplot(1, num_samples, i + 1)
        plt.imshow(images1[i].squeeze(), cmap=plt.cm.gray)
        plt.title(labels[i])
    num_samples = len(images2)
    for i in range(num_samples):
        plt.subplot(2, num_samples, i + 1)
        plt.imshow(images2[i].squeeze(), cmap=plt.cm.gray)
        plt.title(labels[i])
    plt.show()


def test_phototour_content_check():
    """
    Validate PhototourDataset image readings
    """
    logger.info("Test PhototourDataset Op with content check")
    data1 = ds.PhototourDataset(DATA_DIR, NAME, 'test', num_samples=100, shuffle=False)
    images, matches = load_phototour_dataset(DATA_DIR, NAME)
    num_iter = 0
    # in this example, each dictionary has keys "image1" "image2" and "label"

    for i, data in enumerate(data1.create_dict_iterator(num_epochs=1, output_numpy=True)):
        # import pdb; pdb.set_trace()
        np.testing.assert_array_equal(data["image1"], images[matches[i][0]])
        np.testing.assert_array_equal(data["image2"], images[matches[i][1]])
        np.testing.assert_array_equal(data["label"], matches[i][2])
        num_iter += 1
    assert num_iter == 100


def test_phototour_basic():
    """
    Validate PhototourDataset
    """
    logger.info("Test PhototourDataset Op")

    # case 1: test loading whole dataset
    data1 = ds.PhototourDataset(DATA_DIR, NAME, 'test')
    num_iter1 = 0
    for _ in data1.create_dict_iterator(num_epochs=1):
        num_iter1 += 1
    assert num_iter1 == 100000

    # case 2: test num_samples
    data2 = ds.PhototourDataset(DATA_DIR, NAME, 'test', num_samples=500)
    num_iter2 = 0
    for _ in data2.create_dict_iterator(num_epochs=1):
        num_iter2 += 1
    assert num_iter2 == 500

    # case 3: test repeat
    data3 = ds.PhototourDataset(DATA_DIR, NAME, 'test', num_samples=200)
    data3 = data3.repeat(5)
    num_iter3 = 0
    for _ in data3.create_dict_iterator(num_epochs=1):
        num_iter3 += 1
    assert num_iter3 == 1000

    # case 4: test batch with drop_remainder=False
    data4 = ds.PhototourDataset(DATA_DIR, NAME, 'test', num_samples=100)
    assert data4.get_dataset_size() == 100
    assert data4.get_batch_size() == 1
    data4 = data4.batch(batch_size=7)  # drop_remainder is default to be False
    assert data4.get_dataset_size() == 15
    assert data4.get_batch_size() == 7
    num_iter4 = 0
    for _ in data4.create_dict_iterator(num_epochs=1):
        num_iter4 += 1
    assert num_iter4 == 15

    # case 5: test batch with drop_remainder=True
    data5 = ds.PhototourDataset(DATA_DIR, NAME, 'test', num_samples=100)
    assert data5.get_dataset_size() == 100
    assert data5.get_batch_size() == 1
    data5 = data5.batch(batch_size=7, drop_remainder=True)  # the rest of incomplete batch will be dropped
    assert data5.get_dataset_size() == 14
    assert data5.get_batch_size() == 7
    num_iter5 = 0
    for _ in data5.create_dict_iterator(num_epochs=1):
        num_iter5 += 1
    assert num_iter5 == 14


def test_phototour_pk_sampler():
    """
    Test PhototourDataset with PKSampler
    """
    logger.info("Test PhototourDataset Op with PKSampler")
    golden = [0, 0, 0, 1, 1, 1]
    sampler = ds.PKSampler(3)
    data = ds.PhototourDataset(DATA_DIR, NAME, 'test', sampler=sampler)
    num_iter = 0
    label_list = []
    for item in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        label_list.append(item["label"])
        num_iter += 1
    np.testing.assert_array_equal(golden, label_list)
    assert num_iter == 6


def test_phototour_sequential_sampler():
    """
    Test PhototourDataset with SequentialSampler
    """
    logger.info("Test PhototourDataset Op with SequentialSampler")
    num_samples = 50
    sampler = ds.SequentialSampler(num_samples=num_samples)
    data1 = ds.PhototourDataset(DATA_DIR, NAME, 'test', sampler=sampler)
    data2 = ds.PhototourDataset(DATA_DIR, NAME, 'test', shuffle=False, num_samples=num_samples)
    label_list1, label_list2 = [], []
    num_iter = 0
    for item1, item2 in zip(data1.create_dict_iterator(num_epochs=1), data2.create_dict_iterator(num_epochs=1)):
        label_list1.append(item1["label"].asnumpy())
        label_list2.append(item2["label"].asnumpy())
        num_iter += 1
    np.testing.assert_array_equal(label_list1, label_list2)
    assert num_iter == num_samples


def test_phototour_exception():
    """
    Test error cases for PhototourDataset
    """
    logger.info("Test error cases for PhototourDataset")
    error_msg_1 = "sampler and shuffle cannot be specified at the same time"
    with pytest.raises(RuntimeError, match=error_msg_1):
        ds.PhototourDataset(DATA_DIR, NAME, 'test', shuffle=False, sampler=ds.PKSampler(3))

    error_msg_2 = "sampler and sharding cannot be specified at the same time"
    with pytest.raises(RuntimeError, match=error_msg_2):
        ds.PhototourDataset(DATA_DIR, NAME, 'test', sampler=ds.PKSampler(3), num_shards=2, shard_id=0)

    error_msg_3 = "num_shards is specified and currently requires shard_id as well"
    with pytest.raises(RuntimeError, match=error_msg_3):
        ds.PhototourDataset(DATA_DIR, NAME, 'test', num_shards=10)

    error_msg_4 = "shard_id is specified but num_shards is not"
    with pytest.raises(RuntimeError, match=error_msg_4):
        ds.PhototourDataset(DATA_DIR, NAME, 'test', shard_id=0)

    error_msg_5 = "Input shard_id is not within the required interval"
    with pytest.raises(ValueError, match=error_msg_5):
        ds.PhototourDataset(DATA_DIR, NAME, 'test', num_shards=5, shard_id=-1)
    with pytest.raises(ValueError, match=error_msg_5):
        ds.PhototourDataset(DATA_DIR, NAME, 'test', num_shards=5, shard_id=5)
    with pytest.raises(ValueError, match=error_msg_5):
        ds.PhototourDataset(DATA_DIR, NAME, 'test', num_shards=2, shard_id=5)

    error_msg_6 = "num_parallel_workers exceeds"
    with pytest.raises(ValueError, match=error_msg_6):
        ds.PhototourDataset(DATA_DIR, NAME, 'test', shuffle=False, num_parallel_workers=0)
    with pytest.raises(ValueError, match=error_msg_6):
        ds.PhototourDataset(DATA_DIR, NAME, 'test', shuffle=False, num_parallel_workers=256)
    with pytest.raises(ValueError, match=error_msg_6):
        ds.PhototourDataset(DATA_DIR, NAME, 'test', shuffle=False, num_parallel_workers=-2)

    error_msg_7 = "Argument shard_id"
    with pytest.raises(TypeError, match=error_msg_7):
        ds.PhototourDataset(DATA_DIR, NAME, 'test', num_shards=2, shard_id="0")


def test_phototour_visualize(plot=False):
    """
    Visualize PhototourDataset results
    """
    logger.info("Test PhototourDataset visualization")

    data1 = ds.PhototourDataset(DATA_DIR, NAME, 'test', num_samples=10, shuffle=False)
    num_iter = 0
    image_list1, image_list2, label_list = [], [], []
    for item in data1.create_dict_iterator(num_epochs=1, output_numpy=True):
        image1 = item["image1"]
        image2 = item["image2"]
        label = item["label"]
        image_list1.append(image1)
        image_list2.append(image2)
        label_list.append("label {}".format(label))
        assert isinstance(image1, np.ndarray)
        assert isinstance(image2, np.ndarray)
        assert image1.shape == (64, 64, 1)
        assert image1.dtype == np.uint8
        assert image2.shape == (64, 64, 1)
        assert image2.dtype == np.uint8
        assert label.dtype == np.uint32
        num_iter += 1
    assert num_iter == 10
    if plot:
        visualize_dataset(image_list1, image_list2, label_list)


def test_phototour_usage():
    """
    Validate PhototourDataset image readings
    """
    logger.info("Test PhototourDataset usage flag")

    def test_config(phototour_path, name, usage):
        try:
            data = ds.PhototourDataset(phototour_path, name, usage, shuffle=False)
            num_rows = 0
            for _ in data.create_dict_iterator(num_epochs=1, output_numpy=True):
                num_rows += 1
        except (ValueError, TypeError, RuntimeError) as e:
            return str(e)
        return num_rows

    assert test_config(DATA_DIR, NAME, "test") == 100000
    assert test_config(DATA_DIR, NAME, "train") == LEN
    assert "usage is not within the valid set of ['train', 'test']" in test_config(DATA_DIR, NAME, "invalid")
    assert "Argument usage with value ['list'] is not of type (<class 'str'>,)" in test_config(DATA_DIR, NAME, ["list"])


if __name__ == '__main__':
    test_phototour_content_check() #debug
    # test_phototour_basic()
    # test_phototour_pk_sampler()
    # test_phototour_sequential_sampler()
    # test_phototour_exception()
    # test_phototour_visualize(plot=True)
    # test_phototour_usage()
