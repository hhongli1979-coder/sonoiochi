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
Test Mnist dataset operators
"""
import os
import pytest
import numpy as np
import scipy.io as sio
from PIL import Image
import matplotlib.pyplot as plt
import mindspore.dataset as ds
import mindspore.dataset.vision.c_transforms as vision
from mindspore import log as logger

DATA_DIR = "../data/dataset/testFlowers102Dataset"
WRONG_DIR = "../data/dataset/testMnistData"


# refer to tfds source code: https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/image_classification/oxford_flowers102.py
def load_flowers102(path, usage):
    """
    load Flowers102 data
    """
    assert usage in ["train", "test", "validation"]

    imagelabels = (sio.loadmat(os.path.join(path, "imagelabels.mat"))["labels"][0] - 1).astype(np.uint32)
    split = sio.loadmat(os.path.join(path, "setid.mat"))
    if usage == 'train':
        indices = split["trnid"][0]
    elif usage == 'test':
        indices = split["tstid"][0]
    elif usage == 'validation':
        indices = split["valid"][0]

    file_paths = [os.path.join(path, "jpg", "image_" + np.array2string(index).zfill(5) + ".jpg") for index in indices]
    images = [np.asarray(Image.open(file_path).convert("RGB")) for file_path in file_paths]
    labels = [imagelabels[index - 1] for index in indices]

    return images, labels


def visualize_dataset(images, labels):
    """
    Helper function to visualize the dataset samples
    """
    num_samples = len(images)
    for i in range(num_samples):
        plt.subplot(1, num_samples, i + 1)
        plt.imshow(images[i].squeeze())
        plt.title(labels[i])
    plt.show()


def test_flowers102_content_check():
    """
    Validate Flowers102Dataset image readings
    """
    logger.info("Test Flowers102Dataset Op with content check")
    train_data = ds.Flowers102Dataset(DATA_DIR, "train", num_samples=1020, decode=True, shuffle=False)
    images, labels = load_flowers102(DATA_DIR, "train")
    num_iter = 0
    # in this example, each dictionary has keys "image" and "label"
    for i, data in enumerate(train_data.create_dict_iterator(num_epochs=1, output_numpy=True)):
        np.testing.assert_array_equal(data["image"], images[i])
        np.testing.assert_array_equal(data["label"], labels[i])
        num_iter += 1
    assert num_iter == 1020

    test_data = ds.Flowers102Dataset(DATA_DIR, "test", num_samples=6149, decode=True, shuffle=False)
    images, labels = load_flowers102(DATA_DIR, "test")
    num_iter = 0
    # in this example, each dictionary has keys "image" and "label"
    for i, data in enumerate(test_data.create_dict_iterator(num_epochs=1, output_numpy=True)):
        np.testing.assert_array_equal(data["image"], images[i])
        np.testing.assert_array_equal(data["label"], labels[i])
        num_iter += 1
    assert num_iter == 6149

    val_data = ds.Flowers102Dataset(DATA_DIR, "validation", num_samples=1020, decode=True, shuffle=False)
    images, labels = load_flowers102(DATA_DIR, "validation")
    num_iter = 0
    # in this example, each dictionary has keys "image" and "label"
    for i, data in enumerate(val_data.create_dict_iterator(num_epochs=1, output_numpy=True)):
        np.testing.assert_array_equal(data["image"], images[i])
        np.testing.assert_array_equal(data["label"], labels[i])
        num_iter += 1
    assert num_iter == 1020


def test_flowers102_basic():
    """
    Validate Flowers102Dataset
    """
    logger.info("Test Flowers102Dataset Op")

    # case 1: test loading whole dataset
    train_data = ds.Flowers102Dataset(DATA_DIR, "train", decode=True)
    num_iter = 0
    for _ in train_data.create_dict_iterator(num_epochs=1):
        num_iter += 1
    assert num_iter == 1020

    test_data = ds.Flowers102Dataset(DATA_DIR, "test")
    num_iter = 0
    for _ in test_data.create_dict_iterator(num_epochs=1):
        num_iter += 1
    assert num_iter == 6149

    val_data = ds.Flowers102Dataset(DATA_DIR, "validation", decode=True)
    num_iter = 0
    for _ in val_data.create_dict_iterator(num_epochs=1):
        num_iter += 1
    assert num_iter == 1020

    # decode
    train_data = ds.Flowers102Dataset(DATA_DIR, "train", decode=False)
    train_data = train_data.map(operations=vision.Decode(), input_columns=["image"], num_parallel_workers=1)
    for _ in train_data.__iter__():
        pass

    test_data = ds.Flowers102Dataset(DATA_DIR, "test", decode=False)
    test_data = test_data.map(operations=vision.Decode(), input_columns=["image"], num_parallel_workers=1)
    for _ in test_data.__iter__():
        pass

    val_data = ds.Flowers102Dataset(DATA_DIR, "validation", decode=False)
    val_data = val_data.map(operations=vision.Decode(), input_columns=["image"], num_parallel_workers=1)
    for _ in val_data.__iter__():
        pass

    # # case 2: test num_samples
    # train_data = ds.Flowers102Dataset(DATA_DIR, "train", decode=True, num_samples=500)
    # num_iter = 0
    # for _ in train_data.create_dict_iterator(num_epochs=1):
    #     num_iter += 1
    # assert num_iter == 500
    #
    # test_data = ds.Flowers102Dataset(DATA_DIR, "test", decode=True, num_samples=500)
    # num_iter = 0
    # for _ in test_data.create_dict_iterator(num_epochs=1):
    #     num_iter += 1
    # assert num_iter == 500
    #
    # val_data = ds.Flowers102Dataset(DATA_DIR, "validation", decode=True, num_samples=500)
    # num_iter = 0
    # for _ in val_data.create_dict_iterator(num_epochs=1):
    #     num_iter += 1
    # assert num_iter == 500
    #
    # # case 3: test repeat
    # train_data = ds.Flowers102Dataset(DATA_DIR, "train", decode=True, num_samples=200)
    # train_data = train_data.repeat(5)
    # num_iter = 0
    # for _ in train_data.create_dict_iterator(num_epochs=1):
    #     num_iter += 1
    # assert num_iter == 1000
    #
    # test_data = ds.Flowers102Dataset(DATA_DIR, "test", decode=True, num_samples=200)
    # test_data = test_data.repeat(5)
    # num_iter = 0
    # for _ in test_data.create_dict_iterator(num_epochs=1):
    #     num_iter += 1
    # assert num_iter == 1000
    #
    # val_data = ds.Flowers102Dataset(DATA_DIR, "validation", decode=True, num_samples=200)
    # val_data = val_data.repeat(5)
    # num_iter = 0
    # for _ in val_data.create_dict_iterator(num_epochs=1):
    #     num_iter += 1
    # assert num_iter == 1000
    #
    # # case 4: test batch with drop_remainder=False
    # train_data = ds.Flowers102Dataset(DATA_DIR, "train", decode=True, num_samples=100)
    # assert train_data.get_dataset_size() == 100
    # assert train_data.get_batch_size() == 1
    # train_data = train_data.batch(batch_size=7)  # drop_remainder is default to be False
    # assert train_data.get_batch_size() == 7
    # assert train_data.get_dataset_size() == 15
    #
    # num_iter = 0
    # for _ in train_data.create_dict_iterator(num_epochs=1):
    #     num_iter += 1
    # assert num_iter == 15
    #
    # test_data = ds.Flowers102Dataset(DATA_DIR, "test", decode=True, num_samples=100)
    # assert test_data.get_dataset_size() == 100
    # assert test_data.get_batch_size() == 1
    # test_data = test_data.batch(batch_size=7)  # drop_remainder is default to be False
    # assert test_data.get_batch_size() == 7
    # assert test_data.get_dataset_size() == 15
    #
    # num_iter = 0
    # for _ in test_data.create_dict_iterator(num_epochs=1):
    #     num_iter += 1
    # assert num_iter == 15
    #
    # val_data = ds.Flowers102Dataset(DATA_DIR, "validation", decode=True, num_samples=100)
    # assert val_data.get_dataset_size() == 100
    # assert val_data.get_batch_size() == 1
    # val_data = val_data.batch(batch_size=7)  # drop_remainder is default to be False
    # assert val_data.get_batch_size() == 7
    # assert val_data.get_dataset_size() == 15
    #
    # num_iter = 0
    # for _ in val_data.create_dict_iterator(num_epochs=1):
    #     num_iter += 1
    # assert num_iter == 15
    #
    # # case 5: test batch with drop_remainder=True
    # train_data = ds.Flowers102Dataset(DATA_DIR, "train", decode=True, num_samples=100)
    # assert train_data.get_dataset_size() == 100
    # assert train_data.get_batch_size() == 1
    # train_data = train_data.batch(batch_size=7, drop_remainder=True)  # the rest of incomplete batch will be dropped
    # assert train_data.get_dataset_size() == 14
    # assert train_data.get_batch_size() == 7
    # num_iter = 0
    # for _ in train_data.create_dict_iterator(num_epochs=1):
    #     num_iter += 1
    # assert num_iter == 14
    #
    # test_data = ds.Flowers102Dataset(DATA_DIR, "test", decode=True, num_samples=100)
    # assert test_data.get_dataset_size() == 100
    # assert test_data.get_batch_size() == 1
    # test_data = test_data.batch(batch_size=7, drop_remainder=True)  # the rest of incomplete batch will be dropped
    # assert test_data.get_dataset_size() == 14
    # assert test_data.get_batch_size() == 7
    # num_iter = 0
    # for _ in test_data.create_dict_iterator(num_epochs=1):
    #     num_iter += 1
    # assert num_iter == 14
    #
    # val_data = ds.Flowers102Dataset(DATA_DIR, "validation", decode=True, num_samples=100)
    # assert val_data.get_dataset_size() == 100
    # assert val_data.get_batch_size() == 1
    # val_data = val_data.batch(batch_size=7, drop_remainder=True)  # the rest of incomplete batch will be dropped
    # assert val_data.get_dataset_size() == 14
    # assert val_data.get_batch_size() == 7
    # num_iter = 0
    # for _ in val_data.create_dict_iterator(num_epochs=1):
    #     num_iter += 1
    # assert num_iter == 14


def test_flowers102_sequential_sampler():
    """
    Test Flowers102Dataset with SequentialSampler
    """
    logger.info("Test Flowers102Dataset Op with SequentialSampler")
    num_samples = 50
    sampler = ds.SequentialSampler(num_samples=num_samples)
    train_data_1 = ds.Flowers102Dataset(DATA_DIR, "train", decode=True, sampler=sampler)
    train_data_2 = ds.Flowers102Dataset(DATA_DIR, "train", decode=True, shuffle=False, num_samples=num_samples)
    label_list_1, label_list_2 = [], []
    num_iter = 0
    for item1, item2 in zip(train_data_1.create_dict_iterator(num_epochs=1),
                            train_data_2.create_dict_iterator(num_epochs=1)):
        label_list_1.append(item1["label"].asnumpy())
        label_list_2.append(item2["label"].asnumpy())
        num_iter += 1
    np.testing.assert_array_equal(label_list_1, label_list_2)
    assert num_iter == num_samples

    num_samples = 50
    sampler = ds.SequentialSampler(num_samples=num_samples)
    test_data_1 = ds.Flowers102Dataset(DATA_DIR, "test", decode=True, sampler=sampler)
    test_data_2 = ds.Flowers102Dataset(DATA_DIR, "test", decode=True, shuffle=False, num_samples=num_samples)
    label_list_1, label_list_2 = [], []
    num_iter = 0
    for item1, item2 in zip(test_data_1.create_dict_iterator(num_epochs=1),
                            test_data_2.create_dict_iterator(num_epochs=1)):
        label_list_1.append(item1["label"].asnumpy())
        label_list_2.append(item2["label"].asnumpy())
        num_iter += 1
    np.testing.assert_array_equal(label_list_1, label_list_2)
    assert num_iter == num_samples

    num_samples = 50
    sampler = ds.SequentialSampler(num_samples=num_samples)
    val_data_1 = ds.Flowers102Dataset(DATA_DIR, "validation", decode=True, sampler=sampler)
    val_data_2 = ds.Flowers102Dataset(DATA_DIR, "validation", decode=True, shuffle=False, num_samples=num_samples)
    label_list_1, label_list_2 = [], []
    num_iter = 0
    for item1, item2 in zip(val_data_1.create_dict_iterator(num_epochs=1),
                            val_data_2.create_dict_iterator(num_epochs=1)):
        label_list_1.append(item1["label"].asnumpy())
        label_list_2.append(item2["label"].asnumpy())
        num_iter += 1
    np.testing.assert_array_equal(label_list_1, label_list_2)
    assert num_iter == num_samples


def test_flowers102_exception():
    """
    Test error cases for Flowers102Dataset
    """
    logger.info("Test error cases for Flowers102Dataset")
    error_msg_1 = "sampler and shuffle cannot be specified at the same time"
    with pytest.raises(RuntimeError, match=error_msg_1):
        ds.Flowers102Dataset(DATA_DIR, "train", shuffle=False, decode=True, sampler=ds.SequentialSampler(1))
        ds.Flowers102Dataset(DATA_DIR, "test", shuffle=False, decode=True, sampler=ds.SequentialSampler(1))
        ds.Flowers102Dataset(DATA_DIR, "validation", shuffle=False, decode=True, sampler=ds.SequentialSampler(1))

    error_msg_2 = "sampler and sharding cannot be specified at the same time"
    with pytest.raises(RuntimeError, match=error_msg_2):
        ds.Flowers102Dataset(DATA_DIR, "train", sampler=ds.SequentialSampler(1), decode=True, num_shards=2, shard_id=0)
        ds.Flowers102Dataset(DATA_DIR, "test", sampler=ds.SequentialSampler(1), decode=True, num_shards=2, shard_id=0)
        ds.Flowers102Dataset(DATA_DIR, "validation", sampler=ds.SequentialSampler(1), decode=True, num_shards=2,
                             shard_id=0)

    error_msg_3 = "num_shards is specified and currently requires shard_id as well"
    with pytest.raises(RuntimeError, match=error_msg_3):
        ds.Flowers102Dataset(DATA_DIR, "train", decode=True, num_shards=10)
        ds.Flowers102Dataset(DATA_DIR, "test", decode=True, num_shards=10)
        ds.Flowers102Dataset(DATA_DIR, "validation", decode=True, num_shards=10)

    error_msg_4 = "shard_id is specified but num_shards is not"
    with pytest.raises(RuntimeError, match=error_msg_4):
        ds.Flowers102Dataset(DATA_DIR, "train", decode=True, shard_id=0)
        ds.Flowers102Dataset(DATA_DIR, "test", decode=True, shard_id=0)
        ds.Flowers102Dataset(DATA_DIR, "validation", decode=True, shard_id=0)

    error_msg_5 = "Input shard_id is not within the required interval"
    with pytest.raises(ValueError, match=error_msg_5):
        ds.Flowers102Dataset(DATA_DIR, "train", decode=True, num_shards=5, shard_id=-1)
        ds.Flowers102Dataset(DATA_DIR, "test", decode=True, num_shards=5, shard_id=-1)
        ds.Flowers102Dataset(DATA_DIR, "validation", decode=True, num_shards=5, shard_id=-1)
    with pytest.raises(ValueError, match=error_msg_5):
        ds.Flowers102Dataset(DATA_DIR, "train", decode=True, num_shards=5, shard_id=5)
        ds.Flowers102Dataset(DATA_DIR, "test", decode=True, num_shards=5, shard_id=5)
        ds.Flowers102Dataset(DATA_DIR, "validation", decode=True, num_shards=5, shard_id=5)
    with pytest.raises(ValueError, match=error_msg_5):
        ds.Flowers102Dataset(DATA_DIR, "train", decode=True, num_shards=2, shard_id=5)
        ds.Flowers102Dataset(DATA_DIR, "test", decode=True, num_shards=2, shard_id=5)
        ds.Flowers102Dataset(DATA_DIR, "validation", decode=True, num_shards=2, shard_id=5)

    error_msg_6 = "num_parallel_workers exceeds"
    with pytest.raises(ValueError, match=error_msg_6):
        ds.Flowers102Dataset(DATA_DIR, "train", decode=True, shuffle=False, num_parallel_workers=0)
        ds.Flowers102Dataset(DATA_DIR, "test", decode=True, shuffle=False, num_parallel_workers=0)
        ds.Flowers102Dataset(DATA_DIR, "validation", decode=True, shuffle=False, num_parallel_workers=0)
    with pytest.raises(ValueError, match=error_msg_6):
        ds.Flowers102Dataset(DATA_DIR, "train", decode=True, shuffle=False, num_parallel_workers=256)
        ds.Flowers102Dataset(DATA_DIR, "test", decode=True, shuffle=False, num_parallel_workers=256)
        ds.Flowers102Dataset(DATA_DIR, "validation", decode=True, shuffle=False, num_parallel_workers=256)
    with pytest.raises(ValueError, match=error_msg_6):
        ds.Flowers102Dataset(DATA_DIR, "train", decode=True, shuffle=False, num_parallel_workers=-2)
        ds.Flowers102Dataset(DATA_DIR, "test", decode=True, shuffle=False, num_parallel_workers=-2)
        ds.Flowers102Dataset(DATA_DIR, "validation", decode=True, shuffle=False, num_parallel_workers=-2)

    error_msg_7 = "Argument shard_id"
    with pytest.raises(TypeError, match=error_msg_7):
        ds.Flowers102Dataset(DATA_DIR, "train", decode=True, num_shards=2, shard_id="0")
        ds.Flowers102Dataset(DATA_DIR, "test", decode=True, num_shards=2, shard_id="0")
        ds.Flowers102Dataset(DATA_DIR, "validation", decode=True, num_shards=2, shard_id="0")


    error_msg_8 = "does not exist or is not a directory or permission denied!"
    with pytest.raises(ValueError, match=error_msg_8):
        train_data = ds.Flowers102Dataset(WRONG_DIR, "train", decode=True)
        for _ in train_data.__iter__():
            pass
        test_data = ds.Flowers102Dataset(WRONG_DIR, "test", decode=True)
        for _ in test_data.__iter__():
            pass
        val_data = ds.Flowers102Dataset(WRONG_DIR, "validation", decode=True)
        for _ in val_data.__iter__():
            pass

    error_msg_9 = "is not of type"
    with pytest.raises(TypeError, match=error_msg_9):
        train_data = ds.Flowers102Dataset(DATA_DIR, "train", decode=123)
        for _ in train_data.__iter__():
            pass
        test_data = ds.Flowers102Dataset(DATA_DIR, "test", decode=456)
        for _ in test_data.__iter__():
            pass
        val_data = ds.Flowers102Dataset(DATA_DIR, "validation", decode=789)
        for _ in val_data.__iter__():
            pass



def test_flowers102_visualize(plot=False):
    """
    Visualize Flowers102Dataset results
    """
    logger.info("Test Flowers102Dataset visualization")

    train_data = ds.Flowers102Dataset(DATA_DIR, "train", num_samples=10, decode=True, shuffle=False)
    num_iter = 0
    image_list, label_list = [], []
    for item in train_data.create_dict_iterator(num_epochs=1, output_numpy=True):
        image = item["image"]
        label = item["label"]
        image_list.append(image)
        label_list.append("label {}".format(label))
        assert isinstance(image, np.ndarray)
        assert len(image.shape) == 3
        assert image.shape[-1] == 3
        assert image.dtype == np.uint8
        assert label.dtype == np.uint32
        num_iter += 1
    assert num_iter == 10
    if plot:
        visualize_dataset(image_list, label_list)

    test_data = ds.Flowers102Dataset(DATA_DIR, "test", num_samples=10, decode=True, shuffle=False)
    num_iter = 0
    image_list, label_list = [], []
    for item in test_data.create_dict_iterator(num_epochs=1, output_numpy=True):
        image = item["image"]
        label = item["label"]
        image_list.append(image)
        label_list.append("label {}".format(label))
        assert isinstance(image, np.ndarray)
        assert len(image.shape) == 3
        assert image.shape[-1] == 3
        assert image.dtype == np.uint8
        assert label.dtype == np.uint32
        num_iter += 1
    assert num_iter == 10
    if plot:
        visualize_dataset(image_list, label_list)


    val_data = ds.Flowers102Dataset(DATA_DIR, "validation", num_samples=10, decode=True, shuffle=False)
    num_iter = 0
    image_list, label_list = [], []
    for item in val_data.create_dict_iterator(num_epochs=1, output_numpy=True):
        image = item["image"]
        label = item["label"]
        image_list.append(image)
        label_list.append("label {}".format(label))
        assert isinstance(image, np.ndarray)
        assert len(image.shape) == 3
        assert image.shape[-1] == 3
        assert image.dtype == np.uint8
        assert label.dtype == np.uint32
        num_iter += 1
    assert num_iter == 10
    if plot:
        visualize_dataset(image_list, label_list)


def test_flowers102_usage():
    """
    Validate Flowers102Dataset image readings
    """
    logger.info("Test Flowers102Dataset usage flag")

    def test_config(usage, path=None):
        path = DATA_DIR if path is None else path
        try:
            data = ds.Flowers102Dataset(path, usage=usage, decode=True, shuffle=False)
            num_rows = 0
            for _ in data.create_dict_iterator(num_epochs=1, output_numpy=True):
                num_rows += 1
        except (ValueError, TypeError, RuntimeError) as e:
            return str(e)
        return num_rows

    assert test_config("train") == 1020
    assert test_config("test") == 6149
    assert test_config("validation") == 1020

    assert "usage is not within the valid set of ['train', 'test', 'validation']" in test_config("invalid")
    assert "Argument usage with value ['list'] is not of type [<class 'str'>]" in test_config(["list"])


    # _path = None
    # # the following tests on the entire datasets
    # if _path is not None:
    #     assert test_config("train", _path) == 1020
    #     assert test_config("test", _path) == 6149
    #     assert test_config("validation", _path) == 1020
    #     assert ds.Flowers102Dataset(_path, usage="train").get_dataset_size() == 1020
    #     assert ds.Flowers102Dataset(_path, usage="test").get_dataset_size() == 6149
    #     assert ds.Flowers102Dataset(_path, usage="validation").get_dataset_size() == 1020

if __name__ == '__main__':
    test_flowers102_content_check()
    test_flowers102_basic()
    test_flowers102_sequential_sampler()
    test_flowers102_exception()
    test_flowers102_visualize(plot=True)
    test_flowers102_usage()
