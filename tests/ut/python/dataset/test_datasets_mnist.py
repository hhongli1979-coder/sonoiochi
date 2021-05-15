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
Test EMnist dataset operators
"""
import os
import pytest
import numpy as np
import matplotlib.pyplot as plt
import mindspore.dataset as ds
import mindspore.dataset.vision.c_transforms as vision
from mindspore import log as logger

DATA_DIR = "../data/dataset/testEMnistDataset"
WRONG_DIR = "../data/dataset/testMnistData"

def load_emnist(path,usage):
    """
    load EMnist data
    """
    if usage is "train":
        images_path= os.path.join(path, 'emnist-byclass-train-images-idx3-ubyte')
        labels_path= os.path.join(path, 'emnist-byclass-train-labels-idx1-ubyte')
    else:
        images_path= os.path.join(path, 'emnist-byclass-test-images-idx3-ubyte')
        labels_path= os.path.join(path, 'emnist-byclass-test-labels-idx1-ubyte')

    with open(labels_path, 'rb') as lbpath:
        lbpath.read(8)
        labels = np.fromfile(lbpath, dtype=np.uint8)
    with open(images_path, 'rb') as imgpath:
        imgpath.read(16)
        images = np.fromfile(imgpath, dtype=np.uint8)
        images = images.reshape(-1, 28, 28, 1)
        images[images > 0] = 255  # Perform binarization to maintain consistency with our API
    return images, labels


def visualize_dataset(images, labels):
    """
    Helper function to visualize the dataset samples
    """
    num_samples = len(images)
    for i in range(num_samples):
        plt.subplot(1, num_samples, i + 1)
        plt.imshow(images[i].squeeze(), cmap=plt.cm.gray)
        plt.title(labels[i])
    plt.show()


def test_emnist_content_check():
    """
    Validate EMnistDataset image readings
    """
    logger.info("Test EMnistDataset Op with content check")
    train_data = ds.EMnistDataset(DATA_DIR,split="byclass",usage="train",num_samples=100, shuffle=False)
    #train
    images, labels = load_emnist(DATA_DIR,"train")
    num_iter = 0
    # in this example, each dictionary has keys "image" and "label"
    image_list, label_list = [], []
    for i, data in enumerate(train_data.create_dict_iterator(num_epochs=1, output_numpy=True)):
        image_list.append(data["image"])
        label_list.append("label {}".format(data["label"]))
        np.testing.assert_array_equal(data["image"], images[i])
        np.testing.assert_array_equal(data["label"], labels[i])
        num_iter += 1
    assert num_iter == 100
    
    #test
    test_data = ds.EMnistDataset(DATA_DIR,split="byclass",usage="test",num_samples=100, shuffle=False)
    images, labels = load_emnist(DATA_DIR,"test")
    num_iter = 0
    # in this example, each dictionary has keys "image" and "label"
    image_list, label_list = [], []
    for i, data in enumerate(test_data.create_dict_iterator(num_epochs=1, output_numpy=True)):
        image_list.append(data["image"])
        label_list.append("label {}".format(data["label"]))
        np.testing.assert_array_equal(data["image"], images[i])
        np.testing.assert_array_equal(data["label"], labels[i])
        num_iter += 1
    assert num_iter == 100

def test_emnist_basic():
    """
    Validate EMnistDataset
    """
    logger.info("Test EMnistDataset Op")

    # case 1: test loading whole dataset
    train_data = ds.EMnistDataset(DATA_DIR,"byclass","train")
    num_iter1 = 0
    for _ in train_data.create_dict_iterator(num_epochs=1):
        num_iter1 += 1
    assert num_iter1 == 697932

    test_data = ds.EMnistDataset(DATA_DIR,"byclass","test")
    num_iter = 0
    for _ in test_data.create_dict_iterator(num_epochs=1):
        num_iter += 1
    assert num_iter == 116323

    # case 2: test num_samples
    train_data = ds.EMnistDataset(DATA_DIR,"byclass","train",num_samples=500)
    num_iter2 = 0
    for _ in train_data.create_dict_iterator(num_epochs=1):
        num_iter2 += 1
    assert num_iter2 == 500

    test_data = ds.EMnistDataset(DATA_DIR,"byclass","test",num_samples=500)
    num_iter2 = 0
    for _ in test_data.create_dict_iterator(num_epochs=1):
        num_iter2 += 1
    assert num_iter2 == 500

    # case 3: test repeat
    train_data = ds.EMnistDataset(DATA_DIR,"byclass","train", num_samples=200)
    train_data = train_data.repeat(5)
    num_iter3 = 0
    for _ in train_data.create_dict_iterator(num_epochs=1):
        num_iter3 += 1
    assert num_iter3 == 1000

    test_data = ds.EMnistDataset(DATA_DIR,"byclass","test", num_samples=200)
    test_data = test_data.repeat(5)
    num_iter3 = 0
    for _ in test_data.create_dict_iterator(num_epochs=1):
        num_iter3 += 1
    assert num_iter3 == 1000

    # case 4: test batch with drop_remainder=False
    train_data = ds.EMnistDataset(DATA_DIR,"byclass","train",num_samples=100)
    assert train_data.get_dataset_size() == 100
    assert train_data.get_batch_size() == 1

    train_data = train_data.batch(batch_size=7)  # drop_remainder is default to be False
    assert train_data.get_dataset_size() == 15
    assert train_data.get_batch_size() == 7
    num_iter4 = 0
    for _ in train_data.create_dict_iterator(num_epochs=1):
        num_iter4 += 1
    assert num_iter4 == 15

    test_data = ds.EMnistDataset(DATA_DIR,"byclass","test",num_samples=100)
    assert test_data.get_dataset_size() == 100
    assert test_data.get_batch_size() == 1

    test_data = test_data.batch(batch_size=7)  # drop_remainder is default to be False
    assert test_data.get_dataset_size() == 15
    assert test_data.get_batch_size() == 7
    num_iter4 = 0
    for _ in test_data.create_dict_iterator(num_epochs=1):
        num_iter4 += 1
    assert num_iter4 == 15

    # case 5: test batch with drop_remainder=True
    train_data  = ds.EMnistDataset(DATA_DIR,"byclass","train",num_samples=100)
    assert train_data.get_dataset_size() == 100
    assert train_data.get_batch_size() == 1
    train_data = train_data.batch(batch_size=7, drop_remainder=True)  # the rest of incomplete batch will be dropped
    assert train_data.get_dataset_size() == 14
    assert train_data.get_batch_size() == 7
    num_iter5 = 0
    for _ in train_data.create_dict_iterator(num_epochs=1):
        num_iter5 += 1
    assert num_iter5 == 14

    test_data  = ds.EMnistDataset(DATA_DIR,"byclass","test",num_samples=100)
    assert test_data.get_dataset_size() == 100
    assert test_data.get_batch_size() == 1
    test_data = test_data.batch(batch_size=7, drop_remainder=True)  # the rest of incomplete batch will be dropped
    assert test_data.get_dataset_size() == 14
    assert test_data.get_batch_size() == 7
    num_iter5 = 0
    for _ in test_data.create_dict_iterator(num_epochs=1):
        num_iter5 += 1
    assert num_iter5 == 14


def test_emnist_pk_sampler():
    """
    Test EMnistDataset with PKSampler
    """
    logger.info("Test EMnistDataset Op with PKSampler")
    # golden = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4,
    #           5, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9]
    golden=[i for i range(0,62)]
    sampler = ds.PKSampler(1)
    train_data = ds.EMnistDataset(DATA_DIR,"byclass","train",sampler=sampler)
    num_iter = 0
    label_list = []
    for item in train_data.create_dict_iterator(num_epochs=1, output_numpy=True):
        label_list.append(item["label"])
        num_iter += 1
    np.testing.assert_array_equal(golden, label_list)
    assert num_iter == 30

    sampler = ds.PKSampler(3)
    test_data = ds.EMnistDataset(DATA_DIR,"byclass","train",sampler=sampler)
    num_iter = 0
    label_list = []
    for item in test_data.create_dict_iterator(num_epochs=1, output_numpy=True):
        label_list.append(item["label"])
        num_iter += 1
    np.testing.assert_array_equal(golden, label_list)
    assert num_iter == 30

def test_emnist_sequential_sampler():
    """
    Test EMnistDataset with SequentialSampler
    """
    logger.info("Test EMnistDataset Op with SequentialSampler")
    num_samples = 50
    sampler = ds.SequentialSampler(num_samples=num_samples)
    train_data1 = ds.EMnistDataset(DATA_DIR,"byclass","train",sampler=sampler)
    train_data2 = ds.EMnistDataset(DATA_DIR,"byclass","train",shuffle=False,num_samples=num_samples)
    label_list1, label_list2 = [], []
    num_iter = 0
    for item1, item2 in zip(train_data1.create_dict_iterator(num_epochs=1), train_data2.create_dict_iterator(num_epochs=1)):
        label_list1.append(item1["label"].asnumpy())
        label_list2.append(item2["label"].asnumpy())
        num_iter += 1
    np.testing.assert_array_equal(label_list1, label_list2)
    assert num_iter == num_samples

    num_samples = 50
    sampler = ds.SequentialSampler(num_samples=num_samples)
    test_data1 = ds.EMnistDataset(DATA_DIR,"byclass","test",sampler=sampler)
    test_data2 = ds.EMnistDataset(DATA_DIR,"byclass","test",shuffle=False,num_samples=num_samples)
    label_list1, label_list2 = [], []
    num_iter = 0
    for item1, item2 in zip(test_data1.create_dict_iterator(num_epochs=1), test_data2.create_dict_iterator(num_epochs=1)):
        label_list1.append(item1["label"].asnumpy())
        label_list2.append(item2["label"].asnumpy())
        num_iter += 1
    np.testing.assert_array_equal(label_list1, label_list2)
    assert num_iter == num_samples

def test_emnist_exception():
    """
    Test error cases for EMnistDataset
    """
    logger.info("Test error cases for EMnistDataset")
    error_msg_1 = "sampler and shuffle cannot be specified at the same time"
    with pytest.raises(RuntimeError, match=error_msg_1):
        ds.EMnistDataset(DATA_DIR,"byclass","train",shuffle=False, sampler=ds.PKSampler(3))
        ds.EMnistDataset(DATA_DIR,"byclass","test",shuffle=False, sampler=ds.PKSampler(3))

    error_msg_2 = "sampler and sharding cannot be specified at the same time"
    with pytest.raises(RuntimeError, match=error_msg_2):
        ds.EMnistDataset(DATA_DIR,"byclass","train",sampler=ds.PKSampler(3), num_shards=2, shard_id=0)
        ds.EMnistDataset(DATA_DIR,"byclass","test",sampler=ds.PKSampler(3), num_shards=2, shard_id=0)

    error_msg_3 = "num_shards is specified and currently requires shard_id as well"
    with pytest.raises(RuntimeError, match=error_msg_3):
        ds.EMnistDataset(DATA_DIR,"byclass","train",num_shards=10)
        ds.EMnistDataset(DATA_DIR,"byclass","test",num_shards=10)

    error_msg_4 = "shard_id is specified but num_shards is not"
    with pytest.raises(RuntimeError, match=error_msg_4):
        ds.EMnistDataset(DATA_DIR,"byclass","train",shard_id=0)
        ds.EMnistDataset(DATA_DIR,"byclass","test",shard_id=0)

    error_msg_5 = "Input shard_id is not within the required interval"
    with pytest.raises(ValueError, match=error_msg_5):
        ds.EMnistDataset(DATA_DIR,"byclass","train", num_shards=5, shard_id=-1)
        ds.EMnistDataset(DATA_DIR,"byclass","test", num_shards=5, shard_id=-1)
    with pytest.raises(ValueError, match=error_msg_5):
        ds.EMnistDataset(DATA_DIR,"byclass","train", num_shards=5, shard_id=5)
        ds.EMnistDataset(DATA_DIR,"byclass","test", num_shards=5, shard_id=5)
    with pytest.raises(ValueError, match=error_msg_5):
        ds.EMnistDataset(DATA_DIR,"byclass","train", num_shards=2, shard_id=5)
        ds.EMnistDataset(DATA_DIR,"byclass","test", num_shards=2, shard_id=5)

    error_msg_6 = "num_parallel_workers exceeds"
    with pytest.raises(ValueError, match=error_msg_6):
        ds.EMnistDataset(DATA_DIR,"byclass","train",shuffle=False, num_parallel_workers=0)
        ds.EMnistDataset(DATA_DIR,"byclass","test",shuffle=False, num_parallel_workers=0)
    with pytest.raises(ValueError, match=error_msg_6):
        ds.EMnistDataset(DATA_DIR,"byclass","train", shuffle=False, num_parallel_workers=256)
        ds.EMnistDataset(DATA_DIR,"byclass","test", shuffle=False, num_parallel_workers=256)
    with pytest.raises(ValueError, match=error_msg_6):
        ds.EMnistDataset(DATA_DIR,"byclass","train", shuffle=False, num_parallel_workers=-2)
        ds.EMnistDataset(DATA_DIR,"byclass","test", shuffle=False, num_parallel_workers=-2)

    error_msg_7 = "Argument shard_id"
    with pytest.raises(TypeError, match=error_msg_7):
        ds.EMnistDataset(DATA_DIR,"byclass","train", num_shards=2, shard_id="0")
        ds.EMnistDataset(DATA_DIR,"byclass","test", num_shards=2, shard_id="0")

    def exception_func(item):
        raise Exception("Error occur!")

    #  error_msg_8 = "The corresponding data files"
    #  with pytest.raises(RuntimeError, match=error_msg_8):
    #      data = ds.EMnistDataset(DATA_DIR,"byclass")
    #      data = data.map(operations=exception_func, input_columns=["image"], num_parallel_workers=1)
    #      for _ in data.__iter__():
    #          pass
    #  with pytest.raises(RuntimeError, match=error_msg_8):
    #      data = ds.EMnistDataset(DATA_DIR,"byclass")
    #      data = data.map(operations=vision.Decode(), input_columns=["image"], num_parallel_workers=1)
    #      data = data.map(operations=exception_func, input_columns=["image"], num_parallel_workers=1)
    #      for _ in data.__iter__():
    #          pass
    #  with pytest.raises(RuntimeError, match=error_msg_8):
    #      data = ds.EMnistDataset(DATA_DIR,"byclass")
    #      data = data.map(operations=exception_func, input_columns=["label"], num_parallel_workers=1)
    #      for _ in data.__iter__():
    #          pass

    ### 
    error_msg_9 = "Invalid data, no valid data matching the dataset API EMnistDataset. Please check file path or dataset API."
    with pytest.raises(RuntimeError, match=error_msg_9):
        train_data = ds.EMnistDataset(WRONG_DIR,"byclass","train")
        for _ in train_data.__iter__():
            pass

    error_msg_10 = "Invalid data, no valid data matching the dataset API EMnistDataset. Please check file path or dataset API."
    with pytest.raises(RuntimeError, match=error_msg_10):
        test_data = ds.USPSDataset(WRONG_DIR,"byclass","test")
        for _ in test_data.__iter__():
            pass

def test_emnist_visualize(plot=False):
    """
    Visualize EMnistDataset results
    """
    logger.info("Test EMnistDataset visualization")

    train_data = ds.EMnistDataset(DATA_DIR,"byclass","train",num_samples=10, shuffle=False)
    num_iter = 0
    image_list, label_list = [], []
    for item in train_data.create_dict_iterator(num_epochs=1, output_numpy=True):
        image = item["image"]
        label = item["label"]
        image_list.append(image)
        label_list.append("label {}".format(label))
        assert isinstance(image, np.ndarray)
        assert image.shape == (28, 28, 1)
        assert image.dtype == np.uint8
        assert label.dtype == np.uint32
        num_iter += 1
    assert num_iter == 10
    if plot:
        visualize_dataset(image_list, label_list)

    test_data = ds.EMnistDataset(DATA_DIR,"byclass","test",num_samples=10, shuffle=False)
    num_iter = 0
    image_list, label_list = [], []
    for item in test_data.create_dict_iterator(num_epochs=1, output_numpy=True):
        image = item["image"]
        label = item["label"]
        image_list.append(image)
        label_list.append("label {}".format(label))
        assert isinstance(image, np.ndarray)
        assert image.shape == (28, 28, 1)
        assert image.dtype == np.uint8
        assert label.dtype == np.uint32
        num_iter += 1
    assert num_iter == 10
    if plot:
        visualize_dataset(image_list, label_list)

def test_emnist_usage():
    """
    Validate EMnistDataset image readings
    """
    logger.info("Test EMnistDataset usage flag")

    def test_config(usage, emnist_path=None):
        emnist_path = DATA_DIR if emnist_path is None else emnist_path
        try:
            data = ds.EMnistDataset(emnist_path,"byclass",usage=usage, shuffle=False)
            num_rows = 0
            for _ in data.create_dict_iterator(num_epochs=1, output_numpy=True):
                num_rows += 1
        except (ValueError, TypeError, RuntimeError) as e:
            return str(e)
        return num_rows

    assert test_config("train") == 697932
    assert test_config("test") == 116323

    assert "usage is not within the valid set of ['train', 'test', 'all']" in test_config("invalid")
    assert "Argument usage with value ['list'] is not of type [<class 'str'>]" in test_config(["list"])

    # change this directory to the folder that contains all emnist files
    all_files_path = None

    # the following tests on the entire datasets
    if all_files_path is not None:
        assert test_config("train", all_files_path) == 697932
        assert test_config("test", all_files_path) == 116323
        assert test_config("all", all_files_path) == 814255
        assert ds.EMnistDataset(all_files_path,"byclass",usage="test").get_dataset_size() == 697932
        assert ds.EMnistDataset(all_files_path,"byclass",usage="test").get_dataset_size() == 116323
        assert ds.EMnistDataset(all_files_path,"byclass",usage="all").get_dataset_size() == 814255

def test_emnist_split():
    """
    Validate EMnistDataset image readings
    """
    def test_config(split,usage, emnist_path=None):
        emnist_path = DATA_DIR if emnist_path is None else emnist_path
        try:
            data = ds.EMnistDataset(emnist_path,split,usage=usage, shuffle=False)
            num_rows = 0
            for _ in data.create_dict_iterator(num_epochs=1, output_numpy=True):
                num_rows += 1
        except (ValueError, TypeError, RuntimeError) as e:
            return str(e)
        return num_rows

    assert test_config("byclass","train") == 697932
    assert test_config("byclass","test") == 116323
    assert "split is not within the valid set of ['byclass', 'bymerge', 'balanced', 'letters', 'digits', 'mnist']" in test_config("invalid","train")
    assert "Argument split with value ['list'] is not of type [<class 'str'>]" in test_config(["list"],"train")

if __name__ == '__main__':
    test_emnist_content_check()
    test_emnist_basic()
    test_emnist_pk_sampler() 
    test_emnist_sequential_sampler()
    test_emnist_exception()
    test_emnist_visualize(plot=True)
    test_emnist_usage()
    test_emnist_split()
