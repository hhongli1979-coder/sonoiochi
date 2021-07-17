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
Test STL10 dataset operators
"""
import os
import pytest
import numpy as np
from typing import cast, Optional, Tuple
import matplotlib.pyplot as plt
import mindspore.dataset as ds
import mindspore.dataset.vision.c_transforms as vision
from mindspore import log as logger

DATA_DIR = "../data/dataset/testSTL10Dataset"
WRONG_DIR = "../data/dataset/testMnistData"

def loadfile(path_to_data: str, path_to_labels: Optional[str] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    # Pytorch source code
    labels = None
    if path_to_labels:
        with open(path_to_labels, 'rb') as f:
            labels = np.fromfile(f, dtype=np.uint8) - 1  # 0-based

    with open(path_to_data, 'rb') as f:
        # read whole file in uint8 chunks
        everything = np.fromfile(f, dtype=np.uint8)
        images = np.reshape(everything, (-1, 3, 96, 96))
        images = np.transpose(images, (0, 1, 3, 2))
    return images, labels

def load_stl10(path, usage):
    """
    load STL10 data
    """
    assert usage in ["train", "test", "unlabeled", "train+unlabeled"]
    
    if usage == "train":
        image_path = os.path.join(path, "train_X.bin")
        label_path = os.path.join(path, "train_y.bin")
        images, labels = loadfile(image_path, label_path)

    elif usage == "train+unlabeled":
        image_path = os.path.join(path, "train_X.bin")
        label_path = os.path.join(path, "train_y.bin")
        images, labels = loadfile(image_path, label_path)

        image_path = os.path.join(path, "unlabeled_X.bin")
        unlabeled_image, _ = loadfile(image_path)

        images = np.concatenate((images, unlabeled_image))
        labels = np.concatenate((labels, np.asarray([-1] * unlabeled_image.shape[0])))        

    elif usage == "unlabeled":
        image_path = os.path.join(path, "unlabeled_X.bin")

        images, _ = loadfile(image_path)
        labels = np.asarray([-1] * images.shape[0])

    elif usage == "test":     
        image_path = os.path.join(path, "test_X.bin")
        label_path = os.path.join(path, "test_y.bin")

        images, labels = loadfile(image_path, label_path)

    else:   # usage == "all"
        image_path = os.path.join(path, "train_X.bin")
        label_path = os.path.join(path, "train_y.bin")
        images, labels = loadfile(image_path, label_path)

        image_path = os.path.join(path, "test_X.bin")
        label_path = os.path.join(path, "test_y.bin")

        test_image, test_label = loadfile(image_path, label_path)
        
        images = np.concatenate((images, test_image))
        labels = np.concatenate((labels, test_label))

        image_path = os.path.join(path, "unlabeled_X.bin")
        unlabeled_image, _ = loadfile(image_path)

        images = np.concatenate((images, unlabeled_image))
        labels = np.concatenate((labels, np.asarray([-1] * unlabeled_image.shape[0])))        

    return images, labels

def visualize_dataset(images, labels):
    """
    Helper function to visualize the dataset samples
    """
    num_samples = len(images)
    for i in range(num_samples):
        plt.subplot(1, num_samples, i + 1)
        plt.imshow(np.transpose(images[i], (1,2,0)))
        plt.title(labels[i])
    plt.show()

def test_stl10_content_check():
    """
    Validate STL10Dataset image readings
    """
    logger.info("Test STL10Dataset Op with content check")
    # 1. train data
    data1 = ds.STL10Dataset(DATA_DIR, usage = "train", num_samples=5000, shuffle=False)
    images, labels = load_stl10(DATA_DIR, "train")
    num_iter = 0
    # in this example, each dictionary has keys "image" and "label"
    for i, d in enumerate(data1.create_dict_iterator(num_epochs=1, output_numpy=True)):
        np.testing.assert_array_equal(d["image"], np.transpose(images[i], (1,2,0)))
        np.testing.assert_array_equal(d["label"], labels[i])
        num_iter += 1
    assert num_iter == 5000
    
    # 2. test data
    data1 = ds.STL10Dataset(DATA_DIR, usage="test", num_samples=8000, shuffle=False)
    images, labels = load_stl10(DATA_DIR, "test")
    num_iter = 0
    # in this example, each dictionary has keys "image" and "label"
    for i, d in enumerate(data1.create_dict_iterator(num_epochs=1, output_numpy=True)):
        np.testing.assert_array_equal(d["image"], np.transpose(images[i], (1,2,0)))
        np.testing.assert_array_equal(d["label"], labels[i])
        num_iter += 1
    assert num_iter == 8000

    # 3. unlabeled data
    data1 = ds.STL10Dataset(DATA_DIR, usage="unlabeled", num_samples=100000, shuffle=False)
    images, labels = load_stl10(DATA_DIR, "unlabeled")
    num_iter = 0
    # in this example, each dictionary has keys "image" and "label"
    for i, d in enumerate(data1.create_dict_iterator(num_epochs=1, output_numpy=True)):
        np.testing.assert_array_equal(d["image"], np.transpose(images[i], (1,2,0)))
        np.testing.assert_array_equal(d["label"], labels[i])
        num_iter += 1
    assert num_iter == 100000
    
    # 4. train+unlabeled data
    data1 = ds.STL10Dataset(DATA_DIR, usage="train+unlabeled", num_samples=105000, shuffle=False)
    images, labels = load_stl10(DATA_DIR, "train+unlabeled")
    num_iter = 0
    # in this example, each dictionary has keys "image" and "label"
    for i, d in enumerate(data1.create_dict_iterator(num_epochs=1, output_numpy=True)):
        np.testing.assert_array_equal(d["image"], np.transpose(images[i], (1,2,0)))
        np.testing.assert_array_equal(d["label"], labels[i])
        num_iter += 1
    assert num_iter == 105000

    # 4. all data
    data1 = ds.STL10Dataset(DATA_DIR, usage="all", num_samples=113000, shuffle=False)
    images, labels = load_stl10(DATA_DIR, "train+unlabeled")
    num_iter = 0
    # in this example, each dictionary has keys "image" and "label"
    for i, d in enumerate(data1.create_dict_iterator(num_epochs=1, output_numpy=True)):
        np.testing.assert_array_equal(d["image"], np.transpose(images[i], (1,2,0)))
        np.testing.assert_array_equal(d["label"], labels[i])
        num_iter += 1
    assert num_iter == 113000    
    
    
def test_stl10_basic():
    """
    Validate STL10Dataset
    """
    logger.info("Test STL10Dataset Op")

    # case 1: test loading whole dataset
    train_data = ds.STL10Dataset(DATA_DIR, "train")
    num_iter = 0
    for _ in train_data.create_dict_iterator(num_epochs=1):
        num_iter += 1
    assert num_iter == 5000

    test_data = ds.STL10Dataset(DATA_DIR, "test")
    num_iter = 0
    for _ in test_data.create_dict_iterator(num_epochs=1):
        num_iter += 1
    assert num_iter == 8000

    unlabeled_data = ds.STL10Dataset(DATA_DIR, "unlabeled")
    num_iter = 0
    for _ in unlabeled_data.create_dict_iterator(num_epochs=1):
        num_iter += 1
    assert num_iter == 100000

    train_unlabeled_data = ds.STL10Dataset(DATA_DIR, "train+unlabeled")
    num_iter = 0
    for _ in train_unlabeled_data.create_dict_iterator(num_epochs=1):
        num_iter += 1
    assert num_iter == 105000    

    # case 2: test num_samples
    train_data = ds.STL10Dataset(DATA_DIR, "train", num_samples=500)
    num_iter = 0
    for _ in train_data.create_dict_iterator(num_epochs=1):
        num_iter += 1
    assert num_iter == 500

    test_data = ds.STL10Dataset(DATA_DIR, "test", num_samples=500)
    num_iter = 0
    for _ in test_data.create_dict_iterator(num_epochs=1):
        num_iter += 1
    assert num_iter == 500

    unlabeled_data = ds.STL10Dataset(DATA_DIR, "unlabeled", num_samples=500)
    num_iter = 0
    for _ in unlabeled_data.create_dict_iterator(num_epochs=1):
        num_iter += 1
    assert num_iter == 500    

    train_unlabeled_data = ds.STL10Dataset(DATA_DIR, "train+unlabeled", num_samples=500)
    num_iter = 0
    for _ in train_unlabeled_data.create_dict_iterator(num_epochs=1):
        num_iter += 1
    assert num_iter == 500  

    # case 3: test repeat
    train_data = ds.STL10Dataset(DATA_DIR, "train", num_samples=200)
    train_data = train_data.repeat(5)
    num_iter = 0
    for _ in train_data.create_dict_iterator(num_epochs=1):
        num_iter += 1
    assert num_iter == 1000

    test_data = ds.STL10Dataset(DATA_DIR, "test", num_samples=200)
    test_data = test_data.repeat(5)
    num_iter = 0
    for _ in test_data.create_dict_iterator(num_epochs=1):
        num_iter += 1
    assert num_iter == 1000

    unlabeled_data = ds.STL10Dataset(DATA_DIR, "unlabeled", num_samples=200)
    unlabeled_data = unlabeled_data.repeat(5)
    num_iter = 0
    for _ in unlabeled_data.create_dict_iterator(num_epochs=1):
        num_iter += 1
    assert num_iter == 1000    

    train_unlabeled_data = ds.STL10Dataset(DATA_DIR, "train+unlabeled", num_samples=200)
    train_unlabeled_data = train_unlabeled_data.repeat(5)
    num_iter = 0
    for _ in train_unlabeled_data.create_dict_iterator(num_epochs=1):
        num_iter += 1
    assert num_iter == 1000

    # case 4: test batch with drop_remainder=False
    train_data = ds.STL10Dataset(DATA_DIR, "train", num_samples=100)
    assert train_data.get_dataset_size() == 100
    assert train_data.get_batch_size() == 1
    train_data = train_data.batch(batch_size=7)  # drop_remainder is default to be False
    assert train_data.get_batch_size() == 7
    assert train_data.get_dataset_size() == 15

    num_iter = 0
    for _ in train_data.create_dict_iterator(num_epochs=1):
        num_iter += 1
    assert num_iter == 15

    test_data = ds.STL10Dataset(DATA_DIR, "test", num_samples=100)
    assert test_data.get_dataset_size() == 100
    assert test_data.get_batch_size() == 1
    test_data = test_data.batch(batch_size=7)  # drop_remainder is default to be False
    assert test_data.get_batch_size() == 7
    assert test_data.get_dataset_size() == 15

    num_iter = 0
    for _ in test_data.create_dict_iterator(num_epochs=1):
        num_iter += 1
    assert num_iter == 15

    unlabeled_data = ds.STL10Dataset(DATA_DIR, "unlabeled", num_samples=100)
    assert unlabeled_data.get_dataset_size() == 100
    assert unlabeled_data.get_batch_size() == 1
    unlabeled_data = unlabeled_data.batch(batch_size=7)  # drop_remainder is default to be False
    assert unlabeled_data.get_batch_size() == 7
    assert unlabeled_data.get_dataset_size() == 15

    num_iter = 0
    for _ in unlabeled_data.create_dict_iterator(num_epochs=1):
        num_iter += 1
    assert num_iter == 15

    train_unlabeled_data = ds.STL10Dataset(DATA_DIR, "train+unlabeled", num_samples=100)
    assert train_unlabeled_data.get_dataset_size() == 100
    assert train_unlabeled_data.get_batch_size() == 1
    train_unlabeled_data = train_unlabeled_data.batch(batch_size=7)  # drop_remainder is default to be False
    assert train_unlabeled_data.get_batch_size() == 7
    assert train_unlabeled_data.get_dataset_size() == 15

    num_iter = 0
    for _ in train_unlabeled_data.create_dict_iterator(num_epochs=1):
        num_iter += 1
    assert num_iter == 15

    # case 5: test batch with drop_remainder=True
    train_data = ds.STL10Dataset(DATA_DIR, "train", num_samples=100)
    assert train_data.get_dataset_size() == 100
    assert train_data.get_batch_size() == 1
    train_data = train_data.batch(batch_size=7, drop_remainder=True)  # the rest of incomplete batch will be dropped
    assert train_data.get_dataset_size() == 14
    assert train_data.get_batch_size() == 7
    num_iter = 0
    for _ in train_data.create_dict_iterator(num_epochs=1):
        num_iter += 1
    assert num_iter == 14

    test_data = ds.STL10Dataset(DATA_DIR, "test", num_samples=100)
    assert test_data.get_dataset_size() == 100
    assert test_data.get_batch_size() == 1
    test_data = test_data.batch(batch_size=7, drop_remainder=True)  # the rest of incomplete batch will be dropped
    assert test_data.get_dataset_size() == 14
    assert test_data.get_batch_size() == 7
    num_iter = 0
    for _ in test_data.create_dict_iterator(num_epochs=1):
        num_iter += 1
    assert num_iter == 14

    unlabeled_data = ds.STL10Dataset(DATA_DIR, "unlabeled", num_samples=100)
    assert unlabeled_data.get_dataset_size() == 100
    assert unlabeled_data.get_batch_size() == 1
    unlabeled_data = unlabeled_data.batch(batch_size=7, drop_remainder=True)  # the rest of incomplete batch will be dropped
    assert unlabeled_data.get_dataset_size() == 14
    assert unlabeled_data.get_batch_size() == 7
    num_iter = 0
    for _ in unlabeled_data.create_dict_iterator(num_epochs=1):
        num_iter += 1
    assert num_iter == 14

    train_unlabeled_data = ds.STL10Dataset(DATA_DIR, "train+unlabeled", num_samples=100)
    assert train_unlabeled_data.get_dataset_size() == 100
    assert train_unlabeled_data.get_batch_size() == 1
    train_unlabeled_data = train_unlabeled_data.batch(batch_size=7, drop_remainder=True)  # the rest of incomplete batch will be dropped
    assert train_unlabeled_data.get_dataset_size() == 14
    assert train_unlabeled_data.get_batch_size() == 7
    num_iter = 0
    for _ in train_unlabeled_data.create_dict_iterator(num_epochs=1):
        num_iter += 1
    assert num_iter == 14

def test_stl10_sequential_sampler():
    """
    Test STL10Dataset with SequentialSampler
    """
    logger.info("Test STL10Dataset Op with SequentialSampler")
    num_samples = 50
    sampler = ds.SequentialSampler(num_samples=num_samples)
    train_data_1 = ds.STL10Dataset(DATA_DIR, "train", sampler=sampler)
    train_data_2 = ds.STL10Dataset(DATA_DIR, "train", shuffle=False, num_samples=num_samples)
    label_list_1, label_list_2 = [], []
    num_iter = 0
    for item1, item2 in zip(train_data_1.create_dict_iterator(num_epochs=1), train_data_2.create_dict_iterator(num_epochs=1)):
        label_list_1.append(item1["label"].asnumpy())
        label_list_2.append(item2["label"].asnumpy())
        num_iter += 1
    np.testing.assert_array_equal(label_list_1, label_list_2)
    assert num_iter == num_samples

    num_samples = 50
    sampler = ds.SequentialSampler(num_samples=num_samples)
    test_data_1 = ds.STL10Dataset(DATA_DIR, "test", sampler=sampler)
    test_data_2 = ds.STL10Dataset(DATA_DIR, "test", shuffle=False, num_samples=num_samples)
    label_list_1, label_list_2 = [], []
    num_iter = 0
    for item1, item2 in zip(test_data_1.create_dict_iterator(num_epochs=1), test_data_2.create_dict_iterator(num_epochs=1)):
        label_list_1.append(item1["label"].asnumpy())
        label_list_2.append(item2["label"].asnumpy())
        num_iter += 1
    np.testing.assert_array_equal(label_list_1, label_list_2)
    assert num_iter == num_samples

    num_samples = 50
    sampler = ds.SequentialSampler(num_samples=num_samples)
    unlabeled_data_1 = ds.STL10Dataset(DATA_DIR, "unlabeled", sampler=sampler)
    unlabeled_data_2 = ds.STL10Dataset(DATA_DIR, "unlabeled", shuffle=False, num_samples=num_samples)
    label_list_1, label_list_2 = [], []
    num_iter = 0
    for item1, item2 in zip(unlabeled_data_1.create_dict_iterator(num_epochs=1), unlabeled_data_2.create_dict_iterator(num_epochs=1)):
        label_list_1.append(item1["label"].asnumpy())
        label_list_2.append(item2["label"].asnumpy())
        num_iter += 1
    np.testing.assert_array_equal(label_list_1, label_list_2)
    assert num_iter == num_samples

    num_samples = 50
    sampler = ds.SequentialSampler(num_samples=num_samples)
    train_unlabeled_data_1 = ds.STL10Dataset(DATA_DIR, "train+unlabeled", sampler=sampler)
    train_unlabeled_data_2 = ds.STL10Dataset(DATA_DIR, "train+unlabeled", shuffle=False, num_samples=num_samples)
    label_list_1, label_list_2 = [], []
    num_iter = 0
    for item1, item2 in zip(train_unlabeled_data_1.create_dict_iterator(num_epochs=1), train_unlabeled_data_2.create_dict_iterator(num_epochs=1)):
        label_list_1.append(item1["label"].asnumpy())
        label_list_2.append(item2["label"].asnumpy())
        num_iter += 1
    np.testing.assert_array_equal(label_list_1, label_list_2)
    assert num_iter == num_samples

def test_stl10_exception():
    """
    Test error cases for STL10Dataset
    """
    logger.info("Test error cases for STL10Dataset")
    error_msg_1 = "sampler and shuffle cannot be specified at the same time"
    with pytest.raises(RuntimeError, match=error_msg_1):
        ds.STL10Dataset(DATA_DIR, "train", shuffle=False, sampler=ds.PKSampler(3))
        ds.STL10Dataset(DATA_DIR, "test", shuffle=False, sampler=ds.PKSampler(3))
        ds.STL10Dataset(DATA_DIR, "unlabeled", shuffle=False, sampler=ds.PKSampler(3))
        ds.STL10Dataset(DATA_DIR, "train+unlabeled", shuffle=False, sampler=ds.PKSampler(3))
 
    error_msg_2 = "sampler and sharding cannot be specified at the same time"
    with pytest.raises(RuntimeError, match=error_msg_2):
        ds.STL10Dataset(DATA_DIR, "train", sampler=ds.PKSampler(3), num_shards=2, shard_id=0)
        ds.STL10Dataset(DATA_DIR, "test", sampler=ds.PKSampler(3), num_shards=2, shard_id=0)
        ds.STL10Dataset(DATA_DIR, "unlabeled", sampler=ds.PKSampler(3), num_shards=2, shard_id=0)
        ds.STL10Dataset(DATA_DIR, "train+unlabeled", sampler=ds.PKSampler(3), num_shards=2, shard_id=0)

    error_msg_3 = "num_shards is specified and currently requires shard_id as well"
    with pytest.raises(RuntimeError, match=error_msg_3):
        ds.STL10Dataset(DATA_DIR, "train", num_shards=10)
        ds.STL10Dataset(DATA_DIR, "test", num_shards=10)
        ds.STL10Dataset(DATA_DIR, "unlabeled", num_shards=10)
        ds.STL10Dataset(DATA_DIR, "train+unlabeled", num_shards=10)

    error_msg_4 = "shard_id is specified but num_shards is not"
    with pytest.raises(RuntimeError, match=error_msg_4):
        ds.STL10Dataset(DATA_DIR, "train", shard_id=0)
        ds.STL10Dataset(DATA_DIR, "test", shard_id=0)
        ds.STL10Dataset(DATA_DIR, "unlabeled", shard_id=0)
        ds.STL10Dataset(DATA_DIR, "train+unlabeled", shard_id=0)

    error_msg_5 = "Input shard_id is not within the required interval"
    with pytest.raises(ValueError, match=error_msg_5):
        ds.STL10Dataset(DATA_DIR, "train", num_shards=5, shard_id=-1)
        ds.STL10Dataset(DATA_DIR, "test", num_shards=5, shard_id=-1)
        ds.STL10Dataset(DATA_DIR, "unlabeled", num_shards=5, shard_id=-1)
        ds.STL10Dataset(DATA_DIR, "train+unlabeled", num_shards=5, shard_id=-1)
    with pytest.raises(ValueError, match=error_msg_5):
        ds.STL10Dataset(DATA_DIR, "train", num_shards=5, shard_id=5)
        ds.STL10Dataset(DATA_DIR, "test", num_shards=5, shard_id=5)
        ds.STL10Dataset(DATA_DIR, "unlabeled", num_shards=5, shard_id=5)
        ds.STL10Dataset(DATA_DIR, "train+unlabeled", num_shards=5, shard_id=5)
    with pytest.raises(ValueError, match=error_msg_5):
        ds.STL10Dataset(DATA_DIR, "train", num_shards=2, shard_id=5)
        ds.STL10Dataset(DATA_DIR, "test", num_shards=2, shard_id=5)
        ds.STL10Dataset(DATA_DIR, "unlabeled", num_shards=2, shard_id=5)
        ds.STL10Dataset(DATA_DIR, "train+unlabeled", num_shards=2, shard_id=5)
    error_msg_6 = "num_parallel_workers exceeds"
    with pytest.raises(ValueError, match=error_msg_6):
        ds.STL10Dataset(DATA_DIR, "train", shuffle=False, num_parallel_workers=0)
        ds.STL10Dataset(DATA_DIR, "test", shuffle=False, num_parallel_workers=0)
        ds.STL10Dataset(DATA_DIR, "unlabeled", shuffle=False, num_parallel_workers=0)
        ds.STL10Dataset(DATA_DIR, "train+unlabeled", shuffle=False, num_parallel_workers=0)
    with pytest.raises(ValueError, match=error_msg_6):
        ds.STL10Dataset(DATA_DIR, "train", shuffle=False, num_parallel_workers=256)
        ds.STL10Dataset(DATA_DIR, "test", shuffle=False, num_parallel_workers=256)
        ds.STL10Dataset(DATA_DIR, "unlabeled", shuffle=False, num_parallel_workers=256)
        ds.STL10Dataset(DATA_DIR, "train+unlabeled", shuffle=False, num_parallel_workers=256)
    with pytest.raises(ValueError, match=error_msg_6):
        ds.STL10Dataset(DATA_DIR, "train", shuffle=False, num_parallel_workers=-2)
        ds.STL10Dataset(DATA_DIR, "test", shuffle=False, num_parallel_workers=-2)
        ds.STL10Dataset(DATA_DIR, "unlabeled", shuffle=False, num_parallel_workers=-2)
        ds.STL10Dataset(DATA_DIR, "train+unlabeled", shuffle=False, num_parallel_workers=-2)
    error_msg_7 = "Argument shard_id"
    with pytest.raises(TypeError, match=error_msg_7):
        ds.STL10Dataset(DATA_DIR, "train", num_shards=2, shard_id="0")
        ds.STL10Dataset(DATA_DIR, "test", num_shards=2, shard_id="0")
        ds.STL10Dataset(DATA_DIR, "unlabeled", num_shards=2, shard_id="0")
        ds.STL10Dataset(DATA_DIR, "train+unlabeled", num_shards=2, shard_id="0")

    def exception_func(item):
        raise Exception("Error occur!")

    error_msg_8 = "The corresponding data files"
    with pytest.raises(RuntimeError, match=error_msg_8):
        train_data = ds.STL10Dataset(DATA_DIR, "train")
        train_data = train_data.map(operations=exception_func, input_columns=["image"], num_parallel_workers=1)
        for _ in train_data.__iter__():
            pass
        test_data = ds.STL10Dataset(DATA_DIR, "test")
        test_data = test_data.map(operations=exception_func, input_columns=["image"], num_parallel_workers=1)
        for _ in test_data.__iter__():
            pass
        unlabeled_data = ds.STL10Dataset(DATA_DIR, "unlabeled")
        unlabeled_data = unlabeled_data.map(operations=exception_func, input_columns=["image"], num_parallel_workers=1)
        for _ in unlabeled_data.__iter__():
            pass
        train_unlabeled_data = ds.STL10Dataset(DATA_DIR, "train+unlabeled")
        train_unlabeled_data = train_unlabeled_data.map(operations=exception_func, input_columns=["image"], num_parallel_workers=1)
        for _ in train_unlabeled_data.__iter__():
            pass
    with pytest.raises(RuntimeError, match=error_msg_8):
        train_data = ds.STL10Dataset(DATA_DIR, "train")
        train_data = train_data.map(operations=vision.Decode(), input_columns=["image"], num_parallel_workers=1)
        for _ in train_data.__iter__():
            pass
        test_data = ds.STL10Dataset(DATA_DIR, "test")
        test_data = test_data.map(operations=vision.Decode(), input_columns=["image"], num_parallel_workers=1)
        for _ in test_data.__iter__():
            pass
        unlabeled_data = ds.STL10Dataset(DATA_DIR, "unlabeled")
        unlabeled_data = unlabeled_data.map(operations=vision.Decode(), input_columns=["image"], num_parallel_workers=1)
        for _ in unlabeled_data.__iter__():
            pass
        train_unlabeled_data = ds.STL10Dataset(DATA_DIR, "train+unlabeled")
        train_unlabeled_data = train_unlabeled_data.map(operations=vision.Decode(), input_columns=["image"], num_parallel_workers=1)
        for _ in train_unlabeled_data.__iter__():
            pass
    # with pytest.raises(RuntimeError, match=error_msg_8):
    #     train_data = ds.STL10Dataset(DATA_DIR, "train")
    #     train_data = train_data.map(operations=exception_func, input_columns=["label"], num_parallel_workers=1)
    #     for _ in train_data.__iter__():
    #         pass
    #
    #     test_data = ds.STL10Dataset(DATA_DIR, "test")
    #     test_data = test_data.map(operations=exception_func, input_columns=["label"], num_parallel_workers=1)
    #     for _ in test_data.__iter__():
    #         pass

    error_msg_9 = "failed to find STL10 train data file"
    with pytest.raises(RuntimeError, match=error_msg_9):
        train_data = ds.STL10Dataset(WRONG_DIR,"train")
        for _ in train_data.__iter__():
            pass
    error_msg_10 = "failed to find STL10 test data file"
    with pytest.raises(RuntimeError, match=error_msg_10):
        test_data = ds.STL10Dataset(WRONG_DIR,"test")
        for _ in test_data.__iter__():
            pass
    error_msg_11 = "failed to find STL10 unlabeled data file"
    with pytest.raises(RuntimeError, match=error_msg_11):
        unlabeled_data = ds.STL10Dataset(WRONG_DIR,"unlabeled")
        for _ in unlabeled_data.__iter__():
            pass

def test_stl10_visualize(plot=False):
    """
    Visualize STL10Dataset results
    """
    logger.info("Test STL10Dataset visualization")

    train_data = ds.STL10Dataset(DATA_DIR, "train", num_samples=10, shuffle=False)
    num_iter = 0
    image_list, label_list = [], []
    for item in train_data.create_dict_iterator(num_epochs=1, output_numpy=True):
        image = item["image"]
        label = item["label"]
        image_list.append(image)
        label_list.append("label {}".format(label))
        assert isinstance(image, np.ndarray)
        assert image.shape == (96, 96, 3)
        assert image.dtype == np.uint8
        assert label.dtype == np.int32
        num_iter += 1
    assert num_iter == 10
    if plot:
        visualize_dataset(image_list, label_list)

    test_data = ds.STL10Dataset(DATA_DIR, "test", num_samples=10, shuffle=False)
    num_iter = 0
    image_list, label_list = [], []
    for item in test_data.create_dict_iterator(num_epochs=1, output_numpy=True):
        image = item["image"]
        label = item["label"]
        image_list.append(image)
        label_list.append("label {}".format(label))
        assert isinstance(image, np.ndarray)
        assert image.shape == (96, 96, 3)
        assert image.dtype == np.uint8
        assert label.dtype == np.int32
        num_iter += 1
    assert num_iter == 10
    if plot:
        visualize_dataset(image_list, label_list)

    unlabeled_data = ds.STL10Dataset(DATA_DIR, "unlabeled", num_samples=10, shuffle=False)
    num_iter = 0
    image_list, label_list = [], []
    for item in unlabeled_data.create_dict_iterator(num_epochs=1, output_numpy=True):
        image = item["image"]
        label = item["label"]
        image_list.append(image)
        label_list.append("label {}".format(label))
        assert isinstance(image, np.ndarray)
        assert image.shape == (96, 96, 3)
        assert image.dtype == np.uint8
        assert label.dtype == np.int32
        num_iter += 1
    assert num_iter == 10
    if plot:
        visualize_dataset(image_list, label_list)

    train_unlabeled_data = ds.STL10Dataset(DATA_DIR, "train+unlabeled", num_samples=10, shuffle=False)
    num_iter = 0
    image_list, label_list = [], []
    for item in train_unlabeled_data.create_dict_iterator(num_epochs=1, output_numpy=True):
        image = item["image"]
        label = item["label"]
        image_list.append(image)
        label_list.append("label {}".format(label))
        assert isinstance(image, np.ndarray)
        assert image.shape == (96, 96, 3)
        assert image.dtype == np.uint8
        assert label.dtype == np.int32
        num_iter += 1
    assert num_iter == 10
    if plot:
        visualize_dataset(image_list, label_list)

def test_stl10_usage():
    """
    Validate STL10Dataset image readings
    """
    logger.info("Test STL10Dataset usage flag")

    def test_config(usage, path=None):
        path = DATA_DIR if path is None else path
        try:
            data = ds.STL10Dataset(path, usage=usage, shuffle=False)
            num_rows = 0
            for _ in data.create_dict_iterator(num_epochs=1, output_numpy=True):
                num_rows += 1
        except (ValueError, TypeError, RuntimeError) as e:
            return str(e)
        return num_rows

    assert test_config("train") == 5000
    assert test_config("test") == 8000
    assert test_config("unlabeled") == 100000
    assert test_config("train+unlabeled") == 105000

    assert "usage is not within the valid set of ['train', 'test', 'unlabeled', 'train+unlabeled', 'all']" in test_config("invalid")
    assert "Argument usage with value ['list'] is not of type [<class 'str'>]" in test_config(["list"])

    # change this directory to the folder that contains all STL10 files
    all_files_path = None
    # the following tests on the entire datasets
    if all_files_path is not None:
        assert test_config("train", all_files_path) == 5000
        assert test_config("test", all_files_path) == 8000
        assert test_config("unlabeled", all_files_path) == 100000
        assert test_config("train+unlabeled", all_files_path) == 105000

        assert ds.STL10Dataset(all_files_path, usage="train").get_dataset_size() == 5000
        assert ds.STL10Dataset(all_files_path, usage="test").get_dataset_size() == 8000
        assert ds.STL10Dataset(all_files_path, usage="unlabeled").get_dataset_size() == 100000
        assert ds.STL10Dataset(all_files_path, usage="train+unlabeled").get_dataset_size() == 105000



if __name__ == '__main__':
    test_stl10_content_check()
    test_stl10_basic()
    test_stl10_sequential_sampler()
    test_stl10_exception()
    test_stl10_visualize(plot=True)
    test_stl10_usage()
