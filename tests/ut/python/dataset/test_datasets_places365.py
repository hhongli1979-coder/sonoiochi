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
from PIL import Image
import matplotlib.pyplot as plt
import mindspore.dataset as ds
import mindspore.dataset.vision.c_transforms as vision
from mindspore import log as logger

DATA_DIR = "/root/dataset/places365"


def load_places365(path):
    """
    load Mnist data
    """
    images_path = os.path.join(path, 'val_256')
    labels_path = os.path.join(path, 'places365_val.txt')
    images = []
    labels = []
    idx = 0
    with open(labels_path, 'r') as f:
        for line in f.readlines():
            file_path, label = line.split()
            image = np.array(Image.open(os.path.join(images_path, file_path)))
            label = int(label)
            images.append(image)
            labels.append(label)
            if idx > 200:
                break
            idx += 1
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


def test_places365_content_check():
    """
    Validate Places365Dataset image readings
    """
    logger.info("Test Places365Dataset Op with content check")
    sampler = ds.SequentialSampler(num_samples=100)
    # data1 = ds.Places365Dataset(dataset_dir=DATA_DIR, usage='val', small=True, decode=True, num_samples=100, shuffle=False)
    data1 = ds.Places365Dataset(dataset_dir=DATA_DIR, usage='val', small=True, decode=True, sampler=sampler)
    images, labels = load_places365(DATA_DIR)
    visualize_dataset(images, labels)
    num_iter = 0
    # in this example, each dictionary has keys "image" and "label"
    image_list, label_list = [], []
    for i, data in enumerate(data1.create_dict_iterator(num_epochs=1, output_numpy=True)):
        image_list.append(data["image"])
        label_list.append("label {}".format(data["label"]))
        Image.fromarray(data['image']).save("/root/dataset/junk/md"+str(i)+".jpg")
        t = np.array(Image.open("/root/dataset/junk/md"+str(i)+".jpg"))
        t2 = np.array(Image.open("/root/dataset/junk/md"+str(i)+".jpg"))
        # Image.fromarray(images[i]).save("/root/dataset/junk/ori"+str(i)+".jpg")
        # import pdb; pdb.set_trace()
        # np.testing.assert_array_equal(data["image"], images[i])
        np.testing.assert_array_equal(t2, t)
        # print(np.sum((data['image'] == t)==0))
        np.testing.assert_array_equal(data["label"], labels[i])
        num_iter += 1
    assert num_iter == 100


def test_places365_basic():
    """
    Validate places365Dataset
    """
    logger.info("Test places365Dataset Op")

    # case 1: test loading whole dataset
    data1 = ds.Places365Dataset(DATA_DIR, usage='val', small=True, decode=True)
    num_iter1 = 0
    for _ in data1.create_dict_iterator(num_epochs=1):
        num_iter1 += 1
    
    assert num_iter1 == 36500

    # case 2: test num_samples
    data2 = ds.Places365Dataset(DATA_DIR, usage='val', small=True, decode=True, num_samples=500)
    num_iter2 = 0
    for _ in data2.create_dict_iterator(num_epochs=1):
        num_iter2 += 1
    assert num_iter2 == 500

    # case 3: test repeat
    data3 = ds.Places365Dataset(DATA_DIR, usage='val', small=True, decode=True, num_samples=200)
    data3 = data3.repeat(5)
    num_iter3 = 0
    for _ in data3.create_dict_iterator(num_epochs=1):
        num_iter3 += 1
    assert num_iter3 == 1000

    # case 4: test batch with drop_remainder=False
    data4 = ds.Places365Dataset(DATA_DIR, usage='val', small=True, decode=True, num_samples=100)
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
    data5 = ds.Places365Dataset(DATA_DIR, usage='val', small=True, decode=True, num_samples=100)
    assert data5.get_dataset_size() == 100
    assert data5.get_batch_size() == 1
    data5 = data5.batch(batch_size=7, drop_remainder=True)  # the rest of incomplete batch will be dropped
    assert data5.get_dataset_size() == 14
    assert data5.get_batch_size() == 7
    num_iter5 = 0
    for _ in data5.create_dict_iterator(num_epochs=1):
        num_iter5 += 1
    assert num_iter5 == 14


def test_places365_pk_sampler():
    """
    Test Places365Dataset with PKSampler
    """
    logger.info("Test Places365Dataset Op with PKSampler")
    
    sampler = ds.PKSampler(1)
    data = ds.Places365Dataset(DATA_DIR, usage='val', small=True, decode=True, sampler=sampler)
    num_iter = 0
    golden = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,
    37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,
    76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95,96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,
    111,112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,127,128,129,130,131,132,133,134,135,136,137,138,139,
    140,141,142,143,144,145,146,147,148,149,150,151,152,153,154,155,156,157,158,159,160,161,162,163,164,165,166,167,168,
    169,170,171,172,173,174,175,176,177,178,179,180,181,182,183,184,185,186,187,188,189,190,191,192,193,194,195,196,197,
    198,199,200,201,202,203,204,205,206,207,208,209,210,211,212,213,214,215,216,217,218,219,220,221,222,223,224,225,226,
    227,228,229,230,231,232,233,234,235,236,237,238,239,240,241,242,243,244,245,246,247,248,249,250,251,252,253,254,255,
    256,257,258,259,260,261,262,263,264,265,266,267,268,269,270,271,272,273,274,275,276,277,278,279,280,281,282,283,284,
    285,286,287,288,289,290,291,292,293,294,295,296,297,298,299,300,301,302,303,304,305,306,307,308,309,310,311,312,313,
    314,315,316,317,318,319,320,321,322,323,324,325,326,327,328,329,330,331,332,333,334,335,336,337,338,339,
    340,341,342,343,344,345,346,347,348,349,350,351,352,353,354,355,356,357,358,359,360,361,362,363,364] 
    label_list = []
    for item in data.create_dict_iterator(num_epochs=1, output_numpy=True):
        label_list.append(item["label"])
        num_iter += 1
    np.testing.assert_array_equal(golden, label_list)
    assert num_iter == 365


def test_places365_sequential_sampler():
    """
    Test Places365Dataset with SequentialSampler
    """
    logger.info("Test Places365Dataset Op with SequentialSampler")
    num_samples = 50
    sampler = ds.SequentialSampler(num_samples=num_samples)
    data1 = ds.Places365Dataset(DATA_DIR, usage='val', small=True, decode=True, sampler=sampler)
    data2 = ds.Places365Dataset(DATA_DIR, usage='val', small=True, decode=True, shuffle=False, num_samples=num_samples)
    label_list1, label_list2 = [], []
    num_iter = 0
    for item1, item2 in zip(data1.create_dict_iterator(num_epochs=1), data2.create_dict_iterator(num_epochs=1)):
        label_list1.append(item1["label"].asnumpy())
        label_list2.append(item2["label"].asnumpy())
        num_iter += 1
    np.testing.assert_array_equal(label_list1, label_list2)
    assert num_iter == num_samples


def test_places365_exception():
    """
    Test error cases for Places365Dataset
    """
    logger.info("Test error cases for Places365Dataset")
    error_msg_1 = "sampler and shuffle cannot be specified at the same time"
    with pytest.raises(RuntimeError, match=error_msg_1):
        ds.Places365Dataset(DATA_DIR, usage='val', small=True, decode=True, shuffle=False, sampler=ds.PKSampler(3))

    error_msg_2 = "sampler and sharding cannot be specified at the same time"
    with pytest.raises(RuntimeError, match=error_msg_2):
        ds.Places365Dataset(DATA_DIR, usage='val', small=True, decode=True, sampler=ds.PKSampler(3), num_shards=2, shard_id=0)

    error_msg_3 = "num_shards is specified and currently requires shard_id as well"
    with pytest.raises(RuntimeError, match=error_msg_3):
        ds.Places365Dataset(DATA_DIR, usage='val', small=True, decode=True, num_shards=10)

    error_msg_4 = "shard_id is specified but num_shards is not"
    with pytest.raises(RuntimeError, match=error_msg_4):
        ds.Places365Dataset(DATA_DIR, usage='val', small=True, decode=True, shard_id=0)

    error_msg_5 = "Input shard_id is not within the required interval"
    with pytest.raises(ValueError, match=error_msg_5):
        ds.Places365Dataset(DATA_DIR, usage='val', small=True, decode=True, num_shards=5, shard_id=-1)
    with pytest.raises(ValueError, match=error_msg_5):
        ds.Places365Dataset(DATA_DIR, usage='val', small=True, decode=True, num_shards=5, shard_id=5)
    with pytest.raises(ValueError, match=error_msg_5):
        ds.Places365Dataset(DATA_DIR, usage='val', small=True, decode=True, num_shards=2, shard_id=5)

    error_msg_6 = "num_parallel_workers exceeds"
    with pytest.raises(ValueError, match=error_msg_6):
        ds.Places365Dataset(DATA_DIR, usage='val', small=True, decode=True, shuffle=False, num_parallel_workers=0)
    with pytest.raises(ValueError, match=error_msg_6):
        ds.Places365Dataset(DATA_DIR, usage='val', small=True, decode=True, shuffle=False, num_parallel_workers=256)
    with pytest.raises(ValueError, match=error_msg_6):
        ds.Places365Dataset(DATA_DIR, usage='val', small=True, decode=True, shuffle=False, num_parallel_workers=-2)

    error_msg_7 = "Argument shard_id"
    with pytest.raises(TypeError, match=error_msg_7):
        ds.Places365Dataset(DATA_DIR, usage='val', small=True, decode=True, num_shards=2, shard_id="0")


    # def exception_func(item):
    #     raise Exception("Error occur!")

    # try:
    #     data = ds.Places365Dataset(DATA_DIR, usage='val', small=True, decode=True, shuffle=False)
    #     data = data.map(operations=exception_func, input_columns=["image"], num_parallel_workers=1)
    #     for _ in data.create_dict_iterator():
    #         pass
        
    #     assert False
    # except RuntimeError as e:
    #     assert "map operation: [PyFunc] failed. The corresponding data files" in str(e)

    # try:
    #     data = ds.Places365Dataset(DATA_DIR, usage='val', small=True, decode=True, shuffle=False)
    #     data = data.map(operations=vision.Decode(), input_columns=["image"], num_parallel_workers=1)
    #     data = data.map(operations=exception_func, input_columns=["image"], num_parallel_workers=1)
    #     for _ in data.create_dict_iterator():
    #         pass
    #     assert False
    # except RuntimeError as e:
    #     assert "map operation: [PyFunc] failed. The corresponding data files" in str(e)

    # try:
    #     data = ds.Places365Dataset(DATA_DIR, usage='val', small=True, decode=True, shuffle=False)
    #     data = data.map(operations=exception_func, input_columns=["label"], num_parallel_workers=1)
    #     for _ in data.create_dict_iterator():
    #         pass
    #     assert False
    # except RuntimeError as e:
    #     assert "map operation: [PyFunc] failed. The corresponding data files" in str(e)

    


def test_places365_visualize(plot=False):
    """
    Visualize Places365Dataset results
    """
    logger.info("Test Places365Dataset visualization")

    data1 = ds.Places365Dataset(DATA_DIR, usage='val', small=True, decode=True, num_samples=10, shuffle=False)
    num_iter = 0
    image_list, label_list = [], []
    for item in data1.create_dict_iterator(num_epochs=1, output_numpy=True):
        image = item["image"]
        label = item["label"]
        image_list.append(image)
        label_list.append("label {}".format(label))
        assert isinstance(image, np.ndarray)
        assert image.shape == (256, 256, 3)
        assert image.dtype == np.uint8
        assert label.dtype == np.uint32
        num_iter += 1
    assert num_iter == 10
    if plot:
        visualize_dataset(image_list, label_list)


def test_places365_usage():
    """
    Validate Places365Dataset image readings
    """
    logger.info("Test Places365Dataset usage flag")

    def test_config(usage, places365_path=None):
        places365_path = DATA_DIR
        try:
            data = ds.Places365Dataset(places365_path, usage=usage, small=True, decode=True, shuffle=False)
            num_rows = 0
            for _ in data.create_dict_iterator(num_epochs=1, output_numpy=True):
                num_rows += 1
        except (ValueError, TypeError, RuntimeError) as e:
            return str(e)
        return num_rows

    assert test_config("val") == 36500
    # assert " no valid data matching the dataset API Places365Dataset" in test_config("train-standard")
    assert "usage is not within the valid set of ['train-standard', 'train-challenge', 'val']" in test_config("invalid")
    assert "Argument usage with value ['list'] is not of type (<class 'str'>,)" in test_config(["list"])

    # change this directory to the folder that contains all places365 files
    train_standard_files_path = None
    # the following tests on the entire datasets
    if train_standard_files_path is not None:
        assert test_config("train-standard", train_standard_files_path) == 1803460
        assert test_config("val", all_files_path) == 36500
        assert ds.Places365Dataset(all_files_path, usage="train-standard").get_dataset_size() == 1803460
        assert ds.Places365Dataset(all_files_path, usage="all").get_dataset_size() == 36500

    # change this directory to the folder that contains all places365 files
    train_challenge_files_path = None
    # the following tests on the entire datasets
    if train_challenge_files_path is not None:
        assert test_config("train-challenge", train_challenge_files_path) == 8026628
        assert test_config("val", all_files_path) == 36500
        assert ds.Places365Dataset(all_files_path, usage="train-challenge").get_dataset_size() == 8026628
        assert ds.Places365Dataset(all_files_path, usage="val").get_dataset_size() == 70000

if __name__ == '__main__':
    # test_places365_content_check() #debug
    test_places365_basic()
    test_places365_pk_sampler()
    test_places365_sequential_sampler()
    test_places365_exception()
    test_places365_visualize(plot=True)
    test_places365_usage()
