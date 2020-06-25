# Copyright 2019 Huawei Technologies Co., Ltd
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
Testing the random horizontal flip op in DE
"""
import matplotlib.pyplot as plt
import numpy as np
import mindspore.dataset as ds
import mindspore.dataset.transforms.vision.c_transforms as c_vision
import mindspore.dataset.transforms.vision.py_transforms as py_vision
from mindspore import log as logger

import sys
sys.path.insert(1, "../../tests/ut/python/dataset") # this file was put inside /build/testing folder so change the path accordingly

from util import save_and_check_md5, visualize, diff_mse, \
    config_get_set_seed, config_get_set_num_parallel_workers

import matplotlib.patches as patches

GENERATE_GOLDEN = False

DATA_DIR = ["../../tests/ut/data/dataset/test_tf_file_3_images/train-0000-of-0001.data"]
SCHEMA_DIR = "../../tests/ut/data/dataset/test_tf_file_3_images/datasetSchema.json"

DATA_DIR2 = "../../tests/ut/data/dataset/testVOC2012" # UPDATE PATH AS REQUIRED



def fix_annotate(bboxes):
    """
    :param annotaion: in [label, x_min, y_min, w, h, truncate, difficult] format
    :return: annotation in [x_min, y_min, w, h, label, truncate, difficult] format
    """
    for bbox in bboxes:
        tmp = bbox[0]
        bbox[0] = bbox[1]
        bbox[1] = bbox[2]
        bbox[2] = bbox[3]
        bbox[3] = bbox[4]
        bbox[4] = tmp
    return bboxes


def h_flip(image):
    """
    Apply the random_horizontal
    """

    # with the seed provided in this test case, it will always flip.
    # that's why we flip here too
    image = image[:, ::-1, :]
    return image

def add_bounding_boxes(ax, bboxes):
    for bbox in bboxes:
        rect = patches.Rectangle((bbox[0], bbox[1]),
                                 bbox[2], bbox[3],
                                 linewidth=1, edgecolor='r', facecolor='none')
        # Add the patch to the Axes
        ax.add_patch(rect)


def visualize_mse(image_de_random_horizontal, image_pil_random_horizontal, mse, image_original):
    """
    visualizes the image using DE op and Numpy op
    """
    plt.subplot(141)
    plt.imshow(image_original)
    plt.title("Original image")

    plt.subplot(142)
    plt.imshow(image_de_random_horizontal)
    plt.title("DE random_horizontal image")

    plt.subplot(143)
    plt.imshow(image_pil_random_horizontal)
    plt.title("Horizontally flipped image")

    plt.subplot(144)
    plt.imshow(image_de_random_horizontal - image_pil_random_horizontal)
    plt.title("Difference image, mse : {}".format(mse))
    plt.show()

def test_voc_dataset():
    dataVoc1 = ds.VOCDataset(DATA_DIR2, task = "Detection", mode = "train", decode = True, shuffle = False)
    dataVoc2 = ds.VOCDataset(DATA_DIR2, task = "Detection", mode = "train", decode = True, shuffle = False)


    # for x in dataVoc1.create_dict_iterator():
    #     print (x["image"])
    
    print("DATASET LOADED")

    decode_op = c_vision.Decode()
    random_horizontal_bbox_op = c_vision.ResizeWithBBox((400,400)) ## define BB OP HERE << WITH PROB 1 ##

    # dataVoc1 = dataVoc1.map(input_columns=["image"], operations=decode_op)

    # dataVoc2 = dataVoc2.map(input_columns=["image"], operations=decode_op)
    # maps to fix annotations to HQ standard
    dataVoc1 = dataVoc1.map(input_columns=["annotation"],
                            output_columns=["annotation"],
                            operations=fix_annotate)
    dataVoc2 = dataVoc2.map(input_columns=["annotation"],
                            output_columns=["annotation"],
                            operations=fix_annotate)
    # map to apply ops
    dataVoc2 = dataVoc2.map(input_columns=["image", "annotation"],
                            output_columns=["image", "annotation"],
                            columns_order=["image", "annotation"],
                            operations=[random_horizontal_bbox_op]) ## Add column for "annotation"


    for ix, (unAugItem, augItem) in enumerate(zip(dataVoc1.create_dict_iterator(), dataVoc2.create_dict_iterator())):
        print("##########")
        ax = plt.subplot()
        plt.imshow(unAugItem["image"])
        # Create a Rectangle patch
        print("Original: ", unAugItem["annotation"])
        add_bounding_boxes(ax, unAugItem["annotation"]) # add boxes before
        plt.title("Original image: ")
        plt.show()
        ax = plt.subplot()
        plt.imshow(augItem["image"])
        plt.title("resized: ")
        print("Augmented: ", augItem["annotation"])
        add_bounding_boxes(ax, augItem["annotation"]) # add boxes after
        plt.show()

## IGNORE PREEXISTING FUNCTIONS CODE BELOW - ONLY FOR REFERENCE ##


def test_random_horizontal_valid_prob_c():
    """
    Test RandomHorizontalFlip op with c_transforms: valid non-default input, expect to pass
    """
    logger.info("test_random_horizontal_valid_prob_c")
    original_seed = config_get_set_seed(0)
    original_num_parallel_workers = config_get_set_num_parallel_workers(1)

    # Generate dataset
    data = ds.TFRecordDataset(DATA_DIR, SCHEMA_DIR, columns_list=["image"], shuffle=False)
    decode_op = c_vision.Decode()
    random_horizontal_op = c_vision.RandomHorizontalFlip(0.8)
    data = data.map(input_columns=["image"], operations=decode_op)
    data = data.map(input_columns=["image"], operations=random_horizontal_op)

    filename = "random_horizontal_01_c_result.npz"
    save_and_check_md5(data, filename, generate_golden=GENERATE_GOLDEN)

    # Restore config setting
    ds.config.set_seed(original_seed)
    ds.config.set_num_parallel_workers(original_num_parallel_workers)

def test_random_horizontal_valid_prob_py():
    """
    Test RandomHorizontalFlip op with py_transforms: valid non-default input, expect to pass
    """
    logger.info("test_random_horizontal_valid_prob_py")
    original_seed = config_get_set_seed(0)
    original_num_parallel_workers = config_get_set_num_parallel_workers(1)

    # Generate dataset
    data = ds.TFRecordDataset(DATA_DIR, SCHEMA_DIR, columns_list=["image"], shuffle=False)
    transforms = [
        py_vision.Decode(),
        py_vision.RandomHorizontalFlip(0.8),
        py_vision.ToTensor()
    ]
    transform = py_vision.ComposeOp(transforms)
    data = data.map(input_columns=["image"], operations=transform())

    filename = "random_horizontal_01_py_result.npz"
    save_and_check_md5(data, filename, generate_golden=GENERATE_GOLDEN)

    # Restore config setting
    ds.config.set_seed(original_seed)
    ds.config.set_num_parallel_workers(original_num_parallel_workers)

def test_random_horizontal_invalid_prob_c():
    """
    Test RandomHorizontalFlip op in c_transforms: invalid input, expect to raise error
    """
    logger.info("test_random_horizontal_invalid_prob_c")

    # Generate dataset
    data = ds.TFRecordDataset(DATA_DIR, SCHEMA_DIR, columns_list=["image"], shuffle=False)
    decode_op = c_vision.Decode()
    try:
        # Note: Valid range of prob should be [0.0, 1.0]
        random_horizontal_op = c_vision.RandomHorizontalFlip(1.5)
        data = data.map(input_columns=["image"], operations=decode_op)
        data = data.map(input_columns=["image"], operations=random_horizontal_op)
    except ValueError as e:
        logger.info("Got an exception in DE: {}".format(str(e)))
        assert "Input is not" in str(e)

def test_random_horizontal_invalid_prob_py():
    """
    Test RandomHorizontalFlip op in py_transforms: invalid input, expect to raise error
    """
    logger.info("test_random_horizontal_invalid_prob_py")

    # Generate dataset
    data = ds.TFRecordDataset(DATA_DIR, SCHEMA_DIR, columns_list=["image"], shuffle=False)

    try:
        transforms = [
            py_vision.Decode(),
            # Note: Valid range of prob should be [0.0, 1.0]
            py_vision.RandomHorizontalFlip(1.5),
            py_vision.ToTensor()
        ]
        transform = py_vision.ComposeOp(transforms)
        data = data.map(input_columns=["image"], operations=transform())
    except ValueError as e:
        logger.info("Got an exception in DE: {}".format(str(e)))
        assert "Input is not" in str(e)

def test_random_horizontal_comp(plot=False):
    """
    Test test_random_horizontal_flip and compare between python and c image augmentation ops
    """
    logger.info("test_random_horizontal_comp")
    # First dataset
    data1 = ds.TFRecordDataset(DATA_DIR, SCHEMA_DIR, columns_list=["image"], shuffle=False)
    decode_op = c_vision.Decode()
    # Note: The image must be flipped if prob is set to be 1
    random_horizontal_op = c_vision.RandomHorizontalFlip(1)
    data1 = data1.map(input_columns=["image"], operations=decode_op)
    data1 = data1.map(input_columns=["image"], operations=random_horizontal_op)

    # Second dataset
    data2 = ds.TFRecordDataset(DATA_DIR, SCHEMA_DIR, columns_list=["image"], shuffle=False)
    transforms = [
        py_vision.Decode(),
        # Note: The image must be flipped if prob is set to be 1
        py_vision.ResizeWithBBox(400),
        py_vision.ToTensor()
    ]
    transform = py_vision.ComposeOp(transforms)
    data2 = data2.map(input_columns=["image"], operations=transform())

    images_list_c = []
    images_list_py = []
    for item1, item2 in zip(data1.create_dict_iterator(), data2.create_dict_iterator()):
        image_c = item1["image"]
        image_py = (item2["image"].transpose(1, 2, 0) * 255).astype(np.uint8)
        images_list_c.append(image_c)
        images_list_py.append(image_py)

        # Check if the output images are the same
        mse = diff_mse(image_c, image_py)
        assert mse < 0.001
    if plot:
        visualize(images_list_c, images_list_py)

if __name__ == "__main__":
    test_voc_dataset()
    # test_random_horizontal_valid_prob_c()
    # test_random_horizontal_valid_prob_py()
    # test_random_horizontal_invalid_prob_c()
    # test_random_horizontal_invalid_prob_py()
    # test_random_horizontal_comp(True)
