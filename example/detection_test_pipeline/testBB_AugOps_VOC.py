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
TESTING NEW BBOX OPS FOR DD Team
"""
import matplotlib.pyplot as plt
import mindspore.dataset as ds
import mindspore.dataset.transforms.vision.c_transforms as c_vision
import matplotlib.patches as patches
import numpy as np
import mindspore.dataset.transforms.vision.utils as utils

# from mindspore import log as logger
# import mindspore.dataset.transforms.vision.py_transforms as py_vision

# import sys
# sys.path.insert(1, "../../tests/ut/python/dataset")  # this file was put inside /build/tempTesting folder
# from util import save_and_check_md5, visualize, diff_mse, \
#     config_get_set_seed, config_get_set_num_parallel_workers


# DATA_DIR = ["../../tests/ut/data/dataset/test_tf_file_3_images/train-0000-of-0001.data"]
# SCHEMA_DIR = "../../tests/ut/data/dataset/test_tf_file_3_images/datasetSchema.json"

#DATA_DIR2 = "../../../tests/ut/data/dataset/testVOC2012"  # UPDATE PATH AS REQUIRED


DATA_DIR2="/home/ava/working_directory/mindspore/example/detection_test_pipeline/updatedVOC"

def fix_annotate(bboxes):
    """
    :param bboxes: in [label, x_min, y_min, w, h, truncate, difficult] format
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

class create_bbox:
    def __init__(self):
        pass
    def __call__(self, img):
        return img, np.array([[100,100,10000,10000,5,0,0],[10,10,200,400,5,0,0]])

def add_bounding_boxes(ax, bboxes):
    for bbox in bboxes:
        rect = patches.Rectangle((bbox[0], bbox[1]),
                                 bbox[2], bbox[3],
                                 linewidth=1, edgecolor='r', facecolor='none')
        # Add the patch to the Axes
        ax.add_patch(rect)

def test_voc_dataset():
    """
     Prints images side by side with and without Aug applied + bboxes to compare and test
    """
    dataVoc1 = ds.VOCDataset(DATA_DIR2, task="Detection", mode="train", decode=True, shuffle=False)
    dataVoc2 = ds.VOCDataset(DATA_DIR2, task="Detection", mode="train", decode=True, shuffle=False)

    test_op = c_vision.ResizeWithBBox((400,100))  # DEFINE TEST OP HERE -- (PROB1 IN CASE OF RANDOM)

    # maps to fix annotations to HQ standard

    dataVoc1 = dataVoc1.map(input_columns=["annotation"],
                            output_columns=["annotation"],
                            operations=fix_annotate)
    dataVoc2 = dataVoc2.map(input_columns=["annotation"],
                            output_columns=["annotation"],
                            operations=fix_annotate)

    #dataVoc1=dataVoc1.map(input_columns="image",operations=create_bbox(),output_columns=["image","badbbox"],columns_order=["image", "badbbox"])
    #dataVoc2=dataVoc2.map(input_columns="image",operations=create_bbox(),output_columns=["image","badbbox"],columns_order=["image", "badbbox"])

    # map to apply ops

    dataVoc2 = dataVoc2.map(input_columns=["image", "annotation"],
                            output_columns=["image", "annotation"],
                            columns_order=["image", "annotation"],
                            operations=[test_op])  # Add column for "annotation"


    for ix, (unAugItem, augItem) in enumerate(zip(dataVoc1.create_dict_iterator(), dataVoc2.create_dict_iterator())):

        ax = plt.subplot()
        plt.imshow(unAugItem["image"])
        print(unAugItem["image"].shape)
        add_bounding_boxes(ax, unAugItem["annotation"])  # add Orig BBoxes
        plt.title("Original" + str(ix+1))
        print("Original ", str(ix), " :",  unAugItem["annotation"])
        plt.show()

        ax = plt.subplot()
        plt.imshow(augItem["image"])

        print(augItem["image"].shape)
        add_bounding_boxes(ax, augItem["annotation"])  # add AugBBoxes
        plt.title("Augmented" + str(ix+1))
        print("Augmented ", str(ix), " ", augItem["annotation"], "\n")
        plt.show()


if __name__ == "__main__":
    test_voc_dataset()
