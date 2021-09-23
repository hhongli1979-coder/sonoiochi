# Copyright 2021 Huawei Technologies Co., Ltd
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
# ============================================================================
"""Post process for 310 inference: calculate mIoU."""
import os
import cv2
import random
import argparse
import numpy as np

from src.config import config_hrnetv2_w48 as config


def parse_args():
    """Get arguments from command-line."""
    parser = argparse.ArgumentParser(description="HRNet Semantic Segmentation 310 Inference.")
    parser.add_argument("--result_path", type=str, default="./result_Files", help="Storage path of pred bin.")
    parser.add_argument("--label_path", type=str, help="Storage path of label bin.")
    args, _ = parser.parse_known_args()
    return args


def get_confusion_matrix(label, output, shape, num_class, ignore=-1):
    """
    Calcute the confusion matrix by given label and pred.
    """
    seg_pred = np.asarray(np.argmax(output, axis=3), dtype=np.uint8)
    seg_gt = np.asarray(label[:, :shape[-2], :shape[-1]], dtype=np.int32)

    ignore_index = seg_gt != ignore
    seg_gt = seg_gt[ignore_index]
    seg_pred = seg_pred[ignore_index]

    index = (seg_gt * num_class + seg_pred).astype("int32")
    label_count = np.bincount(index)
    confusion_matrix = np.zeros((num_class, num_class))

    for i_label in range(num_class):
        for i_pred in range(num_class):
            cur_index = i_label * num_class + i_pred
            if cur_index < len(label_count):
                confusion_matrix[i_label, i_pred] = label_count[cur_index]
    return confusion_matrix


def main(args):
    """Main function for mIoU calculation."""
    result_list = os.listdir(args.label_path)
    num_classes = config.dataset.num_classes
    confusion_matrix = np.zeros((num_classes, num_classes))
    ignore_label = config.dataset.ignore_label
    count = 0
    for result in result_list:
        prefix = result.rstrip(".bin")
        pred = np.fromfile(os.path.join(args.result_path, prefix + "_0.bin"), dtype=np.float32).reshape(19, 256, 512)
        output = pred.transpose(1, 2, 0)
        output = np.array([cv2.resize(output, (2048, 1024), interpolation=cv2.INTER_LINEAR)])
        label = np.fromfile(os.path.join(args.label_path, prefix + ".bin"), dtype=np.int32).reshape(1, 1024, 2048)
        confusion_matrix += get_confusion_matrix(label, output, [1, 1024, 2048], num_classes, ignore_label)
        count += 1
    print("Total number of images: ", count)

    pos = confusion_matrix.sum(1)
    res = confusion_matrix.sum(0)
    tp = np.diag(confusion_matrix)
    IoU_array = (tp / np.maximum(1.0, pos + res - tp))
    mean_IoU = IoU_array.mean()

    # Show results
    print("=========== 310 Inference Result ===========")
    print("mIoU:", mean_IoU)
    print("IoU array: \n", IoU_array)
    print("=========================================")


if __name__ == "__main__":
    args_opt = parse_args()
    main(args=args_opt)
