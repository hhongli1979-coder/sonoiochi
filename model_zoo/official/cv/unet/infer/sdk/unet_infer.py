# coding=utf-8
#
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

import argparse
import base64
import json
import os

import cv2
import numpy as np

from multiclass_loader import MultiClassLoader
from sdk_infer_wrapper import SDKInferWrapper


def _parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", type=str, required=True,
                        help="path of dataset directory")
    parser.add_argument("--pipeline", type=str, required=True,
                        help="path of pipeline file")
    parser.add_argument("--output_dir", type=str, default="./infer_result",
                        help="path of output directory")
    return parser.parse_args()


def _parse_output_data(output_data):
    infer_result_data = json.loads(output_data.data.decode())
    content = json.loads(infer_result_data['metaData'][0]['content'])
    tensor_vec = content['tensorPackageVec'][0]['tensorVec'][0]
    data_str = tensor_vec['dataStr']
    tensor_shape = tensor_vec['tensorShape']
    infer_array = np.frombuffer(base64.b64decode(data_str), dtype=np.float32)
    return infer_array.reshape(tensor_shape)


def _calculate_accuracy(infer_image, mask_image):
    # import pdb;pdb.set_trace()
    mask_image = cv2.resize(mask_image, infer_image.shape[1:3])
    mask_image = mask_image.transpose(2, 1, 0)
    print(mask_image.shape)
    mask_image = (mask_image / 255.0).astype(np.int)
    mask_image = (mask_image > 0.5).astype(np.int)
    mask_image = (np.arange(2) == mask_image[..., None]).astype(np.int)

    infer_image = np.squeeze(infer_image, axis=0)
    inter = np.dot(infer_image.flatten(), mask_image.flatten())
    union = np.dot(infer_image.flatten(), infer_image.flatten()) + \
        np.dot(mask_image.flatten(), mask_image.flatten())

    single_dice = 2 * float(inter) / float(union + 1e-6)
    single_iou = single_dice / (2 - single_dice)
    return single_dice, single_iou


def main():
    args = _parser_args()
    sdk_infer = SDKInferWrapper()
    sdk_infer.load_pipeline(args.pipeline)
    data_loader = MultiClassLoader(args.dataset_dir)
    
    dice_sum = 0
    iou_sum = 0
    cnt = 0
    for image_id, image, mask in data_loader.iter_dataset():
        output_data = sdk_infer.do_infer(image)
        output_tensor = _parse_output_data(output_data)
        dice, iou=_calculate_accuracy(output_tensor, mask)
        print(f"single dice is: {dice}, single iou is: {iou}")
        dice_sum += dice
        iou_sum += iou
        os.makedirs(args.output_dir, exist_ok=True)
        np.save(os.path.join(args.output_dir, f"{image_id}"), output_tensor[0])
    
    print(f"========== Cross Valid dice coeff is: {dice_sum / cnt}")
    print(f"========== Cross Valid IOU is: {iou_sum / cnt}")

if __name__ == "__main__":
    main()

