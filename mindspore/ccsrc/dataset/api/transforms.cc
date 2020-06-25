/**
 * Copyright 2020 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "dataset/include/transforms.h"
#include "dataset/kernels/image/image_utils.h"
#include "dataset/kernels/image/normalize_op.h"
#include "dataset/kernels/image/decode_op.h"
#include "dataset/kernels/image/resize_op.h"
#include "dataset/kernels/image/random_crop_op.h"
#include "dataset/kernels/image/center_crop_op.h"
#include "dataset/kernels/image/uniform_aug_op.h"
#include "dataset/kernels/image/random_horizontal_flip_op.h"
#include "dataset/kernels/image/random_vertical_flip_op.h"
#include "dataset/kernels/image/cut_out_op.h"
#include "dataset/kernels/image/random_color_adjust_op.h"
#include "dataset/kernels/image/pad_op.h"

namespace mindspore {
namespace dataset {

// Transform operations for computer vision.
namespace vision
{
  // Function to create NormalizeOp.
  std::shared_ptr<TensorOp> Normalize(std::vector<float> mean, std::vector<float> std) {
    // Do some input validation.
    if (mean.size() != 3) {
      MS_LOG(ERROR) << "Normalize: mean vector has incorrect size: " << mean.size();
      return nullptr;
    }

    if (std.size() != 3) {
      MS_LOG(ERROR) << "Normalize: std vector has incorrect size: " << std.size();
      return nullptr;
    }

    std::shared_ptr<NormalizeOp> tensor_op = std::make_shared<NormalizeOp>(mean[0], mean[1], mean[2],
                                                                           std[0], std[1], std[2]);
    return tensor_op;
  }

  // Function to create DecodeOp.
  std::shared_ptr<TensorOp> Decode(bool rgb) {
    std::shared_ptr<DecodeOp> tensor_op = std::make_shared<DecodeOp>(rgb);
    return tensor_op;
  }

  // Function to create ResizeOp.
  std::shared_ptr<TensorOp> Resize(std::vector<int32_t> size) {
    // Do some input validation.
    if (size.empty() || size.size() > 2) {
      MS_LOG(ERROR) << "Resize: size vector has incorrect size: " << size.size();
      return nullptr;
    }

    int32_t height = size[0];
    int32_t width = 0;

    // User specified the width value.
    if (size.size() == 2) {
      width = size[1];
    }

    std::shared_ptr<ResizeOp> tensor_op = std::make_shared<ResizeOp>(height, width);
    return tensor_op;
  }

  // Function to create RandomCropOp.
  std::shared_ptr<TensorOp> RandomCrop(std::vector<int32_t> size,
                                       std::vector<int32_t> padding,
                                       bool pad_if_needed,
                                       std::vector<uint8_t> fill_value) {
    // Do some input validation.
    if (size.empty() || size.size() > 2) {
      MS_LOG(ERROR) << "RandomCrop: size vector has incorrect size: " << size.size();
      return nullptr;
    }

    if (padding.empty() || padding.size() != 4) {
      MS_LOG(ERROR) << "RandomCrop: padding vector has incorrect size: padding.size()";
      return nullptr;
    }

    if (fill_value.empty() || fill_value.size() != 3) {
      MS_LOG(ERROR) << "RandomCrop: fill_value vector has incorrect size: fill_value.size()";
      return nullptr;
    }

    int32_t crop_height = size[0];
    int32_t crop_width = 0;

    int32_t pad_top = padding[0];
    int32_t pad_bottom = padding[1];
    int32_t pad_left = padding[2];
    int32_t pad_right = padding[3];

    uint8_t fill_r = fill_value[0];
    uint8_t fill_g = fill_value[1];
    uint8_t fill_b = fill_value[2];

    // User has specified the crop_width value.
    if (size.size() == 2) {
      crop_width = size[1];
    }

    std::shared_ptr<RandomCropOp> tensor_op = std::make_shared<RandomCropOp>(crop_height, crop_width,
                                                                             pad_top, pad_bottom, pad_left, pad_right,
                                                                             BorderType::kConstant, pad_if_needed,
                                                                             fill_r, fill_g, fill_b);
    return tensor_op;
  }

  // Function to create CenterCropOp.
  std::shared_ptr<TensorOp> CenterCrop(std::vector<int32_t> size) {
    // Do some input validation.
    if (size.empty() || size.size() > 2) {
      MS_LOG(ERROR) << "CenterCrop: size vector has incorrect size.";
      return nullptr;
    }

    int32_t crop_height = size[0];
    int32_t crop_width = 0;

    // User has specified crop_width.
    if (size.size() == 2) {
      crop_width = size[1];
    }

    std::shared_ptr<CenterCropOp> tensor_op = std::make_shared<CenterCropOp>(crop_height, crop_width);
    return tensor_op;
  }

  // Function to create UniformAugOp.
  std::shared_ptr<TensorOp> UniformAug(std::vector<std::shared_ptr<TensorOp>> op_list, int32_t num_ops) {
    std::shared_ptr<UniformAugOp> tensor_op = std::make_shared<UniformAugOp>(op_list, num_ops);
    return tensor_op;
  }

  // Function to create RandomHorizontalFlip.
  std::shared_ptr<TensorOp> RandomHorizontalFlip(float probability) {
    std::shared_ptr<RandomHorizontalFlipOp> tensor_op = std::make_shared<RandomHorizontalFlipOp>(probability);
    return tensor_op;
  }

  // Function to create RandomVerticalFlip.
  std::shared_ptr<TensorOp> RandomVerticalFlip(float probability) {
    std::shared_ptr<RandomVerticalFlipOp> tensor_op = std::make_shared<RandomVerticalFlipOp>(probability);
    return tensor_op;
  }

  // Function to create PadOp.
  std::shared_ptr<TensorOp> Pad(std::vector<int32_t> padding, std::vector<uint8_t> fill_value,
                                BorderType padding_mode) {
    // Do some input validation.

    if (padding.empty() || padding.size() == 3 || padding.size() > 4) {
      MS_LOG(ERROR) << "Pad: padding vector has incorrect size: padding.size()";
      return nullptr;
    }

    if (fill_value.empty() || (fill_value.size() != 1 && fill_value.size() != 3)) {
      MS_LOG(ERROR) << "Pad: fill_value vector has incorrect size: fill_value.size()";
      return nullptr;
    }
    int32_t pad_top, pad_bottom, pad_left,  pad_right;
    switch (padding.size()) {
      case 1:
        pad_left = padding[0];
        pad_top = padding[0];
        pad_right = padding[0];
        pad_bottom = padding[0];
        break;
      case 2:
        pad_left = padding[0];
        pad_top = padding[1];
        pad_right = padding[0];
        pad_bottom = padding[1];
        break;
      default:
        pad_left = padding[0];
        pad_top = padding[1];
        pad_right = padding[2];
        pad_bottom = padding[3];
    }
    uint8_t fill_r, fill_g, fill_b;

    fill_r = fill_value[0];
    fill_g = fill_value[0];
    fill_b = fill_value[0];

    if (fill_value.size() == 3) {
      fill_r = fill_value[0];
      fill_g = fill_value[1];
      fill_b = fill_value[2];
    }

    std::shared_ptr<PadOp> tensor_op = std::make_shared<PadOp>(pad_top, pad_bottom, pad_left, pad_right,
                                                               padding_mode, fill_r, fill_g, fill_b);
    return tensor_op;
  }

  // Function to create CutOutOp.
  std::shared_ptr<TensorOp> CutOut(int32_t length, int32_t num_patches) {
    // Do some input validation.
    if (length < 0) {
      MS_LOG(ERROR) << "CutOut: length cannot be negative";
      return nullptr;
    }
    if (num_patches < 0) {
      MS_LOG(ERROR) << "CutOut: number of patches cannot be negative";
      return nullptr;
    }

    std::shared_ptr<CutOutOp> tensor_op = std::make_shared<CutOutOp>(length, length, num_patches, false, 0, 0, 0);
    return tensor_op;
}

  // Function to create RandomColorAdjustOp.
  std::shared_ptr<TensorOp> RandomColorAdjust(std::vector<float> brightness, std::vector<float> contrast,
                                              std::vector<float> saturation, std::vector<float> hue) {
    // Do some input validation.
    if (brightness.empty() || brightness.size() > 2) {
      MS_LOG(ERROR) << "RandomColorAdjust: brightness must be a vector of one or two values";
      return nullptr;
    }
    if (contrast.empty() || contrast.size() > 2) {
      MS_LOG(ERROR) << "RandomColorAdjust: contrast must be a vector of one or two values";
      return nullptr;
    }
    if (saturation.empty() || saturation.size() > 2) {
      MS_LOG(ERROR) << "RandomColorAdjust: saturation must be a vector of one or two values";
      return nullptr;
    }
    if (hue.empty() || hue.size() > 2) {
      MS_LOG(ERROR) << "RandomColorAdjust: hue must be a vector of one or two values";
      return nullptr;
    }

    float brightness_lb, brightness_ub, contrast_lb, contrast_ub, saturation_lb, saturation_ub, hue_lb, hue_ub;

    brightness_lb = brightness[0];
    brightness_ub = brightness[0];

    if (brightness.size() == 2)
      brightness_ub = brightness[1];

    contrast_lb = contrast[0];
    contrast_ub = contrast[0];

    if (contrast.size() == 2)
      contrast_ub = contrast[1];

    saturation_lb = saturation[0];
    saturation_ub = saturation[0];

    if (saturation.size() == 2)
      saturation_ub = saturation[1];

    hue_lb = hue[0];
    hue_ub = hue[0];

    if (hue.size() == 2)
      hue_ub = hue[1];

    std::shared_ptr<RandomColorAdjustOp> tensor_op = std::make_shared<RandomColorAdjustOp>(brightness_lb, brightness_ub,
                                                                                           contrast_lb, contrast_ub,
                                                                                           saturation_lb, saturation_ub,
                                                                                           hue_lb, hue_ub);
    return tensor_op;
}

}  // namespace vision
}  // namespace dataset
}  // namespace mindspore
