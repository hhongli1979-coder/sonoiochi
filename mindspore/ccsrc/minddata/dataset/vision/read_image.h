/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_VISION_READ_IMAGE_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_VISION_READ_IMAGE_H_

#include <algorithm>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <opencv2/opencv.hpp>

#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/include/dataset/iterator.h"

namespace mindspore {
namespace dataset {

enum class ImageReadMode {
  kUnchanged = -1,  ///load the image as is unchanged(with alpha channel, otherwise it gets cropped).
  kGRAYSCALE = 0,  ///convert image to the single channel grayscale image.
  kCOLOR = 1   ///convert image to the 3 channel BGR color image.
};

/// \brief read_image.
  
Status read_image(const std::string &path, int mode, TensorPtr *out);

}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_VISION_READ_IMAGE_H_
