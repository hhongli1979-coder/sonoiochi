/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_INCLUDE_VISION_ASCEND_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_INCLUDE_VISION_ASCEND_H_

#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "include/api/status.h"
#include "minddata/dataset/include/constants.h"
#include "minddata/dataset/include/transforms.h"

namespace mindspore {
namespace dataset {

class TensorOperation;

// Transform operations for performing DVPP computer vision.
namespace vision {

class DvppCropJpegOperation;
class DvppDecodeResizeOperation;
class DvppDecodeResizeCropOperation;
class DvppDecodeJpegOperation;
class DvppDecodePngOperation;
class DvppResizeJpegOperation;

/// \brief Function to create a DvppCropJpeg TensorOperation.
/// \notes Tensor operation to crop JPEG image using the simulation algorithm of Ascend series
///     chip DVPP module. It is recommended to use this algorithm in the following scenarios:
///     When training, the DVPP of the Ascend chip is not used,
///     and the DVPP of the Ascend chip is used during inference,
///     and the accuracy of inference is lower than the accuracy of training;
///     and the input image size should be in range [32*32, 2048*2048].
///     Only images with an even resolution can be output. The output of odd resolution is not supported.
class DvppCropJpeg : public TensorTransform {
 public:
  /// \brief Constructor.
  /// \param[in] crop vector representing the output size of the final crop image.
  explicit DvppCropJpeg(std::vector<uint32_t> crop = {256, 256});

  /// \brief Destructor.
  ~DvppCropJpeg() = default;

  /// \brief Function to convert TensorTransform object into a TensorOperation object.
  /// \return Shared pointer to TensorOperation object.
  std::shared_ptr<TensorOperation> Parse() override;

 private:
  std::vector<uint32_t> crop_;
};

/// \brief Function to create a DvppDecodeResizeJpeg TensorOperation.
/// \notes Tensor operation to decode and resize JPEG image using the simulation algorithm of Ascend series
///     chip DVPP module. It is recommended to use this algorithm in the following scenarios:
///     When training, the DVPP of the Ascend chip is not used,
///     and the DVPP of the Ascend chip is used during inference,
///     and the accuracy of inference is lower than the accuracy of training;
///     and the input image size should be in range [32*32, 2048*2048].
///     Only images with an even resolution can be output. The output of odd resolution is not supported.
class DvppDecodeResizeJpeg : public TensorTransform {
 public:
  /// \brief Constructor.
  /// \param[in] resize A vector representing the output size of the intermediate resized image.
  ///     If size is a single value, smaller edge of the image will be resized to this value with
  ///     the same image aspect ratio. If size has 2 values, it should be (height, width).
  explicit DvppDecodeResizeJpeg(std::vector<uint32_t> resize = {256, 256});

  /// \brief Destructor.
  ~DvppDecodeResizeJpeg() = default;

  /// \brief Function to convert TensorTransform object into a TensorOperation object.
  /// \return Shared pointer to TensorOperation object.
  std::shared_ptr<TensorOperation> Parse() override;

 private:
  std::vector<uint32_t> resize_;
};

/// \brief Function to create a DvppDecodeResizeCropJpeg TensorOperation.
/// \notes Tensor operation to decode and resize JPEG image using the simulation algorithm of Ascend series
///     chip DVPP module. It is recommended to use this algorithm in the following scenarios:
///     When training, the DVPP of the Ascend chip is not used,
///     and the DVPP of the Ascend chip is used during inference,
///     and the accuracy of inference is lower than the accuracy of training;
///     and the input image size should be in range [32*32, 2048*2048].
///     Only images with an even resolution can be output. The output of odd resolution is not supported.
class DvppDecodeResizeCropJpeg : public TensorTransform {
 public:
  /// \brief Constructor.
  /// \param[in] crop vector representing the output size of the final crop image.
  /// \param[in] resize vector representing the output size of the intermediate resized image.
  ///     If size is a single value, smaller edge of the image will be resized to the value with
  ///     the same image aspect ratio. If size has 2 values, it should be (height, width).
  explicit DvppDecodeResizeCropJpeg(std::vector<uint32_t> crop = {224, 224}, std::vector<uint32_t> resize = {256, 256});

  /// \brief Destructor.
  ~DvppDecodeResizeCropJpeg() = default;

  /// \brief Function to convert TensorTransform object into a TensorOperation object.
  /// \return Shared pointer to TensorOperation object.
  std::shared_ptr<TensorOperation> Parse() override;

 private:
  std::vector<uint32_t> crop_;
  std::vector<uint32_t> resize_;
};

/// \brief Function to create a DvppDecodeJpeg TensorOperation.
/// \notes Tensor operation to decode JPEG image using the simulation algorithm of Ascend series
///     chip DVPP module. It is recommended to use this algorithm in the following scenarios:
///     When training, the DVPP of the Ascend chip is not used,
///     and the DVPP of the Ascend chip is used during inference,
///     and the accuracy of inference is lower than the accuracy of training;
///     and the input image size should be in range [32*32, 2048*2048].
///     Only images with an even resolution can be output. The output of odd resolution is not supported.
class DvppDecodeJpeg : public TensorTransform {
 public:
  /// \brief Constructor.
  DvppDecodeJpeg();

  /// \brief Destructor.
  ~DvppDecodeJpeg() = default;

  /// \brief Function to convert TensorTransform object into a TensorOperation object.
  /// \return Shared pointer to TensorOperation object.
  std::shared_ptr<TensorOperation> Parse() override;
};

/// \brief Function to create a DvppDecodePng TensorOperation.
/// \notes Tensor operation to decode PNG image using the simulation algorithm of Ascend series
///     chip DVPP module. It is recommended to use this algorithm in the following scenarios:
///     When training, the DVPP of the Ascend chip is not used,
///     and the DVPP of the Ascend chip is used during inference,
///     and the accuracy of inference is lower than the accuracy of training;
///     and the input image size should be in range [32*32, 2048*2048].
///     Only images with an even resolution can be output. The output of odd resolution is not supported.
class DvppDecodePng : public TensorTransform {
 public:
  /// \brief Constructor.
  DvppDecodePng();

  /// \brief Destructor.
  ~DvppDecodePng() = default;

  /// \brief Function to convert TensorTransform object into a TensorOperation object.
  /// \return Shared pointer to TensorOperation object.
  std::shared_ptr<TensorOperation> Parse() override;
};

/// \brief Function to create a DvppResizeJpeg TensorOperation.
/// \notes Tensor operation to resize JPEG image using Ascend series chip DVPP module.
///     It is recommended to use this algorithm in the following scenarios:
///     When training, the DVPP of the Ascend chip is not used,
///     and the DVPP of the Ascend chip is used during inference,
///     and the accuracy of inference is lower than the accuracy of training;
///     and the input image size should be in range [32*32, 2048*2048].
///     Only images with an even resolution can be output. The output of odd resolution is not supported.
class DvppResizeJpeg : public TensorTransform {
 public:
  /// \brief Constructor.
  /// \param[in] resize vector represents the shape of image after resize.
  explicit DvppResizeJpeg(std::vector<uint32_t> resize = {256, 256});

  /// \brief Destructor.
  ~DvppResizeJpeg() = default;

  /// \brief Function to convert TensorTransform object into a TensorOperation object.
  /// \return Shared pointer to TensorOperation object.
  std::shared_ptr<TensorOperation> Parse() override;

 private:
  std::vector<uint32_t> resize_;
};

}  // namespace vision
}  // namespace dataset
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_INCLUDE_VISION_ASCEND_H_
