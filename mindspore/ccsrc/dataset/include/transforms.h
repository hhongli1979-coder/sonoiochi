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

#ifndef DATASET_API_TRANSFORMS_H_
#define DATASET_API_TRANSFORMS_H_

#include <vector>
#include <memory>

namespace mindspore {
namespace dataset {

// Forward declare
class TensorOp;
enum class BorderType;

// Transform operations for performing computer vision.
namespace vision
{
  // Function to create a Normalize TensorOp.
  // @notes Normalize the input image with respect to mean and standard deviation.
  // @param mean - a vector of mean values for each channel, w.r.t channel order.
  // @param std - a vector of standard deviations for each channel, w.r.t. channel order.
  // @return Shared pointer to the current TensorOp.
  std::shared_ptr<TensorOp> Normalize(std::vector<float> mean, std::vector<float> std);

  // Function to create a Decode TensorOp.
  // @notes Decode the input image in RGB mode.
  // @param rgb - a boolean of whether to decode in RGB mode or not.
  // @return Shared pointer to the current TensorOp.
  std::shared_ptr<TensorOp> Decode(bool rgb = true);

  // Function to create a Resize TensorOp.
  // @notes Resize the input image to the given size..
  // @param size - a vector representing the output size of the resized image.
  //               If size is a single value, the image will be resized to this value with
  //               the same image aspect ratio. If size has 2 values, it should be (height, width).
  // @return Shared pointer to the current TensorOp.
  std::shared_ptr<TensorOp> Resize(std::vector<int32_t> size);

  // Function to create a RandomCrop TensorOp.
  // @notes Crop the input image at a random location.
  // @param size - a vector representing the output size of the cropped image.
  //               If size is a single value, a square crop of size (size, size) is returned.
  //               If size has 2 values, it should be (height, width).
  // @param padding - a vector with the value of pixels to pad the image. If 4 values are provided,
  //                  it pads the left, top, right and bottom respectively.
  // @param pad_if_needed - a boolean whether to pad the image if either side is smaller than
  //                        the given output size.
  // @param fill_value - a vector representing the pixel intensity of the borders, it is used to
  //                     fill R, G, B channels respectively.
  // @return Shared pointer to the current TensorOp.
  std::shared_ptr<TensorOp> RandomCrop(std::vector<int32_t> size,
                                       std::vector<int32_t> padding = {0,0,0,0},
                                       bool pad_if_needed = false,
                                       std::vector<uint8_t> fill_value = {0,0,0});

  // Function to create a CenterCrop TensorOp.
  // @notes Crops the input image at the center to the given size.
  // @param size - a vector representing the output size of the cropped image.
  //               If size is a single value, a square crop of size (size, size) is returned.
  //               If size has 2 values, it should be (height, width).
  // @return Shared pointer to the current TensorOp.
  std::shared_ptr<TensorOp> CenterCrop(std::vector<int32_t> size);

  // Function to create a UniformAug TensorOp.
  // @notes Tensor operation to perform randomly selected augmentation.
  // @param operations - a vector of TensorOp operations.
  // @param num_ops - integer representing the number of OPs to be selected and applied.
  // @return Shared pointer to the current TensorOp.
  std::shared_ptr<TensorOp> UniformAug(std::vector<std::shared_ptr<TensorOp>> op_list, int32_t num_ops = 2);

  // Function to create a RandomHorizontalFlip TensorOp.
  // @notes Tensor operation to perform random horizontal flip.
  // @param probability - float representing the probability of flip.
  // @return Shared pointer to the current TensorOp.
  std::shared_ptr<TensorOp> RandomHorizontalFlip(float probability = 0);

  // Function to create a RandomVerticalFlip TensorOp.
  // @notes Tensor operation to perform random vertical flip.
  // @param probability - float representing the probability of flip.
  // @return Shared pointer to the current TensorOp.
  std::shared_ptr<TensorOp> RandomVerticalFlip(float probability = 0);

  /// \brief Function to create a Pad TensorOp
  /// \notes Pads the image according to padding parameters
  /// \param[in] padding A vector representing the number of pixels to pad the image
  ///    If vector has one value, it pads all sides of the image with that value
  ///    If vector has two values, it pads left and right with the first and
  ///    top and bottom with the second value
  ///    If vector has four values, it pads left, top, right, and bottom with
  ///    those values respectively
  /// \param[in] fill_value A vector representing the pixel intensity of the borders if the padding_mode is
  ///    BorderType.kConstant. If 3 values are provided,
  ///    it is used to fill R, G, B channels respectively
  /// \param[in] padding_mode The method of padding (default=BorderType.kConstant)
  ///    Can be any of
  ///    [BorderType.kConstant, BorderType.kEdge, BorderType.kReflect, BorderType.kSymmetric]
  ///    - BorderType.kConstant, means it fills the border with constant values
  ///    - BorderType.kEdge, means it pads with the last value on the edge
  ///    - BorderType.kReflect, means it reflects the values on the edge omitting the last value of edge
  ///    - BorderType.kSymmetric, means it reflects the values on the edge repeating the last value of edge
  /// \return Shared pointer to the current TensorOp
  std::shared_ptr<TensorOp> Pad(std::vector<int32_t> padding, std::vector<uint8_t> fill_value,
                                BorderType padding_mode);



  /// \brief Function to create a CutOut TensorOp
  /// \notes Randomly cut (mask) out a given number of square patches from the input image
  /// \param[in] length Integer representing the side length of each square patch
  /// \param[in] num_patches Integer representing the number of patches to be cut out of an image
  /// \return Shared pointer to the current TensorOp
  std::shared_ptr<TensorOp> CutOut(int32_t length, int32_t num_patches);

  /// \brief Randomly adjust the brightness, contrast, saturation, and hue of the input image
  /// \param[in] brightness Brightness adjustment factor. Must be a vector of one or two values
  ///     if it's a vector of two values it needs to be in the form of [min, max]
  /// \param[in] contrast Contrast adjustment factor. Must be a vector of one or two values
  ///     if it's a vector of two values it needs to be in the form of [min, max]
  /// \param[in] saturation Saturation adjustment factor. Must be a vector of one or two values
  ///     if it's a vector of two values it needs to be in the form of [min, max]
  /// \param[in] hue Brightness adjustment factor. Must be a vector of one or two values
  ///     if it's a vector of two values it must be in the form of [min, max] where -0.5 <= min <= max <= 0.5
  /// \return Shared pointer to the current TensorOp
  std::shared_ptr<TensorOp> RandomColorAdjust(std::vector<float> brightness, std::vector<float> contrast,
                                              std::vector<float> saturation, std::vector<float> hue);

}
}  // namespace dataset
}  // namespace mindspore

#endif // DATASET_API_TRANSFORMS_H_
