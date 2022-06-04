/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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
#include "minddata/dataset/kernels/image/resized_crop_op.h"
#include "minddata/dataset/kernels/image/image_utils.h"
#include "minddata/dataset/util/status.h"

#include "minddata/dataset/kernels/ir/validators.h"

namespace mindspore {
namespace dataset {
const InterpolationMode ResizedCropOp::kDefInterpolation = InterpolationMode::kLinear;
Status ResizedCropOp::Compute(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output) {
  // input output tensor shape check
  int32_t rank1 = 2;
  int32_t rank2 = 3;
  IO_CHECK(input, output);
  if (input->Rank() != rank1 && input->Rank() != rank2) {
    std::string err_msg =
      "ResizedCropOp: image shape is not <H,W,C> or <H, W>, but got rank:" + std::to_string(input->Rank());
    RETURN_STATUS_UNEXPECTED(err_msg);
  }

  int32_t input_h = static_cast<int>(input->shape()[0]);
  int32_t input_w = static_cast<int>(input->shape()[1]);
  constexpr size_t dimension_zero = 0;
  constexpr size_t dimension_one = 1;
  RETURN_IF_NOT_OK(ValidateVectorSize(Name(), size_));
  int32_t size1 = size_[dimension_zero];
  int32_t size2 = size_[dimension_one];
  int32_t output_h = 0;
  int32_t output_w = 0;

  // crop check
  CHECK_FAIL_RETURN_UNEXPECTED(top_ + height_ <= input_h,
                               "ResizedCrop: ResizedCrop height dimension: " + std::to_string(top_ + height_) +
                                 " exceeds image height: " + std::to_string(input_h));
  CHECK_FAIL_RETURN_UNEXPECTED(left_ + width_ <= input_w,
                               "ResizedCrop: ResizedCrop width dimension: " + std::to_string(left_ + width_) +
                                 " exceeds image width: " + std::to_string(input_w));

  // resize check
  CHECK_FAIL_RETURN_UNEXPECTED(height_ != 0, "ResizedCrop: the coped height cannot be 0.");
  CHECK_FAIL_RETURN_UNEXPECTED(width_ != 0, "ResizedCrop: the coped width cannot be 0.");

  if (size2 == 0) {
    if (input_h < input_w) {
      output_h = size1;
      output_w = static_cast<int>(std::lround((static_cast<float>(width_) / height_) * output_h));
    } else {
      output_w = size1;
      output_h = static_cast<int>(std::lround((static_cast<float>(height_) / width_) * output_w));
    }
  } else {
    output_h = size1;
    output_w = size2;
  }

  RETURN_IF_NOT_OK(ValidateImageRank("CropAndResize", static_cast<int32_t>(input->shape().Size())));
  RETURN_IF_NOT_OK(CropAndResize(input, output, left_, top_, height_, width_, output_h, output_w, interpolation_));

  return Status::OK();
}

Status ResizedCropOp::OutputShape(const std::vector<TensorShape> &inputs, std::vector<TensorShape> &outputs) {
  RETURN_IF_NOT_OK(TensorOp::OutputShape(inputs, outputs));
  outputs.clear();

  constexpr size_t dimension_zero = 0;
  constexpr size_t dimension_one = 1;
  RETURN_IF_NOT_OK(ValidateVectorSize(Name(), size_));
  int32_t size1 = size_[dimension_zero];
  int32_t size2 = size_[dimension_one];
  int32_t output_h = 0;
  int32_t output_w = 0;
  if (size2 != 0) {
    output_h = size1;
    output_w = size2;
  }

  TensorShape out = TensorShape{output_h, output_w};
  if (inputs[0].Rank() == rank1) {
    (void)outputs.emplace_back(out);
  }
  int32_t dim1 = 0;
  int32_t dim2 = 2;
  if (inputs[0].Rank() == rank2) {
    (void)outputs.emplace_back(out.AppendDim(inputs[dim1][dim2]));
  }
  if (!outputs.empty()) {
    return Status::OK();
  }
  return Status(StatusCode::kMDUnexpectedError,
                "ResizedCrop: invalid input shape, expected 2D or 3D input, but got input dimension is:" +
                  std::to_string(inputs[0].Rank()));
}
}  // namespace dataset
}  // namespace mindspore