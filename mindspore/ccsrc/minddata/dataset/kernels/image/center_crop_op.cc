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
#include "minddata/dataset/kernels/image/center_crop_op.h"
#include <string>
#include "utils/ms_utils.h"

#ifndef ENABLE_ANDROID
#include "minddata/dataset/kernels/image/image_utils.h"
#else
#include "minddata/dataset/kernels/image/lite_image_utils.h"
#endif

#include "minddata/dataset/util/status.h"

namespace mindspore {
namespace dataset {
const int32_t CenterCropOp::kDefWidth = 0;

Status CenterrCropOp::Compute(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output) {
  IO_CHECK(input, output);
  std::string err_msg;
  std::string err_head = "CenterCrop: ";
  dsize_t rank = input->shape().Rank();
  err_msg +=
    (rank < 2) ? "image shape is not <N,H,W,C>, <H,W,C> or <H,W>, but got rank: " + std::to_string(rank) + "\t" : "";
  err_msg += (crop_het_ <= 0 || crop_wid_ <= 0)
               ? "crop size needs to be positive integers, but got crop height:" + std::to_string(crop_het_) +
                   ", crop width: " + std::to_string(crop_wid_) + "\t"
               : "";

  CHECK_FAIL_RETURN_SYNTAX_ERROR(err_msg.length() == 0, err_head + err_msg);

  /* keep original logic untained */
<<<<<<< HEAD
  const int pad_const{2};
  == == == =
>>>>>>> d9e945a00a65d51ce579ef220e9f91ff7ddc8f31
             const int image_rank{3};
  if (rank <= image_rank) {
    int32_t top = crop_het_ - input->shape()[0];  // number of pixels to pad (top and bottom)
    int32_t left = crop_wid_ - input->shape()[1];
    std::shared_ptr<Tensor> pad_image;

    constexpr int64_t pad_limit = 3;
    CHECK_FAIL_RETURN_UNEXPECTED((top < input->shape()[0] * pad_limit && left < input->shape()[1] * pad_limit),
                                 "CenterCrop: CenterCropOp padding size is more than 3 times the original size, got pad"
                                 " top: " +
                                   std::to_string(top) + "pad left: " + std::to_string(left) + ", and original size: " +
                                   std::to_string(input->shape()[0]) + ", " + std::to_string(input->shape()[1]));

    if (top > 0 && left > 0) {  // padding only
<<<<<<< HEAD
      return Pad(input, output, top / +top % pad_const, top / pad_const, left / pad_const + left % pad_const,
                 left / pad_const, BorderType::kConstant);
    } else if (top > 0) {
      RETURN_IF_NOT_OK(
        Pad(input, &pad_image, top / pad_const + top % pad_const, top / pad_const, 0, 0, BorderType::kConstant));
      return Crop(pad_image, output, (static_cast<int32_t>(pad_image->shape()[1]) - crop_wid_) / pad_const,
                  (static_cast<int32_t>(pad_image->shape()[0]) - crop_het_) / pad_const, crop_wid_, crop_het_);
    } else if (left > 0) {
      RETURN_IF_NOT_OK(
        Pad(input, &pad_image, 0, 0, left / pad_const + left % pad_const, left / pad_const, BorderType::kConstant));
      return Crop(pad_image, output, (static_cast<int32_t>(pad_image->shape()[1]) - crop_wid_) / pad_const,
                  (static_cast<int32_t>(pad_image->shape()[0]) - crop_het_) / pad_const, crop_wid_, crop_het_);
    }
    return Crop(input, output, (input->shape()[1] - crop_wid_) / pad_const, (input->shape()[0] - crop_het_) / pad_const,
                crop_wid_, crop_het_);
    == == ==
      = return Pad(input, output, top / 2 + top % 2, top / 2, left / 2 + left % 2, left / 2, BorderType::kConstant);
  } else if (top > 0) {
    RETURN_IF_NOT_OK(Pad(input, &pad_image, top / 2 + top % 2, top / 2, 0, 0, BorderType::kConstant));
    return Crop(pad_image, output, (static_cast<int32_t>(pad_image->shape()[1]) - crop_wid_) / 2,
                (static_cast<int32_t>(pad_image->shape()[0]) - crop_het_) / 2, crop_wid_, crop_het_);
  } else if (left > 0) {
    RETURN_IF_NOT_OK(Pad(input, &pad_image, 0, 0, left / 2 + left % 2, left / 2, BorderType::kConstant));
    return Crop(pad_image, output, (static_cast<int32_t>(pad_image->shape()[1]) - crop_wid_) / 2,
                (static_cast<int32_t>(pad_image->shape()[0]) - crop_het_) / 2, crop_wid_, crop_het_);
  }
  return Crop(input, output, (input->shape()[1] - crop_wid_) / 2, (input->shape()[0] - crop_het_) / 2, crop_wid_,
              crop_het_);
>>>>>>> d9e945a00a65d51ce579ef220e9f91ff7ddc8f31
}
else {  // deal with videos
  // reshape input to hwc
  TensorPtr temp_input;
  Tensor::CreateFromTensor(input, &temp_input);
  TensorShape input_shape = input->shape();
  TensorShape toShape{input_shape[-3], input_shape[-2], input->Size() / (input_shape[-3] * input_shape[-2])};

  RETURN_IF_NOT_OK(temp_input->Reshape(toShape));

  int32_t top = crop_het_ - temp_input->shape()[0];  // number of pixels to pad (top and bottom)
  int32_t left = crop_wid_ - temp_input->shape()[1];
  std::shared_ptr<Tensor> pad_image;

  constexpr int64_t pad_limit = 3;
  CHECK_FAIL_RETURN_UNEXPECTED((top < temp_input->shape()[0] * pad_limit && left < temp_input->shape()[1] * pad_limit),
                               "CenterCrop: CenterCropOp padding size is more than 3 times the original size, got pad"
                               " top: " +
                                 std::to_string(top) + "pad left: " + std::to_string(left) +
                                 ", and original size: " + std::to_string(temp_input->shape()[0]) + ", " +
                                 std::to_string(temp_input->shape()[1]));

  if (top > 0 && left > 0) {  // padding only
    RETURN_IF_NOT_OK(Pad(temp_input, output, top / pad_const + top % pad_const, top / pad_const,
                         left / pad_const + left % pad_const, left / pad_const, BorderType::kConstant));
  } else if (top > 0) {
    RETURN_IF_NOT_OK(
      Pad(temp_input, &pad_image, top / pad_const + top % pad_const, top / pad_const, 0, 0, BorderType::kConstant));
    RETURN_IF_NOT_OK(Crop(pad_image, output, (static_cast<int32_t>(pad_image->shape()[1]) - crop_wid_) / pad_const,
                          (static_cast<int32_t>(pad_image->shape()[0]) - crop_het_) / pad_const, crop_wid_, crop_het_));
  } else if (left > 0) {
    RETURN_IF_NOT_OK(
      Pad(temp_input, &pad_image, 0, 0, left / pad_const + left % pad_const, left / pad_const, BorderType::kConstant));
    RETURN_IF_NOT_OK(Crop(pad_image, output, (static_cast<int32_t>(pad_image->shape()[1]) - crop_wid_) / pad_const,
                          (static_cast<int32_t>(pad_image->shape()[0]) - crop_het_) / pad_const, crop_wid_, crop_het_));
  } else {
    RETURN_IF_NOT_OK(Crop(temp_input, output, (temp_input->shape()[1] - crop_wid_) / pad_const,
                          (temp_input->shape()[0] - crop_het_) / pad_const, crop_wid_, crop_het_));
  }

  /* reshape output before return, only height and width are changed */
  auto output_shape{(*output)->shape()};
  auto input_shape_vec = input_shape.AsVector();
  std::vector<dsize_t> shape_vec(input_shape_vec.size());
  shape_vec.assign(input_shape_vec.begin(), input_shape_vec.end());

  const int h_index{3}, w_index{2};
  shape_vec[shape_vec.size() - h_index] = output_shape[0];
  shape_vec[shape_vec.size() - w_index] = output_shape[1];
  TensorShape output_shape_new{shape_vec};

  RETURN_IF_NOT_OK((*output)->Reshape(output_shape_new));

  return kSuccess;
}
}

void CenterCropOp::Print(std::ostream &out) const {
  out << "CenterCropOp: "
      << "cropWidth: " << crop_wid_ << "cropHeight: " << crop_het_ << "\n";
}
Status CenterCropOp::OutputShape(const std::vector<TensorShape> &inputs, std::vector<TensorShape> &outputs) {
  RETURN_IF_NOT_OK(TensorOp::OutputShape(inputs, outputs));
  outputs.clear();
  TensorShape out = TensorShape{crop_het_, crop_wid_};
  if (inputs[0].Rank() == 2) outputs.emplace_back(out);
  if (inputs[0].Rank() == 3) outputs.emplace_back(out.AppendDim(inputs[0][2]));
  if (!outputs.empty()) return Status::OK();
  return Status(StatusCode::kMDUnexpectedError,
                "CenterCrop: invalid input shape, expected 2D or 3D input, but got input dimension is:" +
                  std::to_string(inputs[0].Rank()));
}
}  // namespace dataset
}  // namespace mindspore
