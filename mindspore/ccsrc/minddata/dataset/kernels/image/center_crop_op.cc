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
#include "minddata/dataset/kernels/data/data_utils.h"

#ifndef ENABLE_ANDROID
#include "minddata/dataset/kernels/image/image_utils.h"
#else
#include "minddata/dataset/kernels/image/lite_image_utils.h"
#endif

#include "minddata/dataset/util/status.h"

namespace mindspore {
namespace dataset {
const int32_t CenterCropOp::kDefWidth = 0;

Status CenterCropOp::Compute(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output) {
  IO_CHECK(input, output);
  std::string err_msg;
  std::string err_head = "CenterCrop: ";
  dsize_t rank = input->shape().Rank();
  err_msg += (rank < DEFAULT_IMAGE_RANK - 1)
               ? "CenterCrop: input tensor should have at least 2 dimensions, but got: " + std::to_string(rank) + "\t"
               : "";
  err_msg +=
    (crop_het_ <= 0 || crop_wid_ <= 0)
      ? "CenterCrop: crop size needs to be positive integers, but got crop height:" + std::to_string(crop_het_) +
          ", crop width: " + std::to_string(crop_wid_) + "\t"
      : "";

  CHECK_FAIL_RETURN_SYNTAX_ERROR(err_msg.length() == 0, err_head + err_msg);

  if (rank <= DEFAULT_IMAGE_RANK) {  // images
    RETURN_IF_NOT_OK(CenterCropImg(input, output, crop_het_, crop_wid_));
  } else {  // deal with videos
    // reshape input to nhwc
    auto input_shape = input->shape();
    dsize_t num_batch = input->Size() / (input_shape[-3] * input_shape[-2] * input_shape[-1]);
    TensorShape new_shape({num_batch, input_shape[-3], input_shape[-2], input_shape[-1]});
    RETURN_IF_NOT_OK(input->Reshape(new_shape));

    MS_LOG(WARNING) << "first reshape: " << endl;

    // split [N, H, W, C] to N [H, W, C], and center crop N [H, W, C]
    std::vector<std::shared_ptr<Tensor>> input_vector_hwc, output_vector_hwc;
    RETURN_IF_NOT_OK(BatchTensorToTensorVector(input, &input_vector_hwc));
    for (int i = 0; i < num_batch; i++) {
      std::shared_ptr<Tensor> center_crop;
      RETURN_IF_NOT_OK(CenterCropImg(input_vector_hwc[i], &center_crop, crop_het_, crop_wid_));
      output_vector_hwc.push_back(center_crop);
    }

    // integrate N [H, W, C] to [N, H, W, C], and reshape [..., H, W, C]
    RETURN_IF_NOT_OK(TensorVectorToBatchTensor(output_vector_hwc, output));
    // reshape output before return, only height and width are changed
    auto output_shape{(*output)->shape()};
    auto input_shape_vec = input_shape.AsVector();
    std::vector<dsize_t> shape_vec(input_shape_vec.size());
    shape_vec.assign(input_shape_vec.begin(), input_shape_vec.end());

    const int h_index{3}, w_index{2};
    shape_vec[shape_vec.size() - h_index] = output_shape[0];
    shape_vec[shape_vec.size() - w_index] = output_shape[1];
    TensorShape output_shape_new{shape_vec};

    RETURN_IF_NOT_OK((*output)->Reshape(output_shape_new));
    MS_LOG(WARNING) << "second reshape: " << endl;
  }

  return kSuccess;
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
  if (inputs[0].Rank() > 3) {
    auto input_shape_vec = inputs[0].AsVector();
    std::vector<dsize_t> shape_vec(input_shape_vec.size());
    shape_vec.assign(input_shape_vec.begin(), input_shape_vec.end());

    const int h_index{3}, w_index{2};
    shape_vec[shape_vec.size() - h_index] = crop_het_;
    shape_vec[shape_vec.size() - w_index] = crop_wid_;
    TensorShape output_shape_new{shape_vec};

    outputs.emplace_back(output_shape_new);
  }
  if (!outputs.empty()) return Status::OK();
  return Status(
    StatusCode::kMDUnexpectedError,
    "CenterCrop: input tensor should have at least 2 dimensions, but got: " + std::to_string(inputs[0].Rank()));
}
}  // namespace dataset
}  // namespace mindspore
