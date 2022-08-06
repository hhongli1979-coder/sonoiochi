/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include "minddata/dataset/kernels/image/vertical_flip_op.h"
#include "minddata/dataset/kernels/data/data_utils.h"
#include "minddata/dataset/kernels/image/image_utils.h"
#include "minddata/dataset/util/status.h"

namespace mindspore {
namespace dataset {
Status VerticalFlipOp::Compute(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output) {
  // IO_CHECK(input, output);
  // // RETURN_IF_NOT_OK(ValidateImageRank("VerticalFlip", input->Rank()));
  // std::string err_msg;
  // dsize_t rank = input->shape().Rank();
  // // err_msg = "For VerticalFlip, input tensor should have at least 2 dimensions, but got " + std::to_string(rank) + ".";
  // // CHECK_FAIL_RETURN_SYNTAX_ERROR(rank >= 2, err_msg);
  IO_CHECK(input, output);
  std::string err_msg;
  std::string err_head = "VerticalFlip: ";
  dsize_t rank = input->shape().Rank();
  err_msg += (rank < 2)
               ? "input tensor should have at least 2 dimensions, but got: " + std::to_string(rank) + "\t"
               : "";
  CHECK_FAIL_RETURN_SYNTAX_ERROR(err_msg.length() == 0, err_head + err_msg);

  if (rank < 4) {  // images
    RETURN_IF_NOT_OK(VerticalFlip(input, output));
  } else {  // deal with videos
           // reshape input to nhwc
    auto input_shape = input->shape();
    dsize_t num_batch = input->Size() / (input_shape[-3] * input_shape[-2] * input_shape[-1]);
    TensorShape new_shape({num_batch, input_shape[-3], input_shape[-2], input_shape[-1]});
    RETURN_IF_NOT_OK(input->Reshape(new_shape));

    // split [N, H, W, C] to N [H, W, C], and vertical flip N [H, W, C]
    std::vector<std::shared_ptr<Tensor>> input_vector_hwc, output_vector_hwc;
    RETURN_IF_NOT_OK(BatchTensorToTensorVector(input, &input_vector_hwc));
    for (int i = 0; i < num_batch; i++) {
      std::shared_ptr<Tensor> flip;
      RETURN_IF_NOT_OK(VerticalFlip(input_vector_hwc[i], &flip));
      output_vector_hwc.push_back(flip);
    }

    // integrate N [H, W, C] to [N, H, W, C], and reshape [..., H, W, C]
    RETURN_IF_NOT_OK(TensorVectorToBatchTensor(output_vector_hwc, output));
    RETURN_IF_NOT_OK((*output)->Reshape(input_shape));
  }
  return Status::OK();
}
}  // namespace dataset
}  // namespace mindspore
