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

#include "minddata/dataset/text/kernels/truncate_op.h"
#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/kernels/data/slice_op.h"
#include "minddata/dataset/kernels/tensor_op.h"
namespace mindspore {
namespace dataset {
Status TruncateOp::Compute(const std::shared_ptr<Tensor> &input,
                           std::shared_ptr<Tensor> *output) {
  IO_CHECK(input, output);
  CHECK_FAIL_RETURN_UNEXPECTED(
      input->shape().Rank() == 1 || input->shape().Rank() == 2,
      "Truncate: data column should be of rank 1 or 2.");
  CHECK_FAIL_RETURN_UNEXPECTED(
      input->type() == DataType::DE_STRING || input->type() == DataType::DE_INT64,
      "Truncate: data column should be List[int] or List[str].");

  if (input->shape().Rank() == 1) {
    dsize_t length = input->shape()[0];
    std::shared_ptr<Tensor> outSeq;
    if (length > max_seq_len_) {
      std::unique_ptr<SliceOp> slice =
          std::make_unique<SliceOp>(Slice(max_seq_len_));
      RETURN_IF_NOT_OK(slice->Compute(input, &outSeq));
    } else {
      outSeq = std::move(input);
    }
    *output = outSeq;
  } else if (input->shape().Rank() == 2) {
    std::vector<std::string> output_vector;
    int shape = input->shape()[-1];
    int dim = input->Size() / shape;
    int count = 0;
    for (auto it = input->begin<std::string_view>();
         it != input->end<std::string_view>(); ++it) {
      if (count >= shape) count = 0;
      if (count < max_seq_len_) output_vector.emplace_back(*it);
      count++;
    }
    if (max_seq_len_ < shape) shape = max_seq_len_;
    RETURN_IF_NOT_OK(Tensor::CreateFromVector(
        output_vector, TensorShape({dim, shape}), output));
  }

  return Status::OK();
}
}  // namespace dataset
}  // namespace mindspore
