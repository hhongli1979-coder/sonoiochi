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
#include "minddata/dataset/kernels/image/example_op.h"

#include "minddata/dataset/kernels/image/image_utils.h"

namespace mindspore {
namespace dataset {
ExampleOp::ExampleOp(int32_t param_a, float param_b, const std::string &param_c, const std::vector<int32_t> &param_d)
    : param_a_(param_a), param_b_(param_b), param_c_(param_c), param_d_(param_d) {}

Status ExampleOp::Compute(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output) {
  IO_CHECK(input, output);
  return Example(input, output, param_a_, param_b_, param_c_, param_d_);
}

Status ExampleOp::OutputShape(const std::vector<TensorShape> &inputs, std::vector<TensorShape> &outputs) {
  RETURN_IF_NOT_OK(TensorOp::OutputShape(inputs, outputs));
  outputs.clear();

  // Todo: compute the output shape
  outputs = inputs;

  return Status::OK();
}

Status ExampleOp::OutputType(const std::vector<TensorShape> &inputs, std::vector<TensorShape> &outputs) {
  RETURN_IF_NOT_OK(TensorOp::OutputShape(inputs, outputs));
  outputs.clear();

  // Todo: compute the output type
  outputs = inputs;

  return Status::OK();
}
}  // namespace dataset
}  // namespace mindspore
