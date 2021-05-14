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
#include "minddata/dataset/audio/kernels/allpass_biquad_op.h"

#include "minddata/dataset/audio/kernels/data_utils.h"
#include "minddata/dataset/util/status.h"

namespace mindspore {
namespace dataset {
Status AllpassBiquadOp::Compute(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output) {
  IO_CHECK(input, output);
  // CHECK_FAIL_RETURN_UNEXPECTED(input->shape().Size() == 2, "AllpassBiquad: input shape size should be 2,but got
  // "+input->shape().ToString());
  CHECK_FAIL_RETURN_UNEXPECTED(input->type() == DataType(DataType::DE_FLOAT32) ||
                                 input->type() == DataType(DataType::DE_FLOAT16) ||
                                 input->type() == DataType(DataType::DE_FLOAT64),
                               "AllpassBiquad: input type should be float,but got " + input->type().ToString());
  double w0 = 2 * PI * central_freq_ / sample_rate_;
  double alpha = sin(w0) / 2 / Q_;
  double b0 = 1 - alpha;
  double b1 = -2 * cos(w0);
  double b2 = 1 + alpha;
  double a0 = 1 + alpha;
  double a1 = -2 * cos(w0);
  double a2 = 1 - alpha;
  return Biquad(input, output, b0, b1, b2, a0, a1, a2);
}
}  // namespace dataset
}  // namespace mindspore
