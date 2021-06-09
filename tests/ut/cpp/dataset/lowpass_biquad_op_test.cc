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

#include <fstream>
#include "common/common.h"
#include "minddata/dataset/kernels/tensor_op.h"
#include "minddata/dataset/audio/kernels/lowpass_biquad_op.h"
#include "utils/log_adapter.h"

using namespace mindspore::dataset;
using mindspore::LogStream;
using mindspore::ExceptionType::NoExceptionType;
using mindspore::MsLogLevel::INFO;

class MindDataTestLowpassBiquadOp : public UT::Common {
 protected:
 MindDataTestLowpassBiquadOp() {}
};

TEST_F(MindDataTestLowpassBiquadOp, TestOp1) {
  MS_LOG(INFO) << "Doing MindDataTestLowpassBiquadOp::TestOp1.";
  std::shared_ptr<Tensor> output_tensor;
  std::shared_ptr<Tensor> input_tensor_;
  std::vector<int64_t> input_vec = {1, 1, 2};
  Tensor::CreateFromVector(input_vec, &input_tensor_);
  int sample_rate = 44100;
  float  cutoff_freq = 3000.5;// float
  float  Q = 0.707;
  std::unique_ptr<LowpassBiquadOp> op(new LowpassBiquadOp(sample_rate, cutoff_freq, Q));
  Status s = op->Compute(input_tensor_, &output_tensor);
  EXPECT_TRUE(s.IsOk());
}