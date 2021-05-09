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

#include <iostream>
#include "common/common.h"
#include "minddata/dataset/audio/kernels/overdrive_op.h"

using namespace mindspore::dataset;

class MindDataTestOverdriveOp : public UT::Common {
  public:
    MindDataTestOverdriveOp() {}
};

TEST_F(MindDataTestOverdriveOp, TestOverdrive) {
  std::cout << "overdrive_op_test.cc-INIT." << std::endl;
  MS_LOG(INFO) << "Doing MindDataTestOverdrive-TestOverdrive.";

  // create input tensor, attributes and output tensor
  std::vector<float_t> waveform = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
  std::shared_ptr<Tensor> input;
  Tensor::CreateFromVector(waveform, TensorShape{2, 3}, &input);

  float_t gain = 20.0f;
  float_t colour = 20.0f;

  std::shared_ptr<Tensor> output;

  std::cout << "overdrive_op_test.cc-create overdrive object with defalut values." << std::endl;
  // create overdrive object with defalut values
  std::unique_ptr<OverdriveOp> op(new OverdriveOp(gain, colour));
  Status s = op->Compute(input, &output);

  std::vector<float_t> out = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::shared_ptr<Tensor> expected;
  Tensor::CreateFromVector(out, TensorShape{2, 3}, &expected);
  std::cout << "overdrive_op_test.cc-finish computing." << std::endl;
  std::cout << "overdrive_op_test.cc-output-shape: " << output->shape() << std::endl;
  std::cout << "overdrive_op_test.cc-expected-shape: " << expected->shape() << std::endl;

  // EXPECT_TRUE(s.IsOk());
  // EXPECT_TRUE(s.IsOk());
  // ASSERT_TRUE(output->shape() == expected->shape());
  // ASSERT_TRUE(output->type() == expected->type());
  // MS_LOG(DEBUG) << *output << std::endl;
  // MS_LOG(DEBUG) << *expected << std::endl;

  // ASSERT_TRUE(*output == *expected);
  MS_LOG(INFO) << "MindDataTestOverdriveOp end.";
}