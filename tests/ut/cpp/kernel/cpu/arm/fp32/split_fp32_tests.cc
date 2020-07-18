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

#include <iostream>
#include <memory>
#include "utils/log_adapter.h"
#include "common/common_test.h"
#include "mindspore/lite/common/utils.h"
#include "common/file_utils.h"
#include "mindspore/lite/src/backend/arm/fp32/split.h"
#include "mindspore/lite/src/backend/arm/opclib/split.h"
#include "mindspore/lite/src/kernel_registry.h"
#include "mindspore/lite/src/lite_kernel.h"

namespace mindspore {
namespace {
void CompareOutput(float *output_data, float *correct_data, int size) {
  std::cout << "Compare split outout:\n";
  for (int i = 0; i < size && i < 30; i++) {
    std::cout << output_data[i] << " ";
  }
  std::cout << std::endl;

  float error = 0;
  for (size_t i = 0; i < size; i++) {
    float abs = fabs(output_data[i] - correct_data[i]);
    ASSERT_LE(abs, 0.000001);
  }
}
}  // namespace
class TestSplitFp32 : public UT::Common {
 public:
  TestSplitFp32(){};
};

void InitSplitParamFP32(SplitParameter *split_param) {
  // input shape 1x2x3x4
  int split_sizes[3] = {1, 1, 2};
  int strides[8] = {24, 12, 4, 1, 1, 1, 1, 1};
  split_param->num_split_ = 3;
  split_param->n_dims_ = 4;
  memcpy(split_param->strides_, strides, sizeof(split_param->strides_));
  split_param->split_sizes_[0] = split_sizes[0];
  split_param->split_sizes_[1] = split_sizes[1];
  split_param->split_sizes_[2] = split_sizes[2];

  split_param->split_dim_ = 3;
}

void InitSplitParamFP32_test2(SplitParameter *split_param) {
  // input shape 1x2x3x4
  int split_sizes[2] = {1, 2};
  int strides[8] = {24, 12, 4, 1, 1, 1, 1, 1};
  split_param->num_split_ = 2;
  split_param->n_dims_ = 4;
  memcpy(split_param->strides_, strides, sizeof(split_param->strides_));
  split_param->split_sizes_[0] = split_sizes[0];
  split_param->split_sizes_[1] = split_sizes[1];

  split_param->split_dim_ = 2;
}

void InitSplitParamFP32_test3(SplitParameter *split_param) {
  // input shape 1x2x3x4
  int split_sizes[2] = {1, 2};
  split_param->num_split_ = 2;
  split_param->split_dim_ = 2;
  split_param->split_sizes_[0] = split_sizes[0];
  split_param->split_sizes_[1] = split_sizes[1];
}

TEST_F(TestSplitFp32, SplitFp32) {
  // prepare stage
  auto split_param = new SplitParameter();
  InitSplitParamFP32(split_param);

  int input_shape[4] = {1, 2, 3, 4};
  float input_data[24] = {
    1.62434536,  -0.61175641, -0.52817175, -1.07296862, 0.86540763,  -2.3015387,  1.74481176, -0.7612069,
    0.3190391,   -0.24937038, 1.46210794,  -2.06014071, -0.3224172,  -0.38405435, 1.13376944, -1.09989127,
    -0.17242821, -0.87785842, 0.04221375,  0.58281521,  -1.10061918, 1.14472371,  0.90159072, 0.50249434,
  };

  float *correct[3];
  float correct0[6] = {1.62434536, 0.86540763, 0.3190391, -0.3224172, -0.17242821, -1.10061918};
  float correct1[6] = {-0.61175641, -2.3015387, -0.24937038, -0.38405435, -0.87785842, 1.14472371};
  float correct2[12] = {-0.52817175, -1.07296862, 1.74481176, -0.7612069, 1.46210794, -2.06014071,
                        1.13376944,  -1.09989127, 0.04221375, 0.58281521, 0.90159072, 0.50249434};
  correct[0] = correct0;
  correct[1] = correct1;
  correct[2] = correct2;

  float *output_data[3];
  float out0[6], out1[6], out2[12];
  output_data[0] = out0;
  output_data[1] = out1;
  output_data[2] = out2;
  int split_count = split_param->strides_[0] * input_shape[0] /
                    (input_shape[split_param->split_dim_] * split_param->strides_[split_param->split_dim_]);
  int num_unit = split_param->num_split_ * split_count;

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;

  // warm up loop
  for (int i = 0; i < 3; i++) {
    DoSplit(input_data, output_data, input_shape, 0, num_unit, split_param);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    DoSplit(input_data, output_data, input_shape, 0, num_unit, split_param);
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  printf("==================output data=================\n");
  for (int i = 0; i < 3; i++) {
    std::cout << output_data[i] << " ,";
  }
  std::cout << std::endl;

  CompareOutput(output_data[0], correct[0], 6);
  CompareOutput(output_data[1], correct[1], 6);
  CompareOutput(output_data[2], correct[2], 12);

  delete split_param;
  MS_LOG(INFO) << "TestSplitFp32 passed";
}

TEST_F(TestSplitFp32, SplitFp32_test2) {
  // prepare stage
  auto split_param = new SplitParameter();
  InitSplitParamFP32_test2(split_param);

  int input_shape[4] = {1, 2, 3, 4};
  float input_data[24] = {
    1.62434536,  -0.61175641, -0.52817175, -1.07296862, 0.86540763,  -2.3015387,  1.74481176, -0.7612069,
    0.3190391,   -0.24937038, 1.46210794,  -2.06014071, -0.3224172,  -0.38405435, 1.13376944, -1.09989127,
    -0.17242821, -0.87785842, 0.04221375,  0.58281521,  -1.10061918, 1.14472371,  0.90159072, 0.50249434,
  };

  float *correct[2];
  float correct0[8] = {1.62434536, -0.61175641, -0.52817175, -1.07296862,
                       -0.3224172, -0.38405435, 1.13376944,  -1.09989127};
  float correct1[16] = {0.86540763,  -2.3015387,  1.74481176,  -0.7612069,  0.3190391,  -0.24937038,
                        1.46210794,  -2.06014071, -0.17242821, -0.87785842, 0.04221375, 0.58281521,
                        -1.10061918, 1.14472371,  0.90159072,  0.50249434};

  correct[0] = correct0;
  correct[1] = correct1;

  float *output_data[2];
  float out0[8], out1[16];
  output_data[0] = out0;
  output_data[1] = out1;

  int split_count = split_param->strides_[0] * input_shape[0] /
                    (input_shape[split_param->split_dim_] * split_param->strides_[split_param->split_dim_]);
  int num_unit = split_param->num_split_ * split_count;

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;

  // warm up loop
  for (int i = 0; i < 3; i++) {
    DoSplit(input_data, output_data, input_shape, 0, num_unit, split_param);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    DoSplit(input_data, output_data, input_shape, 0, num_unit, split_param);
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  printf("==================output data=================\n");
  for (int i = 0; i < 2; i++) {
    std::cout << output_data[i] << " ,";
  }
  std::cout << std::endl;

  CompareOutput(output_data[0], correct[0], 8);
  CompareOutput(output_data[1], correct[1], 16);

  delete split_param;
  MS_LOG(INFO) << "TestSplitFp32_test2 passed";
}

TEST_F(TestSplitFp32, Split2_test_0) {
  // prepare stage
  auto split_param = new SplitParameter();
  InitSplitParamFP32_test3(split_param);

  std::vector<int> input_shape = {1, 2, 3, 4};
  float input_data[24] = {
    1.62434536,  -0.61175641, -0.52817175, -1.07296862, 0.86540763,  -2.3015387,  1.74481176, -0.7612069,
    0.3190391,   -0.24937038, 1.46210794,  -2.06014071, -0.3224172,  -0.38405435, 1.13376944, -1.09989127,
    -0.17242821, -0.87785842, 0.04221375,  0.58281521,  -1.10061918, 1.14472371,  0.90159072, 0.50249434,
  };

  float *correct[2];
  float correct0[8] = {1.62434536, -0.61175641, -0.52817175, -1.07296862,
                       -0.3224172, -0.38405435, 1.13376944,  -1.09989127};
  float correct1[16] = {0.86540763,  -2.3015387,  1.74481176,  -0.7612069,  0.3190391,  -0.24937038,
                        1.46210794,  -2.06014071, -0.17242821, -0.87785842, 0.04221375, 0.58281521,
                        -1.10061918, 1.14472371,  0.90159072,  0.50249434};

  correct[0] = correct0;
  correct[1] = correct1;

  float *output_data[2];
  float out0[8], out1[16];
  output_data[0] = out0;
  output_data[1] = out1;

  // int split_count = split_param->strides_[0] * input_shape[0] /
  //                   (input_shape[split_param->split_dim_] * split_param->strides_[split_param->split_dim_]);
  // int num_unit = split_param->num_split_ * split_count;

  std::vector<int> output0_shape = {1, 2, 1, 4};
  std::vector<int> output1_shape = {1, 2, 2, 4};

  tensor::Tensor input_tensor0;
  input_tensor0.SetData(input_data);
  input_tensor0.set_shape(input_shape);

  std::vector<tensor::Tensor *> inputs_tensor(1);
  inputs_tensor[0] = &input_tensor0;

  std::vector<tensor::Tensor *> outputs_tensor;
  tensor::Tensor output0_tensor;
  outputs_tensor.push_back(&output0_tensor);
  output0_tensor.SetData(output_data[0]);
  output0_tensor.set_data_type(input_tensor0.data_type());
  output0_tensor.set_shape(output0_shape);

  tensor::Tensor output1_tensor;
  outputs_tensor.push_back(&output1_tensor);
  output1_tensor.SetData(output_data[1]);
  output1_tensor.set_data_type(input_tensor0.data_type());
  output1_tensor.set_shape(output1_shape);

  lite::Context *ctx = new lite::Context();
  ctx->threadNum = 2;
  split_param->op_parameter_.type_ = schema::PrimitiveType_Split;
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_Split};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  kernel::LiteKernel *kernel = creator(inputs_tensor, outputs_tensor, (OpParameter *)split_param, ctx, desc);
  ASSERT_NE(kernel, nullptr);
  kernel->Run();

  CompareOutput(output_data[0], correct0, 8);
  CompareOutput(output_data[1], correct1, 16);
  input_tensor0.SetData(nullptr);
  output1_tensor.SetData(nullptr);
  output0_tensor.SetData(nullptr);
  std::cout << "test Split2_test_0 success.\n";
}

}  // namespace mindspore
