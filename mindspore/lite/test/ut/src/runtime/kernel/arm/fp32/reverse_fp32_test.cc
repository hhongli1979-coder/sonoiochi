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
#include <random>
#include <ctime>
#include "common/common_test.h"
#include "src/common/file_utils.h"
#include "include/context.h"
#include "mindspore/core/utils/log_adapter.h"
#include "src/runtime/runtime_api.h"
#include "mindspore/lite/src/runtime/kernel/arm/opclib/fp32/reverse.h"
#include "mindspore/lite/src/kernel_registry.h"
#include "mindspore/lite/src/lite_kernel.h"

using mindspore::lite::Context;

namespace mindspore {
class TestReverseFp32 : public mindspore::Common {
 public:
  TestReverseFp32(){};
};

TEST_F(TestReverseFp32, ReverseTest1) {
  // prepare stage
  std::vector<lite::tensor::Tensor *> inputs_tensor;
  std::vector<lite::tensor::Tensor *> outputs_tensor;
  ReverseParameter op_param;
  op_param.op_parameter_.type_ = schema::PrimitiveType_Reverse;

  op_param.num_axis_ = 2;
  op_param.axis_[0] = 0;
  op_param.axis_[1] = 1;
  // op_param.axis_[2] = 0;
  // op_param.axis_[3] = 1;

  size_t input_size = 12;
  std::vector<float> in = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  auto input_data = in.data();
  std::vector<int> in_shape = {1, 2, 2, 3};
  std::vector<float> corr_out = {7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6};

  printf("==================input data=================\n");
  for (int i = 0; i < 12; i++) {
    std::cout << input_data[i] << " ";
  }
  std::cout << std::endl;

  lite::tensor::Tensor input0_tensor;
  inputs_tensor.push_back(&input0_tensor);
  input0_tensor.SetData(input_data);
  input0_tensor.set_shape(in_shape);

  std::vector<float> output(input_size);
  lite::tensor::Tensor output0_tensor;
  outputs_tensor.push_back(&output0_tensor);
  output0_tensor.set_shape(in_shape);
  output0_tensor.SetData(output.data());
  const lite::Context *ctx = new Context();

  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_Reverse};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  kernel::LiteKernel *kernel = creator(inputs_tensor, outputs_tensor, (OpParameter *)&op_param, ctx, desc);
  ASSERT_NE(kernel, nullptr);

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;

  // warm up loop
  for (int i = 0; i < 1; i++) {
    kernel->Run();
  }

  int loop_count = 1;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    kernel->Run();
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  printf("==================output data=================\n");
  for (int i = 0; i < 12; i++) {
    std::cout << output[i] << " ";
  }
  std::cout << std::endl;

  CompareOutputData(output.data(), corr_out.data(), 12, 0.00001);
  input0_tensor.SetData(nullptr);
  output0_tensor.SetData(nullptr);
  MS_LOG(INFO) << "TestReverseFp32 passed";
}

TEST_F(TestReverseFp32, ReverseTest2) {
  // prepare stage
  std::vector<lite::tensor::Tensor *> inputs_tensor;
  std::vector<lite::tensor::Tensor *> outputs_tensor;
  ReverseParameter op_param;
  op_param.op_parameter_.type_ = schema::PrimitiveType_Reverse;

  op_param.num_axis_ = 3;
  op_param.axis_[0] = 1;
  op_param.axis_[1] = 2;
  op_param.axis_[2] = 1;
  // op_param.axis_[3] = 0;

  size_t input_size = 128 * 280;
  float *input_data = new float[input_size];
  std::default_random_engine e(time(0));
  std::uniform_real_distribution<float> u(-1.2, 1.2);
  for (int k = 0; k < input_size; ++k) {
    input_data[k] = u(e);
  }
  std::vector<int> in_shape = {10, 28, 1, 128};

  lite::tensor::Tensor input0_tensor;
  inputs_tensor.push_back(&input0_tensor);
  input0_tensor.SetData(input_data);
  input0_tensor.set_shape(in_shape);

  std::vector<float> output(input_size);
  lite::tensor::Tensor output0_tensor;
  outputs_tensor.push_back(&output0_tensor);
  output0_tensor.set_shape(in_shape);
  output0_tensor.SetData(output.data());
  lite::Context *ctx = new Context();
  ctx->threadNum = 4;

  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_Reverse};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  kernel::LiteKernel *kernel = creator(inputs_tensor, outputs_tensor, (OpParameter *)&op_param, ctx, desc);
  ASSERT_NE(kernel, nullptr);

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;

  // warm up loop
  for (int i = 0; i < 3; i++) {
    kernel->Run();
  }

  int loop_count = 1000;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    kernel->Run();
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  input_size = inputs_tensor[0]->ElementsNum();
  CompareOutputData(output.data(), input_data, input_size, 0.00001);
  input0_tensor.SetData(nullptr);
  output0_tensor.SetData(nullptr);
  delete[] input_data;
  delete ctx;
  MS_LOG(INFO) << "TestReverseFp32 passed";
}
}  // namespace mindspore