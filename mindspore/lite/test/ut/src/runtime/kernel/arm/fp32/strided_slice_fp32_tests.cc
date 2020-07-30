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
#include "mindspore/core/utils/log_adapter.h"
#include "common/common_test.h"
#include "mindspore/lite/src/common/utils.h"
// #include "common/file_utils.h"
#include "mindspore/lite/src/runtime/kernel/arm/fp32/strided_slice.h"
#include "mindspore/lite/src/runtime/kernel/arm/opclib/fp32/strided_slice.h"
#include "mindspore/lite/src/kernel_registry.h"
#include "mindspore/lite/src/lite_kernel.h"

namespace mindspore {
class TestStridedSliceFp32 : public mindspore::Common {
 public:
  TestStridedSliceFp32(){};
};

void InitStridedSliceParamFP32(StridedSliceParameter *strided_slice_param) {
  // input shape 1x2x4

  strided_slice_param->begins_[0] = 0;
  strided_slice_param->begins_[1] = 0;
  strided_slice_param->begins_[2] = 0;

  strided_slice_param->ends_[0] = 1;
  strided_slice_param->ends_[1] = 2;
  strided_slice_param->ends_[2] = 4;

  strided_slice_param->strides_[0] = 1;
  strided_slice_param->strides_[1] = 2;
  strided_slice_param->strides_[2] = 2;

  strided_slice_param->in_shape_[0] = 1;
  strided_slice_param->in_shape_[1] = 2;
  strided_slice_param->in_shape_[2] = 4;
  strided_slice_param->num_axes_ = 3;
}

TEST_F(TestStridedSliceFp32, StridedSliceFp32) {
  // prepare stage
  auto strided_slice_param = new StridedSliceParameter();
  InitStridedSliceParamFP32(strided_slice_param);

  int input_shape[3] = {1, 2, 4};
  float input_data[8] = {0.2390374, 0.92039955, 0.05051243, 0.49574447, 0.8355223, 0.02647042, 0.08811307, 0.4566604};

  float correct[2] = {0.2390374, 0.05051243};
  int out_shape[3] = {1, 1, 2};

  float output_data[2];

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;

  // warm up loop
  for (int i = 0; i < 3; i++) {
    DoStridedSlice(input_data, output_data, strided_slice_param);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    DoStridedSlice(input_data, output_data, strided_slice_param);
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  printf("==================output data=================\n");
  std::cout << output_data[0] << " , " << output_data[1];
  std::cout << std::endl;
  printf("==================corret data=================\n");
  std::cout << correct[0] << " , " << correct[1];
  std::cout << std::endl;

  CompareOutputData(output_data, correct, 2, 0.00001);

  delete strided_slice_param;
  MS_LOG(INFO) << "Teststrided_sliceFp32 passed";
}

TEST_F(TestStridedSliceFp32, StridedSlice2_test_0) {
  // prepare stage
  auto strided_slice_param = new StridedSliceParameter();
  InitStridedSliceParamFP32(strided_slice_param);

  // int input_shape[3] = {1, 2, 4};
  std::vector<int> input_shape = {1, 2, 4};
  float input_data[8] = {0.2390374, 0.92039955, 0.05051243, 0.49574447, 0.8355223, 0.02647042, 0.08811307, 0.4566604};

  float correct[2] = {0.2390374, 0.05051243};
  float output_data[2];
  // int out_shape[3] = {1, 1, 2};
  std::vector<int> output_shape = {1, 1, 2};

  lite::tensor::Tensor input_tensor;
  input_tensor.SetData(input_data);
  input_tensor.set_shape(input_shape);
  std::vector<lite::tensor::Tensor *> inputs_tensor(1);
  inputs_tensor[0] = &input_tensor;

  std::vector<lite::tensor::Tensor *> outputs_tensor;
  lite::tensor::Tensor output_tensor;
  outputs_tensor.push_back(&output_tensor);
  output_tensor.SetData(output_data);
  output_tensor.set_data_type(input_tensor.data_type());
  output_tensor.set_shape(output_shape);

  lite::Context *ctx = new lite::Context();
  ctx->threadNum = 2;
  strided_slice_param->op_parameter_.type_ = schema::PrimitiveType_StridedSlice;
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_StridedSlice};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  kernel::LiteKernel *kernel = creator(inputs_tensor, outputs_tensor, (OpParameter *)strided_slice_param, ctx, desc);
  ASSERT_NE(kernel, nullptr);
  kernel->Run();
  delete ctx;

  CompareOutputData(output_data, correct, 2, 0.000001);
  input_tensor.SetData(nullptr);
  output_tensor.SetData(nullptr);
  std::cout << "test strided_slice2_test_0 success.\n";
}


}  // namespace mindspore
