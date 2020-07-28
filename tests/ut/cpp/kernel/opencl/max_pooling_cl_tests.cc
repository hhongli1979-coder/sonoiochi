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
#include "mindspore/lite/src/common/file_utils.h"
#include "mindspore/lite/src/runtime/opencl/opencl_runtime.h"
#include "mindspore/lite/src/runtime/kernel/opencl/subgraph_opencl_kernel.h"
#include "mindspore/lite/src/runtime/kernel/opencl/kernel/pooling2d.h"

using namespace mindspore::kernel;
using namespace mindspore::lite;
using namespace mindspore;

namespace mindspore {

class TestMaxPoolingOpenCL : public UT::Common {};

void LoadData1(void *dst, size_t dst_size, const std::string &file_path) {
  if (file_path.empty()) {
    memset_s(dst, dst_size, 0x00, dst_size);
  } else {
    auto src_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(file_path.c_str(), &dst_size));
    memcpy_s(dst, dst_size, src_data, dst_size);
  }
}

void MyCompareOutput1(lite::tensor::Tensor *output_tensor, const std::string &file_path) {
  auto *output_data = reinterpret_cast<float *>(output_tensor->Data());
  size_t output_size = output_tensor->Size();
  auto expect_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(file_path.c_str(), &output_size));

  printf("output[0:10]:");
  for (int i = 0; i < 10; i++) {
    printf("[%d]:%.3f ", i, output_data[i]);
  }
  printf("\n");
  printf("expect[0:10]:");
  for (int i = 0; i < 10; i++) {
    printf("[%d]:%.3f ", i, expect_data[i]);
  }
  printf("\n");

  constexpr float atol = 1e-5;
  for (int i = 0; i < output_tensor->ElementsNum(); ++i) {
    if (std::fabs(output_data[i] - expect_data[i]) > atol) {
      printf("error at idx[%d] expect=%.3f output=%.3f\n", i, expect_data[i], output_data[i]);
      printf("error at idx[%d] expect=%.3f output=%.3f\n", i, expect_data[i], output_data[i]);
      printf("error at idx[%d] expect=%.3f output=%.3f\n\n\n", i, expect_data[i], output_data[i]);
      return;
    }
  }
  printf("compare success!\n");
  printf("compare success!\n");
  printf("compare success!\n\n\n");
}

void InitParameter(PoolingParameter *param) {
  param->window_h_ = 2;
  param->window_w_ = 2;
  param->stride_h_ = 2;
  param->stride_w_ = 2;
  param->pad_u_ = 0;
  param->pad_d_ = 0;
  param->pad_l_ = 0;
  param->pad_r_ = 0;
  param->avg_pooling_ = false;
  param->max_pooling_ = true;
}

TEST_F(TestMaxPoolingOpenCL, MaxPool_1_32_512_96) {
  MS_LOG(INFO) << "ocl runtime";
  auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();
  ocl_runtime->Init();

  MS_LOG(INFO) << "PoolingParameter";
  auto param = new PoolingParameter;
  InitParameter(param);

  // define tensor
  MS_LOG(INFO) << "define tensor";
  std::vector<int> input_shape = {1, 16, 256, 192};
  std::vector<int> output_shape = {1, 8, 128, 192};
  auto data_type = kNumberTypeFloat32;
  auto tensorType = schema::NodeType_ValueNode;
  auto input_tensor = new lite::tensor::Tensor(data_type, input_shape, schema::Format_NHWC4, tensorType);
  auto output_tensor = new lite::tensor::Tensor(data_type, output_shape, schema::Format_NHWC4, tensorType);
  std::vector<lite::tensor::Tensor *> inputs{input_tensor};
  std::vector<lite::tensor::Tensor *> outputs{output_tensor};

  // run
  auto *pooling_kernel = new PoolingOpenCLKernel(reinterpret_cast<OpParameter *>(param), inputs, outputs);
  pooling_kernel->Init();
  std::vector<LiteKernel *> kernels{pooling_kernel};
  auto *pGraph = new SubGraphOpenCLKernel(inputs, outputs, kernels, kernels, kernels);
  pGraph->Init();

  // load data
  MS_LOG(INFO) << "load data";
  std::string input_file = "maxpool_in.bin";
  std::string expect_file = "maxpool_out.bin";
  LoadData1(input_tensor->Data(), input_tensor->Size(), input_file);
  auto *input_data = reinterpret_cast<float *>(input_tensor->Data());
  printf("input[0:10]:");
  for (int i = 0; i < 10; i++) {
    printf("[%d]:%.3f ", i, input_data[i]);
  }
  printf("\n");

  pGraph->Run();

  MS_LOG(INFO) << "compare result";
  MyCompareOutput1(output_tensor, expect_file);
}

}  // namespace mindspore
