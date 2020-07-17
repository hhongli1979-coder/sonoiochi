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
#include "mindspore/lite/common/file_utils.h"
#include "mindspore/lite/src/backend/arm/opclib/opclib.h"
#include "mindspore/lite/src/backend/arm/opclib/nhwc2nchw.h"
#include "mindspore/lite/src/runtime/opencl/opencl_runtime.h"
#include "mindspore/lite/src/backend/opencl/subgraph_opencl_kernel.h"
#include "mindspore/lite/src/backend/opencl/kernel/convolution.h"

using namespace mindspore::kernel;
using namespace mindspore::lite;
using namespace mindspore;

namespace mindspore {

class TestConvolutionOpenCL : public UT::Common {};

void InitConvParam(ConvParameter *param) {
  param->input_batch_ = 1;
  param->input_h_ = 224;
  param->input_w_ = 224;
  param->input_channel_ = 3;

  param->output_batch_ = 1;
  param->output_h_ = 112;
  param->output_w_ = 112;
  param->output_channel_ = 32;

  param->kernel_h_ = 3;
  param->kernel_w_ = 3;

  param->stride_h_ = 2;
  param->stride_w_ = 2;

  param->pad_u_ = 1;
  param->pad_d_ = 1;
  param->pad_l_ = 1;
  param->pad_r_ = 1;

  param->dilation_h_ = 1;
  param->dilation_w_ = 1;
}

TEST_F(TestConvolutionOpenCL, ConvFp32) {
  MS_LOG(INFO) << "start TEST_F(TestConvolutionOpenCL, ConvFp32)";
  auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();
  ocl_runtime->Init();

  MS_LOG(INFO) << "create ConvParameter";
  auto param = new ConvParameter();
  InitConvParam(param);

  MS_LOG(INFO) << "create Tensors";
  std::vector<int> input_shape = {param->input_batch_, param->input_h_, param->input_w_, param->input_channel_};
  std::vector<int> weight_shape = {param->output_channel_, param->kernel_h_, param->kernel_w_, param->input_channel_};
  std::vector<int> bias_shape = {param->output_channel_};
  std::vector<int> output_shape = {param->output_batch_, param->output_h_, param->output_w_, param->output_channel_};
  auto data_type = kNumberTypeFloat32;
  auto tensorType = schema::NodeType_ValueNode;
  tensor::Tensor *input_tensor = new tensor::Tensor(data_type, input_shape, schema::Format_NCHW, tensorType);
  tensor::Tensor *weight_tensor = new tensor::Tensor(data_type, weight_shape, schema::Format_NCHW, tensorType);
  tensor::Tensor *bias_tensor = new tensor::Tensor(data_type, bias_shape, schema::Format_NCHW, tensorType);
  tensor::Tensor *output_tensor = new tensor::Tensor(data_type, output_shape, schema::Format_NCHW, tensorType);
  std::vector<tensor::Tensor *> inputs{input_tensor, weight_tensor, bias_tensor};
  std::vector<tensor::Tensor *> outputs{output_tensor};

  MS_LOG(INFO) << "create OpenCL Kernel";
  auto *conv_kernel = new ConvolutionOpenCLKernel(reinterpret_cast<OpParameter *>(param), inputs, outputs);
  conv_kernel->Init();
  std::vector<LiteKernel *> kernels{conv_kernel};

  MS_LOG(INFO) << "create SubGraphOpenCLKernel";
  auto *sub_graph = new SubGraphOpenCLKernel(inputs, outputs, kernels, kernels, kernels);
  sub_graph->Init();

  MS_LOG(INFO) << "initialize data";
  std::vector<std::pair<tensor::Tensor *, std::string>> tensor_file_map = {
    {input_tensor, "input_NHWC.bin"}, {weight_tensor, "weight_OHWI.bin"}, {bias_tensor, "bias.bin"}};
  for (auto &item : tensor_file_map) {
    auto tensor = item.first;
    auto file = item.second;
    size_t size = tensor->Size();
    if (file.empty()) {
      memset(tensor->Data(), 0x00, size);
    } else {
      auto data = reinterpret_cast<float *>(mindspore::lite::ReadFile(file.c_str(), &size));
      memcpy(tensor->Data(), data, size);
    }
  }
  printf("input[0]=%.3f\n", reinterpret_cast<float *>(input_tensor->Data())[0]);
  printf("weight[0]=%.3f\n", reinterpret_cast<float *>(weight_tensor->Data())[0]);
  printf("bias[0]=%.3f\n", reinterpret_cast<float *>(bias_tensor->Data())[0]);

  MS_LOG(INFO) << "sub_graph->Run()";
  sub_graph->Run();

  MS_LOG(INFO) << "==================output data=================";
  auto *output_data = reinterpret_cast<float *>(output_tensor->Data());
  printf("output[0:10]:");
  for (int i = 0; i < 20; i++) {
    printf("%d:%.3f ", i, output_data[i]);
  }
  printf("\n");
  size_t output_size = output_tensor->Size();
  auto expect_data = reinterpret_cast<float *>(mindspore::lite::ReadFile("expect_NHWC.bin", &output_size));
  constexpr float atol = 1e-5;
  for (int i = 0; i < output_tensor->ElementsNum(); ++i) {
    if (std::fabs(output_data[i] - expect_data[i]) > atol) {
      printf("error at idx[%d] expect=%.3f output=%.3f\n", i, expect_data[i], output_data[i]);
      break;
    }
  }
  lite::CompareOutput(output_data, "expect_NHWC.bin");
}

}  // namespace mindspore
