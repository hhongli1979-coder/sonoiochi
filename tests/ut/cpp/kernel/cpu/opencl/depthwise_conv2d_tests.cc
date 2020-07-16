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
#include "mindspore/lite/src/backend/opencl/kernel/depthwise_conv2d.h"

using namespace mindspore::kernel;
using namespace mindspore::lite;
using namespace mindspore;

#define SAFE_DELETE_ARRAY(a) if (a != nullptr) { \
  delete[] a; \
  a = nullptr; \
}
#define SAFE_DELETE_PTR(a) if (a != nullptr) { \
  delete a; \
  a = nullptr; \
}

namespace mindspore {
class TestConvolutionDwOpenCL : public UT::Common {
 public:
  TestConvolutionDwOpenCL(){};
};

static void InitConvDwSParam(ConvParameter *conv_param) {
  conv_param->input_batch_ = 1;
  conv_param->input_h_ = 3;
  conv_param->input_w_ = 3;
  conv_param->input_channel_ = 5;

  conv_param->output_batch_ = 1;
  conv_param->output_h_ = 3;
  conv_param->output_w_ = 3;
  conv_param->output_channel_ = 5;

  conv_param->kernel_h_ = 3;
  conv_param->kernel_w_ = 3;

  conv_param->stride_h_ = 1;
  conv_param->stride_w_ = 1;

  conv_param->dilation_h_ = 1;
  conv_param->dilation_w_ = 1;

  conv_param->pad_h_ = 1;
  conv_param->pad_w_ = 1;
}
static void Nhwc2Nchw(float *input_ptr, float *output_ptr, std::vector<int> &dims_nchw) {
  int dims_n = dims_nchw[0];
  int dims_c = dims_nchw[1];
  int dims_h = dims_nchw[2];
  int dims_w = dims_nchw[3];

  for (int n = 0; n < dims_n; n++) {
    for (int c = 0; c < dims_c; c++) {
      for (int h = 0; h < dims_h; h++) {
        for (int w = 0; w < dims_w; w++) {
          int nhwc_index = n * dims_h * dims_w * dims_c + h * dims_w * dims_c + w * dims_c + c;
          int nchw_index = n * dims_h * dims_w * dims_c + c * dims_h * dims_w + h * dims_w + w;
          output_ptr[nchw_index] = input_ptr[nhwc_index];
        }
      }
    }
  }
  return;
}
static void ChwN2Nhwc(float *input_ptr, float *output_ptr, std::vector<int> &dims_nhwc) {
  int dims_n = dims_nhwc[0];
  int dims_h = dims_nhwc[1];
  int dims_w = dims_nhwc[2];
  int dims_c = dims_nhwc[3];

  for (int n = 0; n < dims_n; n++) {
    for (int c = 0; c < dims_c; c++) {
      for (int h = 0; h < dims_h; h++) {
        for (int w = 0; w < dims_w; w++) {
          int chwn_index = c * dims_h * dims_w * dims_n + h * dims_w * dims_n + w * dims_n + n;
          int nhwc_index = n * dims_h * dims_w * dims_c + h * dims_w * dims_c + w * dims_c + c;
          output_ptr[nhwc_index] = input_ptr[chwn_index];
        }
      }
    }
  }
  return;
}
TEST_F(TestConvolutionDwOpenCL, ConvDwFp32) {
  auto ocl_runtime = lite::opencl::OpenCLRuntime::GetInstance();
  ocl_runtime->Init();
  // prepare stage
  auto conv_param = new ConvParameter();
  InitConvDwSParam(conv_param);
  std::cout << "ConvDwFp32->conv_param=" << conv_param << std::endl;

  size_t input_size;
  std::string input_path = "./test_data/convDw/convDwfp32_input_1_24_24_3.bin";
  std::cout << "ReadFile " << input_path << std::endl;
  auto input_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));

  // pack input
  int IC4 = UP_DIV(conv_param->input_channel_, C4NUM);
  int pack_input_size = C4NUM * IC4 * conv_param->input_h_ * conv_param->input_w_;
  float *packed_input = new float[pack_input_size];
  memset(packed_input, 0, pack_input_size * sizeof(float));
  std::vector<int> shape_in = {conv_param->input_batch_, conv_param->input_channel_, conv_param->input_h_, conv_param->input_w_};
  std::vector<int> shape_filter = {conv_param->output_channel_, conv_param->kernel_h_, conv_param->kernel_w_, conv_param->input_channel_};
  std::vector<int> shape_bias = {conv_param->output_channel_};
  std::vector<int> shape_out = {conv_param->output_batch_, conv_param->output_channel_, conv_param->input_h_, conv_param->input_w_};
  Nhwc2Nchw(input_data, packed_input, shape_in);

  size_t weight_size;
  std::string weight_path = "./test_data/convDw/convDwfp32_weight_3_3_3_1.bin";
  std::cout << "ReadFile " << weight_path << std::endl;
  auto weight_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(weight_path.c_str(), &weight_size));

  // pack weight
  int OC4 = UP_DIV(conv_param->output_channel_, C4NUM);
  int pack_weight_size = C4NUM * OC4 * conv_param->kernel_h_ * conv_param->kernel_w_;
  float *packed_weight = new float[pack_weight_size];
  Nhwc2Nchw(packed_weight, weight_data, shape_filter);

  auto bias_data = new float[conv_param->output_channel_];
  memset(bias_data, 0, conv_param->output_channel_ * sizeof(float));

  size_t packed_output_size = conv_param->output_batch_ * C4NUM * UP_DIV(conv_param->output_channel_, C4NUM) *
                              conv_param->output_h_ * conv_param->output_w_;
  auto packed_output = new float[packed_output_size];
  memset(packed_output, 0, packed_output_size * sizeof(float));

  tensor::Tensor *tensor_a = new tensor::Tensor(TypeId(kNumberTypeFloat32), shape_in, schema::Format_NCHW, schema::NodeType_ValueNode);
  tensor::Tensor *tensor_b = new tensor::Tensor(TypeId(kNumberTypeFloat32), shape_filter, schema::Format_NHWC, schema::NodeType_ValueNode);
  tensor::Tensor *tensor_c = new tensor::Tensor(TypeId(kNumberTypeFloat32), shape_bias, schema::Format_NHWC, schema::NodeType_ValueNode);
  tensor::Tensor *tensor_d = new tensor::Tensor(TypeId(kNumberTypeFloat32), shape_out, schema::Format_NCHW, schema::NodeType_ValueNode);
  std::vector<tensor::Tensor *> inputs{tensor_a, tensor_b, tensor_c};
  std::vector<tensor::Tensor *> outputs{tensor_d};
  auto *pKernel = new DepthwiseConv2dOpenCLKernel((OpParameter *)(conv_param), inputs, outputs);
  pKernel->Init();

  std::vector<LiteKernel *> kernels{pKernel};
  auto *pGraph = new SubGraphOpenCLKernel(inputs, outputs, kernels, kernels, kernels);
  pGraph->Init();

  memcpy(inputs[0]->Data(), input_data, sizeof(float) * pack_input_size);
  memcpy(inputs[1]->Data(), packed_weight, sizeof(float) * pack_weight_size);
  memcpy(inputs[2]->Data(), bias_data, sizeof(float) * conv_param->output_channel_);
  pGraph->Run();
  memcpy(packed_output, outputs[0]->Data(), sizeof(float) * packed_output_size);

  size_t output_size;
  std::string output_path = "./test_data/convDw/convDwfp32_out_1_24_24_3.bin";
  std::cout << "ReadFile " << output_path << std::endl;
  auto correct_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(output_path.c_str(), &output_size));

  // pack correct data
  float *packed_correct_data = new float[packed_output_size];
  memset(packed_correct_data, 0, packed_output_size * sizeof(float));
  Nhwc2Nchw(packed_correct_data, correct_data, shape_out);

  printf("==================output data=================\n");
  std::cout << std::endl;
  for (int i = 0; i < packed_output_size; i++) {
      std::cout << packed_output[i] << ", ";
  }
  std::cout << std::endl;
  printf("==================expected output data=================\n");
  for (int i = 0; i < packed_output_size; i++) {
  std::cout << packed_correct_data[i] << ", ";
  }
  std::cout << std::endl;
  // compare
  CompareOutputData(packed_output, packed_correct_data, packed_output_size, 0.00001);

  SAFE_DELETE_ARRAY(bias_data)
  SAFE_DELETE_ARRAY(input_data)
  SAFE_DELETE_ARRAY(packed_input)
  SAFE_DELETE_ARRAY(weight_data)
  SAFE_DELETE_ARRAY(packed_weight)
  SAFE_DELETE_ARRAY(packed_output)
  SAFE_DELETE_ARRAY(packed_correct_data)
  SAFE_DELETE_PTR(pKernel)
  SAFE_DELETE_PTR(pGraph)
  for (auto tensor : inputs) {
    SAFE_DELETE_PTR(tensor)
  }
  for (auto tensor : outputs) {
    SAFE_DELETE_PTR(tensor)
  }
  MS_LOG(INFO) << "TestConvolutionDwFp32 passed";
}
}  // namespace mindspore
