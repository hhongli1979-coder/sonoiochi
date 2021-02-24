/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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
#include <algorithm>
#include "src/ops/adder.h"
#include "src/common/log_adapter.h"
#include "common/common_test.h"
#include "nnacl/fp32/adder_fp32.h"
#include "src/common/utils.h"
#include "src/kernel_registry.h"
#include "src/ops/primitive_c.h"

using mindspore::schema::PrimitiveType_Adder;
using mindspore::schema::Format::Format_NHWC;

namespace mindspore {
class TestAdderFp32 : public mindspore::CommonTest {
 public:
  TestAdderFp32() = default;
};

namespace {
void ConvInferShape(ConvParameter *param) {
  int kernel_w = param->kernel_w_;
  int kernel_h = param->kernel_h_;
  int stride_w = param->stride_w_;
  int stride_h = param->stride_h_;
  int dilate_w = param->dilation_w_;
  int dilate_h = param->dilation_h_;

  if (param->pad_mode_ == Pad_Same) {
    param->output_w_ = std::ceil(static_cast<float>(param->input_w_) / static_cast<float>(stride_w));
    param->output_h_ = std::ceil(static_cast<float>(param->input_h_) / static_cast<float>(stride_h));
    auto pad_h_all = ((param->output_h_ - 1) * stride_h + (kernel_h - 1) * dilate_h + 1 - param->input_h_);
    auto pad_w_all = ((param->output_w_ - 1) * stride_w + (kernel_w - 1) * dilate_w + 1 - param->input_w_);
    if (pad_h_all < 0) {
      param->pad_u_ = param->pad_d_ = 0;
    } else {
      param->pad_u_ = pad_h_all / 2;
      param->pad_d_ = pad_h_all - param->pad_u_;
    }
    if (pad_w_all < 0) {
      param->pad_l_ = param->pad_r_ = 0;
    } else {
      param->pad_l_ = pad_w_all / 2;
      param->pad_r_ = pad_w_all - param->pad_l_;
    }
  } else {
    param->output_w_ = std::ceil((static_cast<float>(param->input_w_) + param->pad_l_ + param->pad_r_ -
                                  (static_cast<float>(kernel_w) - 1) * static_cast<float>(dilate_w)) /
                                 static_cast<float>(stride_w));
    param->output_h_ = std::ceil((static_cast<float>(param->input_h_) + param->pad_u_ + param->pad_d_ -
                                  (static_cast<float>(kernel_h) - 1) * static_cast<float>(dilate_h)) /
                                 static_cast<float>(stride_h));
  }
}

void InitAdderParameter(ConvParameter *param, const std::vector<int> &in_shape, const std::vector<int> &filter_shape,
                        int stride) {
  param->output_channel_ = filter_shape[0];
  param->kernel_h_ = filter_shape[1];
  param->kernel_w_ = filter_shape[2];
  param->output_batch_ = in_shape[0];
  param->input_batch_ = in_shape[0];
  param->input_h_ = in_shape[1];
  param->input_w_ = in_shape[2];
  param->input_channel_ = in_shape[3];
  param->dilation_h_ = 1;
  param->dilation_w_ = 1;
  param->stride_h_ = stride;
  param->stride_w_ = stride;
  param->pad_mode_ = Pad_Same;
  ConvInferShape(param);
}

void InitAdderTensors(std::vector<lite::Tensor *> *inputs, std::vector<lite::Tensor *> *outputs,
                      const ConvParameter *conv_param) {
  // prepare input, format NHWC
  auto *input = new lite::Tensor;
  input->set_data_type(kNumberTypeFloat32);
  input->set_format(schema::Format::Format_NHWC);
  input->set_shape({conv_param->input_batch_, conv_param->input_h_, conv_param->input_w_, conv_param->input_channel_});
  input->MallocData();

  // prepare weight, format co kh kw ci, ci = 1
  auto *weight = new lite::Tensor;
  weight->set_data_type(kNumberTypeFloat32);
  weight->set_format(schema::Format::Format_NHWC);
  weight->set_shape(
    {conv_param->output_channel_, conv_param->kernel_h_, conv_param->kernel_w_, conv_param->input_channel_});
  weight->MallocData();

  // prepare bias
  auto *bias = new lite::Tensor;
  bias->set_data_type(kNumberTypeFloat32);
  bias->set_format(schema::Format::Format_NHWC);
  bias->set_shape({conv_param->output_channel_});
  bias->MallocData();
  memset(bias->data_c(), 0, bias->ElementsNum() * sizeof(float));

  inputs->push_back(input);
  inputs->push_back(weight);
  inputs->push_back(bias);

  auto *output = new lite::Tensor;
  output->set_data_type(kNumberTypeFloat32);
  output->set_shape(
    {conv_param->output_batch_, conv_param->output_h_, conv_param->output_w_, conv_param->output_channel_});
  output->set_format(schema::Format_NHWC);
  output->MallocData();
  outputs->push_back(output);
}

void PrintResult(std::vector<int> input_shape, std::vector<int> filter_shape, const std::string &kernel_type,
                 const float &avg_time) {
  std::cout << "------------------------------------------------------------------" << std::endl;
  std::cout << "Kernel Type : " << kernel_type << std::endl;
  std::cout << "------------------------------------------------------------------" << std::endl;
  std::cout << "input shape  : [" << input_shape[0] << "," << input_shape[1] << "," << input_shape[2] << ","
            << input_shape[3] << "]" << std::endl;
  std::cout << "filter shape : [" << filter_shape[0] << "," << filter_shape[1] << "," << filter_shape[2] << ","
            << filter_shape[3] << "]" << std::endl;
  std::cout << "thread_num   :  2" << std::endl;
  std::cout << "loop_count   :  100" << std::endl;
  std::cout << "AvgTime = " << avg_time << " ms" << std::endl;
  std::cout << "------------------------------------------------------------------" << std::endl;
}
}  // namespace

void AdderOpTestBase(const std::vector<int> &input_shape, const std::vector<int> &filter_shape, int stride) {
  // Create new opParameter
  auto conv_param = new ConvParameter();
  InitAdderParameter(conv_param, input_shape, filter_shape, stride);

  // Create a new context
  auto ctx = new lite::InnerContext();
  ctx->thread_num_ = 2;
  if (ctx->Init() != lite::RET_OK) {
    std::cout << "Context init failed." << std::endl;
    return;
  }

  // Create primitiveC
  auto conv2d_primitive = new (std::nothrow) lite::Adder();

  // Create input/output tensors for kernel
  std::vector<lite::Tensor *> inputs;
  std::vector<lite::Tensor *> outputs;
  InitAdderTensors(&inputs, &outputs, conv_param);

  // Create AdderKernel
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, kNumberTypeFloat32, schema::PrimitiveType_Adder};
  auto creator = lite::KernelRegistry::GetInstance()->GetCreator(desc);
  if (creator == nullptr) {
    std::cout << "Get creator failed." << std::endl;
    return;
  }
  kernel::LiteKernel *kernel =
    creator(inputs, outputs, reinterpret_cast<OpParameter *>(conv_param), ctx, desc, conv2d_primitive);

  // kernel time profiling
  auto time_begin = lite::GetTimeUs();
  for (int i = 0; i < 100; ++i) {
    kernel->Run();
  }
  auto time_end = lite::GetTimeUs();
  float cost = static_cast<float>(time_end - time_begin) / (100 * 1000.0f);

  PrintResult(input_shape, filter_shape, "AdderKernel", cost);

  delete conv_param;
  delete ctx;
  delete conv2d_primitive;
}

//               N    H   W   C
// input shape : 1, 120, 120, 3
// filter shape: 16,  1,   1, 3
TEST_F(TestAdderFp32, Test1) {
  std::vector<int> input_shape{1, 120, 120, 3};
  std::vector<int> filter_shape{16, 1, 1, 3};
  AdderOpTestBase(input_shape, filter_shape, 1);
}

//               N    H   W   C
// input shape : 1, 120, 120, 256
// filter shape: 16,  1,   1, 256
TEST_F(TestAdderFp32, Test2) {
  std::vector<int> input_shape{1, 120, 120, 256};
  std::vector<int> filter_shape{16, 1, 1, 256};
  AdderOpTestBase(input_shape, filter_shape, 1);
}

//               N    H   W   C
// input shape : 1, 512, 512, 3
// filter shape: 16,  1,   1, 3
TEST_F(TestAdderFp32, Test3) {
  std::vector<int> input_shape{1, 512, 512, 3};
  std::vector<int> filter_shape{16, 1, 1, 3};
  AdderOpTestBase(input_shape, filter_shape, 1);
}

//               N    H   W   C
// input shape : 1, 120, 120, 3
// filter shape: 256,  1,   1, 3
TEST_F(TestAdderFp32, Test4) {
  std::vector<int> input_shape{1, 120, 120, 3};
  std::vector<int> filter_shape{256, 1, 1, 3};
  AdderOpTestBase(input_shape, filter_shape, 1);
}

//               N    H   W   C
// input shape : 1, 120, 120, 3
// filter shape: 16,  3,   3, 3
TEST_F(TestAdderFp32, Test5) {
  std::vector<int> input_shape{1, 120, 120, 3};
  std::vector<int> filter_shape{16, 3, 3, 3};
  AdderOpTestBase(input_shape, filter_shape, 1);
}

//               N    H   W   C
// input shape : 1, 120, 120, 256
// filter shape: 16,  3,   3, 256
TEST_F(TestAdderFp32, Test6) {
  std::vector<int> input_shape{1, 120, 120, 256};
  std::vector<int> filter_shape{16, 3, 3, 256};
  AdderOpTestBase(input_shape, filter_shape, 1);
}

//               N    H   W   C
// input shape : 1, 512, 512, 3
// filter shape: 16,  3,   3, 3
TEST_F(TestAdderFp32, Test7) {
  std::vector<int> input_shape{1, 512, 512, 3};
  std::vector<int> filter_shape{16, 3, 3, 3};
  AdderOpTestBase(input_shape, filter_shape, 1);
}

//               N    H   W   C
// input shape : 1, 120, 120, 3
// filter shape: 256,  3,   3, 3
TEST_F(TestAdderFp32, Test8) {
  std::vector<int> input_shape{1, 120, 120, 3};
  std::vector<int> filter_shape{256, 3, 3, 3};
  AdderOpTestBase(input_shape, filter_shape, 1);
}

//               N    H   W   C
// input shape : 1, 120, 120, 3
// filter shape: 16,  5,   5, 3
TEST_F(TestAdderFp32, Test9) {
  std::vector<int> input_shape{1, 120, 120, 3};
  std::vector<int> filter_shape{16, 5, 5, 3};
  AdderOpTestBase(input_shape, filter_shape, 1);
}

//               N    H   W   C
// input shape : 1, 120, 120, 256
// filter shape: 16,  5,   5, 256
TEST_F(TestAdderFp32, Test10) {
  std::vector<int> input_shape{1, 120, 120, 256};
  std::vector<int> filter_shape{16, 5, 5, 256};
  AdderOpTestBase(input_shape, filter_shape, 1);
}

//               N    H   W   C
// input shape : 1, 512, 512, 3
// filter shape: 16,  5,   5, 3
TEST_F(TestAdderFp32, Test11) {
  std::vector<int> input_shape{1, 512, 512, 3};
  std::vector<int> filter_shape{16, 5, 5, 3};
  AdderOpTestBase(input_shape, filter_shape, 1);
}

//               N    H   W   C
// input shape : 1, 120, 120, 3
// filter shape: 256,  5,   5, 3
TEST_F(TestAdderFp32, Test12) {
  std::vector<int> input_shape{1, 120, 120, 3};
  std::vector<int> filter_shape{256, 5, 5, 3};
  AdderOpTestBase(input_shape, filter_shape, 1);
}

//               N    H   W   C
// input shape : 1, 120, 120, 3
// filter shape: 16,  1,   1, 3
TEST_F(TestAdderFp32, Test13) {
  std::vector<int> input_shape{1, 120, 120, 3};
  std::vector<int> filter_shape{16, 1, 1, 3};
  AdderOpTestBase(input_shape, filter_shape, 2);
}

//               N    H   W   C
// input shape : 1, 120, 120, 256
// filter shape: 16,  1,   1, 256
TEST_F(TestAdderFp32, Test14) {
  std::vector<int> input_shape{1, 120, 120, 256};
  std::vector<int> filter_shape{16, 1, 1, 256};
  AdderOpTestBase(input_shape, filter_shape, 2);
}

//               N    H   W   C
// input shape : 1, 512, 512, 3
// filter shape: 16,  1,   1, 3
TEST_F(TestAdderFp32, Test15) {
  std::vector<int> input_shape{1, 512, 512, 3};
  std::vector<int> filter_shape{16, 1, 1, 3};
  AdderOpTestBase(input_shape, filter_shape, 2);
}

//               N    H   W   C
// input shape : 1, 120, 120, 3
// filter shape: 256,  1,   1, 3
TEST_F(TestAdderFp32, Test16) {
  std::vector<int> input_shape{1, 120, 120, 3};
  std::vector<int> filter_shape{256, 1, 1, 3};
  AdderOpTestBase(input_shape, filter_shape, 2);
}

//               N    H   W   C
// input shape : 1, 120, 120, 3
// filter shape: 16,  3,   3, 3
TEST_F(TestAdderFp32, Test17) {
  std::vector<int> input_shape{1, 120, 120, 3};
  std::vector<int> filter_shape{16, 3, 3, 3};
  AdderOpTestBase(input_shape, filter_shape, 2);
}

//               N    H   W   C
// input shape : 1, 120, 120, 256
// filter shape: 16,  3,   3, 256
TEST_F(TestAdderFp32, Test18) {
  std::vector<int> input_shape{1, 120, 120, 256};
  std::vector<int> filter_shape{16, 3, 3, 256};
  AdderOpTestBase(input_shape, filter_shape, 2);
}

//               N    H   W   C
// input shape : 1, 512, 512, 3
// filter shape: 16,  3,   3, 3
TEST_F(TestAdderFp32, Test19) {
  std::vector<int> input_shape{1, 512, 512, 3};
  std::vector<int> filter_shape{16, 3, 3, 3};
  AdderOpTestBase(input_shape, filter_shape, 2);
}

//               N    H   W   C
// input shape : 1, 120, 120, 3
// filter shape: 256,  3,   3, 3
TEST_F(TestAdderFp32, Test20) {
  std::vector<int> input_shape{1, 120, 120, 3};
  std::vector<int> filter_shape{256, 3, 3, 3};
  AdderOpTestBase(input_shape, filter_shape, 2);
}

//               N    H   W   C
// input shape : 1, 120, 120, 3
// filter shape: 16,  5,   5, 3
TEST_F(TestAdderFp32, Test21) {
  std::vector<int> input_shape{1, 120, 120, 3};
  std::vector<int> filter_shape{16, 5, 5, 3};
  AdderOpTestBase(input_shape, filter_shape, 2);
}

//               N    H   W   C
// input shape : 1, 120, 120, 256
// filter shape: 16,  5,   5, 256
TEST_F(TestAdderFp32, Test22) {
  std::vector<int> input_shape{1, 120, 120, 256};
  std::vector<int> filter_shape{16, 5, 5, 256};
  AdderOpTestBase(input_shape, filter_shape, 2);
}

//               N    H   W   C
// input shape : 1, 512, 512, 3
// filter shape: 16,  5,   5, 3
TEST_F(TestAdderFp32, Test23) {
  std::vector<int> input_shape{1, 512, 512, 3};
  std::vector<int> filter_shape{16, 5, 5, 3};
  AdderOpTestBase(input_shape, filter_shape, 2);
}

//               N    H   W   C
// input shape : 1, 120, 120, 3
// filter shape: 256,  5,   5, 3
TEST_F(TestAdderFp32, Test24) {
  std::vector<int> input_shape{1, 120, 120, 3};
  std::vector<int> filter_shape{256, 5, 5, 3};
  AdderOpTestBase(input_shape, filter_shape, 2);
}
}  // namespace mindspore
