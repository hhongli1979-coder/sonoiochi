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
#include "common/file_utils.h"
#include "mindspore/lite/src/backend/arm/base/convolution_base.h"
#include "mindspore/lite/src/backend/arm/opclib/conv_depthwise.h"
#include "mindspore/lite/src/kernel_registry.h"
#include "mindspore/lite/src/ops/ops.h"

namespace mindspore {
class TestConvolutionDwFp32 : public UT::Common {
 public:
  TestConvolutionDwFp32(){};
};

void InitConvDwParam(ConvParameter *conv_param) {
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

TEST_F(TestConvolutionDwFp32, ConvDwFp32) {
  // prepare stage
  auto conv_param = new ConvParameter();
  InitConvDwParam(conv_param);

  // prepare input, format NHWC
  size_t input_size;
  std::string input_path = "./test_data/convDw/convDwfp32_input.bin";
  auto input_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));

  tensor::Tensor input_tensor1;
  input_tensor1.SetData(input_data);
  input_tensor1.set_data_type(kNumberTypeFloat32);
  input_tensor1.set_shape(
    {conv_param->input_batch_, conv_param->input_h_, conv_param->input_w_, conv_param->input_channel_});

  // prepare weight, format co kh kw ci, ci = 1
  size_t weight_size;
  std::string weight_path = "./test_data/convDw/convDwfp32_weight.bin";
  auto weight_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(weight_path.c_str(), &weight_size));

  tensor::Tensor input_tensor2;
  input_tensor2.SetData(weight_data);
  input_tensor2.set_shape({conv_param->output_channel_, conv_param->kernel_h_, conv_param->kernel_w_, 1});

  // prepare bias
  auto bias_data = reinterpret_cast<float *>(malloc(conv_param->output_channel_ * sizeof(float)));
  memset(bias_data, 0, conv_param->output_channel_ * sizeof(float));
  tensor::Tensor input_tensor3;
  input_tensor3.SetData(bias_data);
  input_tensor3.set_shape({conv_param->output_channel_});

  std::vector<tensor::Tensor *> inputs_tensor(3);
  inputs_tensor[0] = &input_tensor1;
  inputs_tensor[1] = &input_tensor2;
  inputs_tensor[2] = &input_tensor3;

  // malloc output buffer, for arm cpu, format: N C4 H W 4
  tensor::Tensor output0_tensor;
  size_t packed_output_size = conv_param->output_batch_ * C4NUM * UP_DIV(conv_param->output_channel_, C4NUM) *
                              conv_param->output_h_ * conv_param->output_w_;
  auto packed_output = new float[packed_output_size];
  memset(packed_output, 0, packed_output_size * sizeof(float));
  output0_tensor.SetData(packed_output);
  output0_tensor.set_shape(
    {conv_param->output_batch_, conv_param->output_h_, conv_param->output_w_, conv_param->output_channel_});

  std::vector<tensor::Tensor *> outputs_tensor;
  outputs_tensor.push_back(&output0_tensor);

  // register op
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_DepthwiseConv2D};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  kernel::LiteKernel *kernel = creator(inputs_tensor, outputs_tensor, (OpParameter *)conv_param, nullptr, desc);
  ASSERT_NE(kernel, nullptr);
  // op run
  kernel->Run();

  printf("==================output data=================\n");
  std::cout << std::endl;
  for (int i = 0; i < packed_output_size; i++) {
    std::cout << packed_output[i] << ", ";
  }
  std::cout << std::endl;

  // read output data, format NHWC
  size_t output_size;
  std::string output_path = "./test_data/convDw/convDwfp32_output.bin";
  auto correct_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(output_path.c_str(), &output_size));

  // compare data, adjust calib data: NHWC -> N C4 H W 4
  float *packed_correct_data = reinterpret_cast<float *>(malloc(packed_output_size * sizeof(float)));
  memset(packed_correct_data, 0, packed_output_size * sizeof(float));
  PackNHWCToNC4HW4Fp32(correct_data, packed_correct_data, conv_param->output_batch_,
                       conv_param->output_h_ * conv_param->output_w_, conv_param->output_channel_);
  // compare
  CompareOutputData(packed_output, packed_correct_data, packed_output_size, 0.00001);

  delete input_data;
  delete weight_data;
  free(bias_data);
  delete[] packed_output;
  delete correct_data;
  delete packed_correct_data;
  delete conv_param;
  MS_LOG(INFO) << "TestConvolutionDwFp32 passed";
}
}  // namespace mindspore
