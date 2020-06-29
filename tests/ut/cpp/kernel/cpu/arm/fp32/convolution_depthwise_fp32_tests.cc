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
#include "tools/lite/common/file_utils.h"
#include "kernel/cpu/arm/common/convolution_common.h"
#include "kernel/cpu/arm/opclib/opclib.h"

namespace mindspore {
class TestConvolutionDwFp32 : public UT::Common {
 public:
  TestConvolutionDwFp32(){};
};

void InitConvDwParam(mindspore::kernel::ConvParameter *conv_param) {
  conv_param->input_batch_ = 1;
  conv_param->input_h_ = 24;
  conv_param->input_w_ = 24;
  conv_param->input_channel_ = 3;

  conv_param->output_batch_ = 1;
  conv_param->output_h_ = 24;
  conv_param->output_w_ = 24;
  conv_param->output_channel_ = 3;

  conv_param->kernel_h_ = 3;
  conv_param->kernel_w_ = 3;

  conv_param->stride_h_ = 1;
  conv_param->stride_w_ = 1;

  conv_param->dilation_h_ = 1;
  conv_param->dilation_w_ = 1;

  conv_param->pad_h_ = 1;
  conv_param->pad_w_ = 1;
}

TEST_F(TestConvolutionDwFp32, ConvFp32) {
  // prepare stage
  auto conv_param = new mindspore::kernel::ConvParameter();
  InitConvDwParam(conv_param);

  size_t weight_size;
  std::string weight_path = "./test_data/convDw/convDwfp32_weight_3_3_3_1.bin";
  auto weight_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(weight_path.c_str(), &weight_size));

  size_t input_size;
  std::string input_path = "./test_data/convDw/convDwfp32_input_1_24_24_3.bin";
  auto input_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));

  auto bias_data = reinterpret_cast<float *>(malloc(conv_param->output_channel_ * sizeof(float)));
  memset(bias_data, 0, conv_param->output_channel_ * sizeof(float));

  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;
  auto output_data = new float[output_data_size];
  memset(output_data, 0, output_data_size * sizeof(float));

  DwConv(input_data, weight_data, bias_data, output_data, conv_param);

  printf("==================output data=================\n");
  for (int i = 0; i < 20; i++) {
    std::cout << output_data[i] << " ,";
  }
  std::cout << std::endl;

  std::string output_path = "./test_data/convDw/convDwfp32_out_1_24_24_3.bin";
  lite::CompareOutput(output_data, output_path);

  delete input_data;
  delete weight_data;
  free(bias_data);
  delete[] output_data;
  delete conv_param;
  MS_LOG(INFO) << "TestConvolutionDwFp32 passed";
}
}  // namespace mindspore
