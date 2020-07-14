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
#include "mindspore/lite/src/backend/arm/opclib/opclib.h"

namespace mindspore {
class TestConvolutionDwFp32 : public UT::Common {
 public:
  TestConvolutionDwFp32(){};
};

void InitConvDwSParam(ConvParameter *conv_param) {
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
  InitConvDwSParam(conv_param);

  size_t input_size;
  std::string input_path = "./test_data/convDw/convDwfp32_input.bin";
  auto input_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));

  // pack input
  int IC4 = UP_DIV(conv_param->input_channel_, C4NUM);
  int pack_input_size = C4NUM * IC4 * conv_param->input_h_ * conv_param->input_w_;
  float *packed_input = reinterpret_cast<float *>(malloc(pack_input_size * sizeof(float)));
  memset(packed_input, 0, pack_input_size * sizeof(float));
  PackNHWCToNC4HW4Fp32(input_data, packed_input, conv_param->input_batch_, conv_param->input_h_ * conv_param->input_w_,
                       conv_param->input_channel_);

  size_t weight_size;
  std::string weight_path = "./test_data/convDw/convDwfp32_weight.bin";
  auto weight_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(weight_path.c_str(), &weight_size));

  // pack weight
  int OC4 = UP_DIV(conv_param->output_channel_, C4NUM);
  int pack_weight_size = C4NUM * OC4 * conv_param->kernel_h_ * conv_param->kernel_w_;
  float *packed_weight = reinterpret_cast<float *>(malloc(pack_weight_size * sizeof(float)));
  memset(packed_weight, 0, pack_weight_size * sizeof(float));
  PackNCHWToNC4HW4Fp32(weight_data, packed_weight, 1, conv_param->kernel_h_ * conv_param->kernel_w_,
                       conv_param->output_channel_);

  auto bias_data = reinterpret_cast<float *>(malloc(conv_param->output_channel_ * sizeof(float)));
  memset(bias_data, 0, conv_param->output_channel_ * sizeof(float));

  size_t packed_output_size = conv_param->output_batch_ * C4NUM * UP_DIV(conv_param->output_channel_, C4NUM) *
                              conv_param->output_h_ * conv_param->output_w_;
  auto packed_output = new float[packed_output_size];
  memset(packed_output, 0, packed_output_size * sizeof(float));

  DwConvC4(packed_input, packed_weight, bias_data, packed_output, conv_param);

  printf("==================output data=================\n");
  std::cout << std::endl;
  for (int i = 0; i < packed_output_size; i++) {
    std::cout << packed_output[i] << ", ";
  }
  std::cout << std::endl;

  size_t output_size;
  std::string output_path = "./test_data/convDw/convDwfp32_output.bin";
  auto correct_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(output_path.c_str(), &output_size));

  // pack correct data
  float *packed_correct_data = reinterpret_cast<float *>(malloc(packed_output_size * sizeof(float)));
  memset(packed_correct_data, 0, packed_output_size * sizeof(float));
  PackNHWCToNC4HW4Fp32(correct_data, packed_correct_data, conv_param->output_batch_,
                       conv_param->output_h_ * conv_param->output_w_, conv_param->output_channel_);
  // compare
  CompareOutputData(packed_output, packed_correct_data, packed_output_size, 0.00001);

  delete input_data;
  delete packed_input;
  delete weight_data;
  delete packed_weight;
  free(bias_data);
  delete[] packed_output;
  delete correct_data;
  delete packed_correct_data;
  delete conv_param;
  MS_LOG(INFO) << "TestConvolutionDwFp32 passed";
}
}  // namespace mindspore
