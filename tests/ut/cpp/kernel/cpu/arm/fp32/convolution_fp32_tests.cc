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
#include "tools/lite/common/utils.h"
#include "tools/lite/common/file_utils.h"
#include "kernel/cpu/arm/fp32/convolution.h"
#include "kernel/cpu/arm/optimized/optimized_op.h"
#include "kernel/cpu/arm/common/pack.h"
#include "kernel/cpu/arm/common/convolution_common.h"

namespace mindspore {
class TestConvolutionFp32 : public UT::Common {
 public:
  TestConvolutionFp32(){};
};

void InitConvParam(mindspore::kernel::ConvParameter *conv_param) {
  conv_param->input_batch_ = 1;
  conv_param->input_h_ = 28;
  conv_param->input_w_ = 28;
  conv_param->input_channel_ = 3;

  conv_param->output_batch_ = 1;
  conv_param->output_h_ = 28;
  conv_param->output_w_ = 28;
  conv_param->output_channel_ = 32;

  conv_param->kernel_h_ = 3;
  conv_param->kernel_w_ = 3;

  conv_param->stride_h_ = 1;
  conv_param->stride_w_ = 1;

  conv_param->dilation_h_ = 1;
  conv_param->dilation_w_ = 1;

  conv_param->pad_h_ = 1;
  conv_param->pad_w_ = 1;
}

void CompareOutput(float *output_data) {
  size_t output_size;
  std::string output_path = "./test_data/convfp32_out_1_28_28_32.bin";
  auto ground_truth = reinterpret_cast<float *>(mindspore::lite::ReadFile(output_path.c_str(), &output_size));
  size_t output_num = output_size / sizeof(float);
  printf("output num : %zu\n", output_num);

  float error = 0;
  for (size_t i = 0; i < output_num; i++) {
    float abs = fabs(output_data[i] - ground_truth[i]);
    if (abs > 0.00001) {
      error += abs;
    }
  }
  error /= output_num;
  if (error < 0.0001) {
    printf("output is equal to ground truth !\n");
  } else {
    printf("has accuracy error!\n");
    printf("%f\n", error);
  }
}

TEST_F(TestConvolutionFp32, ConvFp32) {
  // prepare stage
  auto conv_param = new mindspore::kernel::ConvParameter();
  InitConvParam(conv_param);

  size_t weight_size;
  std::string weight_path = "./test_data/convfp32_weight_3_3_3_32.bin";
  auto weight_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(weight_path.c_str(), &weight_size));
  auto packed_weight = new mindspore::kernel::Packed;
  PackWeight(weight_data, conv_param, packed_weight);

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;

  size_t input_size;
  std::string input_path = "./test_data/convfp32_input_1_28_28_3.bin";
  auto input_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));
  auto bias_data = reinterpret_cast<float *>(malloc(conv_param->output_channel_ * sizeof(float)));
  memset(bias_data, 0, conv_param->output_channel_ * sizeof(float));

  auto output_data = new float[output_data_size];
  // warm up loop
  for (int i = 0; i < 3; i++) {
    Conv(input_data, packed_weight, bias_data, output_data, conv_param);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    Conv(input_data, packed_weight, bias_data, output_data, conv_param);
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  printf("==================output data=================\n");
  for (int i = 0; i < 20; i++) {
    std::cout << output_data[i] << " ,";
  }
  std::cout << std::endl;

  CompareOutput(output_data);

  delete input_data;
  delete weight_data;
  free(bias_data);
  delete[] output_data;
  delete packed_weight;
  delete conv_param;
  MS_LOG(INFO) << "TestConvolutionFp32 passed";
}

TEST_F(TestConvolutionFp32, Conv3x3Fp32) {
  auto *input_data = new float[64];
  auto *packed_weight = new mindspore::kernel::Packed;
  auto *bias_data = new float[64];
  auto *output_data = new float[64];
  auto *conv_param = new mindspore::kernel::ConvParameter;
  Conv(input_data, packed_weight, bias_data, output_data, conv_param);
  delete[] input_data;
  delete packed_weight;
  delete[] bias_data;
  delete[] output_data;
  delete conv_param;
  MS_LOG(INFO) << "TestConvolutionFp32 Conv3x3 passed";
}

TEST_F(TestConvolutionFp32, ConvWinogradFp32) {
  auto *input_data = new float[64];
  auto *packed_weight = new mindspore::kernel::Packed;
  auto *bias_data = new float[64];
  auto *output_data = new float[64];
  auto *conv_param = new mindspore::kernel::ConvParameter();
  Conv(input_data, packed_weight, bias_data, output_data, conv_param);
  delete[] input_data;
  delete packed_weight;
  delete[] bias_data;
  delete[] output_data;
  delete conv_param;
  MS_LOG(INFO) << "TestConvolutionFp32 Winograd passed";
}
}  // namespace mindspore
