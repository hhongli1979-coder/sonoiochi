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
#include "tools/lite/lite_common/utils.h"
#include "tools/lite/lite_common/file_utils.h"
#include "kernel/cpu/arm/uint8/convolution_uint8.h"
#include "kernel/cpu/arm/optimized/optimized_op.h"
#include "kernel/cpu/arm/quantization/quantize.h"
#include "kernel/cpu/arm/common/pack.h"
#include "kernel/cpu/arm/common/convolution_common.h"

namespace mindspore {
class TestConvolutionUint8 : public UT::Common {
 public:
  TestConvolutionUint8() {}
};

void InitConvParamUint8(mindspore::kernel::ConvParameter *conv_param) {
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

  conv_param->quant_arg_ = new kernel::QuantArg;
  int *in_zp = new int[1];
  in_zp[0] = 2;
  conv_param->quant_arg_->input_zero_point_ = in_zp;
  double *input_scale = new double[1];
  input_scale[0] = 0.452523673;
  conv_param->quant_arg_->input_scale_ = input_scale;
  int *filter_zp = new int[1];
  filter_zp[0] = 3;
  conv_param->quant_arg_->weight_zero_point_ = filter_zp;
  double *filter_scale = new double[1];
  filter_scale[0] = 0.85734625965;
  conv_param->quant_arg_->weight_scale_ = filter_scale;
  int *out_zp = new int[1];
  out_zp[0] = 45;
  conv_param->quant_arg_->output_zero_point_ = out_zp;
  double *out_scale = new double[1];
  out_scale[0] = 0.64375824;
  conv_param->quant_arg_->output_scale_ = out_scale;
  double *real_multiplier = new double[1];
  real_multiplier[0] = filter_scale[0] * input_scale[0] / out_scale[0];
  conv_param->quant_arg_->real_multiplier_ = real_multiplier;

  int shift;
  kernel::QuantizeMultiplierSmallerThanOne(real_multiplier[0], &conv_param->quant_arg_->quant_multiplier_, &shift);
  shift = -shift;
  if (shift < 0) {
    conv_param->quant_arg_->left_shift_ = 0;
    conv_param->quant_arg_->right_shift_ = shift;
  } else {
    conv_param->quant_arg_->left_shift_ = shift;
    conv_param->quant_arg_->right_shift_ = 0;
  }

  conv_param->quant_arg_->out_act_min_ = std::numeric_limits<uint8_t>::min();
  conv_param->quant_arg_->out_act_max_ = std::numeric_limits<uint8_t>::max();
}

void CompareOutput(uint8_t *output_data) {
  size_t output_size;
  std::string output_path = "./test_data/convuint8_out_1_28_28_32.bin";
  auto ground_truth = reinterpret_cast<uint8_t *>(mindspore::lite::ReadFile(output_path.c_str(), &output_size));
  size_t output_num = output_size / sizeof(uint8_t);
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

TEST_F(TestConvolutionUint8, ConvUint8) {
  auto conv_param = new mindspore::kernel::ConvParameter();
  InitConvParamUint8(conv_param);

  size_t weight_size;
  std::string weight_path = "./test_data/convuint8_weight_3_3_3_32.bin";
  auto weight_data = reinterpret_cast<uint8_t *>(mindspore::lite::ReadFile(weight_path.c_str(), &weight_size));
  auto packed_weight = new mindspore::kernel::Packed;
  PackWeight(weight_data, conv_param, packed_weight);

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;

  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;

  size_t input_size;
  std::string input_path = "./test_data/convuint8_input_1_28_28_3.bin";
  auto input_data = reinterpret_cast<uint8_t *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));
  auto bias_data = reinterpret_cast<int32_t *>(malloc(conv_param->output_channel_ * sizeof(int32_t)));
  memset(bias_data, 0, conv_param->output_channel_ * sizeof(int32_t));

  auto time_start = mindspore::lite::GetTimeUs();
  auto output_data = new uint8_t[output_data_size];
  Conv(input_data, packed_weight, bias_data, output_data, conv_param);
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg += cost;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  printf("==================output data=================\n");
  for (int i = 0; i < 20; i++) {
    std::cout << (int)output_data[i] << " ,";
  }
  std::cout << std::endl;

  CompareOutput(output_data);

  delete input_data;
  delete weight_data;
  free(bias_data);
  delete[] output_data;
  delete packed_weight;
  delete conv_param;
  MS_LOG(INFO) << "TestConvolutionUint8 Conv passed";
}

TEST_F(TestConvolutionUint8, Conv3x3) {
  auto input_data = new uint8_t[64];
  auto packed_weight = new mindspore::kernel::Packed;
  auto bias_data = new uint8_t[64];
  auto output_data = new uint8_t[64];
  auto conv_param = new mindspore::kernel::ConvParameter();
  // Conv(input_data, packed_weight, bias_data, output_data, conv_param);
  delete[] input_data;
  delete packed_weight;
  delete[] bias_data;
  delete[] output_data;
  delete conv_param;
  MS_LOG(INFO) << "TestConvolutionUint8 Conv3x3 passed";
}
}  // namespace mindspore
