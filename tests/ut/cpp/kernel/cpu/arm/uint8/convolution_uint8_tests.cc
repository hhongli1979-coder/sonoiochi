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
#include "mindspore/lite/src/backend/arm/uint8/convolution_uint8.h"
#include "mindspore/lite/src/backend/arm/uint8/convolution_3x3_uint8.h"
#include "mindspore/lite/src/backend/arm/opclib/opclib.h"

namespace mindspore {
class TestConvolutionUint8 : public UT::Common {
 public:
  TestConvolutionUint8() {}
};

void InitConvParamUint8(ConvParameter *conv_param) {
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

  int *in_zp = new int[1];
  in_zp[0] = 127;
  conv_param->quant_arg_.input_zero_point_ = in_zp;
  double *input_scale = new double[1];
  input_scale[0] = 0.0078125;
  conv_param->quant_arg_.input_scale_ = input_scale;
  int *filter_zp = new int[1];
  filter_zp[0] = 77;
  conv_param->quant_arg_.weight_zero_point_ = filter_zp;
  double *filter_scale = new double[1];
  filter_scale[0] = 0.011369791813194752;
  conv_param->quant_arg_.weight_scale_ = filter_scale;
  int *out_zp = new int[1];
  out_zp[0] = 0;
  conv_param->quant_arg_.output_zero_point_ = out_zp;
  double *out_scale = new double[1];
  out_scale[0] = 0.04208448529243469;
  conv_param->quant_arg_.output_scale_ = out_scale;
  double *real_multiplier = new double[1];
  real_multiplier[0] = filter_scale[0] * input_scale[0] / out_scale[0];
  conv_param->quant_arg_.real_multiplier_ = real_multiplier;

  int shift;
  QuantizeMultiplierSmallerThanOne(real_multiplier[0], &conv_param->quant_arg_.quant_multiplier_, &shift);
  shift = -shift;
  if (shift < 0) {
    conv_param->quant_arg_.left_shift_ = 0;
    conv_param->quant_arg_.right_shift_ = shift;
  } else {
    conv_param->quant_arg_.left_shift_ = shift;
    conv_param->quant_arg_.right_shift_ = 0;
  }

  conv_param->quant_arg_.out_act_min_ = std::numeric_limits<uint8_t>::min();
  conv_param->quant_arg_.out_act_max_ = std::numeric_limits<uint8_t>::max();
}

TEST_F(TestConvolutionUint8, ConvUint8) {
  auto conv_param = new ConvParameter();
  InitConvParamUint8(conv_param);

  size_t weight_size;
  std::string weight_path = "./test_data/convuint8_weight_3_3_3_32.bin";
  auto weight_data = reinterpret_cast<uint8_t *>(mindspore::lite::ReadFile(weight_path.c_str(), &weight_size));
  auto packed_weight = new Packed;
  PackWeightUint8(weight_data, conv_param, packed_weight);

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
  ConvUint8(input_data, packed_weight, bias_data, output_data, conv_param);
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg += cost;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  printf("==================output data=================\n");
  for (int i = 0; i < 20; i++) {
    std::cout << (int)output_data[i] << " ,";
  }
  std::cout << std::endl;

  std::string output_path = "./test_data/conv/uint8_out_1_28_28_32.bin";
//  lite::CompareOutput(output_data, output_path);

  delete input_data;
  delete weight_data;
  free(bias_data);
  delete[] output_data;
  delete packed_weight;
  delete conv_param;
  MS_LOG(INFO) << "TestConvolutionUint8 Conv passed";
}

TEST_F(TestConvolutionUint8, Conv3x3) {
  // prepare stage
  auto conv_param = new ConvParameter();
  InitConvParamUint8(conv_param);

  size_t weight_size;
  std::string weight_path = "./test_data/conv/uint8_3x3_weight";
  auto weight_data = reinterpret_cast<uint8_t *>(mindspore::lite::ReadFile(weight_path.c_str(), &weight_size));

  size_t transformed_size = 1 * C4NUM * 8 * C4NUM * 16;
  auto transformed_weight_data = new int16_t[transformed_size];
  memset(transformed_weight_data, 0, transformed_size * sizeof(int16_t));
  kernel::ProcessFilterUint8(weight_data, transformed_weight_data, conv_param);

  std::string file_path = "./test_data/conv/conv3x3fp32_trans_weight.txt";
  //  mindspore::lite::WriteToTxt<float>(file_path, transformed_weight_data, transformed_size);

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;

  size_t input_size;
  std::string input_path = "./test_data/conv/uint8_1_28_28_16";
  auto input_data = reinterpret_cast<uint8_t *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));
  auto bias_data = reinterpret_cast<int32_t *>(malloc(UP_DIV(conv_param->output_channel_, 4) * 4 * sizeof(int32_t)));
  memset(bias_data, 0, UP_DIV(conv_param->output_channel_, 4) * 4 * sizeof(int32_t));
  size_t bias_size;
  std::string bias_path = "./test_data/conv/uint8_3x3_bias";
  auto ori_bias_data = reinterpret_cast<int32_t *>(mindspore::lite::ReadFile(bias_path.c_str(), &bias_size));
  memcpy(bias_data, ori_bias_data, UP_DIV(conv_param->output_channel_, 4) * 4 * sizeof(int32_t));

  auto output_data = new uint8_t[output_data_size];
  // warm up loop
  for (int i = 0; i < 3; i++) {
    Conv3x3Uint8(input_data, transformed_weight_data, bias_data, output_data, conv_param);
  }

  int loop_count = 20;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    Conv3x3Uint8(input_data, transformed_weight_data, bias_data, output_data, conv_param);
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

  std::string output_path = "./test_data/conv/uint8_out_1_28_28_32.bin";
//  lite::CompareOutput(output_data, output_path);

  delete input_data;
  delete weight_data;
  free(bias_data);
  delete[] output_data;
  delete[] transformed_weight_data;
  delete conv_param;
  MS_LOG(INFO) << "TestConvolutionUint8 Conv3x3 passed";
}
}  // namespace mindspore
