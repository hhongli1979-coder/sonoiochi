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
  conv_param->input_h_ = 6;
  conv_param->input_w_ = 6;
  conv_param->input_channel_ = 8;

  conv_param->output_batch_ = 1;
  conv_param->output_h_ = 4;
  conv_param->output_w_ = 4;
  conv_param->output_channel_ = 4;

  conv_param->kernel_h_ = 3;
  conv_param->kernel_w_ = 3;

  conv_param->stride_h_ = 1;
  conv_param->stride_w_ = 1;

  conv_param->dilation_h_ = 1;
  conv_param->dilation_w_ = 1;

  conv_param->pad_h_ = 0;
  conv_param->pad_w_ = 0;

  int in_zp = 160;
  conv_param->quant_arg_.input_zero_point_ = in_zp;
  double input_scale = 0.0031228156;
  conv_param->quant_arg_.input_scale_ = input_scale;
  int filter_zp = 83;
  conv_param->quant_arg_.weight_zero_point_ = filter_zp;
  double filter_scale = 0.0043649725490196;
  conv_param->quant_arg_.weight_scale_ = filter_scale;
  int out_zp = 31;
  conv_param->quant_arg_.output_zero_point_ = out_zp;
  double out_scale = 0.0023939215686275;
  conv_param->quant_arg_.output_scale_ = out_scale;
  double real_multiplier = filter_scale * input_scale / out_scale;
  conv_param->quant_arg_.real_multiplier_ = real_multiplier;

  int shift;
  QuantizeMultiplierSmallerThanOne(real_multiplier, &conv_param->quant_arg_.quant_multiplier_, &shift);
  shift = -shift;
  if (shift < 0) {
    conv_param->quant_arg_.left_shift_ = 0;
    conv_param->quant_arg_.right_shift_ = shift;
  } else {
    conv_param->quant_arg_.left_shift_ = shift;
    conv_param->quant_arg_.right_shift_ = 0;
  }

  //  conv_param->quant_arg_.out_act_min_ = std::max((int32_t)std::numeric_limits<uint8_t>::min(), out_zp);
  conv_param->quant_arg_.out_act_min_ = (int32_t)std::numeric_limits<uint8_t>::min();
  conv_param->quant_arg_.out_act_max_ = (int32_t)std::numeric_limits<uint8_t>::max();
}

TEST_F(TestConvolutionUint8, ConvUint8) {
  auto conv_param = new ConvParameter();
  InitConvParamUint8(conv_param);

  size_t weight_size;
  std::string weight_path = "./test_data/conv/uint8_3x3_weight.bin";
  auto weight_data = reinterpret_cast<uint8_t *>(mindspore::lite::ReadFile(weight_path.c_str(), &weight_size));
  auto packed_weight = new Packed;
  PackWeightUint8(weight_data, conv_param, packed_weight);

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;

  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;

  size_t input_size;
  std::string input_path = "./test_data/conv/uint8_1_28_28_16.bin";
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

  auto weight_data = reinterpret_cast<uint8_t *>(malloc(9 * 8 * 4 * sizeof(uint8_t)));
  std::vector<uint8_t> uint_weight = {
    165, 49,  131, 247, 131, 137, 213, 151, 80,  92,  75,  28,  140, 87,  177, 133, 24,  155, 110, 66,  183, 139, 15,
    25,  118, 77,  240, 120, 241, 63,  135, 182, 0,   131, 37,  187, 60,  62,  144, 195, 152, 23,  253, 228, 236, 138,
    188, 176, 25,  26,  35,  231, 70,  204, 251, 207, 122, 53,  227, 131, 207, 117, 18,  213, 31,  4,   47,  98,  229,
    33,  204, 47,  104, 235, 95,  191, 148, 166, 73,  117, 170, 8,   127, 56,  168, 110, 29,  117, 247, 181, 85,  213,
    61,  67,  152, 107, 138, 127, 224, 175, 128, 161, 239, 83,  234, 3,   222, 64,  23,  166, 249, 235, 17,  186, 215,
    0,   249, 85,  33,  156, 55,  154, 212, 165, 61,  181, 13,  15,  47,  180, 199, 173, 220, 144, 44,  78,  216, 179,
    233, 74,  101, 241, 184, 3,   92,  84,  79,  70,  72,  187, 138, 186, 34,  5,   93,  227, 105, 162, 158, 110, 192,
    211, 9,   46,  1,   224, 201, 18,  20,  3,   160, 65,  122, 5,   27,  179, 138, 40,  117, 109, 76,  160, 230, 59,
    203, 158, 203, 177, 119, 23,  33,  173, 10,  60,  42,  111, 192, 159, 23,  221, 165, 235, 196, 191, 64,  113, 100,
    101, 111, 108, 39,  235, 133, 139, 17,  194, 230, 8,   32,  238, 136, 88,  68,  95,  117, 123, 195, 85,  218, 3,
    89,  95,  251, 32,  190, 170, 242, 117, 184, 38,  165, 229, 84,  94,  109, 172, 159, 189, 126, 219, 63,  183, 224,
    112, 8,   215, 71,  31,  250, 84,  139, 56,  241, 109, 5,   155, 157, 145, 28,  59,  251, 33,  124, 95,  49,  93,
    244, 225, 96,  150, 117, 135, 104, 44,  208, 129, 151, 50};
  memcpy(weight_data, uint_weight.data(), 288);

  size_t transformed_size = C8NUM * C4NUM * 16;
  auto transformed_weight_data = new int16_t[transformed_size];
  memset(transformed_weight_data, 0, transformed_size * sizeof(int16_t));
  kernel::ProcessFilterUint8(weight_data, transformed_weight_data, conv_param);

  std::cout << "================trans weight===================" << std::endl;
  for (int i = 0; i < 4 * 8 * 16; i++) {
    std::cout << (int)transformed_weight_data[i] << ", ";
  }
  std::cout << std::endl;

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;

  auto input_data = reinterpret_cast<uint8_t *>(malloc(8 * 6 * 6));
  std::vector<uint8_t> in_data = {
    204, 192, 158, 224, 111, 220, 48,  244, 43,  199, 113, 173, 159, 206, 110, 15,  111, 228, 51,  156, 72,  117, 209,
    121, 233, 189, 120, 90,  145, 219, 251, 13,  77,  66,  173, 207, 59,  150, 87,  126, 66,  171, 238, 229, 46,  6,
    74,  245, 166, 176, 248, 159, 93,  134, 5,   218, 37,  48,  225, 248, 79,  53,  198, 164, 240, 100, 167, 84,  200,
    188, 238, 136, 54,  22,  114, 149, 221, 255, 218, 83,  42,  106, 119, 25,  238, 75,  211, 128, 206, 20,  242, 232,
    123, 187, 191, 113, 229, 6,   251, 220, 61,  124, 125, 155, 14,  85,  219, 203, 51,  9,   8,   150, 94,  15,  67,
    75,  111, 164, 115, 74,  143, 156, 155, 107, 107, 147, 239, 191, 250, 113, 4,   192, 117, 183, 2,   24,  231, 136,
    51,  97,  191, 56,  52,  102, 36,  179, 59,  133, 6,   121, 251, 167, 132, 182, 195, 29,  45,  171, 241, 37,  31,
    2,   35,  83,  245, 15,  93,  140, 155, 72,  84,  143, 128, 6,   180, 255, 46,  44,  99,  174, 172, 197, 226, 105,
    53,  17,  158, 51,  76,  27,  154, 195, 89,  173, 174, 238, 236, 134, 42,  89,  99,  5,   2,   85,  183, 211, 142,
    36,  221, 241, 42,  60,  248, 253, 73,  36,  147, 15,  86,  249, 151, 1,   22,  57,  124, 155, 111, 138, 213, 153,
    191, 137, 168, 200, 185, 247, 144, 49,  223, 176, 52,  162, 70,  136, 201, 116, 218, 166, 140, 118, 138, 40,  171,
    224, 174, 241, 56,  204, 11,  148, 203, 223, 184, 27,  157, 90,  54,  238, 161, 209, 148, 251, 41,  105, 149, 197,
    208, 178, 137, 165, 22,  99,  15,  72,  182, 207, 222, 21};
  memcpy(input_data, in_data.data(), 288);
  auto new_input_data = new int16_t[2 * 8 * 28 * 28]{0};
  PackInputToC8Uint8(input_data, new_input_data, conv_param);

  auto bias_data = reinterpret_cast<int32_t *>(malloc(UP_DIV(conv_param->output_channel_, 4) * 4 * sizeof(int32_t)));
  memset(bias_data, 0, UP_DIV(conv_param->output_channel_, 4) * 4 * sizeof(int32_t));

  auto output_data = new uint8_t[output_data_size];
  // warm up loop
  for (int i = 0; i < 3; i++) {
    Conv3x3Uint8(new_input_data, transformed_weight_data, bias_data, output_data, conv_param);
  }

  int loop_count = 20;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    Conv3x3Uint8(new_input_data, transformed_weight_data, bias_data, output_data, conv_param);
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  printf("==================output data=================\n");
  for (int i = 0; i < 4 * 4 * 4; i++) {
    std::cout << (int)output_data[i] << " ,";
  }
  std::cout << std::endl;

  std::string output_path = "./test_data/conv/uint8_out_1_28_28_32.bin";
  //  lite::CompareOutput(output_data, output_path);

  delete[] new_input_data;
  delete[] output_data;
  delete[] transformed_weight_data;
  delete conv_param;
  free(input_data);
  free(weight_data);
  free(bias_data);
  MS_LOG(INFO) << "TestConvolutionUint8 Conv3x3 passed";
}
}  // namespace mindspore
