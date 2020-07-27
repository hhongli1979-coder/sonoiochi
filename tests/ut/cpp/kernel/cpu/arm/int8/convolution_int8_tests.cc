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
#include "src/common/file_utils.h"
#include "src/common/utils.h"
#include "mindspore/lite/src/runtime/kernel/arm/int8/convolution_int8.h"
#include "mindspore/lite/src/runtime/kernel/arm/int8/convolution_3x3_int8.h"
#include "mindspore/lite/src/runtime/kernel/arm/opclib/int8/conv_int8.h"

namespace mindspore {
class TestConvolutionInt8 : public UT::Common {
 public:
  TestConvolutionInt8() {}
};

namespace {
void CompareOutput(uint8_t *output_data, std::string file_path) {
  size_t output_size;
  auto ground_truth = reinterpret_cast<uint8_t *>(mindspore::lite::ReadFile(file_path.c_str(), &output_size));
  size_t output_num = output_size;
  printf("output num : %zu\n", output_num);
  float error = 0;
  for (size_t i = 0; i < output_num; i++) {
    float abs = fabs(output_data[i] - ground_truth[i]);
    if (abs > 0.00001) {
      error += abs;
    }
  }
  error /= output_num;
  if (error > 0.0001) {
    printf("has accuracy error!\n");
    printf("%f\n", error);
  }
}
}  // namespace

void InitQuantParam(ConvParameter *conv_param) {
  ConvQuantArg conv_quant_arg{};
  QuantArg **quant_args = (QuantArg **)malloc(3 * sizeof(QuantArg *));
  quant_args[0] = (QuantArg *)malloc(1 * sizeof(QuantArg));
  quant_args[1] = (QuantArg *)malloc(1 * sizeof(QuantArg));
  quant_args[2] = (QuantArg *)malloc(1 * sizeof(QuantArg));
  auto *real_multiplier1 = (double *)malloc(sizeof(double));
  auto *left_shift = (int32_t *)malloc(sizeof(int32_t));
  auto *right_shift = (int32_t *)malloc(sizeof(int32_t));
  auto *quant_multiplier = (int32_t *)malloc(sizeof(int32_t));
  auto *out_act_min = (int32_t *)malloc(sizeof(int32_t));
  auto *out_act_max = (int32_t *)malloc(sizeof(int32_t));

  conv_quant_arg.quant_args_ = quant_args;
  conv_quant_arg.real_multiplier_ = real_multiplier1;
  conv_quant_arg.left_shift_ = left_shift;
  conv_quant_arg.right_shift_ = right_shift;
  conv_quant_arg.quant_multiplier_ = quant_multiplier;
  conv_quant_arg.out_act_min_ = out_act_min;
  conv_quant_arg.out_act_max_ = out_act_max;

  conv_param->conv_quant_arg_ = conv_quant_arg;
  int in_zp = 0;
  conv_param->conv_quant_arg_.quant_args_[0][0].zp_ = in_zp;
  double input_scale = 0.0031228156;
  conv_param->conv_quant_arg_.quant_args_[0][0].scale_ = input_scale;
  int filter_zp = 83;
  conv_param->conv_quant_arg_.quant_args_[1][0].zp_ = filter_zp;
  double filter_scale = 0.0043649725490196;
  conv_param->conv_quant_arg_.quant_args_[1][0].scale_ = filter_scale;
  int out_zp = 31;
  conv_param->conv_quant_arg_.quant_args_[2][0].zp_ = out_zp;
  double out_scale = 0.0023939215686275;
  conv_param->conv_quant_arg_.quant_args_[2][0].scale_ = out_scale;
  double real_multiplier = filter_scale * input_scale / out_scale;
  conv_param->conv_quant_arg_.real_multiplier_[0] = real_multiplier;

  int shift;
  QuantizeMultiplierSmallerThanOne(real_multiplier, &conv_param->conv_quant_arg_.quant_multiplier_[0], &shift);
  shift = -shift;
  if (shift < 0) {
    conv_param->conv_quant_arg_.left_shift_[0] = 0;
    conv_param->conv_quant_arg_.right_shift_[0] = shift;
  } else {
    conv_param->conv_quant_arg_.left_shift_[0] = shift;
    conv_param->conv_quant_arg_.right_shift_[0] = 0;
  }

  //  conv_param->quant_arg_.out_act_min_ = std::max((int32_t)std::numeric_limits<uint8_t>::min(), out_zp);
  conv_param->conv_quant_arg_.out_act_min_[0] = (int32_t)std::numeric_limits<uint8_t>::min();
  conv_param->conv_quant_arg_.out_act_max_[0] = (int32_t)std::numeric_limits<uint8_t>::max();
}

void FreeQuantArgs(ConvParameter *conv_param) {
  auto conv_quant_arg = conv_param->conv_quant_arg_;
  auto quant_args = conv_quant_arg.quant_args_;
  for (int i = 0; i < 3; i++) {
    free(*(quant_args + i));
  }
  free(conv_quant_arg.quant_multiplier_);
  free(conv_quant_arg.real_multiplier_);
  free(conv_quant_arg.left_shift_);
  free(conv_quant_arg.right_shift_);
}

void InitConvParamInt8(ConvParameter *conv_param) {
  conv_param->input_batch_ = 1;
  conv_param->input_h_ = 4;
  conv_param->input_w_ = 4;
  conv_param->input_channel_ = 1;

  conv_param->output_batch_ = 1;
  conv_param->output_h_ = 3;
  conv_param->output_w_ = 3;
  conv_param->output_channel_ = 1;

  conv_param->kernel_h_ = 2;
  conv_param->kernel_w_ = 2;

  conv_param->stride_h_ = 1;
  conv_param->stride_w_ = 1;

  conv_param->dilation_h_ = 1;
  conv_param->dilation_w_ = 1;

  conv_param->pad_h_ = 0;
  conv_param->pad_w_ = 0;
  conv_param->thread_num_ = 1;

  InitQuantParam(conv_param);
}

void InitConvParamInt83x3(ConvParameter *conv_param) {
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
  conv_param->thread_num_ = 1;

  InitQuantParam(conv_param);
}

static inline uint32_t fp32_to_bits(float f) {
  union {
    float as_value;
    uint32_t as_bits;
  } fp32 = {f};
  return fp32.as_bits;
}

void InitConvParamInt83x3Test2(ConvParameter *conv_param) {
  conv_param->input_batch_ = 1;
  conv_param->input_h_ = 32;
  conv_param->input_w_ = 512;
  conv_param->input_channel_ = 1;

  conv_param->output_batch_ = 1;
  conv_param->output_h_ = 32;
  conv_param->output_w_ = 512;
  conv_param->output_channel_ = 32;

  conv_param->kernel_h_ = 3;
  conv_param->kernel_w_ = 3;

  conv_param->stride_h_ = 1;
  conv_param->stride_w_ = 1;

  conv_param->dilation_h_ = 1;
  conv_param->dilation_w_ = 1;

  conv_param->pad_h_ = 1;
  conv_param->pad_w_ = 1;
  conv_param->thread_num_ = 1;

  int in_zp = 171;
  conv_param->conv_quant_arg_.quant_args_[0][0].zp_ = in_zp;
  double input_scale = 0.003921568859368563;
  conv_param->conv_quant_arg_.quant_args_[0][0].scale_ = input_scale;
  int filter_zp = 130;
  conv_param->conv_quant_arg_.quant_args_[1][0].zp_ = filter_zp;
  double filter_scale = 0.029269589111208916;
  conv_param->conv_quant_arg_.quant_args_[1][0].scale_ = filter_scale;
  int out_zp = 0;
  conv_param->conv_quant_arg_.quant_args_[2][0].zp_ = out_zp;
  double out_scale = 0.01914895325899124;
  conv_param->conv_quant_arg_.quant_args_[2][0].scale_ = out_scale;
  double real_multiplier = filter_scale * input_scale / out_scale;
  conv_param->conv_quant_arg_.real_multiplier_[0] = real_multiplier;

  int shift;
  const uint32_t scale_bits = fp32_to_bits(real_multiplier);

  const int32_t multiplier = (int32_t)(((scale_bits & UINT32_C(0x007FFFFF)) | UINT32_C(0x00800000)) << 7);
  MS_ASSERT(multiplier >= INT32_C(0x40000000));
  MS_ASSERT(multiplier <= INT32_C(0x7FFFFF80));
  shift = 127 + 31 - 32 - (fp32_to_bits(real_multiplier) >> 23);
  MS_ASSERT(shift >= 0);
  MS_ASSERT(shift < 32);
  conv_param->conv_quant_arg_.quant_multiplier_[0] = multiplier;
  shift = -shift;
  if (shift < 0) {
    conv_param->conv_quant_arg_.left_shift_[0] = 0;
    conv_param->conv_quant_arg_.right_shift_[0] = shift;
  } else {
    conv_param->conv_quant_arg_.left_shift_[0] = shift;
    conv_param->conv_quant_arg_.right_shift_[0] = 0;
  }

  conv_param->conv_quant_arg_.out_act_min_[0] = (int32_t)std::numeric_limits<uint8_t>::min();
  conv_param->conv_quant_arg_.out_act_max_[0] = (int32_t)std::numeric_limits<uint8_t>::max();
}

TEST_F(TestConvolutionInt8, ConvTest1) {
  auto conv_param = new ConvParameter();
  InitConvParamInt8(conv_param);

  int k_h = conv_param->kernel_h_;
  int k_w = conv_param->kernel_w_;
  int in_channel = conv_param->input_channel_;
  int out_channel = conv_param->output_channel_;
  int32_t filter_zp = conv_param->conv_quant_arg_.quant_args_[1][0].zp_ - 128;
  int32_t input_zp = conv_param->conv_quant_arg_.quant_args_[0][0].zp_ - 128;
  conv_param->conv_quant_arg_.quant_args_[1][0].zp_ = filter_zp;
  conv_param->conv_quant_arg_.quant_args_[0][0].zp_ = input_zp;
  int ic4 = UP_DIV(in_channel, C4NUM);
  int oc4 = UP_DIV(out_channel, C4NUM);
  int kernel_plane = k_h * k_w;
  int plane_c4 = UP_DIV(kernel_plane, C4NUM);

  // init weight
  auto weight_data = reinterpret_cast<uint8_t *>(malloc(4));
  std::vector<uint8_t> uint_weight = {0, 255, 88, 102};
  memcpy(weight_data, uint_weight.data(), 4);
  int32_t weight_sum[out_channel];
  for (int i = 0; i < out_channel; i++) weight_sum[i] = 0;
  auto packed_weight = reinterpret_cast<int8_t *>(malloc(plane_c4 * C4NUM * ic4 * C4NUM * oc4 * C4NUM));
  memset(packed_weight, 0, plane_c4 * C4NUM * ic4 * C4NUM * oc4 * C4NUM);
  PackWeightInt8(weight_data, conv_param, packed_weight, weight_sum);

  // init bias
  auto bias_data = reinterpret_cast<int32_t *>(malloc(UP_DIV(conv_param->output_channel_, 4) * 4 * sizeof(int32_t)));
  memset(bias_data, 0, UP_DIV(conv_param->output_channel_, 4) * 4 * sizeof(int32_t));
  int c4_kernel_plane_size = k_h * k_w * ic4 * C4NUM;
  for (int i = 0; i < out_channel; i++) {
    bias_data[i] += filter_zp * input_zp * c4_kernel_plane_size - weight_sum[i] * input_zp;
  }

  // init tmp buffer
  int thread_count = 1;
  int tile_n = 4;
  int output_count = conv_param->output_h_ * conv_param->output_w_;
  int output_tile_count = UP_DIV(output_count, tile_n);
  int unit_size = plane_c4 * C4NUM * ic4 * C4NUM;
  int packed_input_size = output_tile_count * tile_n * unit_size;

  auto packed_input = reinterpret_cast<int8_t *>(malloc(conv_param->input_batch_ * packed_input_size));
  memset(packed_input, 0, conv_param->input_batch_ * packed_input_size);
  auto input_sum = reinterpret_cast<int32_t *>(malloc(tile_n * thread_count * sizeof(int32_t)));
  memset(input_sum, 0, tile_n * thread_count * sizeof(int32_t));
  size_t tmp_dst_size = thread_count * tile_n * conv_param->output_channel_ * sizeof(int32_t);
  auto tmp_dst = reinterpret_cast<int32_t *>(malloc(tmp_dst_size));
  memset(tmp_dst, 0, tmp_dst_size);

  auto tmp_out = reinterpret_cast<uint8_t *>(malloc(thread_count * tile_n * conv_param->output_channel_));

  // input
  auto input_data = reinterpret_cast<uint8_t *>(malloc(16 * 4));
  std::vector<uint8_t> in_data = {78, 0, 0,   0, 146, 0, 0,   0, 142, 0, 0,   0, 169, 0, 0,   0, 215, 0, 0,  0, 214, 0,
                                  0,  0, 100, 0, 0,   0, 225, 0, 0,   0, 186, 0, 0,   0, 255, 0, 0,   0, 82, 0, 0,   0,
                                  50, 0, 0,   0, 48,  0, 0,   0, 125, 0, 0,   0, 255, 0, 0,   0, 232, 0, 0,  0};
  memcpy(input_data, in_data.data(), 16 * 4);

  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;
  auto output_data = new uint8_t[output_data_size];

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  auto time_start = mindspore::lite::GetTimeUs();
  ConvInt8(input_data, packed_input, packed_weight, bias_data, tmp_dst, tmp_out, output_data, input_sum, 0, conv_param);
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg += cost;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  int bias = 0;
  std::vector<uint8_t> ground_truth = {167, 119, 157, 173, 45, 212, 209, 23, 74};
  std::cout << "==================output data=================" << std::endl;
  for (int i = 0; i < output_data_size; i++) {
    std::cout << (int)output_data[i] << " ,";
    bias += output_data[i] - ground_truth[i];
  }
  std::cout << std::endl;

  if (bias != 0) {
    std::cout << "result is not correct !!" << std::endl;
  } else {
    std::cout << "TestConvolutionInt8 Conv passed !!" << std::endl;
  }

  FreeQuantArgs(conv_param);
  free(packed_input);
  free(tmp_dst);
  free(tmp_out);
  free(input_sum);
  free(packed_weight);
  free(bias_data);
  delete conv_param;
  delete input_data;
  delete weight_data;
  delete[] output_data;
  MS_LOG(INFO) << "TestConvolutionInt8 Conv Test1 passed";
}

TEST_F(TestConvolutionInt8, ConvOptTest1) {
  auto conv_param = new ConvParameter();
  InitConvParamInt8(conv_param);

  int k_h = conv_param->kernel_h_;
  int k_w = conv_param->kernel_w_;
  int in_channel = conv_param->input_channel_;
  int out_channel = conv_param->output_channel_;
  int32_t filter_zp = conv_param->conv_quant_arg_.quant_args_[1][0].zp_ - 128;
  int32_t input_zp = conv_param->conv_quant_arg_.quant_args_[0][0].zp_ - 128;
  conv_param->conv_quant_arg_.quant_args_[1][0].zp_ = filter_zp;
  conv_param->conv_quant_arg_.quant_args_[0][0].zp_ = input_zp;
  int ic4 = UP_DIV(in_channel, C4NUM);
  int oc4 = UP_DIV(out_channel, C4NUM);

  // init weight
  auto weight_data = reinterpret_cast<uint8_t *>(malloc(4));
  std::vector<uint8_t> uint_weight = {0, 255, 88, 102};
  memcpy(weight_data, uint_weight.data(), 4);
  int32_t weight_sum[out_channel];
  for (int i = 0; i < out_channel; i++) weight_sum[i] = filter_zp * ic4 * C4NUM * k_h * k_w;
  auto packed_weight = reinterpret_cast<int8_t *>(malloc(k_h * k_w * ic4 * C4NUM * oc4 * C4NUM));
  memset(packed_weight, (int8_t)filter_zp, k_h * k_w * ic4 * C4NUM * oc4 * C4NUM);
  PackWeightInt8Opt(weight_data, conv_param, packed_weight, weight_sum);

  // init bias
  auto bias_data = reinterpret_cast<int32_t *>(malloc(UP_DIV(conv_param->output_channel_, 4) * 4 * sizeof(int32_t)));
  memset(bias_data, 0, UP_DIV(conv_param->output_channel_, 4) * 4 * sizeof(int32_t));
  int c4_kernel_plane_size = k_h * k_w * ic4 * C4NUM;
  for (int i = 0; i < out_channel; i++) {
    bias_data[i] += filter_zp * input_zp * c4_kernel_plane_size - weight_sum[i] * input_zp;
  }

  // init tmp buffer
  int thread_count = 1;
  int tile_n = 24;
  int output_count = conv_param->output_h_ * conv_param->output_w_;
  int output_tile_count = UP_DIV(output_count, tile_n);
  int kernel_plane = conv_param->kernel_h_ * conv_param->kernel_w_;
  int unit_size = kernel_plane * ic4 * C4NUM;
  int packed_input_size = output_tile_count * tile_n * unit_size;

  auto packed_input = reinterpret_cast<int8_t *>(malloc(conv_param->input_batch_ * packed_input_size));
  memset(packed_input, 0, conv_param->input_batch_ * packed_input_size);
  auto input_sum = reinterpret_cast<int32_t *>(malloc(tile_n * thread_count * sizeof(int32_t)));
  memset(input_sum, 0, tile_n * thread_count * sizeof(int32_t));
  size_t tmp_dst_size = thread_count * tile_n * conv_param->output_channel_ * sizeof(int32_t);
  auto tmp_dst = reinterpret_cast<int32_t *>(malloc(tmp_dst_size));
  memset(tmp_dst, 0, tmp_dst_size);

  auto tmp_out = reinterpret_cast<uint8_t *>(malloc(thread_count * tile_n * conv_param->output_channel_));

  // input
  auto input_data = reinterpret_cast<uint8_t *>(malloc(16 * 4));
  std::vector<uint8_t> in_data = {78, 0, 0,   0, 146, 0, 0,   0, 142, 0, 0,   0, 169, 0, 0,   0, 215, 0, 0,  0, 214, 0,
                                  0,  0, 100, 0, 0,   0, 225, 0, 0,   0, 186, 0, 0,   0, 255, 0, 0,   0, 82, 0, 0,   0,
                                  50, 0, 0,   0, 48,  0, 0,   0, 125, 0, 0,   0, 255, 0, 0,   0, 232, 0, 0,  0};
  memcpy(input_data, in_data.data(), 16 * 4);

  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;
  auto output_data = new uint8_t[output_data_size];

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  auto time_start = mindspore::lite::GetTimeUs();
  ConvInt8Opt(input_data, packed_input, packed_weight, bias_data, tmp_dst, tmp_out, output_data, input_sum, 0,
              conv_param);
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg += cost;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  int bias = 0;
  std::vector<uint8_t> ground_truth = {167, 119, 157, 173, 45, 212, 209, 23, 74};
  std::cout << "==================output data=================" << std::endl;
  for (int i = 0; i < output_data_size; i++) {
    std::cout << (int)output_data[i] << " ,";
    bias += output_data[i] - ground_truth[i];
  }
  std::cout << std::endl;

  if (bias != 0) {
    std::cout << "result is not correct !!" << std::endl;
  } else {
    std::cout << "TestConvolutionInt8 Conv passed !!" << std::endl;
  }

  FreeQuantArgs(conv_param);
  free(packed_input);
  free(tmp_dst);
  free(tmp_out);
  free(input_sum);
  free(packed_weight);
  free(bias_data);
  delete conv_param;
  delete input_data;
  delete weight_data;
  delete[] output_data;
  MS_LOG(INFO) << "TestConvolutionInt8 ConvOpt Test1 passed";
}

TEST_F(TestConvolutionInt8, ConvOptTest2) {
  auto conv_param = new ConvParameter();
  InitConvParamInt83x3Test2(conv_param);

  int k_h = conv_param->kernel_h_;
  int k_w = conv_param->kernel_w_;
  int in_channel = conv_param->input_channel_;
  int in_h = conv_param->input_h_;
  int in_w = conv_param->input_w_;
  int out_channel = conv_param->output_channel_;
  int32_t filter_zp = conv_param->conv_quant_arg_.quant_args_[1][0].zp_ - 128;
  int32_t input_zp = conv_param->conv_quant_arg_.quant_args_[0][0].zp_ - 128;
  conv_param->conv_quant_arg_.quant_args_[1][0].zp_ = filter_zp;
  conv_param->conv_quant_arg_.quant_args_[0][0].zp_ = input_zp;
  int ic4 = UP_DIV(in_channel, C4NUM);
  int oc4 = UP_DIV(out_channel, C4NUM);

  // init weight
  size_t weight_size;
  std::string weight_path = "./test_data/conv/Int8ConvRelu_24_weight_ohwi.bin";
  auto weight_data = reinterpret_cast<uint8_t *>(mindspore::lite::ReadFile(weight_path.c_str(), &weight_size));

  int32_t weight_sum[out_channel];
  for (int i = 0; i < out_channel; i++) weight_sum[i] = filter_zp * ic4 * C4NUM * k_h * k_w;
  auto packed_weight = reinterpret_cast<int8_t *>(malloc(k_h * k_w * ic4 * C4NUM * oc4 * C4NUM));
  memset(packed_weight, (int8_t)filter_zp, k_h * k_w * ic4 * C4NUM * oc4 * C4NUM);
  PackWeightInt8Opt(weight_data, conv_param, packed_weight, weight_sum);

  // init bias
  size_t bias_size;
  std::string bias_path = "./test_data/conv/Int8ConvRelu_24_bias.bin";
  auto bias_data = reinterpret_cast<int32_t *>(mindspore::lite::ReadFile(bias_path.c_str(), &bias_size));
  int c4_kernel_plane_size = k_h * k_w * ic4 * C4NUM;
  for (int i = 0; i < out_channel; i++) {
    bias_data[i] += filter_zp * input_zp * c4_kernel_plane_size - weight_sum[i] * input_zp;
  }

  // init tmp buffer
  int thread_count = 1;
  int tile_n = 24;
  int output_count = conv_param->output_h_ * conv_param->output_w_;
  int output_tile_count = UP_DIV(output_count, tile_n);

  int inchannel_block = C4NUM;
  int channel_block = UP_DIV(conv_param->input_channel_, inchannel_block);
  int kernel_plane = conv_param->kernel_h_ * conv_param->kernel_w_;
  int unit_size = kernel_plane * channel_block * inchannel_block;
  int packed_input_size = output_tile_count * tile_n * unit_size;

  auto packed_input = reinterpret_cast<int8_t *>(malloc(conv_param->input_batch_ * packed_input_size));
  memset(packed_input, 0, conv_param->input_batch_ * packed_input_size);
  auto input_sum = reinterpret_cast<int32_t *>(malloc(tile_n * thread_count * sizeof(int32_t)));
  memset(input_sum, 0, tile_n * thread_count * sizeof(int32_t));
  size_t tmp_dst_size = thread_count * tile_n * conv_param->output_channel_ * sizeof(int32_t);
  auto tmp_dst = reinterpret_cast<int32_t *>(malloc(tmp_dst_size));
  memset(tmp_dst, 0, tmp_dst_size);

  auto tmp_out = reinterpret_cast<uint8_t *>(malloc(tile_n * conv_param->output_channel_));

  // input
  size_t input_size;
  std::string input_path = "./test_data/conv/Int8ConvRelu_24_input_nhwc.bin";
  auto input_data = reinterpret_cast<uint8_t *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));
  auto new_input_data = new uint8_t[in_h * in_w * ic4 * 4]{0};
  for (int i = 0; i < in_h * in_w; i++) {
    memcpy(new_input_data + i * ic4 * 4, input_data + i * in_channel, in_channel * sizeof(uint8_t));
  }

  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;
  auto output_data = new uint8_t[output_data_size];

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;

  // warm up
  for (int i = 0; i < 3; i++) {
    ConvInt8Opt(new_input_data, packed_input, packed_weight, bias_data, tmp_dst, tmp_out, output_data, input_sum, 0,
                conv_param);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    ConvInt8Opt(new_input_data, packed_input, packed_weight, bias_data, tmp_dst, tmp_out, output_data, input_sum, 0,
                conv_param);
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg += cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  std::cout << "==================output data=================" << std::endl;
  for (int i = 0; i < 50; i++) {
    std::cout << (int)output_data[i] << " ,";
  }
  std::cout << std::endl;

  std::string out_path = "./test_data/conv/int8conv24_ori_nhwc_out.bin";
  CompareOutput(output_data, out_path);

  FreeQuantArgs(conv_param);
  free(packed_input);
  free(tmp_dst);
  free(tmp_out);
  free(input_sum);
  free(packed_weight);
  free(bias_data);
  delete conv_param;
  delete input_data;
  delete weight_data;
  delete[] new_input_data;
  delete[] output_data;
  MS_LOG(INFO) << "TestConvolutionInt8 Conv Test2 passed";
}

TEST_F(TestConvolutionInt8, Conv3x3Test1) {
  // prepare stage
  auto conv_param = new ConvParameter();
  InitConvParamInt83x3(conv_param);
  conv_param->conv_quant_arg_.quant_args_[0][0].zp_ = 160;

  // weight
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

  // bias
  auto bias_data = reinterpret_cast<int32_t *>(malloc(UP_DIV(conv_param->output_channel_, 4) * 4 * sizeof(int32_t)));
  memset(bias_data, 0, UP_DIV(conv_param->output_channel_, 4) * 4 * sizeof(int32_t));

  // input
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
  PackInputToC8Int8(input_data, new_input_data, conv_param);

  // init tmp buffer
  int thread_count = 1;
  int ic8 = UP_DIV(conv_param->input_channel_, C8NUM);
  int oc4 = UP_DIV(conv_param->output_channel_, C4NUM);

  size_t tile_buffer_size = thread_count * TILE_NUM * 16 * ic8 * C8NUM * sizeof(int16_t);
  auto tile_buffer = reinterpret_cast<int16_t *>(malloc(tile_buffer_size));
  memset(tile_buffer, 0, tile_buffer_size);

  size_t block_unit_buffer_size = thread_count * 4 * 4 * C8NUM * sizeof(int16_t);
  auto block_unit_buffer = reinterpret_cast<int16_t *>(malloc(block_unit_buffer_size));
  memset(block_unit_buffer, 0, block_unit_buffer_size);

  size_t tmp_dst_buffer_size = thread_count * TILE_NUM * 16 * oc4 * C4NUM * sizeof(int32_t);
  auto tmp_dst_buffer = reinterpret_cast<int32_t *>(malloc(tmp_dst_buffer_size));
  memset(tmp_dst_buffer, 0, tmp_dst_buffer_size);

  int output_batch = conv_param->output_batch_;
  int output_w = conv_param->output_w_;
  int output_h = conv_param->output_h_;
  size_t tmp_out_size = oc4 * C4NUM * output_batch * output_w * output_h * sizeof(uint8_t);
  auto tmp_out = reinterpret_cast<uint8_t *>(malloc(tmp_out_size));
  memset(tmp_out, 0, tmp_out_size);

  // output
  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;
  auto output_data = new uint8_t[output_data_size];

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;

  // warm up loop
  for (int i = 0; i < 3; i++) {
    Conv3x3Int8(new_input_data, transformed_weight_data, bias_data, output_data, tile_buffer, block_unit_buffer,
                tmp_dst_buffer, tmp_out, 0, conv_param);
  }

  int loop_count = 20;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    Conv3x3Int8(new_input_data, transformed_weight_data, bias_data, output_data, tile_buffer, block_unit_buffer,
                tmp_dst_buffer, tmp_out, 0, conv_param);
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

  FreeQuantArgs(conv_param);
  delete[] new_input_data;
  delete[] output_data;
  delete[] transformed_weight_data;
  delete conv_param;
  free(input_data);
  free(weight_data);
  free(bias_data);
  free(tile_buffer);
  free(block_unit_buffer);
  free(tmp_dst_buffer);
  free(tmp_out);
  MS_LOG(INFO) << "TestConvolutionInt8 Conv3x3 Test1 passed";
}

TEST_F(TestConvolutionInt8, Conv3x3Test2) {
  // prepare stage
  auto conv_param = new ConvParameter();
  InitConvParamInt83x3Test2(conv_param);
  int ic8 = UP_DIV(conv_param->input_channel_, C8NUM);
  int oc4 = UP_DIV(conv_param->output_channel_, C4NUM);

  // weight
  size_t weight_size;
  std::string weight_path = "./test_data/conv/Int8ConvRelu_24_weight_ohwi.bin";
  auto weight_data = reinterpret_cast<uint8_t *>(mindspore::lite::ReadFile(weight_path.c_str(), &weight_size));

  size_t transformed_size = ic8 * C8NUM * oc4 * C4NUM * 16;
  auto transformed_weight_data = new int16_t[transformed_size];
  memset(transformed_weight_data, 0, transformed_size * sizeof(int16_t));
  kernel::ProcessFilterUint8(weight_data, transformed_weight_data, conv_param);

  // bias
  size_t bias_size;
  std::string bias_path = "./test_data/conv/Int8ConvRelu_24_bias.bin";
  auto bias_data = reinterpret_cast<int32_t *>(mindspore::lite::ReadFile(bias_path.c_str(), &bias_size));

  // input
  size_t input_size;
  std::string input_path = "./test_data/conv/Int8ConvRelu_24_input_nhwc.bin";
  auto input_data = reinterpret_cast<uint8_t *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));
  int new_input_data_num = conv_param->input_batch_ * conv_param->input_h_ * conv_param->input_w_ * ic8 * C8NUM;
  auto new_input_data = new int16_t[new_input_data_num]{0};
  PackInputToC8Int8(input_data, new_input_data, conv_param);

  // init tmp buffer
  int thread_count = 1;
  size_t tile_buffer_size = thread_count * TILE_NUM * 16 * ic8 * C8NUM * sizeof(int16_t);
  auto tile_buffer = reinterpret_cast<int16_t *>(malloc(tile_buffer_size));
  memset(tile_buffer, 0, tile_buffer_size);

  size_t block_unit_buffer_size = thread_count * 4 * 4 * C8NUM * sizeof(int16_t);
  auto block_unit_buffer = reinterpret_cast<int16_t *>(malloc(block_unit_buffer_size));
  memset(block_unit_buffer, 0, block_unit_buffer_size);

  size_t tmp_dst_buffer_size = thread_count * TILE_NUM * 16 * oc4 * C4NUM * sizeof(int32_t);
  auto tmp_dst_buffer = reinterpret_cast<int32_t *>(malloc(tmp_dst_buffer_size));
  memset(tmp_dst_buffer, 0, tmp_dst_buffer_size);

  int output_batch = conv_param->output_batch_;
  int output_w = conv_param->output_w_;
  int output_h = conv_param->output_h_;
  size_t tmp_out_size = oc4 * C4NUM * output_batch * output_w * output_h * sizeof(uint8_t);
  auto tmp_out = reinterpret_cast<uint8_t *>(malloc(tmp_out_size));
  memset(tmp_out, 0, tmp_out_size);

  // output
  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;
  auto output_data = new uint8_t[output_data_size];

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;

  // warm up loop
  for (int i = 0; i < 3; i++) {
    Conv3x3Int8(new_input_data, transformed_weight_data, bias_data, output_data, tile_buffer, block_unit_buffer,
                tmp_dst_buffer, tmp_out, 0, conv_param);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    Conv3x3Int8(new_input_data, transformed_weight_data, bias_data, output_data, tile_buffer, block_unit_buffer,
                tmp_dst_buffer, tmp_out, 0, conv_param);
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  printf("==================output data=================\n");
  for (int i = 0; i < 50; i++) {
    std::cout << (int)output_data[i] << " ,";
  }
  std::cout << std::endl;

  std::string out_path = "./test_data/conv/int8conv24_ori_nhwc_out.bin";
  CompareOutput(output_data, out_path);

  FreeQuantArgs(conv_param);
  delete[] new_input_data;
  delete[] output_data;
  delete[] transformed_weight_data;
  delete conv_param;
  free(input_data);
  free(weight_data);
  free(bias_data);
  free(tile_buffer);
  free(block_unit_buffer);
  free(tmp_dst_buffer);
  free(tmp_out);
  MS_LOG(INFO) << "TestConvolutionInt8 Conv3x3 Test2 passed";
}
}  // namespace mindspore
