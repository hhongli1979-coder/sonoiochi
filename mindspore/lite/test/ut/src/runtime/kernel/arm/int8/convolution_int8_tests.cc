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
#include "mindspore/core/utils/log_adapter.h"
#include "common/common_test.h"
#include "src/common/file_utils.h"
#include "src/common/utils.h"
#include "mindspore/lite/src/runtime/kernel/arm/int8/convolution_int8.h"
#include "mindspore/lite/src/runtime/kernel/arm/int8/convolution_3x3_int8.h"
#include "mindspore/lite/src/runtime/kernel/arm/opclib/int8/conv_int8.h"

namespace mindspore {
class TestConvolutionInt8 : public mindspore::Common {
 public:
  TestConvolutionInt8() {}
};

namespace {
void CompareOutput(int8_t *output_data, std::string file_path) {
  size_t output_size;
  auto ground_truth = reinterpret_cast<uint8_t *>(mindspore::lite::ReadFile(file_path.c_str(), &output_size));
  size_t output_num = output_size;
  printf("output num : %zu\n", output_num);
  float error = 0;
  for (size_t i = 0; i < output_num; i++) {
    float abs = fabs(output_data[i] + 128 - ground_truth[i]);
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
  int in_zp = -128;
  conv_param->conv_quant_arg_.quant_args_[0][0].zp_ = in_zp;
  double input_scale = 0.0031228156;
  conv_param->conv_quant_arg_.quant_args_[0][0].scale_ = input_scale;
  int filter_zp = -45;
  conv_param->conv_quant_arg_.quant_args_[1][0].zp_ = filter_zp;
  double filter_scale = 0.0043649725490196;
  conv_param->conv_quant_arg_.quant_args_[1][0].scale_ = filter_scale;
  int out_zp = -97;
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
  conv_param->conv_quant_arg_.out_act_min_[0] = (int32_t)std::numeric_limits<int8_t>::min();
  conv_param->conv_quant_arg_.out_act_max_[0] = (int32_t)std::numeric_limits<int8_t>::max();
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

  int in_zp = 43;
  conv_param->conv_quant_arg_.quant_args_[0][0].zp_ = in_zp;
  double input_scale = 0.003921568859368563;
  conv_param->conv_quant_arg_.quant_args_[0][0].scale_ = input_scale;
  int filter_zp = 2;
  conv_param->conv_quant_arg_.quant_args_[1][0].zp_ = filter_zp;
  double filter_scale = 0.029269589111208916;
  conv_param->conv_quant_arg_.quant_args_[1][0].scale_ = filter_scale;
  int out_zp = -128;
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

  conv_param->conv_quant_arg_.out_act_min_[0] = (int32_t)std::numeric_limits<int8_t>::min();
  conv_param->conv_quant_arg_.out_act_max_[0] = (int32_t)std::numeric_limits<int8_t>::max();
}

TEST_F(TestConvolutionInt8, ConvTest1) {
  auto conv_param = new ConvParameter();
  InitConvParamInt8(conv_param);

  int k_h = conv_param->kernel_h_;
  int k_w = conv_param->kernel_w_;
  int in_channel = conv_param->input_channel_;
  int out_channel = conv_param->output_channel_;
  int32_t filter_zp = conv_param->conv_quant_arg_.quant_args_[1][0].zp_;
  int32_t input_zp = conv_param->conv_quant_arg_.quant_args_[0][0].zp_;
  int ic4 = UP_DIV(in_channel, C4NUM);
  int oc4 = UP_DIV(out_channel, C4NUM);
  int kernel_plane = k_h * k_w;
  int plane_c4 = UP_DIV(kernel_plane, C4NUM);

  // init weight
  auto weight_data = reinterpret_cast<int8_t *>(malloc(4));
  std::vector<int8_t> uint_weight = {-128, 127, -40, -26};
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

  auto tmp_out = reinterpret_cast<int8_t *>(malloc(thread_count * tile_n * conv_param->output_channel_));

  // input
  auto input_data = reinterpret_cast<int8_t *>(malloc(16 * 4));
  std::vector<int8_t> in_data = {-50,  -128, -128, -128, 18,   -128, -128, -128, 14,   -128, -128, -128, 41,
                                 -128, -128, -128, 87,   -128, -128, -128, 86,   -128, -128, -128, -28,  -128,
                                 -128, -128, 97,   -128, -128, -128, 58,   -128, -128, -128, 127,  -128, -128,
                                 -128, -46,  -128, -128, -128, -78,  -128, -128, -128, -80,  -128, -128, -128,
                                 -3,   -128, -128, -128, 127,  -128, -128, -128, 104,  -128, -128, -128};
  memcpy(input_data, in_data.data(), 16 * 4);

  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;
  auto output_data = new int8_t[output_data_size];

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
  // 167, 119, 157, 173, 45, 212, 209, 23, 74
  std::vector<int8_t> ground_truth = {39, -9, 29, 45, -83, 84, 81, -105, -54};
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
  int32_t filter_zp = conv_param->conv_quant_arg_.quant_args_[1][0].zp_;
  int32_t input_zp = conv_param->conv_quant_arg_.quant_args_[0][0].zp_;
  int ic4 = UP_DIV(in_channel, C4NUM);
  int oc4 = UP_DIV(out_channel, C4NUM);

  // init weight
  auto weight_data = reinterpret_cast<int8_t *>(malloc(4));
  std::vector<int8_t> uint_weight = {-128, 127, -40, -26};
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

  auto tmp_out = reinterpret_cast<int8_t *>(malloc(thread_count * tile_n * conv_param->output_channel_));

  // input
  auto input_data = reinterpret_cast<int8_t *>(malloc(16 * 4));
  std::vector<int8_t> in_data = {-50, 0, 0,   0, 18,  0, 0,  0, 14, 0, 0,  0, 41,  0, 0,   0, 87,  0, 0,   0, 86, 0,
                                 0,   0, -28, 0, 0,   0, 97, 0, 0,  0, 58, 0, 0,   0, 127, 0, 0,   0, -46, 0, 0,  0,
                                 -78, 0, 0,   0, -80, 0, 0,  0, -3, 0, 0,  0, 127, 0, 0,   0, 104, 0, 0,   0};
  memcpy(input_data, in_data.data(), 16 * 4);

  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;
  auto output_data = new int8_t[output_data_size];

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  auto time_start = mindspore::lite::GetTimeUs();
  ConvInt8Opt(input_data, packed_input, packed_weight, bias_data, tmp_dst, tmp_out, output_data, input_sum, 0,
              conv_param, nullptr);
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg += cost;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  int bias = 0;
  std::vector<int8_t> ground_truth = {39, -9, 29, 45, -83, 84, 81, -105, -54};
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
  int32_t filter_zp = conv_param->conv_quant_arg_.quant_args_[1][0].zp_;
  int32_t input_zp = conv_param->conv_quant_arg_.quant_args_[0][0].zp_;
  int ic4 = UP_DIV(in_channel, C4NUM);
  int oc4 = UP_DIV(out_channel, C4NUM);

  // init weight
  size_t weight_size;
  std::string weight_path = "./test_data/conv/Int8ConvRelu_24_weight_ohwi.bin";
  auto weight_data = reinterpret_cast<uint8_t *>(mindspore::lite::ReadFile(weight_path.c_str(), &weight_size));
  auto int8_weight = reinterpret_cast<int8_t *>(malloc(weight_size));
  for (int i = 0; i < weight_size; i++) {
    int8_weight[i] = (int8_t)(weight_data[i] - 128);
  }
  int32_t weight_sum[out_channel];
  for (int i = 0; i < out_channel; i++) weight_sum[i] = filter_zp * ic4 * C4NUM * k_h * k_w;
  auto packed_weight = reinterpret_cast<int8_t *>(malloc(k_h * k_w * ic4 * C4NUM * oc4 * C4NUM));
  memset(packed_weight, (int8_t)filter_zp, k_h * k_w * ic4 * C4NUM * oc4 * C4NUM);
  PackWeightInt8Opt(int8_weight, conv_param, packed_weight, weight_sum);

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

  auto tmp_out = reinterpret_cast<int8_t *>(malloc(tile_n * conv_param->output_channel_));

  // input
  size_t input_size;
  std::string input_path = "./test_data/conv/Int8ConvRelu_24_input_nhwc.bin";
  auto input_data = reinterpret_cast<uint8_t *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));
  auto int8_input = reinterpret_cast<int8_t *>(malloc(input_size));
  for (int i = 0; i < input_size; i++) {
    int8_input[i] = (int8_t)(input_data[i] - 128);
  }
  auto new_input_data = new int8_t[in_h * in_w * ic4 * 4]{0};
  for (int i = 0; i < in_h * in_w; i++) {
    memcpy(new_input_data + i * ic4 * 4, int8_input + i * in_channel, in_channel * sizeof(int8_t));
  }

  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;
  auto output_data = new int8_t[output_data_size];

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;

  // warm up
  for (int i = 0; i < 3; i++) {
    ConvInt8Opt(new_input_data, packed_input, packed_weight, bias_data, tmp_dst, tmp_out, output_data, input_sum, 0,
                conv_param, nullptr);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    ConvInt8Opt(new_input_data, packed_input, packed_weight, bias_data, tmp_dst, tmp_out, output_data, input_sum, 0,
                conv_param, nullptr);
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
  free(int8_weight);
  free(int8_input);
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

TEST_F(TestConvolutionInt8, ConvInt8Kernel) {
  // prepare stage
  auto conv_param = new ConvParameter();
  InitConvParamInt8(conv_param);

  MS_LOG(INFO) << "create Tensors";
  std::vector<int> input_shape = {conv_param->input_batch_, conv_param->input_h_, conv_param->input_w_,
                                  conv_param->input_channel_};
  std::vector<int> weight_shape = {conv_param->output_channel_, conv_param->kernel_h_, conv_param->kernel_w_,
                                   conv_param->input_channel_};
  std::vector<int> bias_shape = {conv_param->output_channel_};
  std::vector<int> output_shape = {conv_param->output_batch_, conv_param->output_h_, conv_param->output_w_,
                                   conv_param->output_channel_};
  lite::tensor::QuantArg input_quant_arg;
  lite::tensor::QuantArg weight_quant_arg;
  lite::tensor::QuantArg output_quant_arg;
  input_quant_arg.zeroPoint = -128;
  input_quant_arg.scale = 0.0031228156;
  weight_quant_arg.zeroPoint = -45;
  weight_quant_arg.scale = 0.0043649725490196;
  output_quant_arg.zeroPoint = -97;
  output_quant_arg.scale = 0.0023939215686275;
  auto data_type = kNumberTypeInt8;
  auto tensorType = schema::NodeType_ValueNode;
  auto input_tensor = new lite::tensor::Tensor(data_type, input_shape, schema::Format_NHWC, tensorType);
  auto weight_tensor = new lite::tensor::Tensor(data_type, weight_shape, schema::Format_NHWC, tensorType);
  auto output_tensor = new lite::tensor::Tensor(data_type, output_shape, schema::Format_NHWC, tensorType);
  input_tensor->MallocData();
  weight_tensor->MallocData();
  output_tensor->MallocData();
  MS_LOG(INFO) << "initialize data";
  std::vector<int8_t> uint_weight = {-128, 127, -40, -26};
  weight_tensor->SetData(uint_weight.data());
  std::vector<int8_t> in_data = {-50, 18, 14, 41, 87, 86, -28, 97, 58, 127, -46, -78, -80, -3, 127, 104};
  input_tensor->SetData(in_data.data());
  input_tensor->AddQuantParam(input_quant_arg);
  weight_tensor->AddQuantParam(weight_quant_arg);
  output_tensor->AddQuantParam(output_quant_arg);
  const std::vector<lite::tensor::Tensor *> inputs{input_tensor, weight_tensor};
  const std::vector<lite::tensor::Tensor *> outputs{output_tensor};

  lite::Context ctx;
  ctx.cpuBindMode = lite::NO_BIND;
  ctx.deviceCtx.type = lite::DT_CPU;
  ctx.threadNum = 1;
  ctx.allocator = std::make_shared<lite::DefaultAllocator>();
  const lite::Context ctx2 = (const lite::Context)ctx;

  MS_LOG(INFO) << "create Cpu Kernel";
  auto conv_kernel =
    new kernel::ConvolutionInt8CPUKernel(reinterpret_cast<OpParameter *>(conv_param), inputs, outputs, &ctx2);
  conv_kernel->Init();

  MS_LOG(INFO) << "conv_kernel->Run()";
  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  // warm up
  for (int j = 0; j < 3; ++j) {
    conv_kernel->Run();
  }

  auto time_start = mindspore::lite::GetTimeUs();
  int loop_count = 100;
  for (int k = 0; k < loop_count; ++k) {
    conv_kernel->Run();
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  auto *outData = reinterpret_cast<int8_t *>(output_tensor->Data());
  ASSERT_NE(nullptr, outData);
  std::cout << "============out data===========" << std::endl;
  for (int i = 0; i < 9; i++) {
    std::cout << (int)outData[i] << ", ";
  }
  std::cout << std::endl;

  //===================================================
  ASSERT_EQ(9, output_tensor->Size());
  std::vector<int8_t> ground_truth = {39, -9, 29, 45, -83, 84, 81, -105, -54};
  for (size_t i = 0; i < output_tensor->ElementsNum(); i++) {
    ASSERT_EQ(ground_truth[i], outData[i]);
  }
  MS_LOG(INFO) << "Convolution Int8 Kernel Test Passed";
  input_tensor->SetData(nullptr);
  weight_tensor->SetData(nullptr);
  output_tensor->SetData(nullptr);
  delete conv_kernel;
  delete conv_param;
  delete input_tensor;
  delete weight_tensor;
  delete output_tensor;
}

TEST_F(TestConvolutionInt8, Conv3x3Test1) {
  // prepare stage
  auto conv_param = new ConvParameter();
  InitConvParamInt83x3(conv_param);
  conv_param->conv_quant_arg_.quant_args_[0][0].zp_ = 32;

  // weight
  auto weight_data = reinterpret_cast<int8_t *>(malloc(9 * 8 * 4 * sizeof(int8_t)));
  std::vector<int8_t> uint_weight = {
    37,  -79,  3,    119,  3,    9,    85,   23,   -48,  -36,  -53, -100, 12,   -41,  49,   5,    -104, 27,   -18,  -62,
    55,  11,   -113, -103, -10,  -51,  112,  -8,   113,  -65,  7,   54,   -128, 3,    -91,  59,   -68,  -66,  16,   67,
    24,  -105, 125,  100,  108,  10,   60,   48,   -103, -102, -93, 103,  -58,  76,   123,  79,   -6,   -75,  99,   3,
    79,  -11,  -110, 85,   -97,  -124, -81,  -30,  101,  -95,  76,  -81,  -24,  107,  -33,  63,   20,   38,   -55,  -11,
    42,  -120, -1,   -72,  40,   -18,  -99,  -11,  119,  53,   -43, 85,   -67,  -61,  24,   -21,  10,   -1,   96,   47,
    0,   33,   111,  -45,  106,  -125, 94,   -64,  -105, 38,   121, 107,  -111, 58,   87,   -128, 121,  -43,  -95,  28,
    -73, 26,   84,   37,   -67,  53,   -115, -113, -81,  52,   71,  45,   92,   16,   -84,  -50,  88,   51,   105,  -54,
    -27, 113,  56,   -125, -36,  -44,  -49,  -58,  -56,  59,   10,  58,   -94,  -123, -35,  99,   -23,  34,   30,   -18,
    64,  83,   -119, -82,  -127, 96,   73,   -110, -108, -125, 32,  -63,  -6,   -123, -101, 51,   10,   -88,  -11,  -19,
    -52, 32,   102,  -69,  75,   30,   75,   49,   -9,   -105, -95, 45,   -118, -68,  -86,  -17,  64,   31,   -105, 93,
    37,  107,  68,   63,   -64,  -15,  -28,  -27,  -17,  -20,  -89, 107,  5,    11,   -111, 66,   102,  -120, -96,  110,
    8,   -40,  -60,  -33,  -11,  -5,   67,   -43,  90,   -125, -39, -33,  123,  -96,  62,   42,   114,  -11,  56,   -90,
    37,  101,  -44,  -34,  -19,  44,   31,   61,   -2,   91,   -65, 55,   96,   -16,  -120, 87,   -57,  -97,  122,  -44,
    11,  -72,  113,  -19,  -123, 27,   29,   17,   -100, -69,  123, -95,  -4,   -33,  -79,  -35,  116,  97,   -32,  22,
    -11, 7,    -24,  -84,  80,   1,    23,   -78};
  memcpy(weight_data, uint_weight.data(), 288);

  size_t transformed_size = C8NUM * C4NUM * 16;
  auto transformed_weight_data = new int16_t[transformed_size];
  memset(transformed_weight_data, 0, transformed_size * sizeof(int16_t));
  kernel::ProcessFilterUint8(weight_data, transformed_weight_data, conv_param);

  // bias
  auto bias_data = reinterpret_cast<int32_t *>(malloc(UP_DIV(conv_param->output_channel_, 4) * 4 * sizeof(int32_t)));
  memset(bias_data, 0, UP_DIV(conv_param->output_channel_, 4) * 4 * sizeof(int32_t));

  // input
  auto input_data = reinterpret_cast<int8_t *>(malloc(8 * 6 * 6));
  std::vector<int8_t> in_data = {
    76,   64,   30,   96,   -17,  92,   -80, 116, -85,  71,   -15,  45,   31,  78,   -18,  -113, -17, 100,  -77,  28,
    -56,  -11,  81,   -7,   105,  61,   -8,  -38, 17,   91,   123,  -115, -51, -62,  45,   79,   -69, 22,   -41,  -2,
    -62,  43,   110,  101,  -82,  -122, -54, 117, 38,   48,   120,  31,   -35, 6,    -123, 90,   -91, -80,  97,   120,
    -49,  -75,  70,   36,   112,  -28,  39,  -44, 72,   60,   110,  8,    -74, -106, -14,  21,   93,  127,  90,   -45,
    -86,  -22,  -9,   -103, 110,  -53,  83,  0,   78,   -108, 114,  104,  -5,  59,   63,   -15,  101, -122, 123,  92,
    -67,  -4,   -3,   27,   -114, -43,  91,  75,  -77,  -119, -120, 22,   -34, -113, -61,  -53,  -17, 36,   -13,  -54,
    15,   28,   27,   -21,  -21,  19,   111, 63,  122,  -15,  -124, 64,   -11, 55,   -126, -104, 103, 8,    -77,  -31,
    63,   -72,  -76,  -26,  -92,  51,   -69, 5,   -122, -7,   123,  39,   4,   54,   67,   -99,  -83, 43,   113,  -91,
    -97,  -126, -93,  -45,  117,  -113, -35, 12,  27,   -56,  -44,  15,   0,   -122, 52,   127,  -82, -84,  -29,  46,
    44,   69,   98,   -23,  -75,  -111, 30,  -77, -52,  -101, 26,   67,   -39, 45,   46,   110,  108, 6,    -86,  -39,
    -29,  -123, -126, -43,  55,   83,   14,  -92, 93,   113,  -86,  -68,  120, 125,  -55,  -92,  19,  -113, -42,  121,
    23,   -127, -106, -71,  -4,   27,   -17, 10,  85,   25,   63,   9,    40,  72,   57,   119,  16,  -79,  95,   48,
    -76,  34,   -58,  8,    73,   -12,  90,  38,  12,   -10,  10,   -88,  43,  96,   46,   113,  -72, 76,   -117, 20,
    75,   95,   56,   -101, 29,   -38,  -74, 110, 33,   81,   20,   123,  -87, -23,  21,   69,   80,  50,   9,    37,
    -106, -29,  -113, -56,  54,   79,   94,  -107};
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
  auto tmp_out = reinterpret_cast<int8_t *>(malloc(tmp_out_size));
  memset(tmp_out, 0, tmp_out_size);

  // output
  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;
  auto output_data = new int8_t[output_data_size];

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
  auto int8_weight = reinterpret_cast<int8_t *>(malloc(weight_size));
  for (int i = 0; i < weight_size; i++) {
    int8_weight[i] = (int8_t)(weight_data[i] - 128);
  }
  size_t transformed_size = ic8 * C8NUM * oc4 * C4NUM * 16;
  auto transformed_weight_data = new int16_t[transformed_size];
  memset(transformed_weight_data, 0, transformed_size * sizeof(int16_t));
  kernel::ProcessFilterUint8(int8_weight, transformed_weight_data, conv_param);

  // bias
  size_t bias_size;
  std::string bias_path = "./test_data/conv/Int8ConvRelu_24_bias.bin";
  auto bias_data = reinterpret_cast<int32_t *>(mindspore::lite::ReadFile(bias_path.c_str(), &bias_size));

  // input
  size_t input_size;
  std::string input_path = "./test_data/conv/Int8ConvRelu_24_input_nhwc.bin";
  auto input_data = reinterpret_cast<uint8_t *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));
  auto int8_input = reinterpret_cast<int8_t *>(malloc(input_size));
  for (int i = 0; i < input_size; i++) {
    int8_input[i] = (int8_t)(input_data[i] - 128);
  }
  int new_input_data_num = conv_param->input_batch_ * conv_param->input_h_ * conv_param->input_w_ * ic8 * C8NUM;
  auto new_input_data = new int16_t[new_input_data_num]{0};
  PackInputToC8Int8(int8_input, new_input_data, conv_param);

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
  auto tmp_out = reinterpret_cast<int8_t *>(malloc(tmp_out_size));
  memset(tmp_out, 0, tmp_out_size);

  // output
  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;
  auto output_data = new int8_t[output_data_size];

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
  free(int8_weight);
  free(int8_input);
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
