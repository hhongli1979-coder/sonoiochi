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
#include "mindspore/lite/common/utils.h"
#include "common/file_utils.h"
#include "mindspore/lite/src/backend/arm/opclib/strassen_matmul.h"
#include "mindspore/lite/src/backend/arm/fp32/convolution.h"
#include "mindspore/lite/src/backend/arm/fp32/convolution_3x3.h"
#include "mindspore/lite/src/backend/arm/opclib/opclib.h"
#include "mindspore/lite/src/backend/arm/opclib/pack.h"
#include "src/backend/arm/base/layout_transform.h"

namespace mindspore {
class TestConvolutionFp32 : public UT::Common {
 public:
  TestConvolutionFp32(){};
};

void InitConvParamGroup1FP32(ConvParameter *conv_param) {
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
  conv_param->act_type_ = ACTIVATION_NONE;
}

void InitConvParamGroup2FP32(ConvParameter *conv_param) {
  conv_param->input_batch_ = 1;
  conv_param->input_h_ = 128;
  conv_param->input_w_ = 128;
  conv_param->input_channel_ = 32;

  conv_param->output_batch_ = 1;
  conv_param->output_h_ = 128;
  conv_param->output_w_ = 128;
  conv_param->output_channel_ = 32;

  conv_param->kernel_h_ = 3;
  conv_param->kernel_w_ = 3;

  conv_param->stride_h_ = 1;
  conv_param->stride_w_ = 1;

  conv_param->dilation_h_ = 1;
  conv_param->dilation_w_ = 1;

  conv_param->pad_h_ = 1;
  conv_param->pad_w_ = 1;
  conv_param->act_type_ = ACTIVATION_NONE;
}

TEST_F(TestConvolutionFp32, ConvTest1) {
  // prepare stage
  auto conv_param = new ConvParameter();
  InitConvParamGroup1FP32(conv_param);

  int tile_num = 8;
  int k_h = conv_param->kernel_h_;
  int k_w = conv_param->kernel_w_;
  int kernel_plane = k_h * k_w;
  int in_batch = conv_param->input_batch_;
  int in_channel = conv_param->input_channel_;
  int out_channel = conv_param->output_channel_;
  int ic4 = UP_DIV(in_channel, C4NUM);
  int oc8 = UP_DIV(out_channel, C8NUM);

  size_t weight_size;
  std::string weight_path = "./test_data/conv/convfp32_weight_32_3_3_3.bin";
  auto weight_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(weight_path.c_str(), &weight_size));
  auto packed_weight = reinterpret_cast<float *>(malloc(k_h * k_w * ic4 * C4NUM * oc8 * C8NUM * sizeof(float)));
  PackWeightFp32(weight_data, conv_param, packed_weight);

  auto bias_data = reinterpret_cast<float *>(malloc(conv_param->output_channel_ * sizeof(float)));
  memset(bias_data, 0, conv_param->output_channel_ * sizeof(float));

  size_t input_size;
  std::string input_path = "./test_data/conv/convfp32_input_1_28_28_3.bin";
  auto input_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));
  int output_count = conv_param->output_h_ * conv_param->output_w_;
  int output_tile_count = UP_DIV(output_count, tile_num);
  int unit_size = kernel_plane * ic4 * C4NUM;
  int packed_input_size = output_tile_count * tile_num * unit_size;
  float *packed_input = (float *)malloc(in_batch * packed_input_size * sizeof(float));
  memset(packed_input, 0, in_batch * packed_input_size * sizeof(float));

  float *tmp_output_block = (float *)malloc(tile_num * out_channel * sizeof(float));
  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;
  auto output_data = new float[output_data_size];

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;

  // warm up loop
  for (int i = 0; i < 3; i++) {
    ConvFp32(input_data, packed_input, packed_weight, bias_data, tmp_output_block, output_data, conv_param);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    ConvFp32(input_data, packed_input, packed_weight, bias_data, tmp_output_block, output_data, conv_param);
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

  std::string output_path = "./test_data/conv/convfp32_out_1_28_28_32.bin";
  lite::CompareOutput(output_data, output_path);

  free(packed_input);
  free(bias_data);
  free(packed_weight);
  free(tmp_output_block);
  delete input_data;
  delete weight_data;
  delete conv_param;
  delete[] output_data;
  MS_LOG(INFO) << "TestConvolutionFp32 passed";
}

TEST_F(TestConvolutionFp32, ConvTest2) {
  // prepare stage
  auto conv_param = new ConvParameter();
  InitConvParamGroup2FP32(conv_param);

  int tile_num = 8;
  int k_h = conv_param->kernel_h_;
  int k_w = conv_param->kernel_w_;
  int kernel_plane = k_h * k_w;
  int in_batch = conv_param->input_batch_;
  int in_channel = conv_param->input_channel_;
  int out_channel = conv_param->output_channel_;
  int ic4 = UP_DIV(in_channel, C4NUM);
  int oc8 = UP_DIV(out_channel, C8NUM);

  size_t weight_size;
  std::string weight_path = "./test_data/conv/convfp32_weight_32_3_3_32.bin";
  auto weight_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(weight_path.c_str(), &weight_size));
  auto packed_weight = reinterpret_cast<float *>(malloc(k_h * k_w * ic4 * C4NUM * oc8 * C8NUM * sizeof(float)));
  PackWeightFp32(weight_data, conv_param, packed_weight);

  auto bias_data = reinterpret_cast<float *>(malloc(conv_param->output_channel_ * sizeof(float)));
  memset(bias_data, 0, conv_param->output_channel_ * sizeof(float));

  size_t input_size;
  std::string input_path = "./test_data/conv/convfp32_input_1_128_128_32.bin";
  auto input_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));
  int output_count = conv_param->output_h_ * conv_param->output_w_;
  int output_tile_count = UP_DIV(output_count, tile_num);
  int unit_size = kernel_plane * ic4 * C4NUM;
  int packed_input_size = output_tile_count * tile_num * unit_size;
  float *packed_input = (float *)malloc(in_batch * packed_input_size * sizeof(float));
  memset(packed_input, 0, in_batch * packed_input_size * sizeof(float));

  float *tmp_output_block = (float *)malloc(tile_num * out_channel * sizeof(float));
  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;
  auto output_data = new float[output_data_size];

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;

  // warm up loop
  for (int i = 0; i < 3; i++) {
    ConvFp32(input_data, packed_input, packed_weight, bias_data, tmp_output_block, output_data, conv_param);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    ConvFp32(input_data, packed_input, packed_weight, bias_data, tmp_output_block, output_data, conv_param);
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

  std::string output_path = "./test_data/conv/convfp32_out_1_128_128_32.bin";
  lite::CompareOutput(output_data, output_path);

  free(packed_input);
  free(bias_data);
  free(packed_weight);
  free(tmp_output_block);
  delete input_data;
  delete weight_data;
  delete conv_param;
  delete[] output_data;
  MS_LOG(INFO) << "TestConvolutionFp32 passed";
}

TEST_F(TestConvolutionFp32, Conv3x3Test1) {
  // prepare stage
  auto conv_param = new ConvParameter();
  InitConvParamGroup1FP32(conv_param);
  // todo
  int thread_count = 1;
  int output_batch = conv_param->output_batch_;
  int output_h = conv_param->output_h_;
  int output_w = conv_param->output_w_;
  int ic4 = UP_DIV(conv_param->input_channel_, C4NUM);
  int oc4 = UP_DIV(conv_param->output_channel_, C4NUM);

  // tmp buffer
  int k_plane = 16;
  size_t tile_buffer_size = thread_count * TILE_NUM * k_plane * ic4 * C4NUM * sizeof(float);
  auto tile_buffer = (float *)malloc(tile_buffer_size);
  memset(tile_buffer, 0, tile_buffer_size);

  size_t block_unit_buffer_size = thread_count * k_plane * C4NUM * sizeof(float);
  auto block_unit_buffer = (float *)malloc(block_unit_buffer_size);
  memset(block_unit_buffer, 0, block_unit_buffer_size);

  size_t tmp_dst_buffer_size = thread_count * TILE_NUM * k_plane * oc4 * C4NUM * sizeof(float);
  auto tmp_dst_buffer = (float *)malloc(tmp_dst_buffer_size);
  memset(tmp_dst_buffer, 0, tmp_dst_buffer_size);

  size_t tmp_out_size = oc4 * C4NUM * output_batch * output_w * output_h * sizeof(float);
  auto tmp_out = (float *)malloc(tmp_out_size);
  memset(tmp_out, 0, tmp_out_size);

  // weight
  size_t weight_size;
  std::string weight_path = "./test_data/conv/convfp32_weight_32_3_3_3.bin";
  auto weight_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(weight_path.c_str(), &weight_size));

  size_t transformed_size = ic4 * C4NUM * oc4 * C4NUM * 16;
  auto transformed_weight_data = new float[transformed_size];
  memset(transformed_weight_data, 0, transformed_size * sizeof(float));
  kernel::ProcessFilter(weight_data, transformed_weight_data, conv_param);

  // input
  size_t input_size;
  std::string input_path = "./test_data/conv/convfp32_input_1_28_28_3.bin";
  auto input_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));
  auto bias_data = reinterpret_cast<float *>(malloc(UP_DIV(conv_param->output_channel_, 8) * 8 * sizeof(float)));
  memset(bias_data, 0, UP_DIV(conv_param->output_channel_, 8) * 8 * sizeof(float));

  // output
  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;
  auto output_data = new float[output_data_size];

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  // warm up loop
  for (int i = 0; i < 3; i++) {
    Conv3x3Fp32(input_data, transformed_weight_data, bias_data, tmp_out, tile_buffer, block_unit_buffer, tmp_dst_buffer,
                conv_param);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    Conv3x3Fp32(input_data, transformed_weight_data, bias_data, tmp_out, tile_buffer, block_unit_buffer, tmp_dst_buffer,
                conv_param);
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  for (int batch = 0; batch < output_batch; batch++) {
    int batch_size = batch * conv_param->output_channel_ * output_h * output_w;
    C4UnpackToHwcFp32(tmp_out, output_data, conv_param->output_channel_, output_h, output_w);
  }

  printf("==================output data=================\n");
  for (int i = 0; i < 20; i++) {
    std::cout << output_data[i] << " ,";
  }
  std::cout << std::endl;

  std::string output_path = "./test_data/conv/convfp32_out_1_28_28_32.bin";
  lite::CompareOutput(output_data, output_path);

  free(bias_data);
  free(tile_buffer);
  free(block_unit_buffer);
  free(tmp_dst_buffer);
  free(tmp_out);
  delete conv_param;
  delete input_data;
  delete weight_data;
  delete[] output_data;
  delete[] transformed_weight_data;
  MS_LOG(INFO) << "TestConvolutionFp32 Conv3x3 Test1 passed";
}

TEST_F(TestConvolutionFp32, Conv3x3Test2) {
  // prepare stage
  auto conv_param = new ConvParameter();
  InitConvParamGroup2FP32(conv_param);
  // todo
  int thread_count = 1;
  int output_batch = conv_param->output_batch_;
  int output_h = conv_param->output_h_;
  int output_w = conv_param->output_w_;
  int ic4 = UP_DIV(conv_param->input_channel_, C4NUM);
  int oc4 = UP_DIV(conv_param->output_channel_, C4NUM);

  // tmp buffer
  int k_plane = 16;
  size_t tile_buffer_size = thread_count * TILE_NUM * k_plane * ic4 * C4NUM * sizeof(float);
  auto tile_buffer = (float *)malloc(tile_buffer_size);
  memset(tile_buffer, 0, tile_buffer_size);

  size_t block_unit_buffer_size = thread_count * k_plane * C4NUM * sizeof(float);
  auto block_unit_buffer = (float *)malloc(block_unit_buffer_size);
  memset(block_unit_buffer, 0, block_unit_buffer_size);

  size_t tmp_dst_buffer_size = thread_count * TILE_NUM * k_plane * oc4 * C4NUM * sizeof(float);
  auto tmp_dst_buffer = (float *)malloc(tmp_dst_buffer_size);
  memset(tmp_dst_buffer, 0, tmp_dst_buffer_size);

  size_t tmp_out_size = oc4 * C4NUM * output_batch * output_w * output_h * sizeof(float);
  auto tmp_out = (float *)malloc(tmp_out_size);
  memset(tmp_out, 0, tmp_out_size);

  // weight
  size_t weight_size;
  std::string weight_path = "./test_data/conv/convfp32_weight_32_3_3_32.bin";
  auto weight_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(weight_path.c_str(), &weight_size));

  size_t transformed_size = ic4 * C4NUM * oc4 * C4NUM * 16;
  auto transformed_weight_data = new float[transformed_size];
  memset(transformed_weight_data, 0, transformed_size * sizeof(float));
  kernel::ProcessFilter(weight_data, transformed_weight_data, conv_param);

  // input
  size_t input_size;
  std::string input_path = "./test_data/conv/convfp32_input_1_128_128_32.bin";
  auto input_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));
  auto bias_data = reinterpret_cast<float *>(malloc(UP_DIV(conv_param->output_channel_, 8) * 8 * sizeof(float)));
  memset(bias_data, 0, UP_DIV(conv_param->output_channel_, 8) * 8 * sizeof(float));

  // output
  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;
  auto output_data = new float[output_data_size];

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  // warm up loop
  for (int i = 0; i < 3; i++) {
    Conv3x3Fp32(input_data, transformed_weight_data, bias_data, tmp_out, tile_buffer, block_unit_buffer, tmp_dst_buffer,
                conv_param);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    Conv3x3Fp32(input_data, transformed_weight_data, bias_data, tmp_out, tile_buffer, block_unit_buffer, tmp_dst_buffer,
                conv_param);
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  for (int batch = 0; batch < output_batch; batch++) {
    int batch_size = batch * conv_param->output_channel_ * output_h * output_w;
    C4UnpackToHwcFp32(tmp_out, output_data, conv_param->output_channel_, output_h, output_w);
  }

  printf("==================output data=================\n");
  for (int i = 0; i < 20; i++) {
    std::cout << output_data[i] << " ,";
  }
  std::cout << std::endl;

  std::string output_path = "./test_data/conv/convfp32_out_1_128_128_32.bin";
  lite::CompareOutput(output_data, output_path);

  free(bias_data);
  free(tile_buffer);
  free(block_unit_buffer);
  free(tmp_dst_buffer);
  free(tmp_out);
  delete conv_param;
  delete input_data;
  delete weight_data;
  delete[] output_data;
  delete[] transformed_weight_data;
  MS_LOG(INFO) << "TestConvolutionFp32 Conv3x3 Test2 passed";
}

TEST_F(TestConvolutionFp32, ConvWinograd) {
  //  auto *input_data = new float[64];
  //  auto *packed_weight = new Packed;
  //  auto *bias_data = new float[64];
  //  auto *output_data = new float[64];
  //  auto *conv_param = new ConvParameter();
  //  ConvFp32(input_data, packed_weight, bias_data, output_data, conv_param);
  //  delete[] input_data;
  //  delete packed_weight;
  //  delete[] bias_data;
  //  delete[] output_data;
  //  delete conv_param;
  //  MS_LOG(INFO) << "TestConvolutionFp32 Winograd passed";
}

TEST_F(TestConvolutionFp32, Conv1x1Test) {
  float in[] = {
    0.21463537, 0.381445,   0.8141557,  0.98422146, 0.0984123,  0.6687198,  0.02742409, 0.33605903, 0.85327435,
    0.67454123, 0.818337,   0.5742188,  0.70386416, 0.25740942, 0.90451556, 0.07155657, 0.13086894, 0.03761712,
    0.53969175, 0.9756283,  0.9219133,  0.36588165, 0.7432479,  0.7886823,  0.87032044, 0.23064946, 0.3483969,
    0.09075415, 0.5040036,  0.3496918,  0.09029128, 0.934583,   0.9161665,  0.20659713, 0.97156054, 0.61794025,
    0.43362057, 0.18493,    0.67871714, 0.10642745, 0.73682153, 0.37720668, 0.24864896, 0.9314152,  0.31835917,
    0.365745,   0.52233666, 0.02637782, 0.33939672, 0.9945747,  0.490129,   0.67965686, 0.7567703,  0.61665356,
    0.04913317, 0.10702665, 0.1889904,  0.92952156, 0.46533427, 0.0811585,  0.04080709, 0.28478724, 0.5238441,
    0.0579918,  0.53163296, 0.08542524, 0.6440923,  0.33966395, 0.21628651, 0.6930491,  0.5132713,  0.6383091,
    0.72744596, 0.6758486,  0.06156948, 0.18340753, 0.01387605, 0.19018726, 0.9482882,  0.49153504, 0.5159816,
    0.72272307, 0.5478348,  0.69676846, 0.5937879,  0.6294619,  0.16006981, 0.3542221,  0.13015625, 0.90422475,
    0.7528533,  0.55411136, 0.84783715, 0.3609592,  0.12544385, 0.75906,    0.42341524, 0.1720511,  0.87457484,
    0.48873973, 0.85165167, 0.5708892,  0.60080796, 0.13156562, 0.01235917, 0.7529364,  0.36706424, 0.19572933,
    0.49667576, 0.7077689,  0.72017473, 0.89064467, 0.13420255, 0.5400199,  0.2999363,  0.504275,   0.35316902,
    0.65332294, 0.34905195, 0.6332496,  0.04485842, 0.8522134,  0.39667344, 0.32548252, 0.13922288, 0.17623456,
    0.834701,   0.4588778,  0.46269625, 0.25413138, 0.94896936, 0.7777018,  0.8807606,  0.6277337,  0.10011321,
    0.6187779,  0.7235554,  0.88736427, 0.3965659,  0.35567975, 0.4110327,  0.2300137,  0.01501868, 0.03139007,
    0.7462236,  0.1379998,  0.14164865, 0.6648409,  0.59135234, 0.9869493,  0.09271614, 0.53642434, 0.27071187,
    0.7425979,  0.90505534, 0.03091608, 0.6533186,  0.384818,   0.09867163, 0.18730778, 0.856005,   0.33026078,
    0.03922965, 0.12714967, 0.8618326,  0.99546665, 0.59404075, 0.11257286, 0.5046302,  0.07761805, 0.69371575,
    0.334897,   0.20731628, 0.4252793,  0.1746898,  0.9255302,  0.04534587, 0.22024961, 0.89618564, 0.6315936};
  float weight[] = {-0.252795, 0.5173618, -1.1974916,  0.19321403, 0.20985956, 1.1637713, -0.4106746, -0.28007236,
                    -0.990849, 0.8637206, -0.34150726, 1.6637293,  1.2957337,  0.7658148, -0.15721463};
  float bias[] = {-1.2250332, 1.3819592, 0.9093857, 0.16841137, 1.06925};
  float corr[] = {
    -1.2250332,  1.3819592,   0.9093857,  0.16841137,  1.06925,     -1.2250332, 1.3819592,  0.9093857,  0.16841137,
    1.06925,     -1.2250332,  1.3819592,  0.9093857,   0.16841137,  1.06925,    -1.2250332, 1.3819592,  0.9093857,
    0.16841137,  1.06925,     -1.2250332, 1.3819592,   0.9093857,   0.16841137, 1.06925,    -1.8774385, 2.5264761,
    -0.23050094, 1.5427601,   1.988533,   -1.4059762,  1.9122255,   0.384466,   0.6564692,  1.5178399,  -1.5145898,
    2.344909,    -0.05985123, 1.0431439,  1.983831,    -1.2250332,  1.3819592,  0.9093857,  0.16841137, 1.06925,
    -1.316452,   1.7536606,   0.3169117,  0.94736904,  2.6172628,   -1.0669426, 1.6041477,  0.6520307,  0.17906804,
    1.5380942,   -1.8990554,  2.3664267,  -0.15145302, 1.6536999,   2.2599761,  -1.2250332, 1.3819592,  0.9093857,
    0.16841137,  1.06925,     -1.2250332, 1.3819592,   0.9093857,   0.16841137, 1.06925,    -1.2250332, 1.3819592,
    0.9093857,   0.16841137,  1.06925,    -1.2250332,  1.3819592,   0.9093857,  0.16841137, 1.06925,    -1.2250332,
    1.3819592,   0.9093857,   0.16841137, 1.06925,     -1.2250332,  1.3819592,  0.9093857,  0.16841137, 1.06925,
    -1.2250332,  1.3819592,   0.9093857,  0.16841137,  1.06925,     -1.2250332, 1.3819592,  0.9093857,  0.16841137,
    1.06925,     -1.2250332,  1.3819592,  0.9093857,   0.16841137,  1.06925,    -2.0274217, 2.2106676,  -0.02904409,
    1.7902954,   2.2411635,   -1.9679148, 2.3184,      -0.08413196, 1.667052,   2.0835357,  -1.4463243, 1.679161,
    0.562104,    0.6951983,   1.569901,   -1.2250332,  1.3819592,   0.9093857,  0.16841137, 1.06925,    -2.269022,
    2.7831001,   -0.5071868,  2.1827135,  2.2284102,   -0.9815389,  1.7513533,  0.32030547, 0.55216146, 2.7197034,
    -1.2250038,  1.9821385,   0.26548123, 0.5873256,   1.9155705,   -1.2250332, 1.3819592,  0.9093857,  0.16841137,
    1.06925,     -1.2250332,  1.3819592,  0.9093857,   0.16841137,  1.06925,    -1.2250332, 1.3819592,  0.9093857,
    0.16841137,  1.06925,     -1.2250332, 1.3819592,   0.9093857,   0.16841137, 1.06925};

  ConvParameter *conv_param_ = new ConvParameter();
  conv_param_->input_batch_ = 2;
  conv_param_->input_h_ = 5;
  conv_param_->input_w_ = 6;
  conv_param_->input_channel_ = 3;
  conv_param_->output_h_ = 4;
  conv_param_->output_w_ = 4;
  conv_param_->output_channel_ = 5;
  conv_param_->stride_h_ = 2;
  conv_param_->stride_w_ = 2;
  conv_param_->pad_h_ = 1;
  conv_param_->pad_w_ = 1;

  StrassenMatMulParameter *matmul_param_ = new StrassenMatMulParameter();
  matmul_param_->row_ = 16;
  matmul_param_->col_ = 2;
  matmul_param_->deep_ = 1;
  matmul_param_->a_stride_ = 64;
  matmul_param_->b_stride_ = 14;
  matmul_param_->c_stride_ = 64;

  int oc4 = matmul_param_->row_ * conv_param_->input_batch_ * UP_ROUND(conv_param_->output_channel_, 4);
  float *out_c4 = (float *)malloc(oc4 * sizeof(float));
  memset(out_c4, 0, oc4 * sizeof(float));
  PackNHWCToNC4HW4Fp32(corr, out_c4, conv_param_->input_batch_, matmul_param_->row_, conv_param_->output_channel_);

  /* InitConv1x1BiasWeight */
  float *bias_ptr_ = (float *)malloc(matmul_param_->col_ * C4NUM * sizeof(float));
  memset(bias_ptr_, 0, matmul_param_->col_ * C4NUM * sizeof(float));
  memcpy(bias_ptr_, bias, conv_param_->output_channel_ * sizeof(float));
  float *weight_ptr_ = (float *)malloc(matmul_param_->col_ * matmul_param_->deep_ * 16 * sizeof(float));
  memset(weight_ptr_, 0, matmul_param_->col_ * matmul_param_->deep_ * 16 * sizeof(float));
  Pack1x1WeightFp32(weight, weight_ptr_, conv_param_);

  /* InitInputBuf */
  size_t size = conv_param_->input_batch_ * conv_param_->input_h_ * conv_param_->input_w_ *
                UP_ROUND(conv_param_->input_batch_, C4NUM);
  float *in_c4_buf = (float *)malloc(size * sizeof(float));
  memset(in_c4_buf, 0, size * sizeof(float));
  PackNHWCToNC4HW4Fp32(in, in_c4_buf, conv_param_->input_batch_, conv_param_->input_h_ * conv_param_->input_w_,
                       conv_param_->input_channel_);

  /* InitConv1x1Param  */
  float *input_ptr_ = (float *)malloc(sizeof(float) * matmul_param_->a_stride_ * matmul_param_->deep_);
  memset(input_ptr_, 0, matmul_param_->a_stride_ * matmul_param_->deep_ * sizeof(float));

  int thread_count_ = 1;
  int thread_hw_stride_ = UP_DIV(matmul_param_->row_, thread_count_);
  int thread_oc4_stride_ = UP_DIV(matmul_param_->col_, thread_count_);

  float out_buf[256] = {0};
  for (int batch_index = 0; batch_index < 1; batch_index++) {
    /* Pre1x1Trans */
    float *output_ptr_ = out_buf + batch_index * matmul_param_->col_ * matmul_param_->c_stride_;
    Conv1x1InputPackFp32(in_c4_buf + batch_index * matmul_param_->deep_ * matmul_param_->a_stride_, input_ptr_,
                         conv_param_);

    for (int i = 0; i < 1; i++) {
      matmul_param_->row_ = MSMIN(thread_hw_stride_, matmul_param_->row_ - i * thread_hw_stride_);
      if (matmul_param_->row_ <= 0) break;
      Conv1x1Fp32(input_ptr_ + i * thread_hw_stride_ * C4NUM, weight_ptr_, output_ptr_ + i * thread_hw_stride_ * C4NUM,
                  *matmul_param_);
      matmul_param_->row_ = conv_param_->output_h_ * conv_param_->output_w_;
    }

    for (int i = 0; i < thread_count_; i++) {
      int cur_oc4 = MSMIN(thread_oc4_stride_, matmul_param_->col_ - i * thread_oc4_stride_);
      if (cur_oc4 <= 0) break;
      PostConvFuncFp32C4(output_ptr_ + matmul_param_->row_ * C4NUM * thread_oc4_stride_ * i,
                         bias_ptr_ + 4 * i * thread_oc4_stride_, cur_oc4, matmul_param_->row_, ACTIVATION_NONE);
    }
  }
  //  EXPECT_EQ(0, lite::CompareOutputData(out_buf, out_c4, oc4));
  return;
}

TEST_F(TestConvolutionFp32, Conv1x1WeightTest1) {
  ConvParameter *conv_param = new ConvParameter();
  float in[] = {0.214637,  0.3815,   0.811557, 0.982146,  0.09123,   0.687198,  0.02742,   0.3360,    0.853275,
                0.674123,  0.81337,  0.57188,  0.706416,  0.2740942, 0.9045,    0.07155,   0.130864,  0.037712,
                0.5369175, 0.97283,  0.92133,  0.3588165, 0.7432479, 0.7886823, 0.870324,  0.230946,  0.343969,
                0.095415,  0.50036,  0.396918, 0.09029,   0.934583,  0.91616,   0.206713,  0.9756054, 0.614025,
                0.432057,  0.1493,   0.6787,   0.10642,   0.736823,  0.377668,  0.2464896, 0.93152,   0.315917,
                0.35745,   0.52233,  0.0263,   0.339392,  0.99447,   0.49129,   0.675686,  0.75703,   0.6665356,
                0.0491,    0.1070,   0.18899,  0.929156,  0.4633427, 0.08585,   0.040709,  0.2478724, 0.5238441,
                0.0579918, 0.531636, 0.085524, 0.640923,  0.336395,  0.218651,  0.630491};
  float co[] = {0.214637,  0.81337,   0.92133,   0.09029,  0.3815,    0.57188,   0.3588165, 0.934583,  0.811557,
                0.706416,  0.7432479, 0.91616,   0.982146, 0.2740942, 0.7886823, 0.206713,  0.09123,   0.9045,
                0.870324,  0.9756054, 0.687198,  0.07155,  0.230946,  0.614025,  0.02742,   0.130864,  0.343969,
                0.432057,  0.3360,    0.037712,  0.095415, 0.1493,    0.853275,  0.5369175, 0.50036,   0.6787,
                0.674123,  0.97283,   0.396918,  0.10642,  0,         0,         0,         0,         0,
                0,         0,         0,         0.736823, 0.49129,   0.040709,  0,         0.377668,  0.675686,
                0.2478724, 0,         0.2464896, 0.75703,  0.5238441, 0,         0.93152,   0.6665356, 0.0579918,
                0,         0.315917,  0.0491,    0.531636, 0,         0.35745,   0.1070,    0.085524,  0,
                0.52233,   0.18899,   0.640923,  0,        0.0263,    0.929156,  0.336395,  0,         0.339392,
                0.4633427, 0.218651,  0,         0.99447,  0.08585,   0.630491,  0,         0,         0,
                0,         0,         0,         0,        0,         0};

  conv_param->input_channel_ = 10;
  conv_param->output_channel_ = 7;
  float out[96] = {0};
  Pack1x1WeightFp32(in, out, conv_param);
  EXPECT_EQ(0, lite::CompareOutputData(out, co, 96));
  delete conv_param;
}

TEST_F(TestConvolutionFp32, PostConvFuncTest1) {
  float in[] = {-9.389655,  -5.83877,   7.5724425,  -1.4675674, -5.456284,  0.7406984,   16.965645, 10.888806,
                -0.8614793, -4.404605,  10.917422,  0.11158327, -5.2733865, -0.96367484, -4.731118, -7.576815,
                -6.1621623, -0.6315082, -9.140878,  9.266748,   13.644127,  8.206812,    7.091153,  -0.50162584,
                2.0889723,  6.6916203,  -5.3981733, 11.997365,  -9.254076,  -5.5964484,  -5.981469, -0.51114964,
                -2.6300175, 0,          0,          0,          -7.2690716, 0,           0,         0,
                11.1863365, 0,          0,          0,          -3.4595785, 0,           0,         0,
                -8.344107,  0,          0,          0,          -3.792715,  0,           0,         0,
                -7.0394287, 0,          0,          0,          -2.7693212, 0,           0,         0};
  float bias[] = {0.7429814, 0.4863214, 0.9888875, 0.19727881, 0.009881007, 0, 0, 0};
  float corr_no[] = {-8.646674,   -5.3524485,  8.56133,   -1.2702886, -4.7133026, 1.2270198,   17.954533,  11.086085,
                     -0.11849791, -3.9182835,  11.90631,  0.3088621,  -4.530405,  -0.47735345, -3.7422307, -7.379536,
                     -5.419181,   -0.14518678, -8.15199,  9.464027,   14.387108,  8.693133,    8.080041,   -0.30434704,
                     2.8319538,   7.177942,    -4.409286, 12.194644,  -8.511095,  -5.110127,   -4.992582,  -0.31387085,
                     -2.6201365,  0,           0,         0,          -7.2591906, 0,           0,          0,
                     11.196218,   0,           0,         0,          -3.4496975, 0,           0,          0,
                     -8.334226,   0,           0,         0,          -3.782834,  0,           0,          0,
                     -7.0295477,  0,           0,         0,          -2.7594402, 0,           0,          0};
  float out[64];
  memcpy(out, in, 64 * 4);
  PostConvFuncFp32C4(out, bias, 2, 8, ACTIVATION_NONE);
  EXPECT_EQ(0, lite::CompareOutputData(out, corr_no, 64));

  float corr_relu[] = {
    0, 0,         8.56133, 0, 0, 1.2270198, 17.954533, 11.086085, 0,        0,        11.90631, 0.3088621, 0,
    0, 0,         0,       0, 0, 0,         9.464027,  14.387108, 8.693133, 8.080041, 0,        2.8319538, 7.177942,
    0, 12.194644, 0,       0, 0, 0,         0,         0,         0,        0,        0,        0,         0,
    0, 11.196218, 0,       0, 0, 0,         0,         0,         0,        0,        0,        0,         0,
    0, 0,         0,       0, 0, 0,         0,         0,         0,        0,        0,        0};
  memcpy(out, in, 64 * 4);
  PostConvFuncFp32C4(out, bias, 2, 8, ACTIVATION_RELU);
  EXPECT_EQ(0, lite::CompareOutputData(out, corr_relu, 64));

  float corr_relu6[] = {0, 0, 6,         0, 0, 1.2270198, 6, 6, 0, 0, 6, 0.3088621, 0, 0, 0, 0, 0, 0, 0, 6, 6, 6,
                        6, 0, 2.8319538, 6, 0, 6,         0, 0, 0, 0, 0, 0,         0, 0, 0, 0, 0, 0, 6, 0, 0, 0,
                        0, 0, 0,         0, 0, 0,         0, 0, 0, 0, 0, 0,         0, 0, 0, 0, 0, 0, 0, 0};
  memcpy(out, in, 64 * 4);
  PostConvFuncFp32C4(out, bias, 2, 8, ACTIVATION_RELU6);
  EXPECT_EQ(0, lite::CompareOutputData(out, corr_relu6, 64));

  float corr_nob_relu[] = {
    0, 0, 7.5724425, 0, 0, 0.7406984, 16.965645, 10.888806, 0,        0, 10.917422, 0.11158327, 0,          0,
    0, 0, 0,         0, 0, 9.266748,  13.644127, 8.206812,  7.091153, 0, 2.0889723, 6.6916203,  0,          11.997365,
    0, 0, 0,         0, 0, 0,         0,         0,         0,        0, 0,         0,          11.1863365, 0,
    0, 0, 0,         0, 0, 0,         0,         0,         0,        0, 0,         0,          0,          0,
    0, 0, 0,         0, 0, 0,         0,         0};
  memcpy(out, in, 64 * 4);
  PostConvFuncFp32C4(out, nullptr, 2, 8, ACTIVATION_RELU);
  EXPECT_EQ(0, lite::CompareOutputData(out, corr_nob_relu, 64));
}

TEST_F(TestConvolutionFp32, PostConvFuncTest2) {
  float in[] = {-9.389655,  -5.83877,   7.5724425,  -1.4675674, -5.456284,  0.7406984,   16.965645, 10.888806,
                -0.8614793, -4.404605,  10.917422,  0.11158327, -5.2733865, -0.96367484, -4.731118, -7.576815,
                -6.1621623, -0.6315082, -9.140878,  9.266748,   13.644127,  8.206812,    7.091153,  -0.50162584,
                2.0889723,  6.6916203,  -5.3981733, 11.997365,  -9.254076,  -5.5964484,  -5.981469, -0.51114964,
                -2.6300175, 0,          0,          0,          -7.2690716, 0,           0,         0,
                11.1863365, 0,          0,          0,          -3.4595785, 0,           0,         0,
                -8.344107,  0,          0,          0,          -3.792715,  0,           0,         0,
                -7.0394287, 0,          0,          0,          -2.7693212, 0,           0,         0};
  float bias[] = {0.7429814, 0.4863214, 0.9888875, 0.19727881, 0.009881007, 0, 0, 0};
  float corr_no[] = {-8.646674,   -5.3524485,  8.56133,   -1.2702886, -4.7133026, 1.2270198,   17.954533,  11.086085,
                     -0.11849791, -3.9182835,  11.90631,  0.3088621,  -4.530405,  -0.47735345, -3.7422307, -7.379536,
                     -5.419181,   -0.14518678, -8.15199,  9.464027,   14.387108,  8.693133,    8.080041,   -0.30434704,
                     2.8319538,   7.177942,    -4.409286, 12.194644,  -8.511095,  -5.110127,   -4.992582,  -0.31387085,
                     -2.6201365,  0,           0,         0,          -7.2591906, 0,           0,          0,
                     11.196218,   0,           0,         0,          -3.4496975, 0,           0,          0,
                     -8.334226,   0,           0,         0,          -3.782834,  0,           0,          0,
                     -7.0295477,  0,           0,         0,          -2.7594402, 0,           0,          0};

  int thread_count_ = 2;
  int thread_oc4_stride_ = UP_DIV(2, thread_count_);
  for (int i = 0; i < thread_count_; i++) {
    int cur_oc4 = MSMIN(thread_oc4_stride_, 2 - i * thread_oc4_stride_);
    if (cur_oc4 <= 0) break;
    PostConvFuncFp32C4(in + 8 * C4NUM * thread_oc4_stride_ * i, bias + 4 * i * thread_oc4_stride_, cur_oc4, 8,
                       ACTIVATION_NONE);
  }
  for (int i = 0; i < 64; i++) {
    if (in[i] != corr_no[i]) {
      printf("%d %f %f\n", i, in[i], corr_no[i]);
    }
  }
  EXPECT_EQ(0, lite::CompareOutputData(in, corr_no, 64));
}
}  // namespace mindspore
