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
#include "mindspore/lite/tools/common/file_utils.h"
#include "mindspore/lite/src/backend/arm/opclib/strassen_matmul.h"
#include "mindspore/lite/src/backend/arm/fp32/convolution.h"
#include "mindspore/lite/src/backend/arm/fp32/convolution_3x3.h"
#include "mindspore/lite/src/backend/arm/opclib/opclib.h"

namespace mindspore {
class TestConvolutionFp32 : public UT::Common {
 public:
  TestConvolutionFp32(){};
};

void InitConvParamFP32(ConvParameter *conv_param) {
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

TEST_F(TestConvolutionFp32, ConvFp32) {
  // prepare stage
  auto conv_param = new ConvParameter();
  InitConvParamFP32(conv_param);

  size_t weight_size;
  std::string weight_path = "./test_data/conv/convfp32_weight_32_3_3_3.bin";
  auto weight_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(weight_path.c_str(), &weight_size));
  auto packed_weight = new Packed;
  PackWeight(weight_data, conv_param, packed_weight);

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;

  size_t input_size;
  std::string input_path = "./test_data/conv/convfp32_input_1_28_28_3.bin";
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

  std::string output_path = "./test_data/conv/convfp32_out_1_28_28_32.bin";
  lite::CompareOutput(output_data, output_path);

  delete input_data;
  delete weight_data;
  free(bias_data);
  delete[] output_data;
  delete packed_weight;
  delete conv_param;
  MS_LOG(INFO) << "TestConvolutionFp32 passed";
}

TEST_F(TestConvolutionFp32, Conv3x3Fp32) {
  // prepare stage
  auto conv_param = new ConvParameter();
  InitConvParamFP32(conv_param);

  size_t weight_size;
  std::string weight_path = "./test_data/conv/convfp32_weight_32_3_3_3.bin";
  auto weight_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(weight_path.c_str(), &weight_size));
  std::cout << "=========origin_weight_data=========== " << std::endl;
  for (int i = 0; i < 50; i++) {
    std::cout << weight_data[i] << " ,";
  }
  std::cout << std::endl;

  size_t transformed_size = 1 * C4NUM * 8 * C4NUM * 16 * sizeof(float);
  auto transformed_weight_data = new float[transformed_size];
  memset(transformed_weight_data, 0, transformed_size);
  kernel::ProcessFilter(weight_data, transformed_weight_data, conv_param);

  std::cout << "=========transformed_weight_data=========== " << std::endl;
  for (int i = 0; i < 50; i++) {
    std::cout << transformed_weight_data[i] << " ,";
  }
  std::cout << std::endl;

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;

  size_t input_size;
  std::string input_path = "./test_data/conv/convfp32_input_1_28_28_3.bin";
  auto input_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));
  auto bias_data = reinterpret_cast<float *>(malloc(UP_DIV(conv_param->output_channel_, 4) * sizeof(float)));
  memset(bias_data, 0, UP_DIV(conv_param->output_channel_, 4) * sizeof(float));

  auto output_data = new float[output_data_size];
  // warm up loop
  for (int i = 0; i < 3; i++) {
    Conv3x3(input_data, transformed_weight_data, bias_data, output_data, conv_param);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    Conv3x3(input_data, transformed_weight_data, bias_data, output_data, conv_param);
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

  delete input_data;
  delete weight_data;
  free(bias_data);
  delete[] output_data;
  delete[] transformed_weight_data;
  delete conv_param;
  MS_LOG(INFO) << "TestConvolutionFp32 Conv3x3 passed";
}

TEST_F(TestConvolutionFp32, ConvWinogradFp32) {
  auto *input_data = new float[64];
  auto *packed_weight = new Packed;
  auto *bias_data = new float[64];
  auto *output_data = new float[64];
  auto *conv_param = new ConvParameter();
  Conv(input_data, packed_weight, bias_data, output_data, conv_param);
  delete[] input_data;
  delete packed_weight;
  delete[] bias_data;
  delete[] output_data;
  delete conv_param;
  MS_LOG(INFO) << "TestConvolutionFp32 Winograd passed";
}

TEST_F(TestConvolutionFp32, Conv1x1) {
  auto matmul_param = new MatMulParameter();
  matmul_param->a_col_ = 3;
  matmul_param->a_row_ = 4 * 2;
  matmul_param->a_stride_ = 3;
  matmul_param->b_row_ = 3;
  matmul_param->b_col_ = 5;
  matmul_param->b_stride_ = 5;
  matmul_param->c_row_ = 4 * 2;
  matmul_param->c_col_ = 5;
  matmul_param->c_stride_ = 5;
  /* 1x4x2x3 nhwc */
  float in[24] = {7.7566547,   19.250782, 17.923292,   13.584222, 3.3293908,  9.734102,   18.83455,  -1.5142503,
                  -0.29382008, 18.686155, 0.087307654, 4.2010098, -2.2539594, 4.1795673,  13.142356, -3.5939367,
                  16.505789,   19.899279, 8.556229,    19.969376, -6.2355065, -2.3804698, -9.027744, 9.5542};
  /* 5x3x1x1 ohwi */
  float weight[15] = {0.2674241,   -0.29504573, 1.2040497, 0.08937288, 1.3779447, -0.25650507, -0.08191502, 0.7036582,
                      -0.30964062, 2.0580146,   1.0553783, 0.56046575, 0.6469066, -0.16820651, -0.9563082};
  /* 5 oc */
  float bias[5] = {1.0, 1.0, 1.0, 1.0, 1.0};
  /* 1x4x2x5 nhwc */
  float corr[] = {18.97499,   23.622334,   8.3608055, 47.325558, -14.360467, 15.370769,  4.304931,   -0.78407204,
                  37.925926,  -0.08110428, 6.129812,  0.6721114, -1.5173688, 37.998997,  13.719885,  11.029593,
                  1.7127603,  -1.7700453,  41.90305,  9.056052,  14.988123,  3.186689,   0.05621272, 8.138184,
                  -13.729275, 19.128653,   18.318598, 6.7472067, 22.176342,  -23.131166, -10.111597, 30.880829,
                  16.281498,  36.1893,     9.139168,  14.530734, -14.103183, -8.115819,  -8.071925,  -8.158176};
  int out_size = 4 * 2 * 5;
  auto out = new float[out_size];

  //  CommonMatMul(in, weight, out, bias, matmul_param);
  //  {
  //    auto ptr = out;
  //    printf("%f %f %f %f , %f %f %f %f\n", ptr[0], ptr[1], ptr[2], ptr[3], ptr[4], ptr[5], ptr[6], ptr[7]);
  //  }
  //  EXPECT_EQ(0, lite::CompareOutputData(out, corr, out_size));

  delete[] out;
  delete matmul_param;
  return;
}
}  // namespace mindspore
