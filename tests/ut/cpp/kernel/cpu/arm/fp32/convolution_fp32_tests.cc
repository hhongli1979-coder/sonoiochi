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
  conv_param->act_type_ = ACTIVATION_NONE;
}

TEST_F(TestConvolutionFp32, ConvFp32) {
  // prepare stage
  auto conv_param = new ConvParameter();
  InitConvParamFP32(conv_param);

  int k_h = conv_param->kernel_h_;
  int k_w = conv_param->kernel_w_;
  int in_channel = conv_param->input_channel_;
  int out_channel = conv_param->output_channel_;
  int ic4 = UP_DIV(in_channel, C4NUM);
  int oc8 = UP_DIV(out_channel, C8NUM);

  size_t weight_size;
  std::string weight_path = "./test_data/conv/convfp32_weight_32_3_3_3.bin";
  auto weight_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(weight_path.c_str(), &weight_size));
  auto packed_weight = reinterpret_cast<float *>(malloc(k_h * k_w * ic4 * C4NUM * oc8 * C8NUM * sizeof(float)));
  PackWeightFp32(weight_data, conv_param, packed_weight);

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
    ConvFp32(input_data, packed_weight, bias_data, output_data, conv_param);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    ConvFp32(input_data, packed_weight, bias_data, output_data, conv_param);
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

  free(bias_data);
  free(packed_weight);
  delete input_data;
  delete weight_data;
  delete conv_param;
  delete[] output_data;
  MS_LOG(INFO) << "TestConvolutionFp32 passed";
}

TEST_F(TestConvolutionFp32, Conv3x3Fp32) {
  // prepare stage
  auto conv_param = new ConvParameter();
  InitConvParamFP32(conv_param);

  size_t weight_size;
  std::string weight_path = "./test_data/conv/convfp32_weight_32_3_3_3.bin";
  auto weight_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(weight_path.c_str(), &weight_size));

  size_t transformed_size = 1 * C4NUM * 8 * C4NUM * 16;
  auto transformed_weight_data = new float[transformed_size];
  memset(transformed_weight_data, 0, transformed_size * sizeof(float));
  kernel::ProcessFilter(weight_data, transformed_weight_data, conv_param);

  std::string file_path = "./test_data/conv/conv3x3fp32_trans_weight.txt";
  //  mindspore::lite::WriteToTxt<float>(file_path, transformed_weight_data, transformed_size);

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;

  size_t input_size;
  std::string input_path = "./test_data/conv/convfp32_input_1_28_28_3.bin";
  auto input_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));
  auto bias_data = reinterpret_cast<float *>(malloc(UP_DIV(conv_param->output_channel_, 8) * 8 * sizeof(float)));
  memset(bias_data, 0, UP_DIV(conv_param->output_channel_, 8) * 8 * sizeof(float));

  auto output_data = new float[output_data_size];
  // warm up loop
  for (int i = 0; i < 3; i++) {
    Conv3x3Fp32(input_data, transformed_weight_data, bias_data, output_data, conv_param);
  }

  int loop_count = 20;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    Conv3x3Fp32(input_data, transformed_weight_data, bias_data, output_data, conv_param);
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

TEST_F(TestConvolutionFp32, Conv1x1) {
  //  auto matmul_param = new StrassenMatMulParameter();
  //  matmul_param->a_col_ = 3;
  //  matmul_param->a_row_ = 4 * 2;
  //  matmul_param->a_stride_ = 3;
  //  matmul_param->b_row_ = 3;
  //  matmul_param->b_col_ = 5;
  //  matmul_param->b_stride_ = 5;
  //  matmul_param->c_row_ = 4 * 2;
  //  matmul_param->c_col_ = 5;
  //  matmul_param->c_stride_ = 5;
  //  /* 1x4x2x3 nhwc */
  //  float in[24] = {7.7566547,   19.250782, 17.923292,   13.584222, 3.3293908,  9.734102,   18.83455,  -1.5142503,
  //                  -0.29382008, 18.686155, 0.087307654, 4.2010098, -2.2539594, 4.1795673,  13.142356, -3.5939367,
  //                  16.505789,   19.899279, 8.556229,    19.969376, -6.2355065, -2.3804698, -9.027744, 9.5542};
  //  /* 5x3x1x1 ohwi */
  //  float weight[15] = {0.2674241,   -0.29504573, 1.2040497, 0.08937288, 1.3779447, -0.25650507, -0.08191502,
  //  0.7036582,
  //                      -0.30964062, 2.0580146,   1.0553783, 0.56046575, 0.6469066, -0.16820651, -0.9563082};
  //  /* 5 oc */
  //  float bias[5] = {1.0, 1.0, 1.0, 1.0, 1.0};
  //  /* 1x4x2x5 nhwc */
  //  float corr[] = {18.97499,   23.622334,   8.3608055, 47.325558, -14.360467, 15.370769,  4.304931,   -0.78407204,
  //                  37.925926,  -0.08110428, 6.129812,  0.6721114, -1.5173688, 37.998997,  13.719885,  11.029593,
  //                  1.7127603,  -1.7700453,  41.90305,  9.056052,  14.988123,  3.186689,   0.05621272, 8.138184,
  //                  -13.729275, 19.128653,   18.318598, 6.7472067, 22.176342,  -23.131166, -10.111597, 30.880829,
  //                  16.281498,  36.1893,     9.139168,  14.530734, -14.103183, -8.115819,  -8.071925,  -8.158176};
  //  int out_size = 4 * 2 * 5;
  //  auto out = new float[out_size];
  //
  //  CommonMatMul(in, weight, out, bias, matmul_param);
  //  {
  //    auto ptr = out;
  //    printf("%f %f %f %f , %f %f %f %f\n", ptr[0], ptr[1], ptr[2], ptr[3], ptr[4], ptr[5], ptr[6], ptr[7]);
  //  }
  //  //  EXPECT_EQ(0, lite::CompareOutputData(out, corr, out_size));
  //
  //  delete[] out;
  //  delete matmul_param;
  return;
}

TEST_F(TestConvolutionFp32, PostConvFuncTest1) {
  ConvParameter *conv_param = new ConvParameter();
  conv_param->output_channel_ = 5;
  conv_param->output_h_ = 2;
  conv_param->output_w_ = 4;
  float in[] = {-9.389655,   -5.83877,   7.5724425,  -1.4675674, -2.6300175,  -5.456284,  0.7406984,   16.965645,
                10.888806,   -7.2690716, -0.8614793, -4.404605,  10.917422,   0.11158327, 11.1863365,  -5.2733865,
                -0.96367484, -4.731118,  -7.576815,  -3.4595785, -6.1621623,  -0.6315082, -9.140878,   9.266748,
                -8.344107,   13.644127,  8.206812,   7.091153,   -0.50162584, -3.792715,  2.0889723,   6.6916203,
                -5.3981733,  11.997365,  -7.0394287, -9.254076,  -5.5964484,  -5.981469,  -0.51114964, -2.7693212};
  float bias[] = {0.7429814, 0.4863214, 0.9888875, 0.19727881, 0.009881007};
  float out[40];

  conv_param->act_type_ = ACTIVATION_NONE;
  memcpy(out, in, 40 * 4);
  float corr_no[] = {-8.646674,   -5.3524485, 8.56133,     -1.2702886,  -2.6201365, -4.7133026, 1.2270198,
                     17.954533,   11.086085,  -7.2591906,  -0.11849791, -3.9182835, 11.90631,   0.3088621,
                     11.196218,   -4.530405,  -0.47735345, -3.7422307,  -7.379536,  -3.4496975, -5.419181,
                     -0.14518678, -8.15199,   9.464027,    -8.334226,   14.387108,  8.693133,   8.080041,
                     -0.30434704, -3.782834,  2.8319538,   7.177942,    -4.409286,  12.194644,  -7.0295477,
                     -8.511095,   -5.110127,  -4.992582,   -0.31387085, -2.7594402};
  PostConvFunc(out, bias, conv_param);
  EXPECT_EQ(0, lite::CompareOutputData(out, corr_no, 40));

  conv_param->act_type_ = ACTIVATION_RELU;
  memcpy(out, in, 40 * 4);
  float corr_relu[] = {0,         0,         8.56133,  0,        0,        0,         1.2270198, 17.954533,
                       11.086085, 0,         0,        0,        11.90631, 0.3088621, 11.196218, 0,
                       0,         0,         0,        0,        0,        0,         0,         9.464027,
                       0,         14.387108, 8.693133, 8.080041, 0,        0,         2.8319538, 7.177942,
                       0,         12.194644, 0,        0,        0,        0,         0,         0};
  PostConvFunc(out, bias, conv_param);
  EXPECT_EQ(0, lite::CompareOutputData(out, corr_relu, 40));

  conv_param->act_type_ = ACTIVATION_RELU6;
  memcpy(out, in, 40 * 4);
  float corr_relu6[] = {0, 0, 6, 0, 0, 0, 1.2270198, 6, 6, 0, 0,         0, 6, 0.3088621, 6, 0, 0, 0, 0, 0,
                        0, 0, 0, 6, 0, 6, 6,         6, 0, 0, 2.8319538, 6, 0, 6,         0, 0, 0, 0, 0, 0};
  PostConvFunc(out, bias, conv_param);
  EXPECT_EQ(0, lite::CompareOutputData(out, corr_relu6, 40));
}
}  // namespace mindspore
