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
#include "mindspore/lite/src/backend/arm/fp16/convolution_fp16.h"
#include "mindspore/lite/src/backend/arm/fp16/convolution_3x3_fp16.h"
#include "mindspore/lite/src/backend/arm/opclib/opclib.h"

namespace mindspore {
class TestConvolutionFp16 : public UT::Common {
 public:
  TestConvolutionFp16(){};
};

void InitConvParamFp16(ConvParameter *conv_param) {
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

TEST_F(TestConvolutionFp16, Conv) {
  // prepare stage
  auto conv_param = new ConvParameter();
  InitConvParamFp16(conv_param);

  int k_h = conv_param->kernel_h_;
  int k_w = conv_param->kernel_w_;
  int in_channel = conv_param->input_channel_;
  int out_channel = conv_param->output_channel_;
  int ic4 = UP_DIV(in_channel, C4NUM);
  int oc8 = UP_DIV(out_channel, C8NUM);

  size_t weight_size;
  std::string weight_path = "./test_data/conv/convfp32_weight_32_3_3_3.bin";
  auto weight_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(weight_path.c_str(), &weight_size));
  std::cout << "==============fp32 weight data===========" << std::endl;
  for (int i = 0; i < 20; i++) {
    std::cout << weight_data[i] << ", ";
  }
  std::cout << std::endl;

  std::cout << "weight data size: " << weight_size / sizeof(float) << std::endl;

  int weight_ele_size = weight_size / sizeof(float);
  auto fp16_weight_data = new float16_t[weight_ele_size];
  for (int i = 0; i < weight_ele_size; i++) {
    fp16_weight_data[i] = (float16_t)weight_data[i];
  }

  std::cout << "==============fp16 weight data===========" << std::endl;
  for (int i = 0; i < 20; i++) {
    std::cout << fp16_weight_data[i] << ", ";
  }
  std::cout << std::endl;

  auto packed_weight = reinterpret_cast<float16_t *>(malloc(k_h * k_w * ic4 * C4NUM * oc8 * C8NUM * sizeof(float16_t)));
  PackWeightFp16(fp16_weight_data, conv_param, packed_weight);

  std::cout << "==============fp16 packed weight data===========" << std::endl;
  for (int i = 0; i < 20; i++) {
    std::cout << packed_weight[i] << ", ";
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
  std::cout << "==============fp32 input data===========" << std::endl;
  for (int i = 0; i < 20; i++) {
    std::cout << input_data[i] << ", ";
  }
  std::cout << std::endl;

  int input_ele_size = input_size / sizeof(float);
  auto fp16_input_data = new float16_t[input_ele_size];
  for (int i = 0; i < input_ele_size; i++) {
    fp16_input_data[i] = (float16_t)input_data[i];
  }

  std::cout << "==============fp16 input data===========" << std::endl;
  for (int i = 0; i < 20; i++) {
    std::cout << fp16_input_data[i] << ", ";
  }
  std::cout << std::endl;

  auto bias_data = reinterpret_cast<float16_t *>(malloc(conv_param->output_channel_ * sizeof(float16_t)));
  memset(bias_data, 0, conv_param->output_channel_ * sizeof(float16_t));
  auto output_data = new float16_t[output_data_size];

  // warmup
  for (int i = 0; i < 3; i++) {
    ConvFp16(fp16_input_data, packed_weight, bias_data, output_data, conv_param);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    ConvFp16(fp16_input_data, packed_weight, bias_data, output_data, conv_param);
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  std::cout << "==============fp16 output data===========" << std::endl;
  for (int i = 0; i < 20; i++) {
    std::cout << output_data[i] << ", ";
  }
  std::cout << std::endl;

  auto fp32_output_data = new float[output_data_size];
  for (int i = 0; i < output_data_size; i++) {
    fp32_output_data[i] = (float)output_data[i];
  }
  printf("==================output data=================\n");
  for (int i = 0; i < 20; i++) {
    std::cout << fp32_output_data[i] << " ,";
  }
  std::cout << std::endl;

  std::string output_path = "./test_data/conv/convfp32_out_1_28_28_32.bin";
  lite::CompareOutput(fp32_output_data, output_path);

  free(bias_data);
  free(packed_weight);
  delete conv_param;
  delete input_data;
  delete weight_data;
  delete[] fp16_weight_data;
  delete[] fp16_input_data;
  delete[] fp32_output_data;
  delete[] output_data;
  MS_LOG(INFO) << "TestConvolutionFp16 passed";
}

TEST_F(TestConvolutionFp16, Conv3x3) {
  auto conv_param = new ConvParameter();
  InitConvParamFp16(conv_param);

  size_t weight_size;
  std::string weight_path = "./test_data/conv/convfp32_weight_32_3_3_3.bin";
  auto weight_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(weight_path.c_str(), &weight_size));
  std::cout << "==============fp32 weight data===========" << std::endl;
  for (int i = 0; i < 20; i++) {
    std::cout << weight_data[i] << ", ";
  }
  std::cout << std::endl;

  std::cout << "weight data size: " << weight_size / sizeof(float) << std::endl;

  int weight_ele_size = weight_size / sizeof(float);
  auto fp16_weight_data = new float16_t[weight_ele_size];
  for (int i = 0; i < weight_ele_size; i++) {
    fp16_weight_data[i] = (float16_t)weight_data[i];
  }

  std::cout << "==============fp16 weight data===========" << std::endl;
  for (int i = 0; i < 20; i++) {
    std::cout << fp16_weight_data[i] << ", ";
  }
  std::cout << std::endl;

  int ic4 = UP_DIV(conv_param->input_channel_, C4NUM);
  int oc8 = UP_DIV(conv_param->output_channel_, C8NUM);
  size_t transformed_size = ic4 * C4NUM * oc8 * C8NUM * 36;
  auto transformed_weight_data = new float16_t[transformed_size];
  memset(transformed_weight_data, 0, transformed_size * sizeof(float16_t));
  kernel::ProcessFilterFp16(fp16_weight_data, transformed_weight_data, conv_param);

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;

  size_t input_size;
  std::string input_path = "./test_data/conv/convfp32_input_1_28_28_3.bin";
  auto input_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));
  std::cout << "==============fp32 input data===========" << std::endl;
  for (int i = 0; i < 20; i++) {
    std::cout << input_data[i] << ", ";
  }
  std::cout << std::endl;

  int input_ele_size = input_size / sizeof(float);
  auto fp16_input_data = new float16_t[input_ele_size];
  for (int i = 0; i < input_ele_size; i++) {
    fp16_input_data[i] = (float16_t)input_data[i];
  }

  std::cout << "==============fp16 input data===========" << std::endl;
  for (int i = 0; i < 20; i++) {
    std::cout << fp16_input_data[i] << ", ";
  }
  std::cout << std::endl;

  auto bias_data =
    reinterpret_cast<float16_t *>(malloc(UP_DIV(conv_param->output_channel_, 8) * 8 * sizeof(float16_t)));
  memset(bias_data, 0, UP_DIV(conv_param->output_channel_, 8) * 8 * sizeof(float16_t));
  auto output_data = new float16_t[output_data_size];

  // warmup
  for (int i = 0; i < 3; i++) {
    Conv3x3Fp16(fp16_input_data, transformed_weight_data, bias_data, output_data, conv_param);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    Conv3x3Fp16(fp16_input_data, transformed_weight_data, bias_data, output_data, conv_param);
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  std::cout << "==============fp16 output data===========" << std::endl;
  for (int i = 0; i < 20; i++) {
    std::cout << output_data[i] << ", ";
  }
  std::cout << std::endl;

  auto fp32_output_data = new float[output_data_size];
  for (int i = 0; i < output_data_size; i++) {
    fp32_output_data[i] = (float)output_data[i];
  }
  printf("==================output data=================\n");
  for (int i = 0; i < 20; i++) {
    std::cout << fp32_output_data[i] << " ,";
  }
  std::cout << std::endl;

  std::string output_path = "./test_data/conv/convfp32_out_1_28_28_32.bin";
  lite::CompareOutput(fp32_output_data, output_path);

  delete input_data;
  delete weight_data;
  free(bias_data);
  delete[] fp16_weight_data;
  delete[] fp16_input_data;
  delete[] fp32_output_data;
  delete[] output_data;
  delete[] transformed_weight_data;
  delete conv_param;
  MS_LOG(INFO) << "TestConvolutionFp16 Conv3x3 passed";
}

}  // namespace mindspore
