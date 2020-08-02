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
#include <vector>
#include "mindspore/lite/src/ir/tensor.h"

#include "utils/log_adapter.h"
#include "common/common_test.h"
#include "mindspore/lite/common/utils.h"
#include "common/file_utils.h"
#include "mindspore/lite/schema/inner/model_generated.h"
#include "mindspore/lite/include/model.h"
#include "include/lite_session.h"
#include "mindspore/lite/src/backend/arm/fp32/convolution_winograd.h"
#include "mindspore/lite/src/backend/arm/fp32/convolution.h"
#include "mindspore/lite/src/backend/arm/fp32/convolution_3x3.h"
//#include "mindspore/lite/src/backend/arm/opclib/opclib.h"
#include "mindspore/lite/src/backend/arm/fp32/convolution_grad_filter_kernel.h"
#include "mindspore/lite/src/backend/arm/fp32/convolution_grad_input_kernel.h"
#include "mindspore/lite/src/backend/arm/opclib/pack.h"
#include "mindspore/lite/src/kernel_registry.h"

#include "mindspore/lite/src/backend/arm/fp32/convolution_1x1.h"
#include "mindspore/lite/src/backend/arm/opclib/fp32/conv.h"
#include "mindspore/lite/src/backend/arm/opclib/fp32/strassen_matmul.h"
#include "mindspore/lite/src/backend/arm/opclib/pack.h"
#include "src/backend/arm/base/layout_transform.h"
#include "src/runtime/runtime_api.h"
#include "mindspore/lite/src/runtime/allocator.h"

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

  conv_param->group_ = 1;
  conv_param->is_relu_ = false;
  conv_param->is_relu6_ = false;
  conv_param->thread_num_ = 1;
}

void InitConvParamGroup3FP32(ConvParameter *conv_param) {
  InitConvParamGroup1FP32(conv_param);
  conv_param->group_ = 3;
  conv_param->output_channel_ = 18;
}

void InitConvParamGroup3Dilation2FP32(ConvParameter *conv_param) {
  InitConvParamGroup3FP32(conv_param);
  conv_param->dilation_h_ = 2;
  conv_param->dilation_w_ = 2;
  conv_param->output_h_ = 26;
  conv_param->output_w_ = 26;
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
  conv_param->is_relu_ = false;
  conv_param->is_relu6_ = false;
  conv_param->thread_num_ = 1;
}

void InitConvParamWinograd(ConvParameter *conv_param) {
  conv_param->input_batch_ = 1;
  conv_param->input_h_ = 128;
  conv_param->input_w_ = 128;
  conv_param->input_channel_ = 24;

  conv_param->output_batch_ = 1;
  conv_param->output_h_ = 127;
  conv_param->output_w_ = 127;
  conv_param->output_channel_ = 24;

  conv_param->kernel_h_ = 2;
  conv_param->kernel_w_ = 2;

  conv_param->stride_h_ = 1;
  conv_param->stride_w_ = 1;

  conv_param->dilation_h_ = 1;
  conv_param->dilation_w_ = 1;

  conv_param->pad_h_ = 0;
  conv_param->pad_w_ = 0;
  conv_param->is_relu_ = false;
  conv_param->is_relu6_ = false;
  conv_param->thread_num_ = 1;
}

void InitConvParamWinograd2(ConvParameter *conv_param) {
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
  conv_param->is_relu_ = false;
  conv_param->is_relu6_ = false;
  conv_param->thread_num_ = 1;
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
  int i_h = conv_param->input_h_;
  int i_w = conv_param->input_w_;
  int out_channel = conv_param->output_channel_;
  int ic4 = UP_DIV(in_channel, C4NUM);
  int oc8 = UP_DIV(out_channel, C8NUM);

  size_t weight_size;
  std::string weight_path = "./test_data/conv/convfp32_weight_32_3_3_3.bin";
  auto weight_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(weight_path.c_str(), &weight_size));
  auto packed_weight = reinterpret_cast<float *>(malloc(k_h * k_w * ic4 * C4NUM * oc8 * C8NUM * sizeof(float)));
  memset(packed_weight, 0, k_h * k_w * ic4 * C4NUM * oc8 * C8NUM * sizeof(float));
  PackWeightFp32(weight_data, conv_param, packed_weight);

  auto bias_data = reinterpret_cast<float *>(malloc(conv_param->output_channel_ * sizeof(float)));
  memset(bias_data, 0, conv_param->output_channel_ * sizeof(float));

  size_t input_size;
  std::string input_path = "./test_data/conv/convfp32_input_1_28_28_3.bin";
  auto input_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));
  float nhwc4_input_data[i_h * i_w * ic4 * C4NUM];
  PackNHWCToNHWC4Fp32(input_data, nhwc4_input_data, 1, i_h * i_w, in_channel);

  int output_count = conv_param->output_h_ * conv_param->output_w_;
  int output_tile_count = UP_DIV(output_count, tile_num);
  int unit_size = kernel_plane * ic4 * C4NUM;
  int packed_input_size = output_tile_count * tile_num * unit_size;
  auto *packed_input = (float *)malloc(in_batch * packed_input_size * sizeof(float));
  memset(packed_input, 0, in_batch * packed_input_size * sizeof(float));

  auto *tmp_output_block = (float *)malloc(tile_num * out_channel * sizeof(float));
  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;
  auto output_data = new float[output_data_size];

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;

  // warm up loop
  for (int i = 0; i < 3; i++) {
    ConvFp32(nhwc4_input_data, packed_input, packed_weight, bias_data, tmp_output_block, output_data, 0, conv_param);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    ConvFp32(nhwc4_input_data, packed_input, packed_weight, bias_data, tmp_output_block, output_data, 0, conv_param);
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
  memset(packed_weight, 0, k_h * k_w * ic4 * C4NUM * oc8 * C8NUM * sizeof(float));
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
  auto *packed_input = (float *)malloc(in_batch * packed_input_size * sizeof(float));
  memset(packed_input, 0, in_batch * packed_input_size * sizeof(float));

  auto *tmp_output_block = (float *)malloc(tile_num * out_channel * sizeof(float));
  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;
  auto output_data = new float[output_data_size];

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;

  // warm up loop
  for (int i = 0; i < 3; i++) {
    ConvFp32(input_data, packed_input, packed_weight, bias_data, tmp_output_block, output_data, 0, conv_param);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    ConvFp32(input_data, packed_input, packed_weight, bias_data, tmp_output_block, output_data, 0, conv_param);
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
  int in_channel = conv_param->input_channel_;
  int in_batch = conv_param->input_batch_;
  int in_plane = conv_param->input_h_ * conv_param->input_w_;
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

  float *tmp_buffer_list[4];
  tmp_buffer_list[0] = tile_buffer;
  tmp_buffer_list[1] = block_unit_buffer;
  tmp_buffer_list[2] = tmp_dst_buffer;
  tmp_buffer_list[3] = tmp_out;

  // weight
  size_t weight_size;
  std::string weight_path = "./test_data/conv/convfp32_weight_32_3_3_3.bin";
  auto weight_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(weight_path.c_str(), &weight_size));

  size_t transformed_size = ic4 * C4NUM * oc4 * C4NUM * 16;
  auto transformed_weight_data = new float[transformed_size];
  memset(transformed_weight_data, 0, transformed_size * sizeof(float));
  kernel::ProcessFilter(weight_data, transformed_weight_data, conv_param);

  // bias
  auto bias_data = reinterpret_cast<float *>(malloc(UP_DIV(conv_param->output_channel_, 8) * 8 * sizeof(float)));
  memset(bias_data, 0, UP_DIV(conv_param->output_channel_, 8) * 8 * sizeof(float));

  // input
  size_t input_size;
  std::string input_path = "./test_data/conv/convfp32_input_1_28_28_3.bin";
  auto input_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));
  size_t new_input_size = input_size / sizeof(float) / conv_param->input_channel_ * ic4 * C4NUM;
  auto new_input_data = new float[new_input_size];
  for (int b = 0; b < in_batch; b++) {
    for (int i = 0; i < in_plane; i++) {
      memcpy(new_input_data + (b * in_plane + i) * ic4 * 4, input_data + (b * in_plane + i) * in_channel,
             in_channel * sizeof(float));
    }
  }

  // output
  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_channel_ * conv_param->output_h_ * conv_param->output_w_;
  auto output_data = new float[output_data_size];

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  // warm up loop
  for (int i = 0; i < 3; i++) {
    Conv3x3Fp32(new_input_data, transformed_weight_data, bias_data, output_data, tmp_buffer_list, 0, conv_param);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    Conv3x3Fp32(new_input_data, transformed_weight_data, bias_data, output_data, tmp_buffer_list, 0, conv_param);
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
  free(tile_buffer);
  free(block_unit_buffer);
  free(tmp_dst_buffer);
  free(tmp_out);
  delete conv_param;
  delete input_data;
  delete weight_data;
  delete[] new_input_data;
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

  float *tmp_buffer_list[4];
  tmp_buffer_list[0] = tile_buffer;
  tmp_buffer_list[1] = block_unit_buffer;
  tmp_buffer_list[2] = tmp_dst_buffer;
  tmp_buffer_list[3] = tmp_out;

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
    Conv3x3Fp32(input_data, transformed_weight_data, bias_data, output_data, tmp_buffer_list, 0, conv_param);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    Conv3x3Fp32(input_data, transformed_weight_data, bias_data, output_data, tmp_buffer_list, 0, conv_param);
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

TEST_F(TestConvolutionFp32, ConvWinogradTest1) {
  MS_LOG(INFO) << "create ConvParameter";
  auto param = new ConvParameter();
  InitConvParamWinograd(param);

  MS_LOG(INFO) << "create Tensors";
  std::vector<int> input_shape = {param->input_batch_, param->input_h_, param->input_w_, param->input_channel_};
  std::vector<int> weight_shape = {param->output_channel_, param->kernel_h_, param->kernel_w_, param->input_channel_};
  std::vector<int> bias_shape = {param->output_channel_};
  std::vector<int> output_shape = {param->output_batch_, param->output_h_, param->output_w_, param->output_channel_};
  auto data_type = kNumberTypeFloat32;
  auto tensorType = schema::NodeType_ValueNode;
  auto input_tensor = new tensor::Tensor(data_type, input_shape, schema::Format_NHWC, tensorType);
  auto weight_tensor = new tensor::Tensor(data_type, weight_shape, schema::Format_NHWC, tensorType);
  auto bias_tensor = new tensor::Tensor(data_type, bias_shape, schema::Format_NHWC, tensorType);
  auto output_tensor = new tensor::Tensor(data_type, output_shape, schema::Format_NHWC, tensorType);
  input_tensor->MallocData();
  weight_tensor->MallocData();
  bias_tensor->MallocData();
  output_tensor->MallocData();
  MS_LOG(INFO) << "initialize data";
  std::vector<std::pair<tensor::Tensor *, std::string>> tensor_file_map = {
    {input_tensor, "./test_data/conv/convfp32_input_1_128_128_24.bin"},
    {weight_tensor, "./test_data/conv/convfp32_weight_24_3_3_24.bin"}};
  for (auto &item : tensor_file_map) {
    auto tensor = item.first;
    auto file = item.second;
    size_t size = tensor->Size();
    if (file.empty()) {
      memset(tensor->Data(), 0x00, size);
    } else {
      auto data = reinterpret_cast<float *>(mindspore::lite::ReadFile(file.c_str(), &size));
      memcpy(tensor->Data(), data, size);
    }
  }

  const std::vector<tensor::Tensor *> inputs{input_tensor, weight_tensor};
  const std::vector<tensor::Tensor *> outputs{output_tensor};

  lite::Context ctx;
  ctx.cpuBindMode = lite::NO_BIND;
  ctx.deviceCtx.type = lite::DT_CPU;
  ctx.threadNum = 4;
  ctx.allocator = std::make_shared<lite::DefaultAllocator>();
  const lite::Context ctx2 = (const lite::Context)ctx;

  MS_LOG(INFO) << "create Cpu Kernel";
  auto conv_kernel =
    new kernel::ConvolutionWinogradCPUKernel(reinterpret_cast<OpParameter *>(param), inputs, outputs, &ctx2, 3);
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

  auto *outData = reinterpret_cast<float *>(output_tensor->Data());
  ASSERT_NE(nullptr, outData);
  std::cout << "============out data===========" << std::endl;
  for (int i = 0; i < 50; i++) {
    std::cout << outData[i] << ", ";
  }
  std::cout << std::endl;

  auto buf = new char *[1];
  size_t output_size;
  std::string output_path = "./test_data/conv/convfp32_out_1_127_127_24.bin";
  ReadFile(output_path.c_str(), &output_size, buf);
  ASSERT_NE(nullptr, buf[0]);
  auto output_data = reinterpret_cast<float *>(buf[0]);
  ASSERT_NE(nullptr, output_data);

  std::string out_save_path = "./test_data/conv/winograd_out.bin";
  lite::CompareOutput(outData, output_path);
  //  lite::WriteToBin(out_save_path, outData, output_size);
  //===================================================
  ASSERT_EQ(output_size, output_tensor->Size());
  for (size_t i = 0; i < output_tensor->ElementsNum(); i++) {
    ASSERT_LE(fabs(output_data[i] - outData[i]), 0.0001);
  }
  MS_LOG(INFO) << "Convolution Winograd Test1 Passed";
  delete conv_kernel;
  delete input_tensor;
  delete weight_tensor;
  delete bias_tensor;
  delete output_tensor;
}

TEST_F(TestConvolutionFp32, ConvWinogradTest2) {
  MS_LOG(INFO) << "create ConvParameter";
  auto param = new ConvParameter();
  InitConvParamWinograd(param);

  MS_LOG(INFO) << "create Tensors";
  std::vector<int> input_shape = {param->input_batch_, param->input_h_, param->input_w_, param->input_channel_};
  std::vector<int> weight_shape = {param->output_channel_, param->kernel_h_, param->kernel_w_, param->input_channel_};
  std::vector<int> bias_shape = {param->output_channel_};
  std::vector<int> output_shape = {param->output_batch_, param->output_h_, param->output_w_, param->output_channel_};
  auto data_type = kNumberTypeFloat32;
  auto tensorType = schema::NodeType_ValueNode;
  auto input_tensor = new tensor::Tensor(data_type, input_shape, schema::Format_NHWC, tensorType);
  auto weight_tensor = new tensor::Tensor(data_type, weight_shape, schema::Format_NHWC, tensorType);
  auto bias_tensor = new tensor::Tensor(data_type, bias_shape, schema::Format_NHWC, tensorType);
  auto output_tensor = new tensor::Tensor(data_type, output_shape, schema::Format_NHWC, tensorType);
  input_tensor->MallocData();
  weight_tensor->MallocData();
  bias_tensor->MallocData();
  output_tensor->MallocData();
  MS_LOG(INFO) << "initialize data";
  std::vector<std::pair<tensor::Tensor *, std::string>> tensor_file_map = {
    {input_tensor, "./test_data/conv/convfp32_input_1_128_128_24.bin"},
    {weight_tensor, "./test_data/conv/convfp32_weight_24_3_3_24.bin"}};
  for (auto &item : tensor_file_map) {
    auto tensor = item.first;
    auto file = item.second;
    size_t size = tensor->Size();
    if (file.empty()) {
      memset(tensor->Data(), 0x00, size);
    } else {
      auto data = reinterpret_cast<float *>(mindspore::lite::ReadFile(file.c_str(), &size));
      memcpy(tensor->Data(), data, size);
    }
  }

  const std::vector<tensor::Tensor *> inputs{input_tensor, weight_tensor};
  const std::vector<tensor::Tensor *> outputs{output_tensor};

  lite::Context ctx;
  ctx.cpuBindMode = lite::NO_BIND;
  ctx.deviceCtx.type = lite::DT_CPU;
  ctx.threadNum = 4;
  ctx.allocator = std::make_shared<lite::DefaultAllocator>();
  const lite::Context ctx2 = (const lite::Context)ctx;

  MS_LOG(INFO) << "create Cpu Kernel";
  auto conv_kernel =
    new kernel::ConvolutionWinogradCPUKernel(reinterpret_cast<OpParameter *>(param), inputs, outputs, &ctx2, 7);
  conv_kernel->Init();

  MS_LOG(INFO) << "conv_kernel->Run()";
  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  // warm up
//  for (int j = 0; j < 3; ++j) {
    conv_kernel->Run();
//  }

//  auto time_start = mindspore::lite::GetTimeUs();
//  int loop_count = 100;
//  for (int k = 0; k < loop_count; ++k) {
//    conv_kernel->Run();
//  }
//  auto time_end = mindspore::lite::GetTimeUs();
//  auto cost = time_end - time_start;
//  time_avg = cost / loop_count;
//  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  auto *outData = reinterpret_cast<float *>(output_tensor->Data());
  ASSERT_NE(nullptr, outData);

  auto buf = new char *[1];
  size_t output_size;
  std::string output_path = "./test_data/conv/convfp32_out_1_127_127_24.bin";
  ReadFile(output_path.c_str(), &output_size, buf);
  ASSERT_NE(nullptr, buf[0]);
  auto output_data = reinterpret_cast<float *>(buf[0]);
  ASSERT_NE(nullptr, output_data);
  std::cout << "============out data===========" << std::endl;
  for (int i = 0; i < 50; i++) {
    std::cout << outData[i] << ", ";
  }
  std::cout << std::endl;

  std::string out_save_path = "./test_data/conv/winograd_out.bin";
  lite::CompareOutput(outData, output_path);
  //  lite::WriteToBin(out_save_path, outData, output_size);
  //===================================================
  ASSERT_EQ(output_size, output_tensor->Size());
  //  for (size_t i = 0; i < output_tensor->ElementsNum(); i++) {
  //    ASSERT_LE(fabs(output_data[i] - outData[i]), 0.0001);
  //  }
  MS_LOG(INFO) << "Convolution Winograd Test2 Passed";
  delete conv_kernel;
  delete param;
  delete input_tensor;
  delete weight_tensor;
  delete bias_tensor;
  delete output_tensor;
}

int Conv1x1TestInit1(std::vector<tensor::Tensor *> *inputs_, std::vector<tensor::Tensor *> *outputs_,
                     ConvParameter *conv_param, float **correct) {
  tensor::Tensor *in_t =
    new tensor::Tensor(kNumberTypeFloat, {1, 2, 3, 4}, schema::Format_NHWC, static_cast<schema::NodeType>(1));
  in_t->MallocData();
  float in[] = {12.216284, 3.3466918,  15.327419, 5.234958,  0.804376,   9.952188,  14.727955,  -8.080715,
                13.71383,  8.055829,   6.5845337, -9.25232,  -4.24519,   11.550042, 9.262012,   1.2780352,
                6.7263746, -3.9301445, 3.764492,  -8.602078, -3.3558068, 13.619035, -2.6694393, 3.2008505};
  memcpy(in_t->Data(), in, sizeof(float) * 24);
  inputs_->push_back(in_t);

  tensor::Tensor *weight_t =
    new tensor::Tensor(kNumberTypeFloat, {3, 1, 1, 4}, schema::Format_NHWC, static_cast<schema::NodeType>(1));
  weight_t->MallocData();
  float weight[] = {-0.7308652, 0.5257509,  -0.87825793, -1.123181,   -1.2206168, 0.562695,
                    1.5382664,  -0.5020635, 0.8591602,   -0.26410004, 1.1262615,  0.073132955}; /* nhwc */
  memcpy(weight_t->Data(), weight, sizeof(float) * 12);
  inputs_->push_back(weight_t);

  tensor::Tensor *bias_t =
    new tensor::Tensor(kNumberTypeFloat, {3}, schema::Format_NHWC, static_cast<schema::NodeType>(1));
  bias_t->MallocData();
  float bias[] = {2, 2, 2};
  memcpy(bias_t->Data(), bias, sizeof(float) * 3);
  inputs_->push_back(bias_t);

  tensor::Tensor *out_t =
    new tensor::Tensor(kNumberTypeFloat, {1, 2, 3, 3}, schema::Format_NHWC, static_cast<schema::NodeType>(1));
  out_t->MallocData();
  outputs_->push_back(out_t);

  *correct = (float *)malloc(out_t->ElementsNum() * sizeof(float));
  float co[] = {2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 2., 1.3731456, 1.6877825, 12.427691, 2., 2., 2.};
  memcpy(*correct, co, out_t->ElementsNum() * sizeof(float));

  conv_param->kernel_h_ = conv_param->kernel_w_ = 1;
  conv_param->stride_h_ = conv_param->stride_w_ = 2;
  conv_param->dilation_h_ = conv_param->dilation_w_ = 1;
  conv_param->pad_h_ = conv_param->pad_w_ = 1;
  conv_param->is_relu_ = false;
  conv_param->is_relu6_ = false;
  return out_t->ElementsNum();
}

TEST_F(TestConvolutionFp32, Conv1x1Test1) {
  std::vector<tensor::Tensor *> inputs_;
  std::vector<tensor::Tensor *> outputs_;
  auto conv_param = new ConvParameter();
  lite::Context *ctx = new lite::Context();
  ctx->threadNum = 2;
  float *correct;
  int total_size = Conv1x1TestInit1(&inputs_, &outputs_, conv_param, &correct);
  kernel::Convolution1x1CPUKernel *conv1x1 =
    new kernel::Convolution1x1CPUKernel((OpParameter *)conv_param, inputs_, outputs_, ctx);

  conv1x1->Init();
  conv1x1->Run();

  CompareOutputData((float *)outputs_[0]->Data(), correct, total_size, 0.0001);
}

int Conv1x1TestInit2(std::vector<tensor::Tensor *> *inputs_, std::vector<tensor::Tensor *> *outputs_,
                     ConvParameter *conv_param, float **correct) {
  system("cp ../../../../../mindspore/tests/ut/cpp/kernel/cpu/arm/test_data/conv/conv1x1fp32_* ./");

  size_t buffer_size;
  tensor::Tensor *in_t =
    new tensor::Tensor(kNumberTypeFloat, {1, 300, 300, 24}, schema::Format_NHWC, static_cast<schema::NodeType>(1));
  in_t->MallocData();
  std::string input_path = "./conv1x1fp32_input1_nhwc.bin";
  auto in = reinterpret_cast<float *>(mindspore::lite::ReadFile(input_path.c_str(), &buffer_size));
  memcpy(in_t->Data(), in, buffer_size);
  inputs_->push_back(in_t);

  tensor::Tensor *weight_t =
    new tensor::Tensor(kNumberTypeFloat, {40, 1, 1, 24}, schema::Format_NHWC, static_cast<schema::NodeType>(1));
  weight_t->MallocData();
  std::string weight_path = "./conv1x1fp32_weight1_nhwc.bin";
  auto weight = reinterpret_cast<float *>(mindspore::lite::ReadFile(weight_path.c_str(), &buffer_size));
  memcpy(weight_t->Data(), weight, buffer_size);
  inputs_->push_back(weight_t);

  tensor::Tensor *bias_t =
    new tensor::Tensor(kNumberTypeFloat, {40}, schema::Format_NHWC, static_cast<schema::NodeType>(1));
  bias_t->MallocData();
  std::string bias_path = "./conv1x1fp32_bias1_nhwc.bin";
  auto bias = mindspore::lite::ReadFile(bias_path.c_str(), &buffer_size);
  memcpy(bias_t->Data(), bias, buffer_size);
  inputs_->push_back(bias_t);

  tensor::Tensor *out_t =
    new tensor::Tensor(kNumberTypeFloat, {1, 300, 300, 40}, schema::Format_NHWC, static_cast<schema::NodeType>(1));
  out_t->MallocData();
  outputs_->push_back(out_t);

  std::string out_path = "./conv1x1fp32_output1_nhwc.bin";
  auto out_nhwc = mindspore::lite::ReadFile(out_path.c_str(), &buffer_size);
  *correct = (float *)malloc(buffer_size);
  memcpy(*correct, out_nhwc, buffer_size);

  conv_param->kernel_h_ = conv_param->kernel_w_ = 1;
  conv_param->stride_h_ = conv_param->stride_w_ = 1;
  conv_param->dilation_h_ = conv_param->dilation_w_ = 1;
  conv_param->pad_h_ = conv_param->pad_w_ = 0;
  conv_param->is_relu_ = false;
  conv_param->is_relu6_ = false;
  return out_t->ElementsNum();
}

TEST_F(TestConvolutionFp32, Conv1x1Test2) {
  std::vector<tensor::Tensor *> inputs_;
  std::vector<tensor::Tensor *> outputs_;
  auto conv_param = new ConvParameter();
  lite::Context *ctx = new lite::Context();
  ctx->threadNum = 2;
  float *correct;
  int total_size = Conv1x1TestInit2(&inputs_, &outputs_, conv_param, &correct);
  kernel::Convolution1x1CPUKernel *conv1x1 =
    new kernel::Convolution1x1CPUKernel((OpParameter *)conv_param, inputs_, outputs_, ctx);

  CfgThreadPool(4);
  conv1x1->Init();
  conv1x1->Run();
  CompareOutputData((float *)outputs_[0]->Data(), correct, total_size, 0.0001);

  /* running warm up */
  for (int i = 0; i < 3; i++) {
    conv1x1->Run();
  }

  /* running time cost */
  int loop_count = 5;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    conv1x1->Run();
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  uint64_t time_avg = cost / loop_count;
  printf("1x1 average time : %f ms\n", time_avg / 1000.0f);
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
  float out[40] = {0};

  float no[] = {-8.646674,   -5.3524485, 8.56133,     -1.2702886, -2.6201365,  -4.7133026,  1.2270198,   17.954533,
                11.086085,   -7.2591906, -0.11849791, -3.9182835, 11.90631,    0.3088621,   11.196218,   -4.530405,
                -0.47735345, -3.7422307, -7.379536,   -3.4496975, -5.419181,   -0.14518678, -8.15199,    9.464027,
                -8.334226,   14.387108,  8.693133,    8.080041,   -0.30434704, -3.782834,   2.8319538,   7.177942,
                -4.409286,   12.194644,  -7.0295477,  -8.511095,  -5.110127,   -4.992582,   -0.31387085, -2.7594402};
  PostConvFuncFp32(in, out, bias, 5, 8, 5, false, false);
  CompareOutputData(out, no, 40, 0.0001);

  float relu[] = {0,         0,        8.56133,  0,         0,         0,         1.2270198, 17.954533, 11.086085, 0,
                  0,         0,        11.90631, 0.3088621, 11.196218, 0,         0,         0,         0,         0,
                  0,         0,        0,        9.464027,  0,         14.387108, 8.693133,  8.080041,  0,         0,
                  2.8319538, 7.177942, 0,        12.194644, 0,         0,         0,         0,         0,         0};
  PostConvFuncFp32(in, out, bias, 5, 8, 5, true, false);
  CompareOutputData(out, relu, 40, 0.0001);

  float corr_relu6[] = {0, 0, 6, 0, 0, 0, 1.2270198, 6, 6, 0, 0,         0, 6, 0.3088621, 6, 0, 0, 0, 0, 0,
                        0, 0, 0, 6, 0, 6, 6,         6, 0, 0, 2.8319538, 6, 0, 6,         0, 0, 0, 0, 0, 0};
  PostConvFuncFp32(in, out, bias, 5, 8, 5, false, true);
  CompareOutputData(out, corr_relu6, 40, 0.0001);

  float nob_relu[] = {0,         0,         7.5724425, 0,        0,         0,          0.7406984,  16.965645,
                      10.888806, 0,         0,         0,        10.917422, 0.11158327, 11.1863365, 0,
                      0,         0,         0,         0,        0,         0,          0,          9.266748,
                      0,         13.644127, 8.206812,  7.091153, 0,         0,          2.0889723,  6.6916203,
                      0,         11.997365, 0,         0,        0,         0,          0,          0};
  PostConvFuncFp32(in, out, nullptr, 5, 8, 5, true, false);
  CompareOutputData(out, nob_relu, 40, 0.0001);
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
  float corr[] = {-8.646674,   -5.3524485, 8.56133,     -1.2702886, -2.6201365,  -4.7133026,  1.2270198,   17.954533,
                  11.086085,   -7.2591906, -0.11849791, -3.9182835, 11.90631,    0.3088621,   11.196218,   -4.530405,
                  -0.47735345, -3.7422307, -7.379536,   -3.4496975, -5.419181,   -0.14518678, -8.15199,    9.464027,
                  -8.334226,   14.387108,  8.693133,    8.080041,   -0.30434704, -3.782834,   2.8319538,   7.177942,
                  -4.409286,   12.194644,  -7.0295477,  -8.511095,  -5.110127,   -4.992582,   -0.31387085, -2.7594402};
  float out[40] = {0};

  int thread_count_ = 2;
  int thread_oc4_stride_ = 1;
  int output_channel = 5;
  int plane_size = 8;

  for (int i = 0; i < thread_count_; i++) {
    int cur_oc = MSMIN(thread_oc4_stride_ * 4, output_channel - i * thread_oc4_stride_ * 4);
    if (cur_oc <= 0) break;
    PostConvFuncFp32(in + thread_oc4_stride_ * i * 8 * 4, out + i * i * thread_oc4_stride_ * 4,
                     bias + i * thread_oc4_stride_ * 4, cur_oc, plane_size, output_channel, false, false);
  }

  CompareOutputData(out, corr, 40, 0.0001);
}





TEST_F(TestConvolutionFp32, ConvFp32FilterGrad) {
  // prepare stage
  auto conv_param = new ConvParameter();
  
  InitConvParamGroup1FP32(conv_param);


  size_t dy_size;
  std::string dy_path = "./test_data/conv/convfp32_dy_1_28_28_32.bin";
  auto dy_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(dy_path.c_str(), &dy_size));
  std::vector<int> dim_dy({1,28,28,32});
  tensor::Tensor dy_tensor(TypeId::kNumberTypeFloat32, dim_dy);
  dy_tensor.SetData(dy_data);
  
  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  size_t output_data_size =
    conv_param->output_channel_ * conv_param->kernel_h_ * conv_param->kernel_w_ * conv_param->input_channel_;

  size_t input_size;
  std::string input_path = "./test_data/conv/convfp32_x_1_28_28_3.bin";
  auto input_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));
  std::vector<int> dim_x({1,28,28,3});
  tensor::Tensor x_tensor(TypeId::kNumberTypeFloat32, dim_x);
  x_tensor.SetData(input_data);


  auto dw_data = new float[output_data_size];
  std::vector<int> dim_dw({32,3,3,3});
  tensor::Tensor dw_tensor( TypeId::kNumberTypeFloat32, dim_dw);
  dw_tensor.SetData(dw_data);
  std::vector<tensor::Tensor *> inputs = {&dy_tensor, &x_tensor};
  std::vector<tensor::Tensor *> outputs = {&dw_tensor};

  kernel::KernelKey desc = { kernel::kCPU , schema::PrimitiveType_Conv2DGradFilter };
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  auto kernel = creator(inputs, outputs, (OpParameter*)conv_param, NULL, desc);


  // warm up loop
  for (int i = 0; i < 3; i++) {
    kernel->Run();
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    kernel->Run();
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);


  std::string output_path = "./test_data/conv/convfp32_dw_32_3_3_3.bin";
  auto res = lite::CompareRelativeOutput(dw_data, output_path);

  EXPECT_EQ(res, 0);

  //delete input_data;
  //delete dy_data; 
  //delete [] dw_data;
  delete kernel;
  delete conv_param;
  MS_LOG(INFO) << "TestConvolutionFp32 Filter Grad passed";
}

TEST_F(TestConvolutionFp32, ConvFp32InputGrad) {
  // prepare stage
  auto conv_param = new ConvParameter();
  InitConvParamGroup1FP32(conv_param);

  size_t dy_size;
  std::string dy_path = "./test_data/conv/convfp32_dy_1_28_28_32.bin";
  auto dy_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(dy_path.c_str(), &dy_size));
  std::vector<int> dim_dy({1,28,28,32});
  tensor::Tensor dy_tensor(TypeId::kNumberTypeFloat32, dim_dy);
  dy_tensor.SetData(dy_data);


  size_t w_size;
  std::string w_path = "./test_data/conv/convfp32_w_32_3_3_3.bin";
  auto w_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(w_path.c_str(), &w_size));
  std::vector<int> dim_dw({32,3,3,3});
  tensor::Tensor w_tensor(TypeId::kNumberTypeFloat32, dim_dw);
  w_tensor.SetData(w_data);

  size_t output_data_size =
    conv_param->input_batch_ * conv_param->input_h_ * conv_param->input_w_ * conv_param->input_channel_;  
  auto dx_data = new float[output_data_size];
  std::vector<int> dim_dx({1,28,28,3});
  tensor::Tensor dx_tensor( TypeId::kNumberTypeFloat32, dim_dx);
  dx_tensor.SetData(dx_data);


  std::vector<tensor::Tensor *> inputs = {&dy_tensor, &w_tensor};
  std::vector<tensor::Tensor *> outputs = {&dx_tensor};
  // runtime part

  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  
  kernel::KernelKey desc = { kernel::kCPU , schema::PrimitiveType_Conv2DGradInput };
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  auto kernel = creator(inputs, outputs, (OpParameter*)conv_param, NULL, desc);


  // warm up loop
  for (int i = 0; i < 3; i++) {
    kernel->Run();
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    kernel->Run();
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);


  std::string output_path = "./test_data/conv/convfp32_dx_1_28_28_3.bin";
  auto res = lite::CompareRelativeOutput(dx_data, output_path);
  EXPECT_EQ(res, 0);

  delete kernel;
  delete conv_param;
  MS_LOG(INFO) << "TestConvolutionFp32 Filter Grad passed";
}


TEST_F(TestConvolutionFp32, ConvFp32GroupFilterGrad) {
  // prepare stage
  auto conv_param = new ConvParameter();
  InitConvParamGroup3FP32(conv_param);
  


  size_t dy_size;
  std::string dy_path = "./test_data/conv/convfp32_dy_g3_1_28_28_18.bin";
  auto dy_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(dy_path.c_str(), &dy_size));
  std::vector<int> dim_dy({1,28,28,18});
  tensor::Tensor dy_tensor(TypeId::kNumberTypeFloat32, dim_dy);
  dy_tensor.SetData(dy_data);
  
  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  size_t output_data_size =
    conv_param->output_channel_ * conv_param->kernel_h_ * conv_param->kernel_w_ * conv_param->input_channel_ / conv_param->group_;

  size_t input_size;
  std::string input_path = "./test_data/conv/convfp32_x_g3_1_28_28_3.bin";
  auto input_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));
  std::vector<int> dim_x({1,28,28,3});
  tensor::Tensor x_tensor(TypeId::kNumberTypeFloat32, dim_x);
  x_tensor.SetData(input_data);


  auto dw_data = new float[output_data_size];
  std::vector<int> dim_dw({18,3,3,1});
  tensor::Tensor dw_tensor( TypeId::kNumberTypeFloat32, dim_dw);
  dw_tensor.SetData(dw_data);
  std::vector<tensor::Tensor *> inputs = {&dy_tensor, &x_tensor};
  std::vector<tensor::Tensor *> outputs = {&dw_tensor};


  kernel::KernelKey desc = { kernel::kCPU , schema::PrimitiveType_Conv2DGradFilter };
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  auto kernel = creator(inputs, outputs, (OpParameter*)conv_param, NULL, desc);



  // warm up loop
  for (int i = 0; i < 3; i++) {
    kernel->Run();
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    kernel->Run();
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);


  std::string output_path = "./test_data/conv/convfp32_dw_g3_18_3_3_3.bin";
  auto res = lite::CompareRelativeOutput(dw_data, output_path);
  EXPECT_EQ(res, 0);

  //delete input_data;
  //delete dy_data; 
  //delete [] dw_data;
  delete kernel;
  delete conv_param;
  MS_LOG(INFO) << "TestConvolutionFp32 Filter Grad passed";
}

TEST_F(TestConvolutionFp32, ConvFp32GroupInputGrad) {
  // prepare stage
  auto conv_param = new ConvParameter();
  InitConvParamGroup3FP32(conv_param);
  
  size_t dy_size;
  std::string dy_path = "./test_data/conv/convfp32_dy_g3_1_28_28_18.bin";
  auto dy_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(dy_path.c_str(), &dy_size));
  std::vector<int> dim_dy({1,28,28,18});
  tensor::Tensor dy_tensor(TypeId::kNumberTypeFloat32, dim_dy);
  dy_tensor.SetData(dy_data);


  size_t w_size;
  std::string w_path = "./test_data/conv/convfp32_w_g3_18_3_3_3.bin";
  auto w_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(w_path.c_str(), &w_size));
  std::vector<int> dim_dw({18,3,3,1});
  tensor::Tensor w_tensor(TypeId::kNumberTypeFloat32, dim_dw);
  w_tensor.SetData(w_data);

  size_t output_data_size =
    conv_param->input_batch_ * conv_param->input_h_ * conv_param->input_w_ * conv_param->input_channel_;  
  auto dx_data = new float[output_data_size];
  std::vector<int> dim_dx({1,28,28,3});
  tensor::Tensor dx_tensor( TypeId::kNumberTypeFloat32, dim_dx);
  dx_tensor.SetData(dx_data);


  std::vector<tensor::Tensor *> inputs = {&dy_tensor, &w_tensor};
  std::vector<tensor::Tensor *> outputs = {&dx_tensor};
  // runtime part

  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  

  kernel::KernelKey desc = { kernel::kCPU , schema::PrimitiveType_Conv2DGradInput };
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  auto kernel = creator(inputs, outputs, (OpParameter*)conv_param, NULL, desc);


  // warm up loop
  for (int i = 0; i < 3; i++) {
    kernel->Run();
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    kernel->Run();
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

                                              
  std::string output_path = "./test_data/conv/convfp32_dx_g3_1_28_28_3.bin";
  auto res = lite::CompareRelativeOutput(dx_data, output_path);
  EXPECT_EQ(res, 0);

  delete kernel;
  delete conv_param;
  MS_LOG(INFO) << "TestConvolutionFp32 Filter Grad passed";
}


TEST_F(TestConvolutionFp32, ConvFp32GroupDilationFilterGrad) {
  // prepare stage
  auto conv_param = new ConvParameter();
  
  InitConvParamGroup3Dilation2FP32(conv_param);
  

  size_t dy_size;
  std::string dy_path = "./test_data/conv/convfp32_dy_g3_d2_1_26_26_18.bin";
  auto dy_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(dy_path.c_str(), &dy_size));
  std::vector<int> dim_dy({1,26,26,18});
  tensor::Tensor dy_tensor(TypeId::kNumberTypeFloat32, dim_dy);
  dy_tensor.SetData(dy_data);
  
  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  size_t output_data_size =
    conv_param->output_channel_ * conv_param->kernel_h_ * conv_param->kernel_w_ * conv_param->input_channel_ / conv_param->group_;

  size_t input_size;
  std::string input_path = "./test_data/conv/convfp32_x_g3_d2_1_28_28_3.bin";
  auto input_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));
  std::vector<int> dim_x({1,28,28,3});
  tensor::Tensor x_tensor(TypeId::kNumberTypeFloat32, dim_x);
  x_tensor.SetData(input_data);


  auto dw_data = new float[output_data_size];
  std::vector<int> dim_dw({18,3,3,1});
  tensor::Tensor dw_tensor( TypeId::kNumberTypeFloat32, dim_dw);
  dw_tensor.SetData(dw_data);
  std::vector<tensor::Tensor *> inputs = {&dy_tensor, &x_tensor};
  std::vector<tensor::Tensor *> outputs = {&dw_tensor};



  kernel::KernelKey desc = { kernel::kCPU , schema::PrimitiveType_Conv2DGradFilter };
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  auto kernel = creator(inputs, outputs, (OpParameter*)conv_param, NULL, desc);

  // warm up loop
  for (int i = 0; i < 3; i++) {
    kernel->Run();
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    kernel->Run();
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);


  std::string output_path = "./test_data/conv/convfp32_dw_g3_d2_18_3_3_3.bin";
  auto res = lite::CompareRelativeOutput(dw_data, output_path);
  EXPECT_EQ(res, 0);
  //delete input_data;
  //delete dy_data; 
  //delete [] dw_data;
  delete kernel;
  delete conv_param;
  MS_LOG(INFO) << "TestConvolutionFp32 Filter Grad passed";
}

TEST_F(TestConvolutionFp32, ConvFp32GroupDilationInputGrad) {
  // prepare stage
  auto conv_param = new ConvParameter();
  InitConvParamGroup3Dilation2FP32(conv_param);git 
  

  size_t dy_size;
  std::string dy_path = "./test_data/conv/convfp32_dy_g3_d2_1_26_26_18.bin";
  auto dy_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(dy_path.c_str(), &dy_size));
  std::vector<int> dim_dy({1,26,26,18});
  tensor::Tensor dy_tensor(TypeId::kNumberTypeFloat32, dim_dy);
  dy_tensor.SetData(dy_data);

  size_t w_size;
  std::string w_path = "./test_data/conv/convfp32_w_g3_d2_18_3_3_3.bin";
  auto w_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(w_path.c_str(), &w_size));
  std::vector<int> dim_w({18,3,3,1});
  tensor::Tensor w_tensor(TypeId::kNumberTypeFloat32, dim_w);
  w_tensor.SetData(w_data);

  size_t output_data_size =
    conv_param->input_batch_ * conv_param->input_h_ * conv_param->input_w_ * conv_param->input_channel_;  
  auto dx_data = new float[output_data_size];
  std::vector<int> dim_dx({1,28,28,3});
  tensor::Tensor dx_tensor( TypeId::kNumberTypeFloat32, dim_dx);
  dx_tensor.SetData(dx_data);


  std::vector<tensor::Tensor *> inputs = {&dy_tensor, &w_tensor};
  std::vector<tensor::Tensor *> outputs = {&dx_tensor};
  // runtime part

  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  

  kernel::KernelKey desc = { kernel::kCPU , schema::PrimitiveType_Conv2DGradInput };
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  auto kernel = creator(inputs, outputs, (OpParameter*)conv_param, NULL, desc);

  // warm up loop
  for (int i = 0; i < 3; i++) {
    kernel->Run();
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    kernel->Run();
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

                                              
  std::string output_path = "./test_data/conv/convfp32_dx_g3_d2_1_28_28_3.bin";
  auto res = lite::CompareRelativeOutput(dx_data, output_path);
  EXPECT_EQ(res, 0);

  delete kernel;
  delete conv_param;
  MS_LOG(INFO) << "TestConvolutionFp32 Filter Grad passed";
}




TEST_F(TestConvolutionFp32, ConvGroupDilation) {
  // prepare stage
  auto conv_param = new ConvParameter();
  InitConvParamGroup3Dilation2FP32(conv_param);
  

  size_t x_size;
  std::string x_path = "./test_data/conv/convfp32_x_g3_d2_1_28_28_3.bin";
  auto x_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(x_path.c_str(), &x_size));
  std::vector<int> dim_x({1,28,28,3});
  tensor::Tensor x_tensor(TypeId::kNumberTypeFloat32, dim_x);
  x_tensor.SetData(x_data);

  size_t w_size;
  std::string w_path = "./test_data/conv/convfp32_w_g3_d2_18_3_3_3.bin";
  auto w_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(w_path.c_str(), &w_size));
  std::vector<int> dim_w({18,3,3,1});
  tensor::Tensor w_tensor(TypeId::kNumberTypeFloat32, dim_w);
  w_tensor.SetData(w_data);

  size_t output_data_size =
    conv_param->output_batch_ * conv_param->output_h_ * conv_param->output_w_ * conv_param->output_channel_;  
  auto y_data = new float[output_data_size];
  std::vector<int> dim_y({1,26,26,18});
  tensor::Tensor y_tensor( TypeId::kNumberTypeFloat32, dim_y);
  y_tensor.SetData(y_data);


  std::vector<tensor::Tensor *> inputs = {&x_tensor, &w_tensor};
  std::vector<tensor::Tensor *> outputs = {&y_tensor};
  // runtime part

  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  

  lite::Context context;;
  context.deviceCtx.type = lite::DT_CPU;
  context.threadNum = 1;

  kernel::KernelKey desc = { kernel::kCPU , schema::PrimitiveType_Conv2D };
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  auto kernel = creator(inputs, outputs, (OpParameter*)conv_param, &context, desc);


  kernel->train();
  EXPECT_EQ(kernel->is_train(), 1);

  // warm up loop
  for (int i = 0; i < 3; i++) {
    kernel->Run();
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    kernel->Run();
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

                                              
  std::string output_path = "./test_data/conv/convfp32_y_g3_d2_1_26_26_18.bin";
  auto res = lite::CompareRelativeOutput(y_data, output_path);
  EXPECT_EQ(res, 0);

  delete kernel;
  delete conv_param;

  MS_LOG(INFO) << "TestConvolutionFp32 Filter Grad passed";
}


}  // namespace mindspore
