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
#include "mindspore/lite/schema/inner/model_generated.h"
#include "mindspore/lite/include/model.h"
#include "include/lite_session.h"
#include "mindspore/lite/src/backend/arm/fp32/convolution_winograd.h"
#include "mindspore/lite/src/backend/arm/fp32/convolution.h"
#include "mindspore/lite/src/backend/arm/fp32/convolution_3x3.h"
#include "mindspore/lite/src/backend/arm/fp32/convolution_1x1.h"
#include "mindspore/lite/src/backend/arm/opclib/conv.h"
#include "mindspore/lite/src/backend/arm/opclib/strassen_matmul.h"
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
  conv_param->is_relu_ = false;
  conv_param->is_relu6_ = false;
  conv_param->thread_num_ = 1;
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
  memset(packed_weight, 0, k_h * k_w * ic4 * C4NUM * oc8 * C8NUM * sizeof(float));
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
    Conv3x3Fp32(new_input_data, transformed_weight_data, bias_data, tmp_out, tile_buffer, block_unit_buffer,
                tmp_dst_buffer, 0, conv_param);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    Conv3x3Fp32(new_input_data, transformed_weight_data, bias_data, tmp_out, tile_buffer, block_unit_buffer,
                tmp_dst_buffer, 0, conv_param);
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
                0, conv_param);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    Conv3x3Fp32(input_data, transformed_weight_data, bias_data, tmp_out, tile_buffer, block_unit_buffer, tmp_dst_buffer,
                0, conv_param);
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

TEST_F(TestConvolutionFp32, ConvWinogradNode1) {
  auto meta_graph = std::make_shared<schema::MetaGraphT>();
  meta_graph->name = "graph";

  auto node = std::make_unique<schema::CNodeT>();
  node->inputIndex = {0, 1};
  node->outputIndex = {2};
  node->primitive = std::make_unique<schema::PrimitiveT>();
  node->primitive->value.type = schema::PrimitiveType_Conv2D;
  auto primitive = new schema::Conv2DT;
  primitive->channelIn = 24;
  primitive->channelOut = 24;
  primitive->format = schema::Format_NHWC;
  primitive->strideH = 1;
  primitive->strideW = 1;
  primitive->kernelH = 2;
  primitive->kernelW = 2;
  primitive->dilateH = 1;
  primitive->dilateW = 1;
  primitive->padLeft = 0;
  primitive->padUp = 0;
  primitive->padRight = 0;
  primitive->padDown = 0;
  node->primitive->value.value = primitive;
  node->name = "Conv2D";
  meta_graph->nodes.emplace_back(std::move(node));
  meta_graph->inputIndex = {0};
  meta_graph->outputIndex = {2};

  auto input0 = std::make_unique<schema::TensorT>();
  input0->nodeType = schema::NodeType::NodeType_ValueNode;
  input0->format = schema::Format_NHWC;
  input0->dataType = TypeId::kNumberTypeFloat32;
  input0->dims = {1, 128, 128, 24};
  input0->offset = -1;
  meta_graph->allTensors.emplace_back(std::move(input0));

  auto weight = std::make_unique<schema::TensorT>();
  weight->nodeType = schema::NodeType::NodeType_ValueNode;
  weight->format = schema::Format_KHWC;
  weight->dataType = TypeId::kNumberTypeFloat32;
  weight->dims = {24, 2, 2, 24};

  auto buf = new char *[1];
  //================================================================
  size_t weight_size;
  std::string weight_path = "./test_data/conv/convfp32_weight_24_3_3_24.bin";
  ReadFile(weight_path.c_str(), &weight_size, buf);
  ASSERT_NE(nullptr, buf[0]);
  auto weight_data_temp = reinterpret_cast<float *>(buf[0]);
  ASSERT_NE(nullptr, weight_data_temp);
  weight->data.resize(sizeof(float) * 24 * 2 * 2 * 24);

  //================================================================
  memcpy(weight->data.data(), weight_data_temp, weight_size);
  weight->offset = -1;
  meta_graph->allTensors.emplace_back(std::move(weight));

  auto output = std::make_unique<schema::TensorT>();
  output->nodeType = schema::NodeType::NodeType_Parameter;
  output->format = schema::Format_NHWC;
  output->dataType = TypeId::kNumberTypeFloat32;
  output->dims = {1, 127, 127, 24};
  output->offset = -1;
  meta_graph->allTensors.emplace_back(std::move(output));

  flatbuffers::FlatBufferBuilder builder(1024);
  auto offset = schema::MetaGraph::Pack(builder, meta_graph.get());
  builder.Finish(offset);
  size_t size = builder.GetSize();
  const char *content = (char *)builder.GetBufferPointer();

  auto model = lite::Model::Import(content, size);
  ASSERT_NE(nullptr, model);
  meta_graph.reset();
  content = nullptr;
  auto context = new lite::Context;
  context->cpuBindMode = lite::NO_BIND;
  context->deviceCtx.type = lite::DT_CPU;
  context->threadNum = 4;
  auto session = session::LiteSession::CreateSession(context);
  ASSERT_NE(nullptr, session);
  auto ret = session->CompileGraph(model.get());
  ASSERT_EQ(lite::RET_OK, ret);
  auto inputs = session->GetInputs();
  ASSERT_EQ(inputs.size(), 1);
  auto inTensor = inputs.front();
  ASSERT_NE(nullptr, inTensor);
  auto data = inTensor->MutableData();
  //===================================================
  size_t input_size;
  std::string input_path = "./test_data/conv/convfp32_input_1_128_128_24.bin";
  ReadFile(input_path.c_str(), &input_size, buf);
  ASSERT_NE(nullptr, buf[0]);
  auto input_data = reinterpret_cast<float *>(buf[0]);
  ASSERT_NE(nullptr, input_data);
  //===================================================
  ASSERT_EQ(input_size, inTensor->Size());
  memcpy(data, input_data, input_size);
  ret = session->RunGraph();
  ASSERT_EQ(lite::RET_OK, ret);
  auto outputs = session->GetOutputs();
  ASSERT_EQ(outputs.size(), 1);
  auto outTensor = outputs.front();
  ASSERT_NE(nullptr, outTensor);
  ASSERT_EQ(127 * 127 * 24, outTensor->ElementsNum());
  ASSERT_EQ(TypeId::kNumberTypeFloat32, outTensor->data_type());
  auto *outData = reinterpret_cast<float *>(outTensor->MutableData());
  ASSERT_NE(nullptr, outData);
  //===================================================
  size_t output_size;
  std::string output_path = "./test_data/conv/convfp32_out_1_127_127_24.bin";
  ReadFile(output_path.c_str(), &output_size, buf);
  ASSERT_NE(nullptr, buf[0]);
  auto output_data = reinterpret_cast<float *>(buf[0]);
  ASSERT_NE(nullptr, output_data);
  //===================================================
  ASSERT_EQ(output_size, outTensor->Size());
  for (size_t i = 0; i < outTensor->ElementsNum(); i++) {
    ASSERT_LE(fabs(output_data[i] - outData[i]), 0.0001);
  }
  MS_LOG(INFO) << "Convolution Winograd Node Test Passed";
}

TEST_F(TestConvolutionFp32, ConvWinogradNode2) {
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
  ctx.threadNum = 1;
  ctx.allocator = std::make_shared<lite::DefaultAllocator>();
  const lite::Context ctx2 = (const lite::Context)ctx;

  MS_LOG(INFO) << "create Cpu Kernel";
  auto conv_kernel =
    new kernel::ConvolutionWinogradCPUKernel(reinterpret_cast<OpParameter *>(param), inputs, outputs, &ctx2, 3);
  conv_kernel->Init();

  MS_LOG(INFO) << "conv_kernel->Run()";
  conv_kernel->Run();
  auto *outData = reinterpret_cast<float *>(output_tensor->Data());
  ASSERT_NE(nullptr, outData);

  auto buf = new char *[1];
  size_t output_size;
  std::string output_path = "./test_data/conv/convfp32_out_1_127_127_24.bin";
  ReadFile(output_path.c_str(), &output_size, buf);
  ASSERT_NE(nullptr, buf[0]);
  auto output_data = reinterpret_cast<float *>(buf[0]);
  ASSERT_NE(nullptr, output_data);

  std::string out_save_path = "./test_data/conv/winograd_out.bin";
  lite::CompareOutput(outData, output_path);
  lite::WriteToBin(out_save_path, outData, output_size);
  //===================================================
  ASSERT_EQ(output_size, output_tensor->Size());
  //  for (size_t i = 0; i < output_tensor->ElementsNum(); i++) {
  //    ASSERT_LE(fabs(output_data[i] - outData[i]), 0.0001);
  //  }
  MS_LOG(INFO) << "Convolution Winograd Node Test Passed";
  delete conv_kernel;
  delete param;
  delete input_tensor;
  delete weight_tensor;
  delete bias_tensor;
  delete output_tensor;
}

int Conv1x1TestInit1(std::vector<tensor::Tensor *> *inputs_, std::vector<tensor::Tensor *> *outputs_,
                     ConvParameter *conv_param, float **correct) {
  int total_size = 24;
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
    new tensor::Tensor(kNumberTypeFloat, {1, 2, 3, 3}, schema::Format_NC4HW4, static_cast<schema::NodeType>(1));
  out_t->MallocData();
  outputs_->push_back(out_t);

  *correct = (float *)malloc(total_size * sizeof(float)); /* nc4hw4 */
  float co[] = {2., 2., 2., 0, 2.,        2.,        2.,        0, 2., 2., 2., 0,
                2., 2., 2., 0, 1.3731456, 1.6877825, 12.427691, 0, 2., 2., 2., 0};
  memcpy(*correct, co, total_size * sizeof(float));

  conv_param->input_h_ = 2;
  conv_param->input_w_ = 3;
  conv_param->input_channel_ = 4;

  conv_param->output_h_ = 2;
  conv_param->output_w_ = 3;
  conv_param->output_channel_ = 3;

  conv_param->input_batch_ = conv_param->output_batch_ = 1;
  conv_param->kernel_h_ = conv_param->kernel_w_ = 1;
  conv_param->stride_h_ = conv_param->stride_w_ = 2;
  conv_param->dilation_h_ = conv_param->dilation_w_ = 1;
  conv_param->pad_h_ = conv_param->pad_w_ = 1;
  conv_param->is_relu_ = false;
  conv_param->is_relu6_ = false;
  return total_size;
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

  EXPECT_EQ(0, lite::CompareOutputData((float *)outputs_[0]->Data(), correct, total_size));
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
  auto bias = reinterpret_cast<float *>(mindspore::lite::ReadFile(bias_path.c_str(), &buffer_size));
  memcpy(bias_t->Data(), bias, buffer_size);
  inputs_->push_back(bias_t);

  tensor::Tensor *out_t =
    new tensor::Tensor(kNumberTypeFloat, {1, 300, 300, 40}, schema::Format_NC4HW4, static_cast<schema::NodeType>(1));
  out_t->MallocData();
  outputs_->push_back(out_t);

  *correct = (float *)malloc(1 * 40 * 300 * 300 * sizeof(float)); /* nc4hw4 */
  std::string out_path = "./conv1x1fp32_output1_nhwc.bin";
  auto out_nhwc = reinterpret_cast<float *>(mindspore::lite::ReadFile(out_path.c_str(), &buffer_size));
  PackNHWCToNC4HW4Fp32(out_nhwc, *correct, 1, 90000, 40);

  conv_param->input_h_ = 300;
  conv_param->input_w_ = 300;
  conv_param->input_channel_ = 24;

  conv_param->output_h_ = 300;
  conv_param->output_w_ = 300;
  conv_param->output_channel_ = 40;

  conv_param->input_batch_ = conv_param->output_batch_ = 1;
  conv_param->kernel_h_ = conv_param->kernel_w_ = 1;
  conv_param->stride_h_ = conv_param->stride_w_ = 1;
  conv_param->dilation_h_ = conv_param->dilation_w_ = 1;
  conv_param->pad_h_ = conv_param->pad_w_ = 0;
  conv_param->is_relu_ = false;
  conv_param->is_relu6_ = false;
  return 1 * 40 * 300 * 300;
}

TEST_F(TestConvolutionFp32, Conv1x1Test2) {
  std::vector<tensor::Tensor *> inputs_;
  std::vector<tensor::Tensor *> outputs_;
  auto conv_param = new ConvParameter();
  lite::Context *ctx = new lite::Context();
  ctx->threadNum = 4;
  float *correct;
  int total_size = Conv1x1TestInit2(&inputs_, &outputs_, conv_param, &correct);
  kernel::Convolution1x1CPUKernel *conv1x1 =
    new kernel::Convolution1x1CPUKernel((OpParameter *)conv_param, inputs_, outputs_, ctx);

  CfgThreadPool(2);
  conv1x1->Init();
  conv1x1->Run();
  EXPECT_EQ(0, lite::CompareOutputData((float *)outputs_[0]->Data(), correct, total_size));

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
  PostConvFuncFp32C4(out, bias, 2, 8, false, false);
  EXPECT_EQ(0, lite::CompareOutputData(out, corr_no, 64));

  float corr_relu[] = {
    0, 0,         8.56133, 0, 0, 1.2270198, 17.954533, 11.086085, 0,        0,        11.90631, 0.3088621, 0,
    0, 0,         0,       0, 0, 0,         9.464027,  14.387108, 8.693133, 8.080041, 0,        2.8319538, 7.177942,
    0, 12.194644, 0,       0, 0, 0,         0,         0,         0,        0,        0,        0,         0,
    0, 11.196218, 0,       0, 0, 0,         0,         0,         0,        0,        0,        0,         0,
    0, 0,         0,       0, 0, 0,         0,         0,         0,        0,        0,        0};
  memcpy(out, in, 64 * 4);
  PostConvFuncFp32C4(out, bias, 2, 8, true, false);
  EXPECT_EQ(0, lite::CompareOutputData(out, corr_relu, 64));

  float corr_relu6[] = {0, 0, 6,         0, 0, 1.2270198, 6, 6, 0, 0, 6, 0.3088621, 0, 0, 0, 0, 0, 0, 0, 6, 6, 6,
                        6, 0, 2.8319538, 6, 0, 6,         0, 0, 0, 0, 0, 0,         0, 0, 0, 0, 0, 0, 6, 0, 0, 0,
                        0, 0, 0,         0, 0, 0,         0, 0, 0, 0, 0, 0,         0, 0, 0, 0, 0, 0, 0, 0};
  memcpy(out, in, 64 * 4);
  PostConvFuncFp32C4(out, bias, 2, 8, false, true);
  EXPECT_EQ(0, lite::CompareOutputData(out, corr_relu6, 64));

  float corr_nob_relu[] = {
    0, 0, 7.5724425, 0, 0, 0.7406984, 16.965645, 10.888806, 0,        0, 10.917422, 0.11158327, 0,          0,
    0, 0, 0,         0, 0, 9.266748,  13.644127, 8.206812,  7.091153, 0, 2.0889723, 6.6916203,  0,          11.997365,
    0, 0, 0,         0, 0, 0,         0,         0,         0,        0, 0,         0,          11.1863365, 0,
    0, 0, 0,         0, 0, 0,         0,         0,         0,        0, 0,         0,          0,          0,
    0, 0, 0,         0, 0, 0,         0,         0};
  memcpy(out, in, 64 * 4);
  PostConvFuncFp32C4(out, nullptr, 2, 8, true, false);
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
    PostConvFuncFp32C4(in + 8 * C4NUM * thread_oc4_stride_ * i, bias + 4 * i * thread_oc4_stride_, cur_oc4, 8, false,
                       false);
  }
  EXPECT_EQ(0, lite::CompareOutputData(in, corr_no, 64));
}
}  // namespace mindspore
