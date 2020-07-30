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
#include "mindspore/lite/include/context.h"
#include "mindspore/core/utils/log_adapter.h"
#include "common/common_test.h"
#include "src/common/utils.h"
#include "src/common/file_utils.h"
#include "src/runtime/kernel/arm/fp32/pooling.h"
#include "src/runtime/kernel/arm/opclib/fp32/pooling.h"

namespace mindspore {
class TestPoolingFp32 : public mindspore::Common {
 public:
  TestPoolingFp32(){};
};

void InitPoolingParam1FP32(PoolingParameter *pooling_param) {
  pooling_param->input_batch_ = 1;
  pooling_param->input_h_ = 28;
  pooling_param->input_w_ = 28;
  pooling_param->input_channel_ = 3;

  pooling_param->output_batch_ = 1;
  pooling_param->output_h_ = 28;
  pooling_param->output_w_ = 28;
  pooling_param->output_channel_ = 32;

  pooling_param->window_h_ = 3;
  pooling_param->window_w_ = 3;

  pooling_param->stride_h_ = 1;
  pooling_param->stride_w_ = 1;

  pooling_param->pad_u_ = 1;
  pooling_param->pad_d_ = 1;
  pooling_param->pad_l_ = 1;
  pooling_param->pad_r_ = 1;
  pooling_param->thread_num_ = 1;
}

void InitPoolingParam2FP32(PoolingParameter *pooling_param) {
  pooling_param->input_batch_ = 1;
  pooling_param->input_h_ = 128;
  pooling_param->input_w_ = 128;
  pooling_param->input_channel_ = 24;

  pooling_param->output_batch_ = 1;
  pooling_param->output_h_ = 128;
  pooling_param->output_w_ = 128;
  pooling_param->output_channel_ = 24;

  pooling_param->window_h_ = 3;
  pooling_param->window_w_ = 3;

  pooling_param->stride_h_ = 1;
  pooling_param->stride_w_ = 1;

  pooling_param->pad_u_ = 1;
  pooling_param->pad_d_ = 1;
  pooling_param->pad_l_ = 1;
  pooling_param->pad_r_ = 1;
}

TEST_F(TestPoolingFp32, AvgPoolingFp32) {
  // prepare stage
  auto pooling_param = new PoolingParameter();
  InitPoolingParam1FP32(pooling_param);

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  size_t output_data_size =
    pooling_param->output_batch_ * pooling_param->output_channel_ * pooling_param->output_h_ * pooling_param->output_w_;

  size_t input_size;
  std::string input_path = "./test_data/conv/convfp32_input_1_28_28_3.bin";
  auto input_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));

  auto output_data = new float[output_data_size];
  // warm up loop
  for (int i = 0; i < 3; i++) {
    AvgPooling(input_data, output_data, pooling_param, 0);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    AvgPooling(input_data, output_data, pooling_param, 0);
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
  std::string output_path = "./test_data/pooling/avgpoolingfp32_out_1_28_28_3.bin";
  lite::CompareOutput(output_data, output_path);

  delete input_data;
  delete[] output_data;
  delete pooling_param;
  MS_LOG(INFO) << "TestAvgPoolingFp32 passed";
}

TEST_F(TestPoolingFp32, AvgPoolingFp32Kernel) {
  // prepare stage
  auto pooling_param = new PoolingParameter();
  InitPoolingParam2FP32(pooling_param);
  pooling_param->avg_pooling_ = true;

  MS_LOG(INFO) << "create Tensors";
  std::vector<int> input_shape = {pooling_param->input_batch_, pooling_param->input_h_, pooling_param->input_w_,
                                  pooling_param->input_channel_};
  std::vector<int> output_shape = {pooling_param->output_batch_, pooling_param->output_h_, pooling_param->output_w_,
                                   pooling_param->output_channel_};
  auto data_type = kNumberTypeFloat32;
  auto tensorType = schema::NodeType_ValueNode;
  auto input_tensor = new lite::tensor::Tensor(data_type, input_shape, schema::Format_NHWC, tensorType);
  auto output_tensor = new lite::tensor::Tensor(data_type, output_shape, schema::Format_NHWC, tensorType);
  input_tensor->MallocData();
  output_tensor->MallocData();
  MS_LOG(INFO) << "initialize data";
  std::vector<std::pair<lite::tensor::Tensor *, std::string>> tensor_file_map = {
    {input_tensor, "./test_data/conv/convfp32_input_1_128_128_24.bin"}};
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

  const std::vector<lite::tensor::Tensor *> inputs{input_tensor};
  const std::vector<lite::tensor::Tensor *> outputs{output_tensor};

  lite::Context ctx;
  ctx.cpuBindMode = lite::NO_BIND;
  ctx.deviceCtx.type = lite::DT_CPU;
  ctx.threadNum = 4;
  ctx.allocator = std::make_shared<lite::DefaultAllocator>();
  const lite::Context ctx2 = (const lite::Context)ctx;

  MS_LOG(INFO) << "create Cpu Kernel";
  auto pool_kernel =
    new kernel::PoolingCPUKernel(reinterpret_cast<OpParameter *>(pooling_param), inputs, outputs, &ctx2);
  pool_kernel->Init();

  MS_LOG(INFO) << "pool_kernel->Run()";
  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg;
  // warm up
  for (int j = 0; j < 3; ++j) {
    pool_kernel->Run();
  }

  auto time_start = mindspore::lite::GetTimeUs();
  int loop_count = 100;
  for (int k = 0; k < loop_count; ++k) {
    pool_kernel->Run();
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
  std::string output_path = "./test_data/pooling/avg_pool_1_128_128_24.bin";
  ReadFile(output_path.c_str(), &output_size, buf);
  ASSERT_NE(nullptr, buf[0]);
  auto output_data = reinterpret_cast<float *>(buf[0]);
  ASSERT_NE(nullptr, output_data);
  lite::CompareOutput(outData, output_path);

  //===================================================
  ASSERT_EQ(output_size, output_tensor->Size());
  for (size_t i = 0; i < output_tensor->ElementsNum(); i++) {
    ASSERT_LE(fabs(output_data[i] - outData[i]), 0.0001);
  }
  MS_LOG(INFO) << "TestAvgPoolingFp32 kernel passed";
  delete pool_kernel;
  delete input_tensor;
  delete output_tensor;
}

TEST_F(TestPoolingFp32, MaxPoolingFp32) {
  // prepare stage
  auto pooling_param = new PoolingParameter();
  InitPoolingParam1FP32(pooling_param);

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  size_t output_data_size =
    pooling_param->output_batch_ * pooling_param->output_channel_ * pooling_param->output_h_ * pooling_param->output_w_;

  size_t input_size;
  std::string input_path = "./test_data/conv/convfp32_input_1_28_28_3.bin";
  auto input_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));

  auto output_data = new float[output_data_size];
  // warm up loop
  for (int i = 0; i < 3; i++) {
    MaxPooling(input_data, output_data, pooling_param, 0);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    MaxPooling(input_data, output_data, pooling_param, 0);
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

  std::string output_path = "./test_data/pooling/maxpoolingfp32_out_1_28_28_3.bin";
  lite::CompareOutput(output_data, output_path);

  delete input_data;
  delete[] output_data;
  delete pooling_param;
  MS_LOG(INFO) << "TestMaxPoolingFp32 passed";
}

TEST_F(TestPoolingFp32, MaxPoolingFp32Kernel) {
  // prepare stage
  auto pooling_param = new PoolingParameter();
  InitPoolingParam2FP32(pooling_param);
  pooling_param->max_pooling_ = true;

  MS_LOG(INFO) << "create Tensors";
  std::vector<int> input_shape = {pooling_param->input_batch_, pooling_param->input_h_, pooling_param->input_w_,
                                  pooling_param->input_channel_};
  std::vector<int> output_shape = {pooling_param->output_batch_, pooling_param->output_h_, pooling_param->output_w_,
                                   pooling_param->output_channel_};
  auto data_type = kNumberTypeFloat32;
  auto tensorType = schema::NodeType_ValueNode;
  auto input_tensor = new lite::tensor::Tensor(data_type, input_shape, schema::Format_NHWC, tensorType);
  auto output_tensor = new lite::tensor::Tensor(data_type, output_shape, schema::Format_NHWC, tensorType);
  input_tensor->MallocData();
  output_tensor->MallocData();
  MS_LOG(INFO) << "initialize data";
  std::vector<std::pair<lite::tensor::Tensor *, std::string>> tensor_file_map = {
    {input_tensor, "./test_data/conv/convfp32_input_1_128_128_24.bin"}};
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

  const std::vector<lite::tensor::Tensor *> inputs{input_tensor};
  const std::vector<lite::tensor::Tensor *> outputs{output_tensor};

  lite::Context ctx;
  ctx.cpuBindMode = lite::NO_BIND;
  ctx.deviceCtx.type = lite::DT_CPU;
  ctx.threadNum = 4;
  ctx.allocator = std::make_shared<lite::DefaultAllocator>();
  const lite::Context ctx2 = (const lite::Context)ctx;

  MS_LOG(INFO) << "create Cpu Kernel";
  auto pool_kernel =
    new kernel::PoolingCPUKernel(reinterpret_cast<OpParameter *>(pooling_param), inputs, outputs, &ctx2);
  pool_kernel->Init();

  MS_LOG(INFO) << "pool_kernel->Run()";
  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg;
  // warm up
  for (int j = 0; j < 3; ++j) {
    pool_kernel->Run();
  }

  auto time_start = mindspore::lite::GetTimeUs();
  int loop_count = 100;
  for (int k = 0; k < loop_count; ++k) {
    pool_kernel->Run();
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
  std::string output_path = "./test_data/pooling/max_pool_1_128_128_24.bin";
  ReadFile(output_path.c_str(), &output_size, buf);
  ASSERT_NE(nullptr, buf[0]);
  auto output_data = reinterpret_cast<float *>(buf[0]);
  ASSERT_NE(nullptr, output_data);
  lite::CompareOutput(outData, output_path);

  //===================================================
  ASSERT_EQ(output_size, output_tensor->Size());
  for (size_t i = 0; i < output_tensor->ElementsNum(); i++) {
    ASSERT_LE(fabs(output_data[i] - outData[i]), 0.0001);
  }
  MS_LOG(INFO) << "TestMaxPoolingFp32 kernel passed";
  delete pool_kernel;
  delete input_tensor;
  delete output_tensor;
}
}  // namespace mindspore
