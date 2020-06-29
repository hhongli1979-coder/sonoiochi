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
#include "kernel/cpu/arm/fp32/pooling.h"
#include "kernel/cpu/arm/opclib/opclib.h"

namespace mindspore {
class TestPoolingFp32 : public UT::Common {
 public:
  TestPoolingFp32(){};
};

void InitPoolingParamFP32(mindspore::kernel::PoolingParameter *pooling_param) {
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
}

void AvgPoolingCompareOutput(float *output_data) {
  size_t output_size;
  std::string output_path = "./test_data/avgpoolingfp32_out_1_28_28_3.bin";
  auto ground_truth = reinterpret_cast<float *>(mindspore::lite::ReadFile(output_path.c_str(), &output_size));
  size_t output_num = output_size / sizeof(float);
  printf("output num : %zu\n", output_num);

  float error = 0;
  for (size_t i = 0; i < output_num; i++) {
    float abs = fabs(output_data[i] - ground_truth[i]);
    if (abs > 0.00001) {
      error += abs;
    }
  }
  error /= output_num;
  if (error < 0.0001) {
    printf("Congratulations!! Output is equal to ground truth !\n");
  } else {
    printf("has accuracy error!\n");
    printf("%f\n", error);
  }
}

void MaxPoolingCompareOutput(float *output_data) {
  size_t output_size;
  std::string output_path = "./test_data/maxpoolingfp32_out_1_28_28_3.bin";
  auto ground_truth = reinterpret_cast<float *>(mindspore::lite::ReadFile(output_path.c_str(), &output_size));
  size_t output_num = output_size / sizeof(float);
  printf("output num : %zu\n", output_num);

  float error = 0;
  for (size_t i = 0; i < output_num; i++) {
    float abs = fabs(output_data[i] - ground_truth[i]);
    if (abs > 0.00001) {
      error += abs;
    }
  }
  error /= output_num;
  if (error < 0.0001) {
    printf("Congratulations!! Output is equal to ground truth !\n");
  } else {
    printf("has accuracy error!\n");
    printf("%f\n", error);
  }
}

TEST_F(TestPoolingFp32, AvgPoolingFp32) {
  // prepare stage
  auto pooling_param = new mindspore::kernel::PoolingParameter();
  InitPoolingParamFP32(pooling_param);
  pooling_param->pool_mode_ = lite::PoolMode_MEAN_POOLING;

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  size_t output_data_size =
    pooling_param->output_batch_ * pooling_param->output_channel_ * pooling_param->output_h_ * pooling_param->output_w_;

  size_t input_size;
  std::string input_path = "./test_data/convfp32_input_1_28_28_3.bin";
  auto input_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));

  auto output_data = new float[output_data_size];
  // warm up loop
  for (int i = 0; i < 3; i++) {
    kernel::AvgPooling(input_data, output_data, pooling_param);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    kernel::AvgPooling(input_data, output_data, pooling_param);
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

  AvgPoolingCompareOutput(output_data);

  delete input_data;
  delete[] output_data;
  delete pooling_param;
  MS_LOG(INFO) << "TestAvgPoolingFp32 passed";
}

TEST_F(TestPoolingFp32, MaxPoolingFp32) {
  // prepare stage
  auto pooling_param = new mindspore::kernel::PoolingParameter();
  InitPoolingParamFP32(pooling_param);
  pooling_param->pool_mode_ = lite::PoolMode_MAX_POOLING;

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  size_t output_data_size =
    pooling_param->output_batch_ * pooling_param->output_channel_ * pooling_param->output_h_ * pooling_param->output_w_;

  size_t input_size;
  std::string input_path = "./test_data/convfp32_input_1_28_28_3.bin";
  auto input_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(input_path.c_str(), &input_size));

  auto output_data = new float[output_data_size];
  // warm up loop
  for (int i = 0; i < 3; i++) {
    kernel::MaxPooling(input_data, output_data, pooling_param);
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    kernel::MaxPooling(input_data, output_data, pooling_param);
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

  MaxPoolingCompareOutput(output_data);

  delete input_data;
  delete[] output_data;
  delete pooling_param;
  MS_LOG(INFO) << "TestMaxPoolingFp32 passed";
}
}  // namespace mindspore
