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
#include "src/runtime/kernel/arm/int8/pooling_int8.h"
#include "src/runtime/kernel/arm/opclib/int8/pooling_int8.h"

namespace mindspore {
class TestPoolingInt8 : public mindspore::Common {
 public:
  TestPoolingInt8() {}
};

void InitQuantParam(PoolingParameter *pool_param) {
  QuantArg **quant_args = (QuantArg **)malloc(2 * sizeof(QuantArg *));
  quant_args[0] = (QuantArg *)malloc(1 * sizeof(QuantArg));
  quant_args[1] = (QuantArg *)malloc(1 * sizeof(QuantArg));
  quant_args[0][0].scale_ = 0.0031228156f;
  quant_args[0][0].zp_ = -108;
  quant_args[1][0].scale_ = 0.0031228156f;
  quant_args[1][0].zp_ = -108;
  pool_param->quant_args_ = quant_args;
}

void FreePoolQuantArgs(PoolingParameter *pool_param) {
  auto pool_quant_arg = pool_param->quant_args_;
  for (int i = 0; i < 2; i++) {
    free(*(pool_quant_arg + i));
  }
}

void InitMaxPoolParamInt8(PoolingParameter *pool_param) {
  pool_param->input_batch_ = 1;
  pool_param->input_h_ = 4;
  pool_param->input_w_ = 4;
  pool_param->input_channel_ = 1;

  pool_param->output_batch_ = 1;
  pool_param->output_h_ = 3;
  pool_param->output_w_ = 3;
  pool_param->output_channel_ = 1;

  pool_param->window_h_ = 2;
  pool_param->window_w_ = 2;

  pool_param->stride_h_ = 1;
  pool_param->stride_w_ = 1;

  pool_param->pad_u_ = 0;
  pool_param->pad_l_ = 0;
  pool_param->pad_r_ = 0;
  pool_param->pad_d_ = 0;
  pool_param->thread_num_ = 1;

  InitQuantParam(pool_param);
}

void InitAvgPoolParamInt8(PoolingParameter *pool_param) {
  pool_param->input_batch_ = 1;
  pool_param->input_h_ = 4;
  pool_param->input_w_ = 4;
  pool_param->input_channel_ = 1;

  pool_param->output_batch_ = 1;
  pool_param->output_h_ = 2;
  pool_param->output_w_ = 2;
  pool_param->output_channel_ = 1;

  pool_param->window_h_ = 3;
  pool_param->window_w_ = 3;

  pool_param->stride_h_ = 2;
  pool_param->stride_w_ = 2;

  pool_param->pad_u_ = 0;
  pool_param->pad_l_ = 0;
  pool_param->pad_r_ = 0;
  pool_param->pad_d_ = 0;
  pool_param->thread_num_ = 1;

  InitQuantParam(pool_param);
}

void InitPoolParam2Int8(PoolingParameter *pool_param) {
  pool_param->input_batch_ = 1;
  pool_param->input_h_ = 6;
  pool_param->input_w_ = 6;
  pool_param->input_channel_ = 8;

  pool_param->output_batch_ = 1;
  pool_param->output_h_ = 4;
  pool_param->output_w_ = 4;
  pool_param->output_channel_ = 4;

  pool_param->window_h_ = 3;
  pool_param->window_w_ = 3;

  pool_param->stride_h_ = 1;
  pool_param->stride_w_ = 1;

  pool_param->pad_u_ = 0;
  pool_param->pad_l_ = 0;
  pool_param->thread_num_ = 1;

  InitQuantParam(pool_param);
}

TEST_F(TestPoolingInt8, MaxPoolTest1) {
  auto pool_param = new PoolingParameter();
  InitMaxPoolParamInt8(pool_param);

  // input
  auto input_data = reinterpret_cast<int8_t *>(malloc(16));
  std::vector<int8_t> in_data = {-50, 18, 14, 41, 87, 86, -28, 97, 58, 127, -46, -78, -80, -3, 127, 104};
  memcpy(input_data, in_data.data(), 16);

  size_t output_data_size =
    pool_param->output_batch_ * pool_param->output_channel_ * pool_param->output_h_ * pool_param->output_w_;
  auto output_data = new int8_t[output_data_size];

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  auto time_start = mindspore::lite::GetTimeUs();
  MaxPoolingOptInt8(input_data, output_data, pool_param, 0);
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg += cost;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  int bias = 0;
  // 16, 15, 22, 39, 39, 22, 39, 39, 39
  std::vector<int8_t> ground_truth = {87, 86, 97, 127, 127, 97, 127, 127, 127};
  std::cout << "==================output data=================" << std::endl;
  for (int i = 0; i < output_data_size; i++) {
    std::cout << (int)output_data[i] << " ,";
    bias += output_data[i] - ground_truth[i];
  }
  std::cout << std::endl;

  if (bias != 0) {
    std::cout << "result is not correct !!" << std::endl;
  } else {
    std::cout << "TestPoolingInt8 max_pool passed !!" << std::endl;
  }

  FreePoolQuantArgs(pool_param);
  delete pool_param;
  delete input_data;
  delete[] output_data;
  MS_LOG(INFO) << "TestPoolingInt8 max_pool Test1 passed";
}

TEST_F(TestPoolingInt8, AvgPoolTest1) {
  auto pool_param = new PoolingParameter();
  InitAvgPoolParamInt8(pool_param);

  // input
  auto input_data = reinterpret_cast<int8_t *>(malloc(16));
  std::vector<int8_t> in_data = {-50, 18, 14, 41, 87, 86, -28, 97, 58, 127, -46, -78, -80, -3, 127, 104};
  memcpy(input_data, in_data.data(), 16);

  size_t output_data_size =
    pool_param->output_batch_ * pool_param->output_channel_ * pool_param->output_h_ * pool_param->output_w_;
  auto output_data = new int8_t[output_data_size];

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;
  auto time_start = mindspore::lite::GetTimeUs();
  AvgPoolingOptInt8(input_data, output_data, pool_param, 0);
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg += cost;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  int bias = 0;
  std::vector<int8_t> ground_truth = {30, 0, 31, 27};
  std::cout << "==================output data=================" << std::endl;
  for (int i = 0; i < output_data_size; i++) {
    std::cout << (int)output_data[i] << " ,";
    bias += output_data[i] - ground_truth[i];
  }
  std::cout << std::endl;

  if (bias != 0) {
    std::cout << "result is not correct !!" << std::endl;
  } else {
    std::cout << "TestPoolingInt8 avg_pool Test1 passed !!" << std::endl;
  }

  FreePoolQuantArgs(pool_param);
  delete pool_param;
  delete input_data;
  delete[] output_data;
  MS_LOG(INFO) << "TestPoolingInt8 avg_pool Test1 passed";
}
}  // namespace mindspore
