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
#ifdef ENABLE_ARM64
#include <iostream>
#include <memory>
#include "utils/log_adapter.h"
#include "common/common_test.h"
#include "mindspore/lite/src/backend/arm/opclib/common_func.h"

namespace mindspore {

class TestBiasAddFp32 : public UT::Common {
 public:
  TestBiasAddFp32() {}
  void SetUp() {}
  void TearDown() {
    if (bias != nullptr) {
      free(bias);
      bias = nullptr;
    }
    if (data != nullptr) {
      free(data);
      data = nullptr;
    }
    if (dataE != nullptr) {
      free(dataE);
      dataE = nullptr;
    }
  }
  void InitData(size_t plan_size, size_t oc4) {
    bias = (float *)malloc(sizeof(float) * oc4 * 4);
    dataE = (float *)malloc(sizeof(float) * plan_size * oc4 * 4);
    data = (float *)malloc(sizeof(float) * plan_size * oc4 * 4);
    for (auto i = 0; i < plan_size * oc4 * 4; i++) {
      data[i] = i;
      dataE[i] = i;
    }
    for (auto i = 0; i < oc4 * 4; i++) {
      bias[i] = 1;
    }
  }

  void PostConvFuncFp32C4Test(float *out_ptr, const float *bias_ptr, size_t oc4, size_t plan_size,
                              ActivationTypeEnum act_type) {
    bool relu = (act_type == ACTIVATION_RELU);
    bool relu6 = (act_type == ACTIVATION_RELU6);
    for (int oc = 0; oc < oc4; oc++) {
      for (int hw = 0; hw < plan_size; hw++) {
        float *out = out_ptr + oc * plan_size * C4NUM + hw * C4NUM;
        for (int i = 0; i < 4; i++) {
          if (bias_ptr != nullptr) {
            out[i] = out[i] + bias_ptr[i + oc * C4NUM];
          }
          out[i] = (relu) ? (MSMAX(0, out[i])) : (out[i]);
          out[i] = (relu6) ? (MSMIN(6, MSMAX(0, out[i]))) : (out[i]);
        }
      }
    }
    return;
  }

  size_t plan_size = 100;
  size_t oc4 = 3;
  float *bias = nullptr;
  float *dataE = nullptr;
  float *data = nullptr;
};

TEST_F(TestBiasAddFp32, BiasAdd) {
  // 3*8
  plan_size = 100;
  oc4 = 3;
  InitData(plan_size, oc4);
  PostConvFuncFp32C4Test(dataE, bias, oc4, plan_size, ACTIVATION_NONE);
  // BiasAddC(bias, dataE, oc4, plan_size);

  BiasAdd(bias, data, oc4, plan_size);
  for (auto i = 0; i < plan_size * oc4 * 4; i++) {
    if (data[i] != dataE[i]) {
      std::cout << i << ": data[i] " << data[i] << ": dataE[i] " << dataE[i] << std::endl;
    }
    EXPECT_NEAR(data[i], dataE[i], 0.00001);
  }
}

TEST_F(TestBiasAddFp32, BiasAddRelu6) {
  // 3*8
  plan_size = 100;
  oc4 = 3;
  InitData(plan_size, oc4);
  PostConvFuncFp32C4Test(dataE, bias, oc4, plan_size, ACTIVATION_RELU6);

  BiasAddRelu6(bias, data, oc4, plan_size);
  for (auto i = 0; i < plan_size * oc4 * 4; i++) {
    if (data[i] != dataE[i]) {
      std::cout << i << ": data[i] " << data[i] << ": dataE[i] " << dataE[i] << std::endl;
    }
    EXPECT_NEAR(data[i], dataE[i], 0.00001);
  }
}

TEST_F(TestBiasAddFp32, BiasAddRelu) {
  // 3*8
  plan_size = 100;
  oc4 = 3;
  InitData(plan_size, oc4);
  PostConvFuncFp32C4Test(dataE, bias, oc4, plan_size, ACTIVATION_RELU);

  BiasAddRelu(bias, data, oc4, plan_size);
  for (auto i = 0; i < plan_size * oc4 * 4; i++) {
    if (data[i] != dataE[i]) {
      std::cout << i << ": data[i] " << data[i] << ": dataE[i] " << dataE[i] << std::endl;
    }
    EXPECT_NEAR(data[i], dataE[i], 0.00001);
  }
}

TEST_F(TestBiasAddFp32, Relu) {
  // 3*8
  plan_size = 100;
  oc4 = 3;
  InitData(plan_size, oc4);
  PostConvFuncFp32C4Test(dataE, nullptr, oc4, plan_size, ACTIVATION_RELU);

  Relu(data, oc4 * plan_size);
  for (auto i = 0; i < plan_size * oc4 * 4; i++) {
    if (data[i] != dataE[i]) {
      std::cout << i << ": data[i] " << data[i] << ": dataE[i] " << dataE[i] << std::endl;
    }
    EXPECT_NEAR(data[i], dataE[i], 0.00001);
  }
}

TEST_F(TestBiasAddFp32, Relu6) {
  // 3*8
  plan_size = 100;
  oc4 = 3;
  InitData(plan_size, oc4);
  PostConvFuncFp32C4Test(dataE, nullptr, oc4, plan_size, ACTIVATION_RELU6);

  Relu6(data, oc4 * plan_size);
  for (auto i = 0; i < plan_size * oc4 * 4; i++) {
    if (data[i] != dataE[i]) {
      std::cout << i << ": data[i] " << data[i] << ": dataE[i] " << dataE[i] << std::endl;
    }
    EXPECT_NEAR(data[i], dataE[i], 0.00001);
  }
}
}  // namespace mindspore
#endif
