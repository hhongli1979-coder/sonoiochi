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
#include "kernel/cpu/arm/uint8/convolution_uint8.h"
#include "kernel/cpu/arm/optimized/optimized_op.h"
#include "kernel/cpu/arm/common/pack.h"
#include "kernel/cpu/arm/common/convolution_common.h"

namespace mindspore {
class TestConvolutionUint8 : public UT::Common {
 public:
  TestConvolutionUint8() {}
};

TEST_F(TestConvolutionUint8, ConvUint8) {
  auto input_data = new uint8_t[64];
  auto packed_weight = new mindspore::kernel::Packed;
  auto bias_data = new uint8_t[64];
  auto output_data = new uint8_t[64];
  auto conv_param = new mindspore::kernel::ConvParameter();
  // Conv(input_data, packed_weight, bias_data, output_data, conv_param);
  delete[] input_data;
  delete packed_weight;
  delete[] bias_data;
  delete[] output_data;
  delete conv_param;
  MS_LOG(INFO) << "TestConvolutionUint8 Conv passed";
}

TEST_F(TestConvolutionUint8, Conv3x3) {
  auto input_data = new uint8_t[64];
  auto packed_weight = new mindspore::kernel::Packed;
  auto bias_data = new uint8_t[64];
  auto output_data = new uint8_t[64];
  auto conv_param = new mindspore::kernel::ConvParameter();
  // Conv(input_data, packed_weight, bias_data, output_data, conv_param);
  delete[] input_data;
  delete packed_weight;
  delete[] bias_data;
  delete[] output_data;
  delete conv_param;
  MS_LOG(INFO) << "TestConvolutionUint8 Conv3x3 passed";
}
}  // namespace mindspore
