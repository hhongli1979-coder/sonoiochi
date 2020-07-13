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
#include "common/common_test.h"
#include "mindspore/lite/src/backend/arm/int8/quantized_add.h"
#include "mindspore/lite/src/kernel_registry.h"

namespace mindspore {
class TestQuantizedAdd : public UT::Common {
 public:
  TestQuantizedAdd() {}
};

TEST_F(TestQuantizedAdd, Add1) {
  tensor::Tensor in_tensor0(kNumberTypeUInt8, {1, 1, 2, 2});
  tensor::Tensor in_tensor1(kNumberTypeUInt8, {1, 1, 2, 2});
  tensor::Tensor out_tensor(kNumberTypeUInt8, {1, 1, 2, 2});

  uint8_t input_data0[] = {139, 152, 165, 178}; //0.1 0.2 0.3 0.4
  uint8_t input_data1[] = {203, 178, 165, 139}; //0.6 0.4 0.3 0.1
  uint8_t output_data[4] = {0};
  in_tensor0.SetData(input_data0);
  in_tensor1.SetData(input_data1);
  out_tensor.SetData(output_data);

  const tensor::QuantArg quant_in0 = {0.00784314f, 127}; //-1.0--1.0 -> 0--255
  const tensor::QuantArg quant_in1 = {0.00784314f, 127};
  const tensor::QuantArg quant_out = {0.00784314f, 127};
  in_tensor0.AddQuantParam(quant_in0);
  in_tensor1.AddQuantParam(quant_in1);
  out_tensor.AddQuantParam(quant_out);

  std::vector<tensor::Tensor *> inputs = {&in_tensor0, &in_tensor1};
  std::vector<tensor::Tensor *> outputs = {&out_tensor};

  OpParameter parameter = {};
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_Add};
  
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);

  auto kernel = creator(inputs, outputs, (OpParameter *)(&parameter), nullptr, desc);
  ASSERT_NE(kernel, nullptr);

  auto ret = kernel->Run();
  EXPECT_EQ(0, ret);

  uint8_t expect0[4] = {215, 203, 203, 190}; //0.7 0.6 0.6 0.5
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(output_data[i], expect0[i]);
  }

  in_tensor0.SetData(nullptr);
  in_tensor1.SetData(nullptr);
  out_tensor.SetData(nullptr);
  MS_LOG(INFO) << "TestAddInt8 passed";
}


TEST_F(TestQuantizedAdd, Add2) {
  tensor::Tensor in_tensor0(kNumberTypeInt8, {1, 1, 2, 2});
  tensor::Tensor in_tensor1(kNumberTypeInt8, {1, 1, 2, 2});
  tensor::Tensor out_tensor(kNumberTypeInt8, {1, 1, 2, 2});

  int8_t input_data0[] = {-102, 25, -51, 89}; //-0.8 0.2 -0.4 0.7
  int8_t input_data1[] = {38, 51, 64, -102};  // 0.3 0.4 0.5 -0.8
  int8_t output_data[4] = {0};
  in_tensor0.SetData(input_data0);
  in_tensor1.SetData(input_data1);
  out_tensor.SetData(output_data);

  const tensor::QuantArg quant_in0 = {0.00784314f, 0}; //-1.0--1.0 -> 0--255
  const tensor::QuantArg quant_in1 = {0.00784314f, 0};
  const tensor::QuantArg quant_out = {0.00784314f, 0};
  in_tensor0.AddQuantParam(quant_in0);
  in_tensor1.AddQuantParam(quant_in1);
  out_tensor.AddQuantParam(quant_out);

  std::vector<tensor::Tensor *> inputs = {&in_tensor0, &in_tensor1};
  std::vector<tensor::Tensor *> outputs = {&out_tensor};

  OpParameter parameter = {};
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_Add};
  
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);

  auto kernel = creator(inputs, outputs, (OpParameter *)(&parameter), nullptr, desc);
  ASSERT_NE(kernel, nullptr);

  auto ret = kernel->Run();
  EXPECT_EQ(0, ret);

  int8_t expect0[4] = {-64, 77, 13, -13}; //-0.5 0.6 0.1 -0.1
  for (int i = 0; i < 4; ++i) {
    //EXPECT_EQ(output_data[i], expect0[i]);
  }

  in_tensor0.SetData(nullptr);
  in_tensor1.SetData(nullptr);
  out_tensor.SetData(nullptr);
  MS_LOG(INFO) << "TestAddInt8 passed";
}

TEST_F(TestQuantizedAdd, Add3) {
  tensor::Tensor in_tensor0(kNumberTypeUInt8, {1, 1, 2, 2});
  tensor::Tensor in_tensor1(kNumberTypeUInt8, {1, 1, 2, 2});
  tensor::Tensor out_tensor(kNumberTypeUInt8, {1, 1, 2, 2});

  uint8_t input_data0[] = {78, 146, 142, 169};
  uint8_t input_data1[] = {47, 124, 254, 231};
  uint8_t output_data[4] = {0};
  in_tensor0.SetData(input_data0);
  in_tensor1.SetData(input_data1);
  out_tensor.SetData(output_data);

  const tensor::QuantArg quant_in0 = {0.0031228156f, 1};
  const tensor::QuantArg quant_in1 = {0.0043649725490196f, 83};
  const tensor::QuantArg quant_out = {0.0053939215686275f, 20};
  in_tensor0.AddQuantParam(quant_in0);
  in_tensor1.AddQuantParam(quant_in1);
  out_tensor.AddQuantParam(quant_out);

  std::vector<tensor::Tensor *> inputs = {&in_tensor0, &in_tensor1};
  std::vector<tensor::Tensor *> outputs = {&out_tensor};

  OpParameter parameter = {};
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_Add};
  
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);

  auto kernel = creator(inputs, outputs, (OpParameter *)(&parameter), nullptr, desc);
  ASSERT_NE(kernel, nullptr);

  auto ret = kernel->Run();
  EXPECT_EQ(0, ret);

  uint8_t expect0[4] = {35, 137, 240, 237};
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(output_data[i], expect0[i]);
  }

  in_tensor0.SetData(nullptr);
  in_tensor1.SetData(nullptr);
  out_tensor.SetData(nullptr);
  MS_LOG(INFO) << "TestAddInt8 passed";
}
}  // namespace mindspore
