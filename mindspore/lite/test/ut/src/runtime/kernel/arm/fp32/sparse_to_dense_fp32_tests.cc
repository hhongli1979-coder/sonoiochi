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

#include <memory>
#include "common/common_test.h"
#include "schema/ops_generated.h"

#include "mindspore/lite/src/runtime/kernel/arm/opclib/sparse_to_dense.h"
#include "mindspore/lite/src/kernel_registry.h"
#include "mindspore/lite/src/lite_kernel.h"
#include "mindspore/lite/src/ir/tensor.h"

namespace mindspore {

class TestSparseToDenseFp32 : public mindspore::Common {
 public:
  TestSparseToDenseFp32() = default;
};

TEST_F(TestSparseToDenseFp32, SparseToDenseTest) {
  SparseToDenseParameter s2dParameter;
  std::vector<int> input1 = {0, 2, 1, 3};
  std::vector<int> input2 = {3, 4};
  std::vector<float> input3 = {1.0, 2.0};
  std::vector<float> input4 = {0.0};

  std::vector<int> shape1 = {2, 2};
  lite::tensor::Tensor *input_tensor0 = new lite::tensor::Tensor;
  TypeId tid_int = kNumberTypeInt;
  input_tensor0->SetData(input1.data());
  input_tensor0->set_shape(shape1);
  input_tensor0->set_data_type(tid_int);

  lite::tensor::Tensor *input_tensor1 = new lite::tensor::Tensor;
  input_tensor1->SetData(input2.data());
  input_tensor1->set_data_type(tid_int);

  lite::tensor::Tensor *input_tensor2 = new lite::tensor::Tensor;
  TypeId tid_fp32 = kNumberTypeFloat32;
  input_tensor2->SetData(input3.data());
  input_tensor2->set_data_type(tid_fp32);

  lite::tensor::Tensor *input_tensor3 = new lite::tensor::Tensor;
  input_tensor3->SetData(input4.data());
  input_tensor3->set_data_type(tid_fp32);

  std::vector<lite::tensor::Tensor *> inputs_tensor(4);
  inputs_tensor[0] = input_tensor0;
  inputs_tensor[1] = input_tensor1;
  inputs_tensor[2] = input_tensor2;
  inputs_tensor[3] = input_tensor3;

  float output[12];
  std::vector<int> output_shape = {3, 4};
  std::vector<lite::tensor::Tensor *> outputs_tensor(1);
  lite::tensor::Tensor *output0_tensor = new lite::tensor::Tensor;
  output0_tensor->SetData(output);
  output0_tensor->set_shape(output_shape);
  outputs_tensor[0] = output0_tensor;

  lite::Context *ctx = new lite::Context;
  ctx->threadNum = 2;
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_SparseToDense};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  kernel::LiteKernel *kernel = creator(inputs_tensor, outputs_tensor, (OpParameter *)&s2dParameter, ctx, desc);
  ASSERT_NE(kernel, nullptr);
  auto output_tensor_shape = output0_tensor->shape();
  ASSERT_EQ(output_tensor_shape, output_shape);
  kernel->Run();

  std::vector<float> except_out1 = {0.0, 0.0, 1.0, 0.0,
                                    0.0, 0.0, 0.0, 2.0,
                                    0.0, 0.0, 0.0, 0.0};
  CompareOutputData(output, except_out1.data(), except_out1.size(), 0.000001);

  input_tensor0->SetData(nullptr);
  input_tensor1->SetData(nullptr);
  input_tensor2->SetData(nullptr);
  input_tensor3->SetData(nullptr);
  output0_tensor->SetData(nullptr);
  delete input_tensor0;
  delete input_tensor1;
  delete input_tensor2;
  delete input_tensor3;
  delete output0_tensor;
  delete ctx;
}
}  // namespace mindspore
