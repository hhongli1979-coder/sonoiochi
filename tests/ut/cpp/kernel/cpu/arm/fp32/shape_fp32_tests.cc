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
#include "mindspore/lite/src/backend/arm/fp32/shape.h"
#include "mindspore/lite/src/backend/arm/opclib/shape.h"
#include "mindspore/lite/src/kernel_registry.h"
#include "mindspore/lite/src/lite_kernel.h"
#include "include/errorcode.h"

namespace mindspore {
namespace {
constexpr int kShapeInputNum = 1;
constexpr int kShapeOutputNum = 1;

void CompareOutput(int *output_data, int *correct_data, int size) {
  std::cout << "Compare shape outout:\n";
  for (int i = 0; i < size && i < 30; i++) {
    std::cout << output_data[i] << " ";
  }
  std::cout << std::endl;

  int error = 0;
  for (size_t i = 0; i < size; i++) {
    int abs = fabs(output_data[i] - correct_data[i]);
    ASSERT_LE(abs, 0.000001);
  }
}

int InferShape(std::vector<tensor::Tensor *> inputs_, std::vector<tensor::Tensor *> outputs_) {
  if (inputs_.size() != kShapeInputNum) {
    MS_LOG(ERROR) << "inputs to Shape operator should be 1, but " << inputs_.size() << " is given.";
    return -1;
  }
  if (outputs_.size() != kShapeOutputNum) {
    MS_LOG(ERROR) << "outputs to Shape operator should be 1, but " << outputs_.size() << " is given.";
    return -1;
  }

  auto in_tensor = inputs_.front();
  auto out_tensor = outputs_.front();
  std::vector<int> out_shape;
  out_shape.push_back((int)in_tensor->shape().size());

  auto ret_shape = out_tensor->set_shape(out_shape);
  if (ret_shape != 1 || (size_t)(out_tensor->shape()[0]) != in_tensor->shape().size()) {
    MS_LOG(ERROR) << "Set shape fails.";
    return -1;
  }
  auto ret_dtype = out_tensor->set_data_type({in_tensor->data_type()});
  if (ret_dtype != in_tensor->data_type()) {
    MS_LOG(ERROR) << "Set datatype fails.";
    return -1;
  }

  auto ret_data = out_tensor->MallocData();
  if (ret_data != 0) {
    MS_LOG(ERROR) << "Allocate memory fails.";
    return -1;
  }

  return 0;
}

}  // namespace

class TestShapeFp32 : public UT::Common {
 public:
  TestShapeFp32() {}
};

TEST_F(TestShapeFp32, Shape_test) {
  std::vector<float> input1 = {10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25};
  std::vector<int> shape1 = {2, 3, 2};

  float output[3] = {2, 3, 2};
  std::vector<int> output_shape = {3};

  tensor::Tensor input_tensor1;
  input_tensor1.SetData(input1.data());
  input_tensor1.set_shape(shape1);

  std::vector<tensor::Tensor *> inputs_tensor(1);
  inputs_tensor[0] = &input_tensor1;
  std::vector<tensor::Tensor *> outputs_tensor;
  tensor::Tensor output0_tensor;
  outputs_tensor.push_back(&output0_tensor);

  ShapeParameter op_param;
  op_param.op_parameter_.type_ = schema::PrimitiveType_Shape;
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_Shape};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  kernel::LiteKernel *kernel = creator(inputs_tensor, outputs_tensor, (OpParameter *)&op_param, nullptr, desc);
  ASSERT_NE(kernel, nullptr);
  InferShape(inputs_tensor, outputs_tensor);
  output0_tensor.SetData(output);
  auto output_tensor_shape = output0_tensor.shape();
  ASSERT_EQ(output_tensor_shape, output_shape);
  kernel->Run();

  int *except_result = shape1.data();
  CompareOutput((int *)output0_tensor.Data(), except_result, shape1.size());
  input_tensor1.SetData(nullptr);
  output0_tensor.SetData(nullptr);
  std::cout << "test Shape_test success.\n";
}
}  // namespace mindspore
