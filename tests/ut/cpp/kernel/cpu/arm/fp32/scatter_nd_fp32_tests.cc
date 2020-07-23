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
#include "mindspore/lite/src/backend/arm/fp32/scatter_nd.h"
#include "mindspore/lite/src/backend/arm/opclib/scatter_nd.h"
#include "mindspore/lite/src/kernel_registry.h"
#include "mindspore/lite/src/lite_kernel.h"
#include "include/errorcode.h"
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;

namespace mindspore {
namespace {
constexpr int kScatterNDInputNum = 3;
constexpr int kScatterNDOutputNum = 1;
constexpr int kScatterShapeIndex = 0;
constexpr int kScatterIndicesIndex = 1;
constexpr int kScatterUpdateIndex = 2;

void CompareOutput(float *output_data, float *correct_data, int size) {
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
  if (inputs_.size() != kScatterNDInputNum) {
    MS_LOG(ERROR) << "inputs number is not equal to " << kScatterNDInputNum;
    return RET_ERROR;
  }
  if (outputs_.size() != kScatterNDOutputNum) {
    MS_LOG(ERROR) << "inputs number is not equal to " << kScatterNDInputNum;
    return RET_ERROR;
  }
  auto shape = inputs_.at(kScatterShapeIndex);
  if (shape == nullptr) {
    MS_LOG(ERROR) << "shape pointer null dereferencing.";
    return RET_ERROR;
  }
  auto indices = inputs_.at(kScatterIndicesIndex);
  if (indices == nullptr) {
    MS_LOG(ERROR) << "indices pointer null dereferencing.";
    return RET_ERROR;
  }
  auto update = inputs_.at(kScatterUpdateIndex);
  if (update == nullptr) {
    MS_LOG(ERROR) << "update pointer null dereferencing.";
    return RET_ERROR;
  }
  auto output = outputs_.front();
  auto shape_data = reinterpret_cast<int *>(shape->Data());
  std::vector<int> out_shape(shape->ElementsNum());
  for (int i = 0; i < shape->ElementsNum(); i++) {
    out_shape[i] = shape_data[i];
  }
  output->set_shape(out_shape);
  output->set_data_type(update->data_type());
  return RET_OK;
}
}  // namespace

class TestScatterNDFp32 : public UT::Common {
 public:
  TestScatterNDFp32() {}
};

TEST_F(TestScatterNDFp32, ScatterND_test) {
  std::vector<float> update = {0.7171122,  2.7611985, 0.1515373,  1.4872334, 2.506567,  0.07941127,
                               0.2643392,  1.3699812, 2.3065176,  2.212909,  2.3551483, 0.93607914,
                               0.45559394, 0.6082835, 0.92515683, 1.6204416, 1.3529116, 0.7595748,
                               0.8947946,  2.9183736, 0.59675574, 2.1324773, 2.4278698, 2.4961119};
  std::vector<int> update_shape = {2, 3, 4};

  std::vector<int> shape = {3, 3, 4};
  std::vector<int> shape_shape = {3};

  std::vector<int> indices = {0, 1};
  std::vector<int> indices_shape = {2, 1};

  float output[36] = {0};
  float expected_result[36] = {
    0.7171122, 2.7611985, 0.1515373,  1.4872334,  2.506567,  0.07941127, 0.2643392, 1.3699812, 2.3065176,
    2.212909,  2.3551483, 0.93607914, 0.45559394, 0.6082835, 0.92515683, 1.6204416, 1.3529116, 0.7595748,
    0.8947946, 2.9183736, 0.59675574, 2.1324773,  2.4278698, 2.4961119,  0.,        0.,        0.,
    0.,        0.,        0.,         0.,         0.,        0.,         0.,        0.,        0.};
  std::vector<int> output_shape = {3, 3, 4};

  tensor::Tensor update_tensor;
  update_tensor.SetData(update.data());
  update_tensor.set_shape(update_shape);

  tensor::Tensor shape_tensor;
  shape_tensor.SetData(shape.data());
  shape_tensor.set_shape(shape_shape);

  tensor::Tensor indices_tensor;
  indices_tensor.SetData(indices.data());
  indices_tensor.set_shape(indices_shape);

  std::vector<tensor::Tensor *> inputs_tensor(3);
  inputs_tensor[kScatterUpdateIndex] = &update_tensor;
  inputs_tensor[kScatterShapeIndex] = &shape_tensor;
  inputs_tensor[kScatterIndicesIndex] = &indices_tensor;
  std::vector<tensor::Tensor *> outputs_tensor;
  tensor::Tensor output0_tensor;
  output0_tensor.SetData(output);
  outputs_tensor.push_back(&output0_tensor);

  lite::Context *ctx = new lite::Context();
  ctx->threadNum = 2;
  ScatterNDParameter op_param;
  op_param.op_parameter_.type_ = schema::PrimitiveType_ScatterND;
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_ScatterND};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  kernel::LiteKernel *kernel = creator(inputs_tensor, outputs_tensor, (OpParameter *)&op_param, ctx, desc);
  ASSERT_NE(kernel, nullptr);
  InferShape(inputs_tensor, outputs_tensor);
  auto output_tensor_shape = output0_tensor.shape();
  ASSERT_EQ(output_tensor_shape, output_shape);
  kernel->Run();

  CompareOutput((float *)output0_tensor.Data(), expected_result, output0_tensor.ElementsNum());
  update_tensor.SetData(nullptr);
  shape_tensor.SetData(nullptr);
  indices_tensor.SetData(nullptr);
  output0_tensor.SetData(nullptr);
  std::cout << "test ScatterND_test success.\n";
}
}  // namespace mindspore
