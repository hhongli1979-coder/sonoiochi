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
#include "mindspore/lite/src/runtime/kernel/arm/fp32/squeeze.h"
#include "mindspore/lite/src/runtime/kernel/arm/opclib/squeeze.h"
#include "mindspore/lite/src/kernel_registry.h"
#include "mindspore/lite/src/lite_kernel.h"

namespace mindspore {
namespace {
constexpr int kSqueezeInputNum = 1;
constexpr int kSqueezeOutputNum = 1;

void CompareOutput(float *output_data, float *correct_data, int size) {
  std::cout << "Compare squeeze outout:\n";
  for (int i = 0; i < size && i < 30; i++) {
    std::cout << output_data[i] << " ";
  }
  std::cout << std::endl;

  float error = 0;
  for (size_t i = 0; i < size; i++) {
    float abs = fabs(output_data[i] - correct_data[i]);
    ASSERT_LE(abs, 0.000001);
  }
}

int InferShape(std::vector<lite::tensor::Tensor *> inputs_, std::vector<lite::tensor::Tensor *> outputs_, std::vector<int> axes_) {
  if (kSqueezeInputNum != inputs_.size()) {
    MS_LOG(ERROR) << "Add should has " << kSqueezeInputNum << " inputs";
    return -1;
  }
  if (kSqueezeOutputNum != outputs_.size()) {
    MS_LOG(ERROR) << "Add should has " << kSqueezeOutputNum << " outputs";
    return -1;
  }
  auto *in_tensor = inputs_.front();
  auto in_shape = in_tensor->shape();
  std::vector<int> out_shape;

  if(axes_.size() == 0){
    for (int i = 0; i < in_shape.size(); i++) {
        if (in_shape[i] != 1) {
            out_shape.push_back(in_shape[i]);
        }
    }
  } else {
      int axisIdx = 0;
      for (int i = 0; i < in_shape.size(); i++) {
          if (axisIdx < axes_.size() && axes_[axisIdx] == i) {
              MS_ASSERT(in_shape[i] == 1);
              axisIdx++;
              continue;
          } else {
              out_shape.push_back(in_shape[i]);
          }
      }
  }

  outputs_.front()->set_shape(out_shape);
  outputs_.front()->set_data_type(in_tensor->data_type());

  return 0;
}

}
class TestSqueezeFp32 : public mindspore::Common {
 public:
  TestSqueezeFp32(){};
};

void InitSqueezeParamFP32(SqueezeParameter *squeeze_param) {
//   4 dims
  squeeze_param->axes_[0] = 0;
  squeeze_param->axes_[1] = 2;
}

TEST_F(TestSqueezeFp32, Squeeze_test_0) {
  std::vector<float> input1 = {10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25};
  std::vector<int> shape1 = {1, 2, 1, 6};
  std::vector<float *> input(1, nullptr);
  input[0] = input1.data();
  float output[input1.size()];
  std::vector<int> output_shape = {2, 6};
  lite::tensor::Tensor input_tensor1;
  input_tensor1.SetData(input1.data());
  input_tensor1.set_shape(shape1);
  input_tensor1.set_data_type(kNumberTypeFloat32);

  std::vector<lite::tensor::Tensor *> inputs_tensor(1);
  inputs_tensor[0] = &input_tensor1;
  std::vector<lite::tensor::Tensor *> outputs_tensor;
  lite::tensor::Tensor output0_tensor;
  outputs_tensor.push_back(&output0_tensor);
  std::vector<int> axes = {0, 2};
  auto ret_infer = InferShape(inputs_tensor, outputs_tensor, axes);

  SqueezeParameter op_param;
  op_param.op_parameter_.type_ = schema::PrimitiveType_Squeeze;
  InitSqueezeParamFP32(&op_param);
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_Squeeze};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  kernel::LiteKernel *kernel = creator(inputs_tensor, outputs_tensor, (OpParameter *)&op_param, nullptr, desc);
  // std::cout<< kernel->Run << std::endl;
  ASSERT_NE(kernel, nullptr);
  auto output_tensor_shape = output0_tensor.shape();
  ASSERT_EQ(output_tensor_shape, output_shape);
  output0_tensor.SetData(output);
  kernel->Run();
  
  std::vector<float> except_result = {10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25};
  CompareOutput(output, except_result.data(),  input1.size());
  input_tensor1.SetData(nullptr);
  output0_tensor.SetData(nullptr);
  std::cout << "test Squeeze_test_0 success.\n";
}

}  // namespace mindspore
