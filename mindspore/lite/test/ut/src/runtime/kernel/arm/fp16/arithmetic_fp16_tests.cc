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
#include "mindspore/lite/src/common/utils.h"
#include "src/common/file_utils.h"
#include "mindspore/lite/src/runtime/kernel/arm/fp16/arithmetic_fp16.h"
#include "mindspore/lite/src/runtime/kernel/arm/nnacl/fp16/arithmetic_fp16.h"
#include "mindspore/lite/src/runtime/kernel/arm/fp32/arithmetic.h"

namespace mindspore {
using mindspore::lite::tensor::Tensor;

class TestArithmeticFp16 : public mindspore::CommonTest {
 public:
  TestArithmeticFp16() {}
};

void ArithmeticTestInit(std::vector<Tensor *> *inputs_, std::vector<Tensor *> *outputs_,
                        ArithmeticParameter *arithmeticParameter) {
  Tensor *in0_t_ = new Tensor(kNumberTypeFloat32, {2, 4}, schema::Format_NHWC, static_cast<schema::NodeType>(1));
  in0_t_->MallocData();
  float in0_[] = {1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8};
  memcpy(in0_t_->Data(), in0_, sizeof(float) * in0_t_->ElementsNum());
  inputs_->push_back(in0_t_);

  Tensor *in1_t_ = new Tensor(kNumberTypeFloat32, {1, 4}, schema::Format_NHWC, static_cast<schema::NodeType>(1));
  in1_t_->MallocData();
  float in1_[] = {1, 2, 3, 4};
  memcpy(in1_t_->Data(), in1_, sizeof(float) * in1_t_->ElementsNum());
  inputs_->push_back(in1_t_);

  Tensor *outputs_t_ = new Tensor(kNumberTypeFloat32, {2, 4}, schema::Format_NHWC, static_cast<schema::NodeType>(1));
  outputs_t_->MallocData();
  outputs_->push_back(outputs_t_);

  arithmeticParameter->broadcasting_ = true;
  arithmeticParameter->op_parameter_.type_ = PrimitiveType_Mul;
  arithmeticParameter->ndim_ = 2;
  arithmeticParameter->in_shape0_[0] = 2;
  arithmeticParameter->in_shape0_[1] = 4;
  arithmeticParameter->in_shape1_[0] = 1;
  arithmeticParameter->in_shape1_[1] = 4;
  arithmeticParameter->out_shape_[0] = 2;
  arithmeticParameter->out_shape_[1] = 4;
}

TEST_F(TestArithmeticFp16, ArTest) {
  std::vector<Tensor *> inputs_;
  std::vector<Tensor *> outputs_;
  auto arithmetic_param_ = new ArithmeticParameter();
  ArithmeticTestInit(&inputs_, &outputs_, arithmetic_param_);

  lite::Context *ctx = new lite::Context;
  ctx->thread_num_ = 2;
  kernel::ArithmeticFp16CPUKernel *arithmetic_fp16 = new kernel::ArithmeticFp16CPUKernel(
    reinterpret_cast<OpParameter *>(arithmetic_param_), inputs_, outputs_, ctx, nullptr);
  arithmetic_fp16->Init();
  arithmetic_fp16->Run();

  std::cout << "output shape:" << std::endl;
  for (int i = 0; i < outputs_.front()->shape().size(); ++i) {
    std::cout << outputs_.front()->shape()[i] << ' ';
  }
  std::cout << std::endl;
  float *out = reinterpret_cast<float *>(outputs_.front()->Data());
  for (int i = 0; i < outputs_.front()->ElementsNum(); ++i) {
    std::cout << out[i] << ' ';
  }
  std::cout << std::endl;
}

}  // namespace mindspore
