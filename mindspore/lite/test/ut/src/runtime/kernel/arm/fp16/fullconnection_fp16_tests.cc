/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include "common/common_test.h"
#include "nnacl/matmul_parameter.h"
#include "src/inner_context.h"
#include "src/kernel_registry.h"
#include "src/lite_kernel.h"
#include "schema/ops_generated.h"

namespace mindspore {
class TestFcFp16 : public mindspore::CommonTest {
 public:
  TestFcFp16() {}
  void FcTest4_Resize(std::vector<lite::Tensor *> *inputs, std::vector<lite::Tensor *> *outputs);
};


void TestFcFp16::FcTest4_Resize(std::vector<lite::Tensor *> *inputs, std::vector<lite::Tensor *> *outputs) {
  auto &in_tensor = inputs->at(0);
  in_tensor->FreeData();
  in_tensor->set_shape({2, 4});
  float16_t in[] = {1, 2, 3, 4, 2, 3, 1, 2};
  memcpy(in_tensor->MutableData(), in, in_tensor->Size());

  auto &out_tensor = outputs->at(0);
  out_tensor->FreeData();
  out_tensor->set_shape({2, 10});
  out_tensor->MallocData();
}

TEST_F(TestFcFp16, FcTest4_Vec2Batch) {
  std::vector<lite::Tensor *> inputs;
  inputs.push_back(CreateTensor<float16_t>(kNumberTypeFloat16, {1, 4}, {1, 2, 3, 4}));
  std::vector<float16_t> weight = {1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5,
                               6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 9, 9, 9, 9, 1, 2, 3, 4};
  inputs.push_back(
    CreateTensor<float16_t>(kNumberTypeFloat16, {10, 4}, weight, mindspore::NHWC, lite::Category::CONST_TENSOR));
  inputs.push_back(CreateTensor<float16_t>(kNumberTypeFloat16, {10}, {1, 1, 1, 1, 1, 2, 2, 2, 2, 2}, mindspore::NHWC,
                                       lite::Category::CONST_TENSOR));

  std::vector<lite::Tensor *> outputs;
  outputs.push_back(CreateTensor<float16_t>(kNumberTypeFloat16, {1, 10}, {}));

  auto param = static_cast<MatMulParameter *>(malloc(sizeof(MatMulParameter)));
  memset(param, 0, sizeof(MatMulParameter));
#ifdef SUPPORT_TRAIN
  param->op_parameter_.is_train_session_ = true;
#else
  param->op_parameter_.is_train_session_ = false;
#endif
  param->a_transpose_ = false;
  param->b_transpose_ = true;
  param->has_bias_ = true;
  param->act_type_ = ActType_No;

  auto ctx = std::make_shared<lite::InnerContext>();
  ctx->thread_num_ = 2;
  ASSERT_EQ(ctx->Init(), lite::RET_OK);
  param->op_parameter_.thread_num_ = ctx->thread_num_;

  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, kNumberTypeFloat16, schema::PrimitiveType_FullConnection};
  auto creator = lite::KernelRegistry::GetInstance()->GetCreator(desc);
  ASSERT_NE(creator, nullptr);
  auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx.get(), desc);
  ASSERT_NE(kernel, nullptr);
  ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
#ifdef SUPPORT_TRAIN
  kernel->AllocWorkspace();
#endif
  ASSERT_EQ(kernel->Run(), lite::RET_OK);

  std::vector<float16_t> except_result = {11, 21, 31, 41, 51, 62, 72, 82, 92, 32};
  ASSERT_EQ(0, CompareOutputData(static_cast<float16_t *>(outputs[0]->data()), except_result.data(),
                                 outputs[0]->ElementsNum(), 0.000001));
  FcTest4_Resize(&inputs, &outputs);
  ASSERT_EQ(kernel->ReSize(), lite::RET_OK);
#ifdef SUPPORT_TRAIN
  kernel->FreeWorkspace();
  kernel->AllocWorkspace();
#endif
  ASSERT_EQ(kernel->Run(), lite::RET_OK);
  except_result = {11, 21, 31, 41, 51, 62, 72, 82, 92, 32, 9, 17, 25, 33, 41, 50, 58, 66, 74, 21};
  ASSERT_EQ(0, CompareOutputData(static_cast<float16_t *>(outputs[0]->data()), except_result.data(),
                                 outputs[0]->ElementsNum(), 0.000001));
#ifdef SUPPORT_TRAIN
  kernel->FreeWorkspace();
#endif
  delete kernel;
  DestroyTensors(inputs);
  DestroyTensors(outputs);
}
}  // namespace mindspore
