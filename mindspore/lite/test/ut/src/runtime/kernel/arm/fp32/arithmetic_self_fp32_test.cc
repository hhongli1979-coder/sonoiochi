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
#include <math.h>
#include "mindspore/core/utils/log_adapter.h"
#include "common/common_test.h"
#include "include/context.h"
#include "src/common/file_utils.h"
#include "mindspore/lite/src/lite_kernel.h"
#include "mindspore/lite/src/kernel_registry.h"
#include "mindspore/lite/src/runtime/kernel/arm/opclib/fp32/arithmetic_self.h"
#include "mindspore/lite/src/runtime/kernel/arm/opclib/errorcode.h"

using mindspore::lite::Context;

namespace mindspore {

class TestArithmeticSelfTestFp32 : public mindspore::Common {
 public:
  TestArithmeticSelfTestFp32(){};
};

TEST_F(TestArithmeticSelfTestFp32, AbsTest) {
  std::vector<float> in = {13.71383,  8.055829,  6.5845337,  -9.25232,  -4.24519,  11.550042,
                           4.0682936, -8.254251, -2.4522753, 13.641247, -2.365638, -3548.678};
  std::vector<float> except_out = {13.71383,  8.055829, 6.5845337, 9.25232,   4.24519,  11.550042,
                                   4.0682936, 8.254251, 2.4522753, 13.641247, 2.365638, 3548.678};
  auto in_ptr = in.data();
  auto exc_out_ptr = except_out.data();

  int size = 12;
  auto out = new float[size];

  int ret = ElementAbs(in_ptr, out, size);
  ASSERT_EQ(ret, 0);
  CompareOutputData(out, exc_out_ptr, size, 0.00001);

  delete[] out;
}

TEST_F(TestArithmeticSelfTestFp32, RoundTest) {
  std::vector<float> in = {13.71383,  8.055829,  6.5845337,  -9.25232,  -4.24519,  11.550042,
                           4.0682936, -8.254251, -2.4522753, 13.641247, -2.365638, -3548.678};
  std::vector<float> except_out = {14.0, 8.0, 7.0, -9.0, -4.0, 12.0, 4.0, -8.0, -2.0, 14.0, -2.0, -3549.0};
  auto in_ptr = in.data();
  auto exc_out_ptr = except_out.data();

  int size = 12;
  auto out = new float[size];

  int ret = ElementRound(in_ptr, out, size);
  ASSERT_EQ(ret, 0);
  CompareOutputData(out, exc_out_ptr, size, 0.00001);

  delete[] out;
}

TEST_F(TestArithmeticSelfTestFp32, CosTest) {
  std::vector<float> in = {-1.2, -1.01, -0.03, 0.0, 1.1, 2.3345, 15, 20.01, 35.1, 31.415};
  int size = 10;
  std::vector<float> except_out(size);
  for (int i = 0; i < size; i++) {
    except_out[i] = cos(in[i]);
  }
  auto in_ptr = in.data();
  auto exc_out_ptr = except_out.data();
  auto out = new float[size];
  int ret = ElementCos(in_ptr, out, size);
  ASSERT_EQ(ret, 0);
  CompareOutputData(out, exc_out_ptr, size, 0.00001);

  delete[] out;
}

TEST_F(TestArithmeticSelfTestFp32, SinTest) {
  std::vector<float> in = {-1.2, -1.01, -0.03, 0.0, 1.1, 2.3345, 15, 20.01, 35.1, 31.415};
  int size = 10;
  std::vector<float> except_out(size);
  for (int i = 0; i < size; i++) {
    except_out[i] = sin(in[i]);
  }
  auto in_ptr = in.data();
  auto exc_out_ptr = except_out.data();
  auto out = new float[size];

  int ret = ElementSin(in_ptr, out, size);
  ASSERT_EQ(ret, 0);
  CompareOutputData(out, exc_out_ptr, size, 0.00001);

  delete[] out;
}

TEST_F(TestArithmeticSelfTestFp32, ExpTest) {
  std::vector<float> in = {-1.2, -1.01, -0.03, 0.0, 1.1, 2.3345, 15, 20.01, 3.0, 3.1415};
  int size = 10;
  std::vector<float> except_out(size);
  for (int i = 0; i < size; i++) {
    except_out[i] = exp(in[i]);
  }
  auto in_ptr = in.data();
  auto exc_out_ptr = except_out.data();
  auto out = new float[size];

  int ret = ElementExp(in_ptr, out, size);
  ASSERT_EQ(ret, 0);
  CompareOutputData(out, exc_out_ptr, size, 0.00001);

  delete[] out;
}

TEST_F(TestArithmeticSelfTestFp32, LogTest) {
  std::vector<float> in = {11.2, 1.01, 0.03, 100, 1.1, 2.3345, 15, 20.01, 3.0, 3.1415};
  int size = 10;
  std::vector<float> except_out(size);
  for (int i = 0; i < size; i++) {
    except_out[i] = log(in[i]);
  }
  auto in_ptr = in.data();
  auto exc_out_ptr = except_out.data();
  auto out = new float[size];

  int ret = ElementLog(in_ptr, out, size);
  ASSERT_EQ(ret, 0);
  CompareOutputData(out, exc_out_ptr, size, 0.00001);

  delete[] out;
}

TEST_F(TestArithmeticSelfTestFp32, SqrtTest) {
  std::vector<float> in = {1.2, 100, 0.03, 0.0, 1.1, 2.3345, 15, 20.01, 3.0, 3.1415};
  int size = 10;
  std::vector<float> except_out(size);
  for (int i = 0; i < size; i++) {
    except_out[i] = sqrt(in[i]);
  }
  auto in_ptr = in.data();
  auto exc_out_ptr = except_out.data();
  auto out = new float[size];

  int ret = ElementSqrt(in_ptr, out, size);
  ASSERT_EQ(ret, 0);
  CompareOutputData(out, exc_out_ptr, size, 0.00001);

  delete[] out;
}

TEST_F(TestArithmeticSelfTestFp32, RsqrtTest) {
  std::vector<float> in = {1.2, 100, 0.03, 10.0, 1.1, 2.3345, 15, 20.01, 3.0, 3.1415};
  int size = 10;
  std::vector<float> except_out(size);
  for (int i = 0; i < size; i++) {
    except_out[i] = 1.f / sqrt(in[i]);
  }
  auto in_ptr = in.data();
  auto exc_out_ptr = except_out.data();
  auto out = new float[size];

  int ret = ElementRsqrt(in_ptr, out, size);
  ASSERT_EQ(ret, 0);
  CompareOutputData(out, exc_out_ptr, size, 0.00001);

  delete[] out;
}

TEST_F(TestArithmeticSelfTestFp32, SquareTest) {
  std::vector<float> in = {-1.2, 100, 0.03, 0.0, -1.1, 2.3345, 15, -20.01, 3.0, 3.1415};
  int size = 10;
  std::vector<float> except_out(size);
  for (int i = 0; i < size; i++) {
    except_out[i] = in[i] * in[i];
  }
  auto in_ptr = in.data();
  auto exc_out_ptr = except_out.data();
  auto out = new float[size];

  int ret = ElementSquare(in_ptr, out, size);
  ASSERT_EQ(ret, 0);
  CompareOutputData(out, exc_out_ptr, size, 0.00001);

  delete[] out;
}

TEST_F(TestArithmeticSelfTestFp32, LogicalNotTest) {
  std::vector<float> in = {-1.2, 100, 0.03, 0.0, -1.1, 2.3345, 15, -20.01, 3.0, 3.1415};
  int size = 10;
  std::vector<float> except_out(size);
  for (int i = 0; i < size; i++) {
    except_out[i] = (float)(!((bool)in[i]));
  }
  auto in_ptr = in.data();
  auto exc_out_ptr = except_out.data();
  auto out = new float[size];

  int ret = ElementLogicalNot(in_ptr, out, size);
  ASSERT_EQ(ret, 0);
  CompareOutputData(out, exc_out_ptr, size, 0.00001);

  delete[] out;
}

TEST_F(TestArithmeticSelfTestFp32, LogTest_1) {
  std::vector<float> in = {11.2, 1.01, 0.03, 0, 1.1, 2.3345, 15, 20.01, 3.0, 3.1415};
  int size = 10;
  std::vector<float> except_out(size);
  for (int i = 0; i < size; i++) {
    except_out[i] = log(in[i]);
  }
  auto in_ptr = in.data();
  auto exc_out_ptr = except_out.data();
  auto out = new float[size];

  int ret = ElementLog(in_ptr, out, size);
  ASSERT_EQ(ret, OPCLIB_ERRCODE_LOG_NEGATIVE_OR_ZERO);

  delete[] out;
}

TEST_F(TestArithmeticSelfTestFp32, RsqrtTest_1) {
  std::vector<float> in = {1.2, 100, 0.03, 0.0, 1.1, 2.3345, 15, 20.01, 3.0, 3.1415};
  int size = 10;
  std::vector<float> except_out(size);
  for (int i = 0; i < size; i++) {
    except_out[i] = 1.f / sqrt(in[i]);
  }
  auto in_ptr = in.data();
  auto exc_out_ptr = except_out.data();
  auto out = new float[size];

  int ret = ElementRsqrt(in_ptr, out, size);
  ASSERT_EQ(ret, OPCLIB_ERRCODE_RSQRT_NEGATIVE_OR_ZERO);

  delete[] out;
}

TEST_F(TestArithmeticSelfTestFp32, FloorTest) {
  std::vector<float> input = {1.1, -1.1, 3.123, -5.432, 0.1234, -0.0312};
  std::vector<int> in_shape = {1, 2, 3};
  std::vector<float> correct_out = {1.0, -2.0, 3.0, -6.0, 0, -1.0};
  auto in_ptr = input.data();
  auto corr_out_ptr = correct_out.data();
  int size = 1 * 2 * 3;
  auto out = new float[size];
  std::vector<int> out_shape = {1, 2, 3};
  std::vector<int *> shapes(2, nullptr);
  shapes[0] = in_shape.data();
  shapes[1] = out_shape.data();

  lite::tensor::Tensor input_tensor;
  input_tensor.SetData(input.data());
  input_tensor.set_shape(in_shape);
  std::vector<lite::tensor::Tensor *> inputs_tensor(1);
  inputs_tensor[0] = &input_tensor;
  std::vector<lite::tensor::Tensor *> outputs_tensor;
  lite::tensor::Tensor output_tensor;
  output_tensor.set_shape(in_shape);
  output_tensor.SetData(out);
  outputs_tensor.push_back(&output_tensor);

  ArithmeticSelfParameter op_param;
  lite::Context *ctx = new Context();
  ctx->threadNum = 4;
  op_param.op_parameter_.type_ = schema::PrimitiveType_Floor;
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, schema::PrimitiveType_Floor};
  auto creator = lite::KernelRegistry::GetInstance()->GetKernelCreator(desc);
  ASSERT_NE(creator, nullptr);
  kernel::LiteKernel *kernel = creator(inputs_tensor, outputs_tensor, (OpParameter *)&op_param, ctx, desc);
  ASSERT_NE(kernel, nullptr);
  kernel->Run();

  CompareOutputData(out, corr_out_ptr, size, 0.00001);
  input_tensor.SetData(nullptr);
  output_tensor.SetData(nullptr);
  delete[] out;
  delete ctx;
}

TEST_F(TestArithmeticSelfTestFp32, SqrtTest_1) {
  std::vector<float> in = {1.2, -100, 0.03, 0.0, 1.1, 2.3345, 15, 20.01, 3.0, 3.1415};
  int size = 10;
  std::vector<float> except_out(size);
  for (int i = 0; i < size; i++) {
    except_out[i] = sqrt(in[i]);
  }
  auto in_ptr = in.data();
  auto exc_out_ptr = except_out.data();
  auto out = new float[size];

  int ret = ElementSqrt(in_ptr, out, size);
  ASSERT_EQ(ret, OPCLIB_ERRCODE_SQRT_NEGATIVE);

  delete[] out;
}

}  // namespace mindspore
