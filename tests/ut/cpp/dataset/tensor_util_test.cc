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
#include <memory>
#include <string>

#include "common/common.h"
#include "mindspore/ccsrc/minddata/dataset/core/tensor_util.h"
#include "minddata/dataset/core/client.h"

using namespace mindspore::dataset;

namespace py = pybind11;

class MindDataTestTensorUtil : public UT::Common {
 public:
  MindDataTestTensorUtil() {}

  void SetUp() { GlobalInit(); }
};

TEST_F(MindDataTestTensorUtil, TensorAddBool) {
  std::vector<bool> x1_input = {true, true, false, false, false, true};
  std::shared_ptr<Tensor> x1;
  Tensor::CreateFromVector(x1_input, TensorShape({2, 3}), &x1);

  std::vector<bool> x2_input = {false, false, true, true, false, true};
  std::shared_ptr<Tensor> x2;
  Tensor::CreateFromVector(x2_input, TensorShape({2, 3}), &x2);

  std::shared_ptr<Tensor> output;
  ASSERT_OK(Add(x1, x2, &output));

  std::vector<bool> out = {true, true, true, true, false, true};
  std::shared_ptr<Tensor> expected;
  Tensor::CreateFromVector(out, TensorShape({2, 3}), &expected);

  ASSERT_TRUE(*output == *expected);
  MS_LOG(INFO) << "MindDataTensorAddOp-TestOp end.";
}

TEST_F(MindDataTestTensorUtil, TensorAddUint) {
  std::vector<uint64_t> x1_input = {4, 4, 4, 4, 2, 2};
  std::shared_ptr<Tensor> x1;
  Tensor::CreateFromVector(x1_input, TensorShape({2, 3}), &x1);

  std::vector<uint64_t> x2_input = {2, 2, 2, 4, 4, 1};
  std::shared_ptr<Tensor> x2;
  Tensor::CreateFromVector(x2_input, TensorShape({2, 3}), &x2);

  std::shared_ptr<Tensor> output;
  ASSERT_OK(Add(x1, x2, &output));

  std::vector<uint64_t> out = {6, 6, 6, 8, 6, 3};
  std::shared_ptr<Tensor> expected;
  Tensor::CreateFromVector(out, TensorShape({2, 3}), &expected);

  ASSERT_TRUE(*output == *expected);
  MS_LOG(INFO) << "MindDataTensorAddOp-TestOp end.";
}

TEST_F(MindDataTestTensorUtil, TensorAddInt) {
  std::vector<int64_t> x1_input = {4, 4, 4, 4, 2, 2};
  std::shared_ptr<Tensor> x1;
  Tensor::CreateFromVector(x1_input, TensorShape({2, 3}), &x1);

  std::vector<int64_t> x2_input = {2, 2, 2, 4, 4, 1};
  std::shared_ptr<Tensor> x2;
  Tensor::CreateFromVector(x2_input, TensorShape({2, 3}), &x2);

  std::shared_ptr<Tensor> output;
  ASSERT_OK(Add(x1, x2, &output));

  std::vector<int64_t> out = {6, 6, 6, 8, 6, 3};
  std::shared_ptr<Tensor> expected;
  Tensor::CreateFromVector(out, TensorShape({2, 3}), &expected);

  ASSERT_TRUE(*output == *expected);
  MS_LOG(INFO) << "MindDataTensorAddOp-TestOp end.";
}

TEST_F(MindDataTestTensorUtil, TensorAddFloat) {
  std::vector<float_t> x1_input = {4, 4, 4, 4, 2, 2};
  std::shared_ptr<Tensor> x1;
  Tensor::CreateFromVector(x1_input, TensorShape({2, 3}), &x1);

  std::vector<float_t> x2_input = {2, 2, 2, 4, 4, 1};
  std::shared_ptr<Tensor> x2;
  Tensor::CreateFromVector(x2_input, TensorShape({2, 3}), &x2);

  std::shared_ptr<Tensor> output;
  ASSERT_OK(Add(x1, x2, &output));

  std::vector<float_t> out = {6, 6, 6, 8, 6, 3};
  std::shared_ptr<Tensor> expected;
  Tensor::CreateFromVector(out, TensorShape({2, 3}), &expected);

  ASSERT_TRUE(*output == *expected);
  MS_LOG(INFO) << "MindDataTensorAddOp-TestOp end.";
}

TEST_F(MindDataTestTensorUtil, TensorAddDouble) {
  std::vector<double_t> x1_input = {4, 4, 4, 4, 2, 2};
  std::shared_ptr<Tensor> x1;
  Tensor::CreateFromVector(x1_input, TensorShape({2, 3}), &x1);

  std::vector<double_t> x2_input = {2, 2, 2, 4, 4, 1};
  std::shared_ptr<Tensor> x2;
  Tensor::CreateFromVector(x2_input, TensorShape({2, 3}), &x2);

  std::shared_ptr<Tensor> output;
  ASSERT_OK(Add(x1, x2, &output));

  std::vector<double_t> out = {6, 6, 6, 8, 6, 3};
  std::shared_ptr<Tensor> expected;
  Tensor::CreateFromVector(out, TensorShape({2, 3}), &expected);

  ASSERT_TRUE(*output == *expected);
  MS_LOG(INFO) << "MindDataTensorAddOp-TestOp end.";
}

TEST_F(MindDataTestTensorUtil, TensorSubBool) {
  std::vector<bool> x1_input = {true, false, true, false, true, false};
  std::shared_ptr<Tensor> x1;
  Tensor::CreateFromVector(x1_input, TensorShape({2, 3}), &x1);

  std::vector<bool> x2_input = {true, false, true, false, false, false};
  std::shared_ptr<Tensor> x2;
  Tensor::CreateFromVector(x2_input, TensorShape({2, 3}), &x2);

  std::shared_ptr<Tensor> output;
  ASSERT_OK(Sub(x1, x2, &output));

  std::vector<bool> out = {false, false, false, false, true, false};
  std::shared_ptr<Tensor> expected;
  Tensor::CreateFromVector(out, TensorShape({2, 3}), &expected);

  ASSERT_TRUE(*output == *expected);
  MS_LOG(INFO) << "MindDataTensorSubOp-TestOp end.";
}

TEST_F(MindDataTestTensorUtil, TensorSubUint) {
  std::vector<uint64_t> x1_input = {4, 4, 4, 4, 4, 2};
  std::shared_ptr<Tensor> x1;
  Tensor::CreateFromVector(x1_input, TensorShape({2, 3}), &x1);

  std::vector<uint64_t> x2_input = {2, 2, 2, 4, 2, 1};
  std::shared_ptr<Tensor> x2;
  Tensor::CreateFromVector(x2_input, TensorShape({2, 3}), &x2);

  std::shared_ptr<Tensor> output;
  ASSERT_OK(Sub(x1, x2, &output));

  std::vector<uint64_t> out = {2, 2, 2, 0, 2, 1};
  std::shared_ptr<Tensor> expected;
  Tensor::CreateFromVector(out, TensorShape({2, 3}), &expected);

  ASSERT_TRUE(*output == *expected);
  MS_LOG(INFO) << "MindDataTensorSubOp-TestOp end.";
}

TEST_F(MindDataTestTensorUtil, TensorSubInt) {
  std::vector<int64_t> x1_input = {4, 4, 4, 4, 2, 2};
  std::shared_ptr<Tensor> x1;
  Tensor::CreateFromVector(x1_input, TensorShape({2, 3}), &x1);

  std::vector<int64_t> x2_input = {2, 2, 2, 4, 4, 1};
  std::shared_ptr<Tensor> x2;
  Tensor::CreateFromVector(x2_input, TensorShape({2, 3}), &x2);

  std::shared_ptr<Tensor> output;
  ASSERT_OK(Sub(x1, x2, &output));

  std::vector<int64_t> out = {2, 2, 2, 0, -2, 1};
  std::shared_ptr<Tensor> expected;
  Tensor::CreateFromVector(out, TensorShape({2, 3}), &expected);
  ASSERT_TRUE(*output == *expected);
  MS_LOG(INFO) << "MindDataTensorSubOp-TestOp end.";
}

TEST_F(MindDataTestTensorUtil, TensorSubFloat) {
  std::vector<float_t> x1_input = {4, 4, 4, 4, 2, 2};
  std::shared_ptr<Tensor> x1;
  Tensor::CreateFromVector(x1_input, TensorShape({2, 3}), &x1);

  std::vector<float_t> x2_input = {2, 2, 2, 4, 4, 1};
  std::shared_ptr<Tensor> x2;
  Tensor::CreateFromVector(x2_input, TensorShape({2, 3}), &x2);

  std::shared_ptr<Tensor> output;
  ASSERT_OK(Sub(x1, x2, &output));

  std::vector<float_t> out = {2, 2, 2, 0, -2, 1};
  std::shared_ptr<Tensor> expected;
  Tensor::CreateFromVector(out, TensorShape({2, 3}), &expected);

  ASSERT_TRUE(*output == *expected);
  MS_LOG(INFO) << "MindDataTensorSubOp-TestOp end.";
}

TEST_F(MindDataTestTensorUtil, TensorSubDouble) {
  std::vector<double_t> x1_input = {4, 4, 4, 4, 2, 2};
  std::shared_ptr<Tensor> x1;
  Tensor::CreateFromVector(x1_input, TensorShape({2, 3}), &x1);

  std::vector<double_t> x2_input = {2, 2, 2, 4, 4, 1};
  std::shared_ptr<Tensor> x2;
  Tensor::CreateFromVector(x2_input, TensorShape({2, 3}), &x2);

  std::shared_ptr<Tensor> output;
  ASSERT_OK(Sub(x1, x2, &output));

  std::vector<double_t> out = {2, 2, 2, 0, -2, 1};
  std::shared_ptr<Tensor> expected;
  Tensor::CreateFromVector(out, TensorShape({2, 3}), &expected);

  ASSERT_TRUE(*output == *expected);
  MS_LOG(INFO) << "MindDataTensorSubOp-TestOp end.";
}

TEST_F(MindDataTestTensorUtil, TensorMulBool) {
  std::vector<uint64_t> x1_input = {true, false, true, false, true, false};
  std::shared_ptr<Tensor> x1;
  Tensor::CreateFromVector(x1_input, TensorShape({2, 3}), &x1);

  std::vector<uint64_t> x2_input = {true, false, true, true, false, false};
  std::shared_ptr<Tensor> x2;
  Tensor::CreateFromVector(x2_input, TensorShape({2, 3}), &x2);

  std::shared_ptr<Tensor> output;
  ASSERT_OK(Mul(x1, x2, &output));

  std::vector<uint64_t> out = {true, false, true, false, false, false};
  std::shared_ptr<Tensor> expected;
  Tensor::CreateFromVector(out, TensorShape({2, 3}), &expected);

  ASSERT_TRUE(*output == *expected);
  MS_LOG(INFO) << "MindDataTensorMulOp-TestOp end.";
}

TEST_F(MindDataTestTensorUtil, TensorMulUint) {
  std::vector<uint64_t> x1_input = {4, 4, 4, 4, 2, 2};
  std::shared_ptr<Tensor> x1;
  Tensor::CreateFromVector(x1_input, TensorShape({2, 3}), &x1);

  std::vector<uint64_t> x2_input = {2, 2, 2, 4, 4, 1};
  std::shared_ptr<Tensor> x2;
  Tensor::CreateFromVector(x2_input, TensorShape({2, 3}), &x2);

  std::shared_ptr<Tensor> output;
  ASSERT_OK(Mul(x1, x2, &output));

  std::vector<uint64_t> out = {8, 8, 8, 16, 8, 2};
  std::shared_ptr<Tensor> expected;
  Tensor::CreateFromVector(out, TensorShape({2, 3}), &expected);

  ASSERT_TRUE(*output == *expected);
  MS_LOG(INFO) << "MindDataTensorMulOp-TestOp end.";
}

TEST_F(MindDataTestTensorUtil, TensorMulInt) {
  std::vector<int64_t> x1_input = {4, 4, 4, 4, 2, 2};
  std::shared_ptr<Tensor> x1;
  Tensor::CreateFromVector(x1_input, TensorShape({2, 3}), &x1);

  std::vector<int64_t> x2_input = {2, 2, 2, 4, 4, 1};
  std::shared_ptr<Tensor> x2;
  Tensor::CreateFromVector(x2_input, TensorShape({2, 3}), &x2);

  std::shared_ptr<Tensor> output;
  ASSERT_OK(Mul(x1, x2, &output));

  std::vector<int64_t> out = {8, 8, 8, 16, 8, 2};
  std::shared_ptr<Tensor> expected;
  Tensor::CreateFromVector(out, TensorShape({2, 3}), &expected);

  ASSERT_TRUE(*output == *expected);
  MS_LOG(INFO) << "MindDataTensorMulOp-TestOp end.";
}

TEST_F(MindDataTestTensorUtil, TensorMulFloat) {
  std::vector<float_t> x1_input = {4, 4, 4, 4, 2, 2};
  std::shared_ptr<Tensor> x1;
  Tensor::CreateFromVector(x1_input, TensorShape({2, 3}), &x1);

  std::vector<float_t> x2_input = {2, 2, 2, 4, 4, 1};
  std::shared_ptr<Tensor> x2;
  Tensor::CreateFromVector(x2_input, TensorShape({2, 3}), &x2);

  std::shared_ptr<Tensor> output;
  ASSERT_OK(Mul(x1, x2, &output));

  std::vector<float_t> out = {8, 8, 8, 16, 8, 2};
  std::shared_ptr<Tensor> expected;
  Tensor::CreateFromVector(out, TensorShape({2, 3}), &expected);

  ASSERT_TRUE(*output == *expected);
  MS_LOG(INFO) << "MindDataTensorMulOp-TestOp end.";
}

TEST_F(MindDataTestTensorUtil, TensorMulDouble) {
  std::vector<double_t> x1_input = {4, 4, 4, 4, 2, 2};
  std::shared_ptr<Tensor> x1;
  Tensor::CreateFromVector(x1_input, TensorShape({2, 3}), &x1);

  std::vector<double_t> x2_input = {2, 2, 2, 4, 4, 1};
  std::shared_ptr<Tensor> x2;
  Tensor::CreateFromVector(x2_input, TensorShape({2, 3}), &x2);

  std::shared_ptr<Tensor> output;
  ASSERT_OK(Mul(x1, x2, &output));

  std::vector<double_t> out = {8, 8, 8, 16, 8, 2};
  std::shared_ptr<Tensor> expected;
  Tensor::CreateFromVector(out, TensorShape({2, 3}), &expected);

  ASSERT_TRUE(*output == *expected);
  MS_LOG(INFO) << "MindDataTensorMulOp-TestOp end.";
}

TEST_F(MindDataTestTensorUtil, TensorDivBool) {
  std::vector<bool> x1_input = {true, false, true, true, false, false};
  std::shared_ptr<Tensor> x1;
  Tensor::CreateFromVector(x1_input, TensorShape({2, 3}), &x1);

  std::vector<bool> x2_input = {true, true, true, true, true, true};
  std::shared_ptr<Tensor> x2;
  Tensor::CreateFromVector(x2_input, TensorShape({2, 3}), &x2);

  std::shared_ptr<Tensor> output;
  ASSERT_OK(Div(x1, x2, &output));

  std::vector<bool> out = {true, false, true, true, false, false};
  std::shared_ptr<Tensor> expected;
  Tensor::CreateFromVector(out, TensorShape({2, 3}), &expected);

  ASSERT_TRUE(*output == *expected);
  MS_LOG(INFO) << "MindDataTensorDivOp-TestOp end.";
}

TEST_F(MindDataTestTensorUtil, TensorDivUint) {
  std::vector<uint64_t> x1_input = {4, 4, 4, 4, 2, 2};
  std::shared_ptr<Tensor> x1;
  Tensor::CreateFromVector(x1_input, TensorShape({2, 3}), &x1);

  std::vector<uint64_t> x2_input = {2, 2, 2, 4, 4, 1};
  std::shared_ptr<Tensor> x2;
  Tensor::CreateFromVector(x2_input, TensorShape({2, 3}), &x2);

  std::shared_ptr<Tensor> output;
  ASSERT_OK(Div(x1, x2, &output));

  std::vector<uint64_t> out = {2, 2, 2, 1, 0, 2};
  std::shared_ptr<Tensor> expected;
  Tensor::CreateFromVector(out, TensorShape({2, 3}), &expected);

  ASSERT_TRUE(*output == *expected);
  MS_LOG(INFO) << "MindDataTensorDivOp-TestOp end.";
}

TEST_F(MindDataTestTensorUtil, TensorDivInt) {
  std::vector<int32_t> x1_input = {4, 4, 4, 4, 2, 2};
  std::shared_ptr<Tensor> x1;
  Tensor::CreateFromVector(x1_input, TensorShape({2, 3}), &x1);

  std::vector<int32_t> x2_input = {2, 2, 2, 4, 4, 1};
  std::shared_ptr<Tensor> x2;
  Tensor::CreateFromVector(x2_input, TensorShape({2, 3}), &x2);

  std::shared_ptr<Tensor> output;
  ASSERT_OK(Div(x1, x2, &output));

  std::vector<int32_t> out = {2, 2, 2, 1, 0, 2};
  std::shared_ptr<Tensor> expected;
  Tensor::CreateFromVector(out, TensorShape({2, 3}), &expected);

  ASSERT_TRUE(*output == *expected);
  MS_LOG(INFO) << "MindDataTensorDivOp-TestOp end.";
}

TEST_F(MindDataTestTensorUtil, TensorDivFloat) {
  std::vector<float_t> x1_input = {4, 4, 4, 4, 2, 2};
  std::shared_ptr<Tensor> x1;
  Tensor::CreateFromVector(x1_input, TensorShape({2, 3}), &x1);

  std::vector<float_t> x2_input = {2, 2, 2, 4, 4, 1};
  std::shared_ptr<Tensor> x2;
  Tensor::CreateFromVector(x2_input, TensorShape({2, 3}), &x2);

  std::shared_ptr<Tensor> output;
  ASSERT_OK(Div(x1, x2, &output));

  std::vector<float_t> out = {2, 2, 2, 1, 0.5, 2};
  std::shared_ptr<Tensor> expected;
  Tensor::CreateFromVector(out, TensorShape({2, 3}), &expected);

  ASSERT_TRUE(*output == *expected);
  MS_LOG(INFO) << "MindDataTensorDivOp-TestOp end.";
}

TEST_F(MindDataTestTensorUtil, TensorDivDouble) {
  std::vector<double_t> x1_input = {4, 4, 4, 4, 2, 2};
  std::shared_ptr<Tensor> x1;
  Tensor::CreateFromVector(x1_input, TensorShape({2, 3}), &x1);

  std::vector<double_t> x2_input = {2, 2, 2, 4, 4, 1};
  std::shared_ptr<Tensor> x2;
  Tensor::CreateFromVector(x2_input, TensorShape({2, 3}), &x2);

  std::shared_ptr<Tensor> output;
  ASSERT_OK(Div(x1, x2, &output));

  std::vector<double_t> out = {2, 2, 2, 1, 0.5, 2};
  std::shared_ptr<Tensor> expected;
  Tensor::CreateFromVector(out, TensorShape({2, 3}), &expected);

  ASSERT_TRUE(*output == *expected);
  MS_LOG(INFO) << "MindDataTensorDivOp-TestOp end.";
}
