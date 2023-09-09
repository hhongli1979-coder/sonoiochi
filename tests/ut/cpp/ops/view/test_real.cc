/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "test_view.h"
#include "mindspore/core/ops/view/real_strides_calc.h"

namespace mindspore {
namespace ops {
class TestViewReal : public TestView {
 public:
  TestViewReal() {}
};

/// Feature: Real strides calculator
/// Description: Test view Real strides calculator is right
/// Expectation: success
TEST_F(TestViewReal, View) {
  auto prim = std::make_shared<Primitive>("Real");
  std::vector<int64_t> tensor_data = {1, 2, 3, 4, 5, 6};
  auto input_tensor = std::make_shared<tensor::Tensor>(tensor_data, kInt64);
  input_tensor->set_shape({2, 3});
  std::vector<ValuePtr> inputs;
  inputs.emplace_back(input_tensor);
  auto storage_info = RealCalc(prim, inputs);
  size_t expect_offset = 0;
  std::vector<int64_t> expect_strides({3, 1});
  ASSERT_FALSE(storage_info.empty());
  ASSERT_TRUE(storage_info[0]->is_contiguous);
  ASSERT_TRUE(storage_info[0]->strides == expect_strides);
  ASSERT_TRUE(storage_info[0]->storage_offset == expect_offset);

  // 测试input为复数类型时
  auto input_tensor_comp =
    std::make_shared<tensor::Tensor>(kNumberTypeComplex64, std::vector<int64_t>{2, 3}, &tensor_data, kNumberTypeUInt64);
  std::vector<ValuePtr> inputs_comp;
  inputs_comp.emplace_back(input_tensor_comp);
  storage_info = RealCalc(prim, inputs_comp);
  expect_offset = 0;
  std::vector<int64_t> expect_strides_2({6, 2});
  ASSERT_FALSE(storage_info.empty());
  ASSERT_FALSE(storage_info[0]->is_contiguous);
  ASSERT_TRUE(storage_info[0]->strides == expect_strides_2);
  ASSERT_TRUE(storage_info[0]->storage_offset == expect_offset);
}
}  // namespace ops
}  // namespace mindspore
