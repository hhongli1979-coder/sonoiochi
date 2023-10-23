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
#include "mindspore/core/ops/view/dynamic_broadcast_to_strides_calc.h"

namespace mindspore {
namespace ops {
class TestViewDynamicBroadcastTo : public TestView {
 public:
  TestViewDynamicBroadcastTo() {}
};

/// Feature: DynamicBroadcastTo strides calculator
/// Description: Test view DynamicBroadcastTo strides calculator is right
/// Expectation: success
TEST_F(TestViewDynamicBroadcastTo, func) {
  std::vector<int64_t> tensor_data = {1, 2, 3, 4, 5, 6};
  auto input_tensor = std::make_shared<tensor::Tensor>(tensor_data, kInt64);
  input_tensor->set_shape({2, 3});

  std::vector<int64_t> input_perm_data({2, 2, 3});
  auto input_perm = MakeValue(input_perm_data);

  auto storage_list = DynamicBroadcastToCalc(nullptr, std::vector<ValuePtr>({input_tensor, input_perm}));

  ASSERT_EQ(storage_list.size(), 1);
  ASSERT_FALSE(storage_list[0]->is_contiguous);
  ASSERT_TRUE(storage_list[0]->shape == std::vector<int64_t>({2, 2, 3}));
  ASSERT_TRUE(storage_list[0]->strides == std::vector<int64_t>({0, 3, 1}));
}

/// Feature: DynamicBroadcastTo strides calculator
/// Description: Test view DynamicBroadcastTo strides calculator is right
/// Expectation: success
TEST_F(TestViewDynamicBroadcastTo, ErrorShapeSize) {
  std::vector<int64_t> tensor_data = {1, 2, 3, 4, 5, 6};
  auto input_tensor = std::make_shared<tensor::Tensor>(tensor_data, kInt64);
  input_tensor->set_shape({1, 2, 3});

  auto input_perm = MakeValue(std::vector<int64_t>({2, 3}));
  auto storage_list = DynamicBroadcastToCalc(nullptr, std::vector<ValuePtr>({input_tensor, input_perm}));
  ASSERT_TRUE(storage_list.size() == 0);

  /* primitive error kShape*/
  input_perm = MakeValue(std::vector<int64_t>({-1, 1, 2, 3}));
  storage_list = DynamicBroadcastToCalc(nullptr, std::vector<ValuePtr>({input_tensor, input_perm}));
  ASSERT_TRUE(storage_list.size() == 0);

  /* mismatched shape */
  input_perm = MakeValue(std::vector<int64_t>({2, 1, 3, 3}));
  storage_list = DynamicBroadcastToCalc(nullptr, std::vector<ValuePtr>({input_tensor, input_perm}));
  ASSERT_TRUE(storage_list.size() == 0);
}

/// Feature: DynamicBroadcastTo strides calculator
/// Description: Test view DynamicBroadcastTo strides calculator is right
/// Expectation: success
TEST_F(TestViewDynamicBroadcastTo, BroadDim) {
  auto prim = std::make_shared<Primitive>("DynamicBroadcastTo");

  std::vector<int64_t> tensor_data = {1, 2, 3, 4, 5, 6};
  auto input_tensor = std::make_shared<tensor::Tensor>(tensor_data, kInt64);
  input_tensor->set_shape({1, 2, 3});

  auto input_perm = MakeValue(std::vector<int64_t>({2, 1, -1, 3}));
  auto storage_list = DynamicBroadcastToCalc(prim, std::vector<ValuePtr>({input_tensor, input_perm}));
  ASSERT_EQ(storage_list.size(), 1);
  ASSERT_FALSE(storage_list[0]->is_contiguous);
  ASSERT_TRUE(storage_list[0]->shape == std::vector<int64_t>({2, 1, 2, 3}));
  ASSERT_TRUE(storage_list[0]->strides == std::vector<int64_t>({0, 6, 3, 1}));

  input_perm = MakeValue(std::vector<int64_t>({3, 2, 3}));
  storage_list = DynamicBroadcastToCalc(prim, std::vector<ValuePtr>({input_tensor, input_perm}));
  ASSERT_EQ(storage_list.size(), 1);
  ASSERT_FALSE(storage_list[0]->is_contiguous);
  ASSERT_TRUE(storage_list[0]->shape == std::vector<int64_t>({3, 2, 3}));
  ASSERT_TRUE(storage_list[0]->strides == std::vector<int64_t>({0, 3, 1}));
}
}  // namespace ops
}  // namespace mindspore