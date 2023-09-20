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
#include "mindspore/core/ops/view/split_strides_calc.h"

namespace mindspore {
namespace ops {
class TestViewSplit : public TestView {
 public:
  TestViewSplit() {}
};

/// Feature: Split strides calculator
/// Description: Test view Split strides calculator is right
/// Expectation: success
TEST_F(TestViewSplit, ErrorInputs) {
  std::vector<int64_t> tensor_data = {1, 2, 3, 4, 5, 6};
  auto input_tensor = std::make_shared<tensor::Tensor>(tensor_data, kInt64);
  input_tensor->set_shape({1, 2, 3});

  /* error axis */
  auto input_perm = MakeValue(std::vector<int64_t>({1, 2}));
  auto input_axis = MakeValue(int64_t(-1));
  auto storage_list = SplitCalc(nullptr, std::vector<ValuePtr>({input_tensor, input_perm, input_axis}));
  ASSERT_TRUE(storage_list.size() == 0);

  /* error axis */
  input_perm = MakeValue(std::vector<int64_t>({1, 2}));
  input_axis = MakeValue(int64_t(3));
  storage_list = SplitCalc(nullptr, std::vector<ValuePtr>({input_tensor, input_perm, input_axis}));
  ASSERT_TRUE(storage_list.size() == 0);

  /* error sections */
  input_perm = MakeValue(std::vector<int64_t>({1, 1}));
  input_axis = MakeValue(int64_t(2));
  storage_list = SplitCalc(nullptr, std::vector<ValuePtr>({input_tensor, input_perm, input_axis}));
  ASSERT_TRUE(storage_list.size() == 0);

  /* error sections */
  input_perm = MakeValue(std::vector<int64_t>({-1, 4}));
  input_axis = MakeValue(int64_t(2));
  storage_list = SplitCalc(nullptr, std::vector<ValuePtr>({input_tensor, input_perm, input_axis}));
  ASSERT_TRUE(storage_list.size() == 0);

  /* error size */
  input_perm = MakeValue(int64_t(-1));
  input_axis = MakeValue(int64_t(2));
  storage_list = SplitCalc(nullptr, std::vector<ValuePtr>({input_tensor, input_perm, input_axis}));
  ASSERT_TRUE(storage_list.size() == 0);
}

/// Feature: Split strides calculator
/// Description: Test view Split strides calculator is right
/// Expectation: success
TEST_F(TestViewSplit, SplitFunction) {
  std::vector<int64_t> tensor_data = {1, 2, 3, 4, 5, 6};
  auto input_tensor = std::make_shared<tensor::Tensor>(tensor_data, kInt64);
  input_tensor->set_shape({1, 2, 3});

  auto input_perm = MakeValue(std::vector<int64_t>({1, 2}));
  auto input_axis = MakeValue(int64_t(2));
  auto storage_list = SplitCalc(nullptr, std::vector<ValuePtr>({input_tensor, input_perm, input_axis}));
  ASSERT_EQ(storage_list.size(), 2);
  ASSERT_FALSE(storage_list[0]->is_contiguous);
  ASSERT_TRUE(storage_list[0]->shape == std::vector<int64_t>({1, 2, 1}));
  ASSERT_TRUE(storage_list[0]->strides == std::vector<int64_t>({6, 3, 1}));
  ASSERT_TRUE(storage_list[0]->storage_offset == 0);
  ASSERT_FALSE(storage_list[1]->is_contiguous);
  ASSERT_TRUE(storage_list[1]->shape == std::vector<int64_t>({1, 2, 2}));
  ASSERT_TRUE(storage_list[1]->strides == std::vector<int64_t>({6, 3, 1}));
  ASSERT_TRUE(storage_list[1]->storage_offset == 1);

  input_perm = MakeValue(int64_t(2));
  input_axis = MakeValue(int64_t(2));
  storage_list = SplitCalc(nullptr, std::vector<ValuePtr>({input_tensor, input_perm, input_axis}));
  ASSERT_EQ(storage_list.size(), 2);
  ASSERT_FALSE(storage_list[0]->is_contiguous);
  ASSERT_TRUE(storage_list[0]->shape == std::vector<int64_t>({1, 2, 2}));
  ASSERT_TRUE(storage_list[0]->strides == std::vector<int64_t>({6, 3, 1}));
  ASSERT_TRUE(storage_list[0]->storage_offset == 0);
  ASSERT_FALSE(storage_list[1]->is_contiguous);
  ASSERT_TRUE(storage_list[1]->shape == std::vector<int64_t>({1, 2, 1}));
  ASSERT_TRUE(storage_list[1]->strides == std::vector<int64_t>({6, 3, 1}));
  ASSERT_TRUE(storage_list[1]->storage_offset == 2);

  input_perm = MakeValue(int64_t(4));
  input_axis = MakeValue(int64_t(2));
  storage_list = SplitCalc(nullptr, std::vector<ValuePtr>({input_tensor, input_perm, input_axis}));
  ASSERT_EQ(storage_list.size(), 1);
  ASSERT_TRUE(storage_list[0]->is_contiguous);
  ASSERT_TRUE(storage_list[0]->shape == std::vector<int64_t>({1, 2, 3}));
  ASSERT_TRUE(storage_list[0]->strides == std::vector<int64_t>({6, 3, 1}));
  ASSERT_TRUE(storage_list[0]->storage_offset == 0);

  input_tensor->set_shape({2, 1, 3});
  input_perm = MakeValue(int64_t(1));
  input_axis = MakeValue(int64_t(0));
  storage_list = SplitCalc(nullptr, std::vector<ValuePtr>({input_tensor, input_perm, input_axis}));
  ASSERT_EQ(storage_list.size(), 2);
  ASSERT_TRUE(storage_list[0]->is_contiguous);
  ASSERT_TRUE(storage_list[0]->shape == std::vector<int64_t>({1, 1, 3}));
  ASSERT_TRUE(storage_list[0]->strides == std::vector<int64_t>({3, 3, 1}));
  ASSERT_TRUE(storage_list[0]->storage_offset == 0);
  ASSERT_TRUE(storage_list[1]->is_contiguous);
  ASSERT_TRUE(storage_list[1]->shape == std::vector<int64_t>({1, 1, 3}));
  ASSERT_TRUE(storage_list[1]->strides == std::vector<int64_t>({3, 3, 1}));
  ASSERT_TRUE(storage_list[1]->storage_offset == 3);
}
}  // namespace ops
}  // namespace mindspore