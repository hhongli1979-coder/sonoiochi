/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#define private public
#include "include/api/types.h"
#undef private

namespace mindspore {
class TypesTest : public mindspore::CommonTest {
 public:
  TypesTest() = default;
};

/// Feature: MSTensor PadInfo
/// Description: Test set and get pad info.
/// Expectation: success
TEST_F(TypesTest, test_tensor_set_pad_info_SUCCESS) {
  std::vector<std::vector<int64_t>> pad_info = {{1}, {2}};
  MSTensor tensor("", DataType::kNumberTypeInt32, {1}, nullptr, sizeof(int32_t));
  tensor.SetPadInfo(pad_info);
  auto get_pad_info = tensor.PadInfo();
  for (size_t i = 0; i < pad_info.size(); ++i) {
    ASSERT_EQ(get_pad_info[i][0], pad_info[i][0]);
  }
}

/// Feature: MSTensor RawDataShape
/// Description: Test set and raw data shape.
/// Expectation: success
TEST_F(TypesTest, test_tensor_set_raw_data_shape_SUCCESS) {
  std::vector<int64_t> raw_data_shape = {1, 2};
  MSTensor tensor("", DataType::kNumberTypeInt32, {1}, nullptr, sizeof(int32_t));
  tensor.SetRawDataShape(raw_data_shape);
  auto get_raw_data_shape = tensor.RawDataShape();
  for (size_t i = 0; i < raw_data_shape.size(); ++i) {
    ASSERT_EQ(get_raw_data_shape[i], raw_data_shape[i]);
  }
}
}  // namespace mindspore
