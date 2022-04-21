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

#include "src/delegate/npu/op/npu_op.h"
#include "src/delegate/npu/npu_converter_utils.h"

namespace mindspore {
hiai::op::Reshape *NPUOp::ManuallyExpandDims(const ge::Operator *input, std::vector<int64_t> dst_shape,
                                             std::string name, int idx_from_input) {
  MS_ASSERT(input != nullptr);
  auto reshape = new (std::nothrow) hiai::op::Reshape(name);
  if (reshape == nullptr) {
    MS_LOG(ERROR) << "New Reshape NPU operator failed.";
    return nullptr;
  }
  op_buffer_.emplace_back(reshape);
  MS_CHECK_LE(dst_shape.size(), NPU_SHAPE_SIZE, nullptr);
  int64_t valid_dim = dst_shape.size();
  std::vector<int> valid_shape;
  for (int i = 0; i < valid_dim; i++) {
    valid_shape.emplace_back(static_cast<int>(dst_shape.at(i)));
  }
  auto valid_data_ptr = reinterpret_cast<const uint8_t *>(valid_shape.data());
  auto shape = GetNPUConst<int>(valid_data_ptr, {valid_dim}, ge::DT_INT32, name + "_shape");
  if (shape == nullptr) {
    MS_LOG(ERROR) << "Get NPU Const for shape restoration failed.";
    return nullptr;
  }
  op_buffer_.emplace_back(shape);
  reshape->SetInput(0, *input, idx_from_input);
  reshape->set_input_shape(*shape);
  return reshape;
}

hiai::op::Tile *NPUOp::ManuallyTile(const ge::Operator *input, std::vector<int> tile_pattern, std::string name,
                                    int idx_from_input) {
  MS_ASSERT(input != nullptr);
  auto tile = new (std::nothrow) hiai::op::Tile(name);
  if (tile == nullptr) {
    MS_LOG(ERROR) << "New Tile NPU operator failed.";
    return nullptr;
  }
  op_buffer_.emplace_back(tile);
  auto valid_data_ptr = reinterpret_cast<const uint8_t *>(tile_pattern.data());
  auto pattern_dim = static_cast<int64_t>(tile_pattern.size());
  auto pattern = GetNPUConst<int>(valid_data_ptr, {pattern_dim}, ge::DT_INT32, name + "_tile_pattern");
  if (pattern == nullptr) {
    MS_LOG(ERROR) << "Get NPU Const for tile pattern failed.";
    return nullptr;
  }
  op_buffer_.emplace_back(pattern);
  tile->SetInput(0, *input, idx_from_input);
  tile->set_input_multiples(*pattern);
  return tile;
}

std::vector<ge::Operator *> NPUOp::ManuallyBroadcast(
  const std::vector<ge::Operator *> &npu_inputs, const std::vector<std::vector<int64_t>> &in_shapes,
  bool is_matmul_broadcast, std::string name,
  std::unordered_map<int, std::pair<ge::Operator *, int>> index2_multi_out_index) {
  MS_CHECK_GE(npu_inputs.size(), kInputSize1, {});
  MS_CHECK_GE(in_shapes.size(), kInputSize1, {});
  auto input_shape_a = in_shapes.at(0);
  auto input_shape_b = in_shapes.at(1);
  auto input_dim_a = input_shape_a.size();
  auto input_dim_b = input_shape_b.size();
  ge::Operator *valid_input_a = npu_inputs.at(0);
  ge::Operator *valid_input_b = npu_inputs.at(1);
  int idx_from_input_a =
    index2_multi_out_index.find(0) == index2_multi_out_index.end() ? 0 : index2_multi_out_index[0].second;
  int idx_from_input_b =
    index2_multi_out_index.find(1) == index2_multi_out_index.end() ? 0 : index2_multi_out_index[1].second;
  // make sure two inputs have same dims first
  if (input_dim_a != input_dim_b) {
    if (input_dim_a < input_dim_b) {
      input_shape_a.insert(input_shape_a.begin(), input_dim_b - input_dim_a, 1);
      valid_input_a = ManuallyExpandDims(valid_input_a, input_shape_a, name + "_expand_input_a", idx_from_input_a);
      if (valid_input_a == nullptr) {
        MS_LOG(ERROR) << "Expand input_a's dims failed.";
        return {};
      }
      idx_from_input_a = 0;
    } else {
      input_shape_b.insert(input_shape_b.begin(), input_dim_a - input_dim_b, 1);
      valid_input_b = ManuallyExpandDims(valid_input_b, input_shape_b, name + "_expand_input_b", idx_from_input_b);
      if (valid_input_b == nullptr) {
        MS_LOG(ERROR) << "Expand input_b's dims failed.";
        return {};
      }
      idx_from_input_b = 0;
    }
  }
  // manually tile
  std::vector<int> tile_pattern_a(NPU_SHAPE_SIZE, 1);
  std::vector<int> tile_pattern_b(NPU_SHAPE_SIZE, 1);
  int braodcast_dim = is_matmul_broadcast ? input_shape_a.size() - 2 : input_shape_a.size();
  for (int i = 0; i < braodcast_dim; i++) {
    if (input_shape_a[i] != input_shape_b[i]) {
      if (input_shape_a[i] == 1) {
        tile_pattern_a[i] = input_shape_b[i];
      } else if (input_shape_b[i] == 1) {
        tile_pattern_b[i] = input_shape_a[i];
      } else {
        MS_LOG(ERROR) << "Invalid input shapes for broadcasting.";
        return {};
      }
    }
  }
  if (std::any_of(tile_pattern_a.begin(), tile_pattern_a.end(), [](int k) { return k > 1; })) {
    valid_input_a = ManuallyTile(valid_input_a, tile_pattern_a, valid_input_a->GetName() + "tile", idx_from_input_a);
    if (valid_input_a == nullptr) {
      MS_LOG(ERROR) << "input_a broadcasting failed.";
      return {};
    }
  }
  if (std::any_of(tile_pattern_b.begin(), tile_pattern_b.end(), [](int k) { return k > 1; })) {
    valid_input_b = ManuallyTile(valid_input_b, tile_pattern_b, valid_input_b->GetName() + "tile", idx_from_input_b);
    if (valid_input_b == nullptr) {
      MS_LOG(ERROR) << "input_b broadcasting failed.";
      return {};
    }
  }
  std::vector<ge::Operator *> valid_inputs = {valid_input_a, valid_input_b};
  return valid_inputs;
}
}  // namespace mindspore
