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
#include "c_ops/space_to_batch.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "c_ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
void SpaceToBatch::set_padding(const std::vector<std::vector<int64_t>> &pad) {
  this->AddAttr(kPadding, MakeValue(pad));
  int64_t h = pad.size();
  int64_t w = pad[0].size();
  std::vector<int64_t> temp_w = {2, 2};
  CheckAndConvertUtils::Check(kPadding, {h, w}, kEqual, "pad_shape(2,2)", temp_w, this->name());
  for (int64_t i = 0; i < h; i++) {
    for (int64_t j = 0; j < w; j++) {
      CheckAndConvertUtils::CheckInteger(kPadding, pad[i][j], kGreaterEqual, 0, this->name());
    }
  }
}

std::vector<std::vector<int64_t>> SpaceToBatch::get_padding() const {
  auto value_ptr = GetAttr(kPadding);
  return GetValue<std::vector<std::vector<int64_t>>>(value_ptr);
}
void SpaceToBatch::set_block_size(const int64_t &block_size) {
  CheckAndConvertUtils::Check(kBlockSize, block_size, kGreaterEqual, "", 2, this->name());
  this->AddAttr(kBlockSize, MakeValue(block_size));
}

int64_t SpaceToBatch::get_block_size() const {
  auto value_ptr = GetAttr(kBlockSize);
  return GetValue<int64_t>(value_ptr);
}

void SpaceToBatch::Init(const int64_t &block_size, const std::vector<std::vector<int64_t>> &pad) {
  auto prim_name = this->name();

  this->set_padding(pad);
  this->set_block_size(block_size);
}
REGISTER_PRIMITIVE_C(kNameSpaceToBatch, SpaceToBatch);
}  // namespace mindspore
