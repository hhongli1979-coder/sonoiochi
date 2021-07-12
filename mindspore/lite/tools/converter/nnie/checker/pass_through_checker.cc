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

#include "checker/pass_through_checker.h"
#include <vector>
#include <string>
#include <memory>
#include "ops/custom.h"

namespace mindspore {
namespace lite {
namespace {
bool CheckAttrExist(const std::map<std::string, std::vector<uint8_t>> &custom_attrs) {
  if (custom_attrs.find("num_output") == custom_attrs.end()) {
    MS_LOG(ERROR) << "num_output attr doesn't exist.";
    return false;
  }
  if (custom_attrs.find("block_height") == custom_attrs.end()) {
    MS_LOG(ERROR) << "block_height attr doesn't exist.";
    return false;
  }
  if (custom_attrs.find("block_width") == custom_attrs.end()) {
    MS_LOG(ERROR) << "block_width attr doesn't exist.";
    return false;
  }
  return true;
}
}  // namespace
bool PassThroughChecker::Check(CNodePtr op, int32_t output_num, mindspore::Format format) {
  std::vector<int64_t> input_shape;
  if (GetAnfNodeShape(op->input(1), &input_shape) != RET_OK) {
    MS_LOG(ERROR) << "get node shape failed";
    return false;
  }
  auto primitive_c = GetValueNode<PrimitiveCPtr>(op->input(0));
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "primitive_c is nullptr";
    return false;
  }
  auto custom_prim = utils::cast<std::shared_ptr<mindspore::ops::Custom>>(primitive_c);
  MS_ASSERT(custom_prim != nullptr);
  auto custom_attrs = custom_prim->get_attr();
  if (!CheckAttrExist(custom_attrs)) {
    MS_LOG(ERROR) << "attr doesn't exist.";
    return false;
  }

  uint32_t num_output = 0;
  auto num_output_attr = custom_attrs["num_output"];
  if (memcpy_s(&num_output, sizeof(uint32_t), num_output_attr.data(), num_output_attr.size() * sizeof(uint8_t)) !=
      EOK) {
    MS_LOG(ERROR) << "memcpy_s failed.";
    return false;
  }

  uint32_t block_height = 0;
  auto block_height_ptr = custom_attrs["block_height"];
  if (memcpy_s(&block_height, sizeof(uint32_t), block_height_ptr.data(), block_height_ptr.size() * sizeof(uint8_t)) !=
      EOK) {
    MS_LOG(ERROR) << "memcpy_s failed.";
    return false;
  }

  uint32_t block_width = 0;
  auto block_width_ptr = custom_attrs["block_width"];
  if (memcpy_s(&block_width, sizeof(uint32_t), block_width_ptr.data(), block_width_ptr.size() * sizeof(uint8_t)) !=
      EOK) {
    MS_LOG(ERROR) << "memcpy_s failed.";
    return false;
  }

  int64_t input_h, input_w, input_c;
  if (GetTensorChannel(input_shape, format, &input_c) != RET_OK) {
    MS_LOG(ERROR) << "get tensor input_c failed";
    return false;
  }
  if (GetWidth(input_shape, format, &input_h) != RET_OK) {
    MS_LOG(ERROR) << "get input_h failed";
    return false;
  }
  if (GetWidth(input_shape, format, &input_w) != RET_OK) {
    MS_LOG(ERROR) << "get input_w failed";
    return false;
  }
  if (input_shape.size() == 4 && input_w > kMaxInputW) {
    return false;
  }
  if (block_height < 1 || block_height > 255 || input_h % block_height != 0) {
    MS_LOG(ERROR) << "block_height is invalid. " << block_height;
    return false;
  }
  if (block_width < 1 || block_width > 255 || input_w % block_width != 0) {
    MS_LOG(ERROR) << "block_width is invalid. " << block_width;
    return false;
  }
  if (block_height > (2048 / (input_w / (16.0 * block_width) * block_width * (input_c / 16.0)))) {
    return false;
  }

  return true;
}

OpCheckerRegistrar g_PassThroughChecker("PassThrough", new PassThroughChecker());
}  // namespace lite
}  // namespace mindspore
