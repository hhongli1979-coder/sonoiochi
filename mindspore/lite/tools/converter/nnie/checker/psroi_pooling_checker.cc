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

#include "checker/psroi_pooling_checker.h"
#include <vector>
#include <string>
#include <memory>
#include "ops/custom.h"

namespace mindspore {
namespace lite {
bool PSROIPoolingChecker::Check(CNodePtr op, int32_t output_num, mindspore::Format format) {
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
  if (custom_attrs.find("output_dim") == custom_attrs.end()) {
    MS_LOG(ERROR) << "output_dim attr doesn't exist.";
    return false;
  }
  if (custom_attrs.find("group_size") == custom_attrs.end()) {
    MS_LOG(ERROR) << "group_size attr doesn't exist.";
    return false;
  }
  if (custom_attrs.find("spatial_scale") == custom_attrs.end()) {
    MS_LOG(ERROR) << "spatial_scale attr doesn't exist.";
    return false;
  }
  int output_dim = 0;
  auto output_dim_attr = custom_attrs["output_dim"];
  if (memcpy_s(&output_dim, sizeof(int32_t), output_dim_attr.data(), output_dim_attr.size() * sizeof(uint8_t)) != EOK) {
    MS_LOG(ERROR) << "memcpy_s failed.";
    return false;
  }

  int32_t group_size = 0;
  auto group_size_ptr = custom_attrs["group_size"];
  if (memcpy_s(&group_size, sizeof(int32_t), group_size_ptr.data(), group_size_ptr.size() * sizeof(uint8_t)) != EOK) {
    MS_LOG(ERROR) << "memcpy_s failed.";
    return false;
  }

  int64_t input_h, input_w;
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
  if (2048.0 / (input_w * (output_dim / 16.0)) / (group_size * group_size / 16.0) <= 2.0) {
    return false;
  }
  if (input_w * input_h > 32768 / (output_dim / 16.0)) {
    return false;
  }
  return true;
}

OpCheckerRegistrar g_PSROIPoolingChecker("PSROIPooling", new PSROIPoolingChecker());
}  // namespace lite
}  // namespace mindspore
