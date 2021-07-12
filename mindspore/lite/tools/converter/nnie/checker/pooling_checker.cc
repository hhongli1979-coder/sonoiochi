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

#include "checker/pooling_checker.h"
#include <vector>
#include <string>

namespace mindspore {
namespace lite {
namespace {
bool CheckPad(const PrimitiveCPtr &primitive_c) {
  auto pad_ptr = primitive_c->GetAttr(ops::kPad);
  if (pad_ptr != nullptr) {
    auto pad_data = GetValue<std::vector<int64_t>>(pad_ptr);
    if (pad_data[0] < 0 || pad_data[0] > 255 || pad_data[1] < 0 || pad_data[1] > 255 || pad_data[2] < 0 ||
        pad_data[2] > 255 || pad_data[3] < 0 || pad_data[3] > 255) {
      return false;
    }
  }
  return true;
}
bool CheckKernelSize(const PrimitiveCPtr &primitive_c) {
  auto is_global_ptr = primitive_c->GetAttr(ops::kGlobal);
  auto kernel_ptr = primitive_c->GetAttr(ops::kKernelSize);
  if (kernel_ptr != nullptr) {
    auto kernel_data = GetValue<std::vector<int64_t>>(kernel_ptr);
    if (is_global_ptr != nullptr) {
      auto is_global = GetValue<bool>(is_global_ptr);
      if (!is_global && (kernel_data[0] < 1 || kernel_data[0] > 255 || kernel_data[1] < 1 || kernel_data[1] > 255)) {
        return false;
      }
    }
  }
  return true;
}
bool CheckStride(const PrimitiveCPtr &primitive_c) {
  auto stride_ptr = primitive_c->GetAttr(ops::kStrides);
  if (stride_ptr != nullptr) {
    auto stride_data = GetValue<std::vector<int64_t>>(stride_ptr);
    if (stride_data[0] < 1 || stride_data[0] > 255 || stride_data[1] < 1 || stride_data[1] > 255) {
      return false;
    }
  }
  return true;
}
bool CheckRoundMode(const PrimitiveCPtr &primitive_c) {
  auto round_mode_ptr = primitive_c->GetAttr(ops::kRoundMode);
  if (round_mode_ptr != nullptr) {
    auto round_mode_data = GetValue<int64_t>(round_mode_ptr);
    if (round_mode_data != 0 && round_mode_data != 1) {
      return false;
    }
  }
  return true;
}
bool CheckAttr(const PrimitiveCPtr &primitive_c, int64_t input_w) {
  auto kernel_ptr = primitive_c->GetAttr(ops::kKernelSize);
  auto stride_ptr = primitive_c->GetAttr(ops::kStride);

  if (stride_ptr != nullptr && kernel_ptr != nullptr) {
    auto kernel_data = GetValue<std::vector<int64_t>>(kernel_ptr);
    auto stride_data = GetValue<std::vector<int64_t>>(stride_ptr);
    if (kernel_data[0] > 2048 / (input_w / (16.0 * stride_data[1]) * stride_data[1])) {
      return false;
    }
  }
  return true;
}
}  // namespace

bool PoolingChecker::Check(CNodePtr op, int32_t output_num, mindspore::Format format) {
  std::vector<int64_t> input_shape;
  if (GetAnfNodeShape(op->input(1), &input_shape) != RET_OK) {
    MS_LOG(ERROR) << "get node shape failed";
    return false;
  }
  if (input_shape.size() != 4) {
    MS_LOG(ERROR) << "Error Pooling input, which size should be 4";
    return false;
  }
  int64_t input_w;
  if (GetWidth(input_shape, format, &input_w) != RET_OK) {
    MS_LOG(ERROR) << "get input_w failed";
    return false;
  }
  if (input_shape.size() == 4 && input_w > kMaxInputW) {
    return false;
  }

  auto primitive_c = GetValueNode<PrimitiveCPtr>(op->input(0));
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "primitive_c is nullptr";
    return false;
  }

  return CheckPad(primitive_c) && CheckRoundMode(primitive_c) && CheckKernelSize(primitive_c) &&
         CheckStride(primitive_c) && CheckAttr(primitive_c, input_w);
}

OpCheckerRegistrar g_AvgPoolFusionChecker("AvgPoolFusion", new PoolingChecker());
OpCheckerRegistrar g_MaxPoolFusionChecker("MaxPoolFusion", new PoolingChecker());
}  // namespace lite
}  // namespace mindspore
