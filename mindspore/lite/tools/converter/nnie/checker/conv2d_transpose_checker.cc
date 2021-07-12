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

#include "checker/conv2d_transpose_checker.h"
#include <vector>
#include <string>

namespace mindspore {
namespace lite {
namespace {
bool CheckOutChannel(const PrimitiveCPtr &primitive_c) {
  auto out_channel_ptr = primitive_c->GetAttr(ops::kOutChannel);
  if (out_channel_ptr != nullptr) {
    auto out_channel_data = GetValue<int64_t>(out_channel_ptr);
    if (out_channel_data < 1 || out_channel_data > 32768) {
      return false;
    }
  }
  return true;
}
bool CheckGroup(const PrimitiveCPtr &primitive_c) {
  auto group_ptr = primitive_c->GetAttr(ops::kGroup);
  if (group_ptr != nullptr) {
    auto group_data = GetValue<int64_t>(group_ptr);
    if (group_data < 1 || group_data > 2048) {
      return false;
    }
  }
  return true;
}
bool CheckPadList(const PrimitiveCPtr &primitive_c) {
  auto pad_ptr = primitive_c->GetAttr(ops::kPadList);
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
  auto kernel_ptr = primitive_c->GetAttr(ops::kKernelSize);
  if (kernel_ptr != nullptr) {
    auto kernel_data = GetValue<std::vector<int64_t>>(kernel_ptr);
    if (kernel_data[0] < 1 || kernel_data[0] > 255 || kernel_data[1] < 1 || kernel_data[1] > 255 ||
        kernel_data[0] * kernel_data[1] >= 640) {
      return false;
    }
  }
  return true;
}
bool CheckStride(const PrimitiveCPtr &primitive_c) {
  auto stride_ptr = primitive_c->GetAttr(ops::kStride);
  if (stride_ptr != nullptr) {
    auto stride_data = GetValue<std::vector<int64_t>>(stride_ptr);
    if (stride_data[0] < 1 || stride_data[0] > 255 || stride_data[1] < 1 || stride_data[1] > 255) {
      return false;
    }
  }
  return true;
}
bool CheckDilation(const PrimitiveCPtr &primitive_c) {
  auto dilation_ptr = primitive_c->GetAttr(ops::kDilation);
  if (dilation_ptr != nullptr) {
    auto dilation_data = GetValue<std::vector<int64_t>>(dilation_ptr);
    if (dilation_data[0] < 1 || dilation_data[0] > 255 || dilation_data[1] < 1 || dilation_data[1] > 255) {
      return false;
    }
  }
  return true;
}
bool CheckAttr(const PrimitiveCPtr &primitive_c, int64_t input_w) {
  auto dilation_ptr = primitive_c->GetAttr(ops::kDilation);
  auto kernel_ptr = primitive_c->GetAttr(ops::kKernelSize);
  auto stride_ptr = primitive_c->GetAttr(ops::kStride);

  if (dilation_ptr != nullptr && kernel_ptr != nullptr) {
    auto kernel_data = GetValue<std::vector<int64_t>>(kernel_ptr);
    auto dilation_data = GetValue<std::vector<int64_t>>(dilation_ptr);
    if ((kernel_data[0] - 1) * dilation_data[0] + 1 >= 256 || (kernel_data[1] - 1) * dilation_data[1] + 1 >= 256) {
      return false;
    }
  }
  if (stride_ptr != nullptr && kernel_ptr != nullptr) {
    auto kernel_data = GetValue<std::vector<int64_t>>(kernel_ptr);
    auto stride_data = GetValue<std::vector<int64_t>>(stride_ptr);
    if (kernel_data[0] > 32768 / (input_w - 1.0) * stride_data[0] + 1.0) {
      return false;
    }
  }
  return true;
}
}  // namespace

bool Conv2dTransposeFusionChecker::Check(CNodePtr op, int32_t output_num, mindspore::Format format) {
  std::vector<int64_t> input_shape;
  if (GetAnfNodeShape(op->input(1), &input_shape) != RET_OK) {
    MS_LOG(ERROR) << "get node shape failed";
    return false;
  }
  if (input_shape.size() != 4) {
    MS_LOG(ERROR) << "Error Conv2dTranspose input, which size should be 4";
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

  return CheckOutChannel(primitive_c) && CheckGroup(primitive_c) && CheckPadList(primitive_c) &&
         CheckKernelSize(primitive_c) && CheckStride(primitive_c) && CheckDilation(primitive_c) &&
         CheckAttr(primitive_c, input_w);
}

OpCheckerRegistrar g_Conv2dTransposeFusionChecker("Conv2dTransposeFusion", new Conv2dTransposeFusionChecker());
}  // namespace lite
}  // namespace mindspore
