/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_OPS_CONV2D_GRAD_UTILS_H_
#define MINDSPORE_CORE_OPS_CONV2D_GRAD_UTILS_H_
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "ops/op_name.h"
#include "utils/check_convert_utils.h"

namespace mindspore::ops {
inline void FixKernelSizeAndChannel(const PrimitivePtr &primitive, const auto &weight_shape) {
  if (IsDynamic(weight_shape)) {
    MS_LOG(DEBUG) << "weight_shape is dynamic, weight_shape:" << weight_shape;
    return;
  }

  auto kernel_size_attr = primitive->GetAttr(kKernelSize);
  if (IsDynamic(GetValue<ShapeVector>(kernel_size_attr))) {
    constexpr int64_t kKernel4dSize = 4;
    (void)CheckAndConvertUtils::CheckInteger("kernel_size", SizeToLong(weight_shape.size()), kEqual, kKernel4dSize,
                                             primitive->name());

    std::vector<int64_t> kernel_size = {weight_shape[kIndex2], weight_shape[kIndex3]};
    MS_LOG(DEBUG) << "Update kernel_size, new kernel_size:" << kernel_size;
    (void)primitive->AddAttr(kKernelSize, MakeValue(kernel_size));
  }

  auto out_channel_attr = primitive->GetAttr(kOutChannel);
  if (GetValue<int64_t>(out_channel_attr) < 0) {
    MS_LOG(DEBUG) << "Update kernel_size, new kernel_size:" << weight_shape[1];
    (void)primitive->AddAttr(kOutChannel, MakeValue(weight_shape[1]));
  }
}

inline ShapeVector NormalizeShape(const ShapeVector &shape, Format format) {
  if (format == Format::NCHW) {
    return shape;
  }
  // convert NHWC to NCHW format
  return {shape[kIndex0], shape[kIndex3], shape[kIndex1], shape[kIndex2]};
}
}  // namespace mindspore::ops
#endif  // MINDSPORE_CORE_OPS_CONV2D_GRAD_UTILS_H_
