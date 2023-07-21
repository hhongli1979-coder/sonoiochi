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

#include "ops/ops_func_impl/avg_pool.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "abstract/dshape.h"
#include "abstract/ops/primitive_infer_map.h"
#include "abstract/utils.h"
#include "base/base.h"
#include "ir/anf.h"
#include "ir/dtype/tensor_type.h"
#include "ir/dtype/type.h"
#include "ir/primitive.h"
#include "ir/value.h"
#include "mindapi/base/shared_ptr.h"
#include "mindapi/ir/value.h"
#include "mindapi/src/helper.h"
#include "ops/op_name.h"
#include "ops/primitive_c.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"

namespace mindspore {
namespace ops {
std::vector<ShapeVector> AvgPoolFuncImpl::InferShape(const Primitive *primitive,
                                                     const std::vector<OpArgBase *> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();

  // Get input tensor shape.
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  const auto &in_shape = (input_args[kInputIndex0]->GetShape())[0];
  std::vector<ShapeVector> out_shapes;

  if (IsDynamicRank(in_shape)) {
    ShapeVector dyn_output{abstract::Shape::kShapeRankAny});
    out_shapes.push_back(std::move(dyn_output));
    return out_shapes;
  }
  const int64_t x_size = 4;
  const int64_t attr_size = 4;
  (void)CheckAndConvertUtils::CheckInteger("x_rank", SizeToLong(in_shape.size()), kEqual, x_size, op_name);

  // Get input format value.
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex4]);
  auto format_value = input_args[kInputIndex4]->GetValue();
  MS_EXCEPTION_IF_NULL(format_value);
  if (format_value->isa<ValueAny>()) {
    ShapeVector dyn_output{in_shape[0], abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny,
                           abstract::Shape::kShapeDimAny};
    out_shapes.push_back(std::move(dyn_output));
    return out_shapes;
  }
  mindspore::Format format = static_cast<mindspore::Format>(GetValue<int64_t>(format_value));
  if (format != NCHW && format != NHWC) {
    MS_LOG(EXCEPTION) << "The data format value " << FormatEnumToString(format) << " is invalid, " << op_name
                      << " only support NCHW and NHWC";
  }

  int64_t batch = in_shape[kInputIndex0];
  int64_t channel;
  int64_t in_h;
  int64_t in_w;
  if (format == NCHW) {
    channel = in_shape[kInputIndex1];
    in_h = in_shape[kInputIndex2];
    in_w = in_shape[kInputIndex3];
  } else {
    channel = in_shape[kInputIndex3];
    in_h = in_shape[kInputIndex1];
    in_w = in_shape[kInputIndex2];
  }

  MS_EXCEPTION_IF_NULL(input_args[kInputIndex1]);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex2]);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex3]);
  auto kernel_size_value = input_args[kInputIndex1]->GetValue();
  auto strides_value = input_args[kInputIndex2]->GetValue();
  auto pad_mode_value = input_args[kInputIndex3]->GetValue();
  MS_EXCEPTION_IF_NULL(kernel_size_value);
  MS_EXCEPTION_IF_NULL(strides_value);
  MS_EXCEPTION_IF_NULL(pad_mode_value);

  if (kernel_size_value->isa<ValueAny>() || strides_value->isa<ValueAny>() || pad_mode_value->isa<ValueAny>()) {
    if (format == NHWC) {
      ShapeVector dyn_output{batch, abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny, channel};
      out_shapes.push_back(std::move(dyn_output));
      return out_shapes;
    }
    ShapeVector dyn_output{batch, channel, abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny};
    out_shapes.push_back(std::move(dyn_output));
    return out_shapes;
  }

  const std::vector<int64_t> &kernel_size = GetValue<std::vector<int64_t>>(kernel_size_value);
  const std::vector<int64_t> &strides = GetValue<std::vector<int64_t>>(strides_value);
  mindspore::PadMode pad_mode = static_cast<mindspore::PadMode>(GetValue<int64_t>(pad_mode_value));

  (void)CheckAndConvertUtils::CheckInteger("kernel", SizeToLong(kernel_size.size()), kEqual, attr_size, op_name);
  (void)CheckAndConvertUtils::CheckInteger("strides", SizeToLong(strides.size()), kEqual, attr_size, op_name);
  if (std::any_of(strides.begin(), strides.end(), [](int64_t stride) { return stride <= 0; })) {
    MS_LOG(EXCEPTION) << "For '" << op_name << "', strides must be positive, but it's " << strides << ".";
  }
  if (std::any_of(kernel_size.begin(), kernel_size.end(), [](int64_t size) { return size <= 0; })) {
    MS_LOG(EXCEPTION) << "For '" << op_name << "', kernel size must be positive, but it's " << kernel_size << ".";
  }

  auto kernel_h = kernel_size[kInputIndex2];
  auto kernel_w = kernel_size[kInputIndex3];
  auto stride_h = strides[kInputIndex2];
  auto stride_w = strides[kInputIndex3];
  int64_t out_h = abstract::Shape::kShapeDimAny;
  int64_t out_w = abstract::Shape::kShapeDimAny;

  if (pad_mode == VALID) {
    out_h = in_h == abstract::Shape::kShapeDimAny
              ? abstract::Shape::kShapeDimAny
              : (static_cast<int64_t>(std::ceil((in_h - (kernel_h - 1)) / static_cast<float>(stride_h))));
    out_w = in_w == abstract::Shape::kShapeDimAny
              ? abstract::Shape::kShapeDimAny
              : (static_cast<int64_t>(std::ceil((in_w - (kernel_w - 1)) / static_cast<float>(stride_w))));
  } else if (pad_mode == SAME) {
    out_h = in_h == abstract::Shape::kShapeDimAny
              ? abstract::Shape::kShapeDimAny
              : (static_cast<int64_t>(std::ceil(in_h / static_cast<float>(stride_h))));
    out_w = in_w == abstract::Shape::kShapeDimAny
              ? abstract::Shape::kShapeDimAny
              : (static_cast<int64_t>(std::ceil(in_w / static_cast<float>(stride_w))));
  }
  std::vector<int64_t> out_shape;
  if (format == NCHW) {
    out_shape = {batch, channel, out_h, out_w};
  } else {
    out_shape = {batch, out_h, out_w, channel};
  }

  if (!IsDynamic(in_shape)) {
    if (std::any_of(out_shape.begin(), out_shape.end(), [](int64_t a) { return a <= 0; })) {
      MS_LOG(EXCEPTION) << "For Out_Shape values must be positive, but it's " << out_shape << ".";
    }
  }

  out_shapes.push_back(std::move(out_shape));
  return out_shapes;
}

TypePtr AvgPoolFuncImpl::InferType(const Primitive *primitive, const std::vector<OpArgBase *> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  // Get input object type.
  auto input_type = input_args[kInputIndex0]->GetType();
  MS_EXCEPTION_IF_NULL(input_type);

  // TensorType
  return input_type;
}
}  // namespace ops
}  // namespace mindspore
