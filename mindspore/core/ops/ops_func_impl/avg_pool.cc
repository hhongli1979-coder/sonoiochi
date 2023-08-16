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
#include "abstract/dshape.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr AvgPoolFuncImpl::InferShape(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();

  // Get input tensor shape.
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  BaseShapePtr base_shape = input_args[kInputIndex0]->GetShape();
  MS_EXCEPTION_IF_NULL(base_shape);
  // Could use GetShapeVector to get shape for Tensor type only.
  const auto &in_shape = base_shape->GetShapeVector();

  if (IsDynamicRank(in_shape)) {
    ShapeVector dyn_output{abstract::Shape::kShapeRankAny};
    return std::make_shared<abstract::Shape>(std::move(dyn_output));
  }
  MS_CHECK_VALUE(in_shape.size() == 4, CheckAndConvertUtils::FormatCheckIntegerMsg(
                                         "rank of x", SizeToLong(in_shape.size()), kEqual, 4, primitive));

  // Get and check input format value.
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex4]);
  auto format_value = input_args[kInputIndex4]->GetValue();
  MS_EXCEPTION_IF_NULL(format_value);
  if (format_value->isa<ValueAny>()) {
    ShapeVector dyn_output{in_shape[0], abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny,
                           abstract::Shape::kShapeDimAny};
    return std::make_shared<abstract::Shape>(std::move(dyn_output));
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

  // Get and check kernel_size, strides and pad_mode value.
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
      return std::make_shared<abstract::Shape>(std::move(dyn_output));
    }
    ShapeVector dyn_output{batch, channel, abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny};
    return std::make_shared<abstract::Shape>(std::move(dyn_output));
  }

  const std::vector<int64_t> &kernel_size = GetValue<std::vector<int64_t>>(kernel_size_value);
  const std::vector<int64_t> &strides = GetValue<std::vector<int64_t>>(strides_value);
  mindspore::PadMode pad_mode = static_cast<mindspore::PadMode>(GetValue<int64_t>(pad_mode_value));

  const int64_t attr_size = 4;
  (void)CheckAndConvertUtils::CheckInteger("kernel", SizeToLong(kernel_size.size()), kEqual, attr_size, op_name);
  (void)CheckAndConvertUtils::CheckInteger("strides", SizeToLong(strides.size()), kEqual, attr_size, op_name);
  if (std::any_of(strides.begin(), strides.end(), [](int64_t stride) { return stride <= 0; })) {
    MS_LOG(EXCEPTION) << "For '" << op_name << "', strides must be positive, but it's " << strides << ".";
  }
  if (std::any_of(kernel_size.begin(), kernel_size.end(), [](int64_t size) { return size <= 0; })) {
    MS_LOG(EXCEPTION) << "For '" << op_name << "', kernel size must be positive, but it's " << kernel_size << ".";
  }

  // Infer output shape.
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
  ShapeVector out_shape;
  if (format == NCHW) {
    out_shape = {batch, channel, out_h, out_w};
  } else {
    out_shape = {batch, out_h, out_w, channel};
  }

  if (!IsDynamic(in_shape)) {
    if (std::any_of(out_shape.begin(), out_shape.end(), [](int64_t a) { return a <= 0; })) {
      MS_LOG(EXCEPTION) << "For 'out_shape' values must be positive, but it's " << out_shape << ".";
    }
  }

  return std::make_shared<abstract::Shape>(std::move(out_shape));
}

TypePtr AvgPoolFuncImpl::InferType(const PrimitivePtr &primitive,
                                   const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto input_type = input_args[kInputIndex0]->GetType();
  MS_EXCEPTION_IF_NULL(input_type);
  return input_type;
}
}  // namespace ops
}  // namespace mindspore
