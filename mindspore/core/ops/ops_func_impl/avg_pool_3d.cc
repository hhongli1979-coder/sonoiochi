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

#include "ops/ops_func_impl/avg_pool_3d.h"
#include <algorithm>
#include "abstract/dshape.h"
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"

namespace mindspore {
namespace ops {
namespace {
// Check kernel_size, strides and pad_list values.
inline void CheckValues(const PrimitivePtr &primitive, const ArrayValue<int64_t> &kernel_size_array,
                       const ArrayValue<int64_t> &strides_array, const ArrayValue<int64_t> &pad_list_array) {
  const size_t attr_size = 5;
  MS_CHECK_VALUE(kernel_size_array.size() == attr_size,
                 CheckAndConvertUtils::FormatCheckIntegerMsg("kernel", SizeToLong(kernel_size_array.size()), kEqual,
                                                             SizeToLong(attr_size), primitive));
  MS_CHECK_VALUE(strides_array.size() == attr_size,
                 CheckAndConvertUtils::FormatCheckIntegerMsg("strides", SizeToLong(strides_array.size()), kEqual,
                                                             SizeToLong(attr_size), primitive));

  if (kernel_size_array.HasUnknownValue() || strides_array.HasUnknownValue() || pad_list_array.HasUnknownValue()) {
    return;
  }

  auto op_name = primitive->name();
  for (size_t i = 0; i < kernel_size_array.size(); i++) {
    if (kernel_size_array[i] <= 0) {
      MS_LOG(EXCEPTION) << "For '" << op_name << "', kernel size must be positive, but it's "
                        << kernel_size_array.ToString() << ".";
    }
  }
  for (size_t i = 0; i < strides_array.size(); i++) {
    if (strides_array[i] <= 0) {
      MS_LOG(EXCEPTION) << "For '" << op_name << "', strides must be positive, but it's "
                        << strides_array.ToString() << ".";
    }
  }
  for (size_t i = 0; i < pad_list_array.size(); i++) {
    if (pad_list_array[i] <= 0) {
      MS_LOG(EXCEPTION) << "For '" << op_name << "', pad must be positive, but it's "
                        << pad_list_array.ToString() << ".";
    }
  }
}

inline int64_t GetOutputShape(const PrimitivePtr &primitive, const int64_t in_value,
                              const ArrayValue<int64_t> &kernel_size_array, const ArrayValue<int64_t> &strides_array,
                              size_t index, int64_t pad_value_first, int64_t pad_value_second, bool ceil_mode) {
  int64_t out_value = 0;
  if (ceil_mode) {
    out_value = DoubleToLong(
      std::floor((in_value + pad_value_first + pad_value_second - kernel_size_array[index] + strides_array[index] - 1) /
                   strides_array[index] + 1));
    if ((out_value - 1) * strides_array[index] >= in_value + pad_value_first) {
      out_value--;
    }
  } else {
    auto in_value_with_pad = in_value + pad_value_first + pad_value_second;
    if (in_value_with_pad < kernel_size_array[index]) {
      MS_LOG(EXCEPTION) << "For '" << primitive->name() << ", size of Dimension " << index
                        << " of input with the padding is (" << in_value_with_pad ") smaller than kernel size "
                        << kernel_size_array[index];
    }
    out_value = DoubleToLong(std::floor((in_value_with_pad - kernel_size_array[index]) / strides_array[index] + 1));
  }
  return out_value;
}

inline void GetPadsByPadding(const PrimitivePtr &primitive, int64_t in_value, iconst ArrayValue<int64_t> &kernel_size_array, const ArrayValue<int64_t> &strides_array,
                              size_t index, const int64_t &pad_mode, const std::vector<int64_t> &padding, std::vector<int64_t> *pad_list) {
  MS_EXCEPTION_IF_NULL(pad_list);
  const size_t pad_size = 2;
  if (pad_mode == PadMode::VALID) {
    (void)pad_list->insert(pad_list->begin(), pad_size, 0);
  } else if (pad_mode == PadMode::SAME) {
    if (strides_array[index] == 0) {
      MS_LOG(EXCEPTION) << "For '" << primitive->name() << "', size of Dimension " << index
                        << " of stride must be non-zero, but got : " << strides_array[index] << ".";
    }
    int64_t tail_value = in_value % strides_array[index];
    int64_t pad_value = std::max(
      (tail_value > 0 ? kernel_size_array[index] - tail_value : kernel_size_array[index] - strides_array[index]),
      (int64_t)0);
    constexpr int twice = 2;
    pad_list->push_back(static_cast<int64_t>(std::floor(pad_value / twice)));
    pad_list->push_back(pad_value - pad_list->at(0));
  } else if (pad_mode == PadMode::PAD) {
    pad_list->assign(padding.begin(), padding.end());
  }
}

BaseShapePtr AvgPool3DFuncImpl::InferShape(const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) const {
  auto op_name = primitive->name();

  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  auto x_shape = input_args[kInputIndex0]->GetShape();
  MS_EXCEPTION_IF_NULL(x_shape);
  const auto &in_shape = x_shape->GetShapeVector();

  if (IsDynamicRank(in_shape)) {
    ShapeVector dyn_output{abstract::Shape::kShapeRankAny};
    return std::make_shared<abstract::Shape>(std::move(dyn_output));
  }
  const size_t x_rank = 5;
  MS_CHECK_VALUE(in_shape.size == x_rank,
                 CheckAndConvertUtils::FormatCheckIntegerMsg("x_rank", SizeToLong(in_shape.size()), kEqual,
                                                             SizeToLong(x_rank), primitive));

  // Get and check input format value. Currently only support "NCDHW".
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex8]);
  auto format_value = input_args[kInputIndex8]->GetValue();
  MS_EXCEPTION_IF_NULL(format_value);
  auto format_opt = GetScalarValue<int64_t>(format_value);
  if (!format_opt.has_value()) {
    ShapeVector dyn_output{in_shape[0], abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny,
                           abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny};
    return std::make_shared<abstract::Shape>(std::move(dyn_output));
  }

  mindspore::Format format = static_cast<mindspore::Format>(format_opt.value());
  if (format != NCDHW) {
    MS_LOG(EXCEPTION) << "The data format value " << FormatEnumToString(format) << " is invalid, " << op_name
                      << " only support NCDHW";
  }

  int64_t batch = in_shape[kInputIndex0];
  int64_t channel = in_shape[kInputIndex1];
  int64_t in_d = in_shape[kInputIndex2];
  int64_t in_h = in_shape[kInputIndex3];
  int64_t in_w = in_shape[kInputIndex4];

  // Get and check count_include_pad and divisor_override which do not affect shape.
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex6]);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex7]);
  auto count_include_pad = input_args[kInputIndex6]->GetValue();
  auto divisor_override = input_args[kInputIndex7]->GetValue();
  MS_EXCEPTION_IF_NULL(count_include_pad);
  MS_EXCEPTION_IF_NULL(divisor_override);

  // Get and check kernel_size, strides, pad_mode, pad, and ceil_mode.
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex1]);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex2]);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex3]);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex4]);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex5]);
  auto kernel_size_value = input_args[kInputIndex1]->GetValue();
  auto strides_value = input_args[kInputIndex2]->GetValue();
  auto pad_mode_value = input_args[kInputIndex3]->GetValue();
  auto pad_list_value = input_args[kInputIndex4]->GetValue();
  auto ceil_mode_value = input_args[kInputIndex5]->GetValue();
  MS_EXCEPTION_IF_NULL(kernel_size_value);
  MS_EXCEPTION_IF_NULL(strides_value);
  MS_EXCEPTION_IF_NULL(pad_mode_value);
  MS_EXCEPTION_IF_NULL(pad_list_value);
  MS_EXCEPTION_IF_NULL(ceil_mode_value);

  auto kernel_size_array_opt = GetArrayValue<int64_t>(kernel_size_value);
  auto strides_array_opt = GetArrayValue<int64_t>(strides_value);
  auto pad_mode_opt = GetScalarValue<int64_t>(pad_mode_value);
  auto pad_list_array_opt = GetArrayValue<int64_t>(pad_mode_value);
  auto ceil_mode_opt = GetScalarValue<bool>(ceil_mode_value);

  // If any of the above values is ValueAny, return a dynamic shape, only the Batch and Channel dimension can be
  // inferred.
  if (!kernel_size_array_opt.has_value() || !strides_array_opt.has_value() || !pad_mode_opt.has_value() ||
      !pad_list_array_opt.has_value() || !ceil_mode_opt.has_value()) {
    ShapeVector dyn_output{batch, channel, abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny,
                           abstract::Shape::kShapeDimAny};
    return std::make_shared<abstract::Shape>(std::move(dyn_output));
  }

  const auto &kernel_size_array = kernel_size_array_opt.value();
  const auto &strides_array = strides_array_opt.value();
  const auto pad_list_array = pad_list_array_opt.value();
  mindspore::PadMode pad_mode = static_cast<mindspore::PadMode>(pad_mode_opt.value());
  const auto ceil_mode = ceil_mode_opt.value();
  CheckValues(primitive, kernel_size_array, strides_array, pad_list_array);

  ShapeValueDType out_d = abstract::Shape::kShapeDimAny;
  ShapeValueDType out_h = abstract::Shape::kShapeDimAny;
  ShapeValueDType out_w = abstract::Shape::kShapeDimAny;

  if (in_d != abstract::Shape::kShapeDimAny && !kernel_size_array.IsValueUnknown(kInputIndex2) &&
      !strides_array.IsValueUnknown(kInputIndex2) && !pad_list_array.IsValueUnknown(kInputIndex0) &&
      !pad_list_array.IsValueUnknown(kInputIndex1)) {
    std::vector<int64_t> pad_list_d{pad_list_array[kInputIndex0], pad_list_array[kInputIndex1]};
    std::vector<int64_t> new_pad_list_d;
    GetPadsByPadding(primitive, in_d, kernel_size_array, strides_array, kInputIndex2, pad_mode, pad_list_d,
                     &new_pad_list_d);
    out_d = GetOutputShape(primitive, in_d, kernel_size_array, strides_array, kInputIndex2, new_pad_list_d[0],
                           new_pad_list_d[1], ceil_mode);
  }
  if (in_h != abstract::Shape::kShapeDimAny && !kernel_size_array.IsValueUnknown(kInputIndex3) &&
      !strides_array.IsValueUnknown(kInputIndex3) && !pad_list_array.IsValueUnknown(kInputIndex2) &&
      !pad_list_array.IsValueUnknown(kInputIndex3)) {
    std::vector<int64_t> pad_list_h{pad_list_array[kInputIndex2], pad_list_array[kInputIndex3]};
    std::vector<int64_t> new_pad_list_h;
    GetPadsByPadding(primitive, in_h, kernel_size_array, strides_array, kInputIndex3, pad_mode, pad_list_h,
                     &new_pad_list_h);
    out_h = GetOutputShape(primitive, in_h, kernel_size_array, strides_array, kInputIndex3, new_pad_list_d[0],
                           new_pad_list_d[1], ceil_mode);
  }
  if (in_w != abstract::Shape::kShapeDimAny && !kernel_size_array.IsValueUnknown(kInputIndex4) &&
      !strides_array.IsValueUnknown(kInputIndex4) && !pad_list_array.IsValueUnknown(kInputIndex4) &&
      !pad_list_array.IsValueUnknown(kInputIndex5)) {
    std::vector<int64_t> pad_list_w{pad_list_array[kInputIndex4], pad_list_array[kInputIndex5]};
    std::vector<int64_t> new_pad_list_w;
    GetPadsByPadding(primitive, in_w, kernel_size_array, strides_array, kInputIndex4, pad_mode, pad_list_w,
                     &new_pad_list_w);
    out_w = GetOutputShape(primitive, in_w, kernel_size_array, strides_array, kInputIndex4, new_pad_list_w[0],
                           new_pad_list_w[1], ceil_mode);
  }

  ShapeVector out_shape {batch, channel, in_d, in_h, in_w};
  if (!IsDynamic(in_shape) &&
      std::any_of(out_shape.begin(), out_shape.end(), [](int64_t shp_v) { return shp_v <= 0; })) {
    MS_LOG(EXCEPTION) << "For '" << primitive->name()
                      << "', output shape's all elements must be positive, but got shape: " << out_shape << "."
                      << "Please check input parameter!";
  }

  return std::make_shared<abstract::TensorShape>(std::move(out_shape));
}

TypePtr AvgPool3DFuncImpl::InferType(const PrimitivePtr &primitive,
                                     const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  auto x_type = input_args[0]->GetType();
  MS_EXCEPTION_IF_NULL(x_type);
  return x_type->Clone();
}
}  // namespace
}  // namespace ops
}  // namespace mindspore
