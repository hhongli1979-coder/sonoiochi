/**
 * Copyright 2021-2023 Huawei Technologies Co., Ltd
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

#include <memory>
#include "ops/ops_func_impl/pad_v3.h"
#include "ops/auto_generate/gen_enum_def.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace ops {
constexpr int64_t nTwo = 2;
constexpr int64_t kPaddingsSizeTwo = 2;
constexpr int64_t kPaddingsSizeFour = 4;
void PaddingsSizeCheck(const PrimitivePtr &primitive, const int64_t paddings_size, const int64_t size,
                       PadFillingMode mode) {
  constexpr int64_t kPaddingsSizeSix = 6;
  constexpr int64_t nThree = 3;
  constexpr int64_t nFour = 4;
  constexpr int64_t nFive = 5;
  auto prim_name = primitive->name();
  if (mode == PadFillingMode::CONSTANT) {
    if (paddings_size / nTwo > size) {
      MS_EXCEPTION(ValueError)
        << "For '" << prim_name
        << "' constant mode, paddings length too large for input dims, the pad dims must be less than or equal to "
        << size;
    }
    if (paddings_size % nTwo == 1) {
      MS_EXCEPTION(ValueError) << "For '" << prim_name << "' constant mode, paddings length must be divisible by 2";
    }
  } else {
    if (paddings_size == kPaddingsSizeTwo) {
      MS_CHECK_VALUE(size == nThree, CheckAndConvertUtils::FormatCheckIntegerMsg(
                                       "input dims when padding's size equal 2", size, kEqual, nThree, primitive));
    } else if (paddings_size == kPaddingsSizeFour) {
      MS_CHECK_VALUE(size == nFour, CheckAndConvertUtils::FormatCheckIntegerMsg(
                                      "input dims when padding's size equal 4", size, kEqual, nFour, primitive));
    } else if (paddings_size == kPaddingsSizeSix) {
      MS_CHECK_VALUE(size == nFive, CheckAndConvertUtils::FormatCheckIntegerMsg(
                                      "input dims when padding's size equal 6", size, kEqual, nFive, primitive));
    } else {
      MS_EXCEPTION(ValueError) << "For '" << prim_name << "', the length of paddings must be 2, 4 or 6, but got "
                               << paddings_size;
    }
  }
}

void ReflectModeCheck(const PrimitivePtr &primitive, const int64_t paddings_size, std::vector<int64_t> x_shape,
                      std::vector<int64_t> paddings_arg, const int64_t size) {
  constexpr int64_t kReflectMaxDims = 4;
  constexpr int64_t padding_pos_2 = 2;
  constexpr int64_t padding_pos_3 = 3;
  auto prim_name = primitive->name();
  MS_CHECK_VALUE(size <= kReflectMaxDims,
                 CheckAndConvertUtils::FormatCheckIntegerMsg("input dims for reflect mode", size, kLessEqual,
                                                             kReflectMaxDims, primitive));
  if (paddings_size == kPaddingsSizeTwo) {
    if (paddings_arg[0] >= x_shape[kInputIndex2] || paddings_arg[1] >= x_shape[kInputIndex2]) {
      MS_EXCEPTION(ValueError) << "For '" << prim_name
                               << "' reflect mode, Padding size must be less than the corresponding input dimension"
                               << ", but got: padding (" << paddings_arg[0] << ',' << paddings_arg[1]
                               << ") at dimension 2 of input:[" << x_shape[kInputIndex2] << "]";
    }
  }
  if (paddings_size == kPaddingsSizeFour) {
    if (paddings_arg[0] >= x_shape[kInputIndex3] || paddings_arg[1] >= x_shape[kInputIndex3]) {
      MS_EXCEPTION(ValueError) << "For '" << prim_name
                               << "' reflect mode, Padding size must be less than the corresponding input dimension"
                               << ", but got: padding (" << paddings_arg[0] << ',' << paddings_arg[1]
                               << ") at dimension 3 of input:[" << x_shape[kInputIndex3] << "]";
    }
    if (paddings_arg[padding_pos_2] >= x_shape[kInputIndex2] || paddings_arg[padding_pos_3] >= x_shape[kInputIndex2]) {
      MS_EXCEPTION(ValueError) << "For '" << prim_name
                               << "' reflect mode, Padding size must be less than the corresponding input dimension"
                               << ", but got: padding (" << paddings_arg[padding_pos_2] << ','
                               << paddings_arg[padding_pos_3] << ") at dimension 2 of input:[" << x_shape[kInputIndex2]
                               << "]";
    }
  }
}

abstract::ShapePtr PaddingNoTensor(const ShapeVector &paddings_shape, const std::vector<int64_t> &x_shape) {
  size_t pad_dim = 0;
  if (paddings_shape.size() >= 1) {
    pad_dim = paddings_shape[0] / nTwo;
  }
  auto out_shape = x_shape;
  auto dim_size = x_shape.size();
  for (size_t i = dim_size - pad_dim; i < dim_size; ++i) {
    out_shape[i] = abstract::Shape::kShapeDimAny;
  }
  return std::make_shared<abstract::Shape>(out_shape);
}

BaseShapePtr PadV3FuncImpl::InferShape(const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args) const {
  constexpr int64_t kEdgeMaxDims = 5;
  constexpr int64_t kOtherMinDims = 3;
  auto prim_name = primitive->name();
  auto x_shape = input_args[0]->GetShape()->GetShapeVector();
  if (IsDynamicRank(x_shape)) {
    return std::make_shared<abstract::Shape>(std::vector<int64_t>{abstract::Shape::kShapeRankAny});
  }
  auto dim_size = x_shape.size();
  if (dim_size == 0) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', the dimension of 'x' must bigger than 0.";
  }
  MS_CHECK_VALUE(dim_size > 0, CheckAndConvertUtils::FormatCheckIntegerMsg("the dimension of 'x'", dim_size,
                                                                           kGreaterThan, 0, primitive));
  if (IsDynamicShape(x_shape)) {
    return std::make_shared<abstract::Shape>(std::vector<int64_t>(dim_size, abstract::Shape::kShapeDimAny));
  }

  std::vector<int64_t> paddings_arg;

  auto paddings_shape = input_args[kInputIndex1]->GetShape()->GetShapeVector();
  if (IsDynamic(paddings_shape)) {
    return std::make_shared<abstract::Shape>(std::vector<int64_t>(dim_size, abstract::Shape::kShapeDimAny));
  }
  auto paddings_value = input_args[kInputIndex1]->GetValue();
  if (paddings_value->ContainsValueAny()) {
    return PaddingNoTensor(paddings_shape, x_shape);
  }
  auto paddings_type_ptr = input_args[kInputIndex1]->GetType()->cast<TensorTypePtr>();
  MS_EXCEPTION_IF_NULL(paddings_type_ptr);
  auto paddings_type = paddings_type_ptr->element()->type_id();
  if (paddings_type == kNumberTypeInt32) {
    auto data_opt = GetArrayValue<int32_t>(paddings_value);
    const auto &data = data_opt.value();
    for (size_t i = 0; i < data.size(); i++) {
      paddings_arg.push_back(static_cast<int64_t>(data[i]));
    }
  } else if (paddings_type == kNumberTypeInt64) {
    auto data_opt = GetArrayValue<int64_t>(paddings_value);
    paddings_arg = data_opt.value().ToVector();
  } else {
    MS_EXCEPTION(TypeError)
      << "For primitive[" << prim_name
      << "], the input argument[paddings_value] must be a Tensor[Int64] or Tensor[Int32], but got " << paddings_type;
  }

  int64_t size = SizeToLong(dim_size);
  int64_t paddings_size = SizeToLong(paddings_arg.size());
  std::vector<int64_t> paddings_val;
  auto mode_value = input_args[kInputIndex3]->GetValue();
  auto mode_opt = GetScalarValue<int64_t>(mode_value);
  if (!mode_opt.has_value()) {
    MS_EXCEPTION(TypeError) << "For primitive[" << prim_name << "], the input argument [mode] must be valid";
  }
  auto mode = static_cast<PadFillingMode>(mode_opt.value());
  if (mode != PadFillingMode::CONSTANT) {
    MS_CHECK_VALUE(size >= kOtherMinDims,
                   CheckAndConvertUtils::FormatCheckIntegerMsg("input dims for edge, reflect or circular mode", size,
                                                               kGreaterEqual, kOtherMinDims, primitive));
    if (mode == PadFillingMode::REFLECT) {
      ReflectModeCheck(primitive, paddings_size, x_shape, paddings_arg, size);
    } else {
      MS_CHECK_VALUE(size <= kEdgeMaxDims, CheckAndConvertUtils::FormatCheckIntegerMsg(
                                             "input dims for edge mode", size, kLessEqual, kEdgeMaxDims, primitive));
    }
  }

  PaddingsSizeCheck(primitive, paddings_size, size, mode);
  for (int64_t i = 0; i < paddings_size; ++i) {
    paddings_val.push_back(int64_t(paddings_arg[LongToSize(i)]));
  }
  auto paddings_contiguous_value = input_args[kInputIndex4]->GetValue();
  auto paddings_contiguous_opt = GetScalarValue<bool>(paddings_contiguous_value);
  if (!paddings_contiguous_opt.has_value()) {
    MS_EXCEPTION(TypeError) << "For primitive[" << prim_name
                            << "], the input argument [paddings_contiguous] must be valid";
  }
  auto paddings_contiguous = paddings_contiguous_opt.value();
  if (paddings_contiguous == false) {
    std::vector<int64_t> tmp = paddings_val;
    for (int64_t i = 0; i < paddings_size; ++i) {
      if (i % nTwo == 0) {
        paddings_val[LongToSize(i)] = tmp[LongToSize(i / nTwo)];
      } else {
        paddings_val[LongToSize(i)] = tmp[LongToSize((i + paddings_size) / nTwo)];
      }
    }
  }
  std::vector<std::pair<int64_t, int64_t>> paddings_attr;
  for (int64_t i = 0; i < size; ++i) {
    if (nTwo * i >= paddings_size) {
      paddings_attr.push_back(std::make_pair(int64_t(0), int64_t(0)));
    } else {
      paddings_attr.push_back(
        std::make_pair(paddings_val[LongToSize(nTwo * i)], paddings_val[LongToSize(nTwo * i + 1)]));
    }
  }
  std::vector<int64_t> out_shape;
  for (int64_t i = 0; i < size; ++i) {
    int64_t now_dim_size = x_shape[LongToSize(i)] + paddings_attr[LongToSize(size - i - 1)].first +
                           paddings_attr[LongToSize(size - i - 1)].second;
    MS_CHECK_VALUE(now_dim_size > 0, CheckAndConvertUtils::FormatCheckIntegerMsg("output size", now_dim_size,
                                                                                 kGreaterThan, 0, primitive));
    (void)out_shape.emplace_back(now_dim_size);
  }
  return std::make_shared<abstract::Shape>(out_shape);
}

TypePtr PadV3FuncImpl::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  return input_args[kInputIndex0]->GetType()->Clone();
}
}  // namespace ops
}  // namespace mindspore
