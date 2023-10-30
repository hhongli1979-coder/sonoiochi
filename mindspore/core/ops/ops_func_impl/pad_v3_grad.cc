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
#include "ops/ops_func_impl/pad_v3_grad.h"
#include "ops/auto_generate/gen_enum_def.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace ops {
constexpr size_t kTwo = 2;
constexpr size_t kThree = 3;
constexpr size_t kFour = 4;
constexpr size_t kFive = 5;
constexpr size_t kPaddingsSizeTwo = 2;
constexpr size_t kPaddingsSizeFour = 4;
constexpr size_t kPaddingsSizeSix = 6;
constexpr size_t paddings_pos_2 = 2;
constexpr size_t paddings_pos_3 = 3;
constexpr size_t paddings_pos_4 = 4;
constexpr size_t paddings_pos_5 = 5;
BaseShapePtr PadV3GradFuncImpl::InferShape(const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) const {
  const auto &x_shape = input_args[kInputIndex0]->GetShape()->GetShapeVector();
  // support dynamic rank
  if (IsDynamicRank(x_shape)) {
    return std::make_shared<abstract::Shape>(ShapeVector({abstract::Shape::kShapeRankAny}));
  }
  // support dynamic shape
  auto dim_size = x_shape.size();
  if (IsDynamicShape(x_shape)) {
    return std::make_shared<abstract::Shape>(std::vector<int64_t>(dim_size, abstract::Shape::kShapeDimAny));
  }

  auto prim_name = primitive->name();
  std::vector<int64_t> paddings_val;
  auto paddings_shape = input_args[kInputIndex1]->GetShape()->GetShapeVector();
  if (IsDynamic(paddings_shape)) {
    return std::make_shared<abstract::Shape>(std::vector<int64_t>(dim_size, abstract::Shape::kShapeDimAny));
  }
  auto paddings_value = input_args[kInputIndex1]->GetValue();
  if (paddings_value->ContainsValueAny()) {
    return std::make_shared<abstract::Shape>(std::vector<int64_t>(dim_size, abstract::Shape::kShapeDimAny));
  }

  auto paddings_type_ptr = input_args[kInputIndex1]->GetType()->cast<TensorTypePtr>();
  MS_EXCEPTION_IF_NULL(paddings_type_ptr);
  auto paddings_type = paddings_type_ptr->element()->type_id();
  if (paddings_type == kNumberTypeInt32) {
    auto data_opt = GetArrayValue<int32_t>(paddings_value);
    const auto &data = data_opt.value();
    for (size_t i = 0; i < data.size(); i++) {
      paddings_val.push_back(static_cast<int64_t>(data[i]));
    }
  } else if (paddings_type == kNumberTypeInt64) {
    auto data_opt = GetArrayValue<int64_t>(paddings_value);
    paddings_val = data_opt.value().ToVector();
  } else {
    MS_EXCEPTION(TypeError)
      << "For primitive[" << prim_name
      << "], the input argument[paddings_value] must be a Tensor[Int64] or Tensor[Int32], but got " << paddings_type;
  }

  int64_t paddings_size = SizeToLong(paddings_val.size());
  auto paddings_contiguous_value = input_args[kInputIndex3]->GetValue();
  auto paddings_contiguous_opt = GetScalarValue<bool>(paddings_contiguous_value);
  if (!paddings_contiguous_opt.has_value()) {
    MS_EXCEPTION(TypeError) << "For primitive[" << prim_name
                            << "], the input argument [paddings_contiguous] must be valid";
  }
  auto paddings_contiguous = paddings_contiguous_opt.value();
  if (paddings_contiguous == false) {
    std::vector<int64_t> tmp = paddings_val;
    for (int64_t i = 0; i < paddings_size; ++i) {
      if (i % SizeToLong(kTwo) == 0) {
        paddings_val[LongToSize(i)] = tmp[LongToSize(i) / kTwo];
      } else {
        paddings_val[LongToSize(i)] = tmp[LongToSize(i + paddings_size) / kTwo];
      }
    }
  }

  std::vector<int64_t> out_shape;
  if (paddings_size == SizeToLong(kPaddingsSizeTwo)) {
    MS_CHECK_VALUE(
      SizeToLong(dim_size) == SizeToLong(kThree),
      CheckAndConvertUtils::FormatCheckIntegerMsg("input dims when padding's size equal 2", SizeToLong(dim_size),
                                                  kEqual, SizeToLong(kThree), primitive));
    (void)out_shape.emplace_back(x_shape[0]);
    (void)out_shape.emplace_back(x_shape[1]);
    (void)out_shape.emplace_back(x_shape[kInputIndex2] - paddings_val[0] - paddings_val[1]);
  } else if (paddings_size == SizeToLong(kPaddingsSizeFour)) {
    MS_CHECK_VALUE(
      SizeToLong(dim_size) == SizeToLong(kFour),
      CheckAndConvertUtils::FormatCheckIntegerMsg("input dims when padding's size equal 4", SizeToLong(dim_size),
                                                  kEqual, SizeToLong(kFour), primitive));
    (void)out_shape.emplace_back(x_shape[0]);
    (void)out_shape.emplace_back(x_shape[1]);
    (void)out_shape.emplace_back(x_shape[kInputIndex2] - paddings_val[paddings_pos_2] - paddings_val[paddings_pos_3]);
    (void)out_shape.emplace_back(x_shape[kInputIndex3] - paddings_val[0] - paddings_val[1]);
  } else if (paddings_size == SizeToLong(kPaddingsSizeSix)) {
    MS_CHECK_VALUE(
      SizeToLong(dim_size) == SizeToLong(kFive),
      CheckAndConvertUtils::FormatCheckIntegerMsg("input dims when padding's size equal 6", SizeToLong(dim_size),
                                                  kEqual, SizeToLong(kFive), primitive));
    (void)out_shape.emplace_back(x_shape[0]);
    (void)out_shape.emplace_back(x_shape[1]);
    (void)out_shape.emplace_back(x_shape[kInputIndex2] - paddings_val[paddings_pos_4] - paddings_val[paddings_pos_5]);
    (void)out_shape.emplace_back(x_shape[kInputIndex3] - paddings_val[paddings_pos_2] - paddings_val[paddings_pos_3]);
    (void)out_shape.emplace_back(x_shape[kInputIndex4] - paddings_val[0] - paddings_val[1]);
  } else {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', the length of paddings must be 2, 4 or 6, but got "
                             << paddings_size;
  }
  if (std::any_of(out_shape.begin(), out_shape.end(), [](int64_t item) { return item < 0; })) {
    MS_EXCEPTION(TypeError) << "For primitive[" << prim_name
                            << "], the input argument [out_shape] should be a vector with all positive item";
  }
  return std::make_shared<abstract::Shape>(out_shape);
}

TypePtr PadV3GradFuncImpl::InferType(const PrimitivePtr &primitive,
                                     const std::vector<AbstractBasePtr> &input_args) const {
  return input_args[kInputIndex0]->GetType()->Clone();
}
}  // namespace ops
}  // namespace mindspore
