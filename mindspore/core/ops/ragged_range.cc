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
#include "ops/ragged_range.h"
#include <functional>
#include <algorithm>
#include <memory>
#include <string>
#include <vector>
#include <set>
#include "ops/primitive_c.h"
#include "utils/check_convert_utils.h"
#include "abstract/abstract_value.h"
#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"
namespace mindspore {
namespace ops {
namespace {
const int64_t MAX_LEN = 1000000;
const int64_t INT32 = 3;
const int64_t INT64 = 9;
abstract::TupleShapePtr RaggedRangeInferShape(const PrimitivePtr &primitive,
                                              const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
//  const int64_t input_num = 3;
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, input_num, prim_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  if (input_args[0]->isa<abstract::AbstractTensor>() && !input_args[0]->BuildValue()->isa<AnyValue>() &&
    !input_args[0]->BuildValue()->isa<None>()) {
    if (input_args[1]->isa<abstract::AbstractTensor>() && !input_args[1]->BuildValue()->isa<AnyValue>() &&
      !input_args[1]->BuildValue()->isa<None>()) {
      if (input_args[kInputIndex2]->isa<abstract::AbstractTensor>() &&
        !input_args[kInputIndex2]->BuildValue()->isa<AnyValue>() &&
          !input_args[kInputIndex2]->BuildValue()->isa<None>()) {
        auto starts = input_args[0]->cast<abstract::AbstractTensorPtr>();
        MS_EXCEPTION_IF_NULL(starts);
        auto starts_value_ptr = starts->BuildValue();
        MS_EXCEPTION_IF_NULL(starts_value_ptr);
        auto starts_tensor = starts_value_ptr->cast<tensor::TensorPtr>();
        MS_EXCEPTION_IF_NULL(starts_tensor);
        auto starts_val = reinterpret_cast<double *>(starts_tensor->data_c());
        int64_t starts_val_size = std::accumulate(starts_tensor->shape().begin(), starts_tensor->shape().end(),
                                        1, std::multiplies<int>());
        auto limits = input_args[1]->cast<abstract::AbstractTensorPtr>();
        MS_EXCEPTION_IF_NULL(limits);
        auto limits_value_ptr = limits->BuildValue();
        MS_EXCEPTION_IF_NULL(limits_value_ptr);
        auto limits_tensor = limits_value_ptr->cast<tensor::TensorPtr>();
        MS_EXCEPTION_IF_NULL(limits_tensor);
        auto limits_val = reinterpret_cast<double *>(limits_tensor->data_c());
        int64_t limits_val_size = std::accumulate(limits_tensor->shape().begin(), limits_tensor->shape().end(),
                                        1, std::multiplies<int>());
        auto deltas = input_args[2]->cast<abstract::AbstractTensorPtr>();
        MS_EXCEPTION_IF_NULL(deltas);
        auto deltas_value_ptr = deltas->BuildValue();
        MS_EXCEPTION_IF_NULL(deltas_value_ptr);
        auto deltas_tensor = deltas_value_ptr->cast<tensor::TensorPtr>();
        MS_EXCEPTION_IF_NULL(deltas_tensor);
        auto deltas_val = reinterpret_cast<double *>(deltas_tensor->data_c());
        int64_t deltas_val_size = std::accumulate(deltas_tensor->shape().begin(), deltas_tensor->shape().end(),
                                        1, std::multiplies<int>());
        std::vector<int64_t> in_sizes;
        if (starts_val_size != 0) {
          (void)in_sizes.push_back(starts_val_size);
        }
        if (limits_val_size != 0) {
          (void)in_sizes.push_back(limits_val_size);
        }
        if (deltas_val_size != 0) {
          (void)in_sizes.push_back(deltas_val_size);
        }
        auto nrows = in_sizes.empty() ? 1 : in_sizes[0];
        auto value_index = 0;
        for (int64_t row = 0; row < nrows; ++row) {
          auto start = starts_val_size == 0 ? starts_val[0] : starts_val[row];
          auto limit = limits_val_size == 0 ? limits_val[0] : limits_val[row];
          auto delta = deltas_val_size == 0 ? deltas_val[0] : deltas_val[row];
          if (((delta < 0) && (limit > start)) || ((delta > 0) && (limit < start))) {
            if ((static_cast<int64_t>(start) == start) && (static_cast<int64_t>(limit) == limit) &&
              (static_cast<int64_t>(delta) == delta)) {
                value_index +=
                  ((std::abs(static_cast<int64_t>(limit) - static_cast<int64_t>(start)) +
                    std::abs(static_cast<int64_t>(delta)) - 1) / std::abs(static_cast<int64_t>(delta)));
            } else {
              value_index += (std::ceil(std::abs((limit - start) / delta)));
            }
          }
        }
        ShapeVector rt_dense_values_shape_vec = {};
        ShapeVector rt_nested_splits_shape_vec = {};
        (void)rt_dense_values_shape_vec.push_back(value_index);
        (void)rt_nested_splits_shape_vec.push_back(nrows - 1);
        abstract::ShapePtr rt_dense_values_shape = std::make_shared<abstract::Shape>(rt_dense_values_shape_vec);
        abstract::ShapePtr rt_nested_splits_shape = std::make_shared<abstract::Shape>(rt_nested_splits_shape_vec);
        return (std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{rt_nested_splits_shape,
                                               rt_dense_values_shape}));
      }
    }
  }
  std::vector<int64_t> rt_nested_splits_shape_vec = {abstract::Shape::SHP_ANY};
  std::vector<int64_t> rt_dense_values_shape_vec = {abstract::Shape::SHP_ANY};
  std::vector<int64_t> infer_shape_min = {0};
  std::vector<int64_t> infer_shape_max = {MAX_LEN};
  abstract::ShapePtr rt_nested_splits_shape =
    std::make_shared<abstract::Shape>(rt_nested_splits_shape_vec, infer_shape_min, infer_shape_max);
  abstract::ShapePtr rt_dense_values_shape =
    std::make_shared<abstract::Shape>(rt_dense_values_shape_vec, infer_shape_min, infer_shape_max);
  return (std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{rt_nested_splits_shape,
                                                rt_dense_values_shape}));
}
TuplePtr RaggedRangeInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();

  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, input_num, prim_name);
  MS_EXCEPTION_IF_NULL(input_args[0]);
  MS_EXCEPTION_IF_NULL(input_args[1]);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex2]);
  auto starts = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 0);
  auto limits = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 1);
  auto deltas = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 2);
  (void)abstract::CheckDtypeSame(prim_name, starts, limits);
  (void)abstract::CheckDtypeSame(prim_name, starts, deltas);
  auto input_type = input_args[0]->BuildType();
  MS_EXCEPTION_IF_NULL(input_type);
  if (!input_type->isa<TensorType>()) {
    MS_EXCEPTION(TypeError) << "The " << prim_name << "'s"
                            << " input must be tensor type but got " << input_type->ToString();
  }
  const std::set<TypePtr> valid_types = {kFloat32, kFloat64, kInt32, kInt64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("starts", input_type, valid_types, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("limits", input_type, valid_types, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("deltas", input_type, valid_types, prim_name);
  auto Tsplits = Format(GetValue<int64_t>(primitive->GetAttr("Tsplits")));
  MS_EXCEPTION_IF_NULL(Tsplits);
  auto infer_type = Tsplits->cast<TypePtr>();
  auto rt_nested_splits_type = infer_type;
  auto rt_dense_values_type = input_type;
  return std::make_shared<Tuple>(std::vector<TypePtr>{rt_nested_splits_type, rt_dense_values_type});
}
}  // namespace
AbstractBasePtr RaggedRangeInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                           const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 3;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto shape = RaggedRangeInferShape(primitive, input_args);
  auto type = RaggedRangeInferType(primitive, input_args);
  return abstract::MakeAbstract(shape, type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(RaggedRange, prim::kPrimRaggedRange, RaggedRangeInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
