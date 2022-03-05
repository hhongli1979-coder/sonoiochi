/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "ops/slice.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr SliceInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto input_x_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape());
  auto input_x_shape_ptr = CheckAndConvertUtils::GetTensorInputShape("Slice", input_args, 0);
  auto input_size_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[2]->BuildShape());
  auto input_x_shape = input_x_shape_map[kShape];
  auto input_begin_value_ptr = input_args[1]->BuildValue();
  auto input_size_value_ptr = input_args[2]->BuildValue();
  auto input_size_shape = input_size_shape_map[kShape];
  std::vector<std::vector<int64_t>> input_values;
  std::vector<int64_t> tmp_input;
  ShapeVector out_shape = {};
  if (input_begin_value_ptr->isa<AnyValue>() || input_size_value_ptr->isa<AnyValue>()) {
    if (input_size_value_ptr->isa<AnyValue>()) {
      if (input_size_shape[0] < 0) {
        MS_EXCEPTION(ValueError) << "For Slice, the size shape haven't support dynamic yet.";
      }
      for (size_t i = 0; i < LongToSize(input_size_shape[0]); i++) {
        out_shape.push_back(-1);
      }
    } else {
      if (input_size_value_ptr->isa<tensor::Tensor>()) {
        tmp_input = CheckAndConvertUtils::CheckTensorIntValue("slice args value", input_size_value_ptr, prim_name);
      } else if (input_size_value_ptr->isa<ValueTuple>()) {
        tmp_input = CheckAndConvertUtils::CheckTupleInt("slice args value", input_size_value_ptr, prim_name);
      } else if (input_size_value_ptr->isa<ValueList>()) {
        tmp_input = Slice::CheckListInt("slice args value", input_size_value_ptr, prim_name);
      } else {
        MS_EXCEPTION(TypeError) << "For Slice, the begin and size must be Tuple or List.";
      }
      (void)input_values.emplace_back(tmp_input);
      for (size_t i = 0; i < LongToSize(input_values[0].size()); i++) {
        out_shape.push_back(-1);
      }
    }
    if (input_x_shape_ptr->IsDynamic()) {
      auto min_shape = input_x_shape_map[kMinShape];
      auto max_shape = input_x_shape_map[kMaxShape];
      return std::make_shared<abstract::Shape>(out_shape, min_shape, max_shape);
    } else {
      auto min_shape = input_x_shape;
      auto max_shape = input_x_shape;
      return std::make_shared<abstract::Shape>(out_shape, min_shape, max_shape);
    }
  }
  // get begin and size value
  for (size_t i = 1; i <= 2; ++i) {
    auto input_value = input_args[i]->BuildValue();
    if (input_value->isa<tensor::Tensor>()) {
      tmp_input = CheckAndConvertUtils::CheckTensorIntValue("slice args value", input_value, prim_name);
    } else if (input_value->isa<ValueTuple>()) {
      tmp_input = CheckAndConvertUtils::CheckTupleInt("slice args value", input_value, prim_name);
    } else if (input_value->isa<ValueList>()) {
      tmp_input = Slice::CheckListInt("slice args value", input_value, prim_name);
    } else {
      MS_EXCEPTION(TypeError) << "For Slice, the begin and size must be Tuple or List.";
    }
    (void)input_values.emplace_back(tmp_input);
  }
  auto input_begin_value = input_values[0];
  auto input_size_value = input_values[1];
  auto rank = input_x_shape.size();
  if (input_begin_value.size() != rank || input_size_value.size() != rank) {
    MS_EXCEPTION(ValueError) << "For Slice, the shape of input|begin|size must be equal.";
  }
  for (size_t i = 0; i < input_size_value.size(); ++i) {
    if (input_size_value[i] == -1) {
      input_size_value[i] = input_x_shape[i] - input_begin_value[i];
    }
  }
  (void)CheckAndConvertUtils::CheckPositiveVector("input_begin", input_begin_value, prim_name);
  return std::make_shared<abstract::Shape>(input_size_value);
}

TypePtr SliceInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  return CheckAndConvertUtils::CheckSubClass("input_x", input_args[0]->BuildType(), {kTensorType}, prim_name);
}
}  // namespace

std::vector<int64_t> Slice::CheckListInt(const std::string &arg_name, const ValuePtr &attr,
                                         const std::string &prim_name) {
  std::vector<int64_t> result;
  MS_EXCEPTION_IF_NULL(attr);
  if (attr->isa<ValueList>()) {
    std::vector<ValuePtr> attr_vec = attr->cast<ValueListPtr>()->value();
    (void)std::transform(
      attr_vec.begin(), attr_vec.end(), std::back_inserter(result), [=](const ValuePtr &e) -> int64_t {
        if (!e->isa<Int64Imm>()) {
          MS_EXCEPTION(TypeError) << "For primitive[" << prim_name << "], the " << arg_name
                                  << " must be a list with all Int elements, but got " << attr->ToString();
        }
        return GetValue<int64_t>(e);
      });
  } else {
    MS_EXCEPTION(TypeError) << "For primitive[" << prim_name << "], the " << arg_name
                            << " must be a list with all Int elements, but got " << attr->ToString() << ".";
  }
  return result;
}

AbstractBasePtr SliceInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                           const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto prim_name = primitive->name();
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputIndex3, prim_name);
  return abstract::MakeAbstract(SliceInferShape(primitive, input_args), SliceInferType(primitive, input_args));
}

REGISTER_PRIMITIVE_EVAL_IMPL(Slice, prim::kPrimSlice, SliceInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
