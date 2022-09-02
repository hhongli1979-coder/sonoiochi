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


#include "ops/tensor_scatter_add.h"
#include "ops/tensor_scatter_sub.h"
#include "ops/tensor_scatter_min.h"
#include "ops/tensor_scatter_max.h"
#include "ops/tensor_scatter_update.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "mindapi/src/helper.h"
namespace mindspore {
namespace ops {
namespace {
// infer for tensorscatteradd tensorscattersub tensorscattermin tensorscattermax tensorscatterupdate
abstract::ShapePtr TensorScatterOpInferShape(const PrimitivePtr &primitive,
                                             const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto x_shape_ptr = input_args[kInputIndex0]->BuildShape();
  MS_EXCEPTION_IF_NULL(x_shape_ptr);
  auto indices_shape_ptr = input_args[kInputIndex1]->BuildShape();
  MS_EXCEPTION_IF_NULL(indices_shape_ptr);
  auto updates_shape_ptr = input_args[kInputIndex1]->BuildShape();
  MS_EXCEPTION_IF_NULL(indices_shape_ptr);
  if (x_shape_ptr->IsDimUnknown() || indices_shape_ptr->IsDimUnknown() || updates_shape_ptr->IsDimUnknown()) {
    constexpr int64_t unknown_shape = -2;
    return std::make_shared<abstract::Shape>(ShapeVector{unknown_shape});
  }

  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(x_shape_ptr)[kShape];
  auto indices_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(indices_shape_ptr)[kShape];
  auto updates_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(updates_shape_ptr)[kShape];
  if (indices_shape.size() < 2) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', the dimension of 'indices' cannot be less than 2,"
                             << " but got: " << indices_shape.size();
  }
  if (indices_shape.back() > 0) {
    if (indices_shape.back() > static_cast<int64_t>(x_shape.size())) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                               << "', the last dimension of 'indices' must be less than or equal to "
                               << "the dimension of 'input_x', but got the last dimension of 'indices'"
                               << indices_shape.back() << "and the dimension of 'input_x': " << x_shape.size();
    } else {
      std::vector<int64_t> updates_shape_check = indices_shape;
      updates_shape_check.pop_back();
      for (auto idx = indices_shape.back(); idx < static_cast<int64_t>(x_shape.size()); ++idx) {
        updates_shape_check.emplace_back(x_shape[idx]);
      }
      if (updates_shape_check.size() != updates_shape.size()) {
        MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                                 << "', the shape of 'update' must be equal to updates_shape_check, where "
                                    "updates_shape_check = indices_shape[:-1] + input_x_shape[indices_shape[-1]:], but "
                                    "got the shape of 'update': "
                                 << updates_shape << ", updates_shape_check: " << updates_shape_check
                                 << ", indices_shape: " << indices_shape << ", and input_x_shape: " << x_shape
                                 << ", Please check input_x_shape and indices_shape.";
      }
      for (size_t idx = 0; idx < updates_shape.size(); ++idx) {
        if (updates_shape_check[idx] != -1 && updates_shape[idx] != -1 &&
            updates_shape_check[idx] != updates_shape[idx]) {
          MS_EXCEPTION(ValueError)
            << "For '" << primitive->name()
            << "', the shape of 'update' must be equal to updates_shape_check, where "
               "updates_shape_check = indices_shape[:-1] + input_x_shape[indices_shape[-1]:], but "
               "got the shape of 'update': "
            << updates_shape << ", updates_shape_check: " << updates_shape_check << ", indices_shape: " << indices_shape
            << ", and input_x_shape: " << x_shape << ", Please check input_x_shape and indices_shape.";
        }
      }
    }
  }
  return x_shape_ptr->cast<abstract::ShapePtr>();
}

TypePtr TensorScatterOpInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  TypePtr x_type = input_args[0]->BuildType();
  TypePtr indices_type = input_args[1]->BuildType();
  TypePtr update_type = input_args[2]->BuildType();
  const std::set<TypePtr> x_valid_types = {kInt8,   kInt16,   kInt32,   kInt64,   kUInt8,     kUInt16,    kUInt32,
                                         kUInt64, kFloat16, kFloat32, kFloat64, kComplex64, kComplex128};
  const std::set<TypePtr> indices_valid_types = {kInt32, kInt64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x_type", x_type, x_valid_types, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("indices_type", indices_type, indices_valid_types, prim_name);
  std::map<std::string, TypePtr> args = {{"x", x_type}, {"update", update_type}};
  return CheckAndConvertUtils::CheckTensorTypeSame(args, valid_types, prim_name);
}
}  // namespace

MIND_API_OPERATOR_IMPL(TensorScatterAdd, BaseOperator);
MIND_API_OPERATOR_IMPL(TensorScatterSub, BaseOperator);
MIND_API_OPERATOR_IMPL(TensorScatterMin, BaseOperator);
MIND_API_OPERATOR_IMPL(TensorScatterMax, BaseOperator);
MIND_API_OPERATOR_IMPL(TensorScatterUpdate, BaseOperator);
AbstractBasePtr TensorScatterOpInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                               const std::vector<AbstractBasePtr> &input_args) {
  constexpr auto inputs_num = 3;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, inputs_num, primitive->name());
  auto dtype = TensorScatterOpInferType(primitive, input_args);
  auto shape = TensorScatterOpInferShape(primitive, input_args);
  return abstract::MakeAbstract(shape, dtype);
}
REGISTER_PRIMITIVE_EVAL_IMPL(TensorScatterAdd, prim::kPrimTensorScatterAdd, TensorScatterOpInfer, nullptr, true);
REGISTER_PRIMITIVE_EVAL_IMPL(TensorScatterSub, prim::kPrimTensorScatterSub, TensorScatterOpInfer, nullptr, true);
REGISTER_PRIMITIVE_EVAL_IMPL(TensorScatterMin, prim::kPrimTensorScatterMin, TensorScatterOpInfer, nullptr, true);
REGISTER_PRIMITIVE_EVAL_IMPL(TensorScatterMax, prim::kPrimTensorScatterMax, TensorScatterOpInfer, nullptr, true);
REGISTER_PRIMITIVE_EVAL_IMPL(TensorScatterUpdate, prim::kPrimTensorScatterUpdate, TensorScatterOpInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
