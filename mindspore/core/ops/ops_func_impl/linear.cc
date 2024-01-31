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

#include "ops/ops_func_impl/linear.h"
#include <vector>
#include <memory>
#include <set>
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace ops {

constexpr size_t kLinearIndex0 = 0;
constexpr size_t kLinearIndex1 = 1;
constexpr size_t kLinearIndex2 = 2;
BaseShapePtr LinearFuncImpl::InferShape(const PrimitivePtr &primitive,
                                        const std::vector<AbstractBasePtr> &input_args) const {
  constexpr auto kInputNum = 2;
  const std::string op_name = primitive->name();
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kGreaterEqual, kInputNum,
                                           op_name);
  auto x = CheckAndConvertUtils::CheckArgsType(op_name, input_args, 0, kObjectTypeTensorType);
  MS_EXCEPTION_IF_NULL(x);
  MS_EXCEPTION_IF_NULL(x->GetShape());
  auto w = CheckAndConvertUtils::CheckArgsType(op_name, input_args, 1, kObjectTypeTensorType);
  MS_EXCEPTION_IF_NULL(w);
  MS_EXCEPTION_IF_NULL(w->GetShape());
  auto x_shp = x->GetShape()->GetShapeVector();
  auto w_shp = w->GetShape()->GetShapeVector();
  ShapeVector ret_shape;
  if (IsDynamicRank(x_shp) || IsDynamicRank(w_shp)) {
    ret_shape.push_back(abstract::Shape::kShapeRankAny);
    return std::make_shared<abstract::Shape>(ret_shape);
  }

  bool has_bias = false;
  const size_t kZero = 0;
  const size_t kOne = 1;
  const size_t kTwo = 2;
  const size_t kThree = 3;
  if (input_args.size() == kThree) {
    has_bias = CheckAndConvertUtils::IsTensor(input_args[kLinearIndex2]);
  }
  if (w_shp.size() == kOne) {
    const auto kDimW = " if the dim of w is 1.";
    if (x_shp.size() != kOne) {
      MS_EXCEPTION(ValueError) << "The dim of x should be equal to 1" << kDimW;
    }
    if (x_shp[0] != w_shp[0]) {
      MS_EXCEPTION(ValueError) << "The value of x.shape[0] should be equal to w.shape[0]" << kDimW;
    }
    if (has_bias) {
      auto b_shp = input_args[kLinearIndex2]->GetShape()->GetShapeVector();
      if (b_shp.size() != kZero) {
        MS_EXCEPTION(ValueError) << "The dim of b should be equal to 0" << kDimW;
      }
    }
    return std::make_shared<abstract::Shape>(ret_shape);
  }

  const auto kDimW = " if the dim of w is 2.";
  if (w_shp.size() != kTwo) {
    MS_EXCEPTION(ValueError) << "The dim of w should be equal to 1 or 2.";
  }
  if (x_shp.size() < kTwo) {
    MS_EXCEPTION(ValueError) << "The dim of x should be larger than 1" << kDimW;
  }

  if (has_bias) {
    auto b_shp = input_args[kLinearIndex2]->GetShape()->GetShapeVector();
    if (b_shp.size() != kZero && b_shp.size() != kOne) {
      MS_EXCEPTION(ValueError) << "The dim of b should be equal to 0 or 1" << kDimW;
    }
  }
  (void)primitive->SetAttrs({{"has_bias", MakeValue(has_bias)}});

  auto x_col = x_shp[x_shp.size() - 1];
  auto w_row = w_shp[1];
  if (x_col != -1 && w_row != -1 && x_col != w_row && x_col >= 0 && w_row >= 0) {
    MS_EXCEPTION(ValueError) << "Linear shape error, got x_col: " << x_col << ", w_row: " << w_row
                             << ". In Linear x_col and w_row should be equal." << kDimW;
  }

  ret_shape.assign(x_shp.begin(), x_shp.end() - 1);
  ret_shape.push_back(w_shp[0]);
  return std::make_shared<abstract::Shape>(ret_shape);
}

TypePtr LinearFuncImpl::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  constexpr auto kMatMulInputNum = 2;
  auto op_name = primitive->name();
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kGreaterEqual,
                                           kMatMulInputNum, op_name);
  auto input_tensor = CheckAndConvertUtils::CheckArgsType(op_name, input_args, 0, kObjectTypeTensorType);
  auto weight_tensor = CheckAndConvertUtils::CheckArgsType(op_name, input_args, 1, kObjectTypeTensorType);

  auto x_tensor_type = input_tensor->GetType()->cast<TensorTypePtr>();
  MS_EXCEPTION_IF_NULL(x_tensor_type);
  auto y_tensor_type = weight_tensor->GetType()->cast<TensorTypePtr>();
  MS_EXCEPTION_IF_NULL(y_tensor_type);
  TypePtr x_type = x_tensor_type->element();
  TypePtr y_type = y_tensor_type->element();

  if (x_type->type_id() != y_type->type_id()) {
    MS_EXCEPTION(TypeError) << "For '" << op_name
                            << "', the type of 'x2' should be same as 'x1', but got 'x1' with type Tensor["
                            << x_type->ToString() << "] and 'x2' with type Tensor[" << y_type->ToString() << "].";
  }
  if (primitive->HasAttr("cast_type")) {
    auto out_type = primitive->GetAttr("cast_type");
    MS_EXCEPTION_IF_NULL(out_type);
    if (!out_type->isa<Type>()) {
      MS_EXCEPTION(ValueError) << "MatMul cast_type must be a `Type`";
    }
    x_type = out_type->cast<TypePtr>();
  }

  auto context_ptr = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context_ptr);
  std::string device_target = context_ptr->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  std::set<TypePtr> valid_types;
  if (device_target == kCPUDevice) {
    valid_types = {kUInt8, kInt8, kInt16, kInt32, kInt64, kFloat16, kFloat32, kFloat64, kComplex64, kComplex128};
  } else if (device_target == kGPUDevice) {
    valid_types = {kInt32, kFloat16, kFloat32, kFloat64, kComplex64, kComplex128};
  } else {
    valid_types = {kUInt8, kInt32, kInt64, kFloat16, kFloat32, kBFloat16};
  }
  std::map<std::string, TypePtr> types;
  (void)types.emplace("input_tensor", input_args[kInputIndex0]->GetType());
  (void)types.emplace("weight_tensor", input_args[kInputIndex1]->GetType());
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, primitive->name());
  return x_type;
}
}  // namespace ops
}  // namespace mindspore
