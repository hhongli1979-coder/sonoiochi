/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#include "infer/ops_func_impl/cast.h"
#include <utility>
#include <memory>
#include "mindspore/ops/ops_utils/op_utils.h"
#include "ir/dtype.h"
#include "mindspore/ops/op_def/op_name.h"
#include "utils/check_convert_utils.h"
#include "ops/ops_func_impl/simple_infer.h"
#include "ops_utils/op_constants.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_c.h"

namespace mindspore {
namespace ops {
BaseShapePtr CastFuncImpl::InferShape(const PrimitivePtr &primitive,
                                      const std::vector<AbstractBasePtr> &input_args) const {
  auto ret_shape_base_clone = input_args[kIndex0]->GetShape()->Clone();
  auto ret_shape_base = input_args[kIndex0]->GetShape();
  auto ret_shape = ret_shape_base->GetShapeVector();
  // auto &input_type = input_args[kIndex0]->GetShapeVector()
  // auto ret_type = input_args[kIndex0]->GetType();
  
  auto ret_type_id = input_args[kIndex0]->GetType()->cast<TensorTypePtr>()->element()->type_id();
  
  // ShapeVector ret_shape = x_tensor->shape();
  // const auto &input_type = x_tensor->Dtype();

  MS_LOG(WARNING) <<"ret_type_id: " << ret_type_id;
  MS_LOG(WARNING) <<"shape : " << ret_shape;
  if (ret_type_id == kNumberTypeInt4) {
    ret_shape[ret_shape.size() - 1] *= 2;
    ret_shape_base_clone->SetShapeVector(ret_shape);
  }
  // MS_LOG(WARNING) <<"shape update : " << ret_shape;
  MS_LOG(WARNING) <<"2222_shape: " << ret_shape;
  return ret_shape_base_clone;
}

TypePtr CastFuncImpl::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  const auto prim_name = primitive->name();
  // (void)CheckAndConvertUtils::CheckTypeValid("x", input_args[kIndex0]->GetType(),
  //                                            common_valid_types_with_complex_and_bool, prim_name);
  
  constexpr int64_t kCastInputNumWithDtype = 2;
  if (input_args.size() == kCastInputNumWithDtype) {
    auto dtype_ptr = GetScalarValue<int64_t>(input_args[kIndex1]->GetValue());
    MS_CHECK_VALUE(dtype_ptr.has_value(), primitive->name() + " error: dtype input should has valid value.");
    auto type = TypeIdToType(static_cast<TypeId>(dtype_ptr.value()));
    return std::make_shared<TensorType>(type);
  } else {
    auto dst_type = primitive->GetAttr(kDstType);
    MS_EXCEPTION_IF_NULL(dst_type);
    auto input_scalar = dst_type->cast<Int64ImmPtr>();
    if (input_scalar == 0) {
      return dst_type->cast<TypePtr>();
    }
    MS_EXCEPTION_IF_NULL(input_scalar);
    auto type = TypeIdToType(static_cast<TypeId>(input_scalar->value()));
    return std::make_shared<TensorType>(type);
  }
}
TypePtrList CastFuncImpl::InferType(const PrimitivePtr &primitive, const ValuePtrList &input_values) const {
  const auto &x_tensor = input_values[kIndex0]->cast<tensor::BaseTensorPtr>();
  MS_EXCEPTION_IF_NULL(x_tensor);
  const auto &input_type = x_tensor->Dtype();
  // (void)CheckAndConvertUtils::CheckTypeValid("x", input_type, common_valid_types_with_complex_and_bool,
  //                                            primitive->name());
  auto input_scalar = input_values[kIndex1]->cast<Int64ImmPtr>();
  MS_EXCEPTION_IF_NULL(input_scalar);
  auto type = TypeIdToType(static_cast<TypeId>(input_scalar->value()));
  return {type};
}
ShapeArray CastFuncImpl::InferShape(const PrimitivePtr &primitive, const ValuePtrList &input_values) const {
  const auto &x_tensor = input_values[kIndex0]->cast<tensor::BaseTensorPtr>();
  MS_EXCEPTION_IF_NULL(x_tensor);
  ShapeVector ret_shape = x_tensor->shape();
  const auto &input_type = x_tensor->Dtype();
  MS_LOG(WARNING) <<"input_type: " << input_type;
  MS_LOG(WARNING) <<"shape : " << ret_shape;
  if (input_type == kInt4) {
    ret_shape[ret_shape.size() - 1] *= 2;
  }
  MS_LOG(WARNING) <<"shape update : " << ret_shape;
  return {x_tensor->shape()};
}
REGISTER_SIMPLE_INFER(kNameCast, CastFuncImpl)
}  // namespace ops
}  // namespace mindspore
