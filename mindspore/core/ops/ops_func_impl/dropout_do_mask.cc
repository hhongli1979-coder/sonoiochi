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
#include "ops/ops_func_impl/dropout_do_mask.h"
#include "utils/check_convert_utils.h"
#include "ops/op_utils.h"
#include "abstract/dshape.h"
#include "ops/op_name.h"
#include "utils/shape_utils.h"

namespace mindspore {
namespace ops {

BaseShapePtr DropoutDoMaskFuncImpl::InferShape(const PrimitivePtr &primitive,
                                               const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[kIndex0]);
  MS_EXCEPTION_IF_NULL(input_args[kIndex1]);
  MS_EXCEPTION_IF_NULL(input_args[kIndex2]);

  auto x_shape = input_args[kIndex0]->GetShape();
  auto mask_shape = input_args[kIndex1]->GetShape();
  auto keep_prob_shape = input_args[kIndex2]->GetShape();
  auto x_shape_vector = x_shape->GetShapeVector();
  auto mask_shape_vector = mask_shape->GetShapeVector();

  if (!x_shape->IsDynamic() && !mask_shape->IsDynamic()) {
    auto x_size = std::accumulate(x_shape_vector.begin(), x_shape_vector.end(), 1, std::multiplies<int>());
    if (mask_shape_vector.size() != 1) {
      MS_EXCEPTION(ValueError) << "For 'DropoutDoMask', the input 'mask' must be 1-D, but got: "
                               << mask_shape_vector.size() << "-D.";
    }
    auto mask_size = mask_shape_vector[0] * 8;
    if (x_size > mask_size) {
      MS_EXCEPTION(ValueError)
        << "For 'DropoutDoMask', the input 'mask' must be less than or equal to match input, but got 'input_x' shape: "
        << x_shape->ToString() << ", 'mask' shape: " << mask_shape->ToString() << ".";
    }
  }
  auto keep_prop = input_args[kIndex2];
  if (keep_prop->isa<abstract::AbstractTensor>()) {
    auto keep_prop_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(keep_prop->BuildShape())[kShape];
    if (!keep_prop_shape.empty()) {
      MS_EXCEPTION(ValueError) << "'For 'DropoutDoMask', dim of 'keep_prop' must be 0(scalar), but got: "
                               << keep_prop_shape.size() << ".";
    }
  }
  MS_EXCEPTION_IF_NULL(x_shape);
  return x_shape;
}

TypePtr DropoutDoMaskFuncImpl::InferType(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  auto x_type = input_args[kIndex0]->GetType();
  auto mask_type = input_args[kIndex0]->GetType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("mask", mask_type, {kUInt8}, op_name);
  return x_type->Clone();
}

template <typename T>
T GetAndCheckKeepProp(const tensor::TensorPtr &keep_prop) {
  auto value = reinterpret_cast<T *>(keep_prop->data_c());
  MS_EXCEPTION_IF_NULL(value);
  T min = T(0.0);
  T max = T(1.0);
  if (*value < min || *value > max) {
    MS_EXCEPTION(ValueError)
      << "For 'DropoutDoMask', the 'keep_prop' input value must be in the range [0, 1], but got: " << *value << ".";
  }
  return *value;
}

int32_t DropoutDoMaskFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                               const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  auto keep_prop = input_args[kIndex2];
  MS_EXCEPTION_IF_NULL(keep_prop);
  auto keep_prop_value = keep_prop->GetValue();
  MS_EXCEPTION_IF_NULL(keep_prop_value);

  if (keep_prop->isa<abstract::AbstractTensor>()) {
    const std::set<TypePtr> keep_prop_valid_types = {kFloat16, kFloat32, kFloat64};
    (void)CheckAndConvertUtils::CheckTensorTypeValid("keep_prop", keep_prop->GetType(), keep_prop_valid_types, op_name);
    if (keep_prop_value->isa<tensor::Tensor>()) {
      auto keep_prop_tensor = keep_prop_value->cast<tensor::TensorPtr>();
      MS_EXCEPTION_IF_NULL(keep_prop_tensor);
      TypeId tensor_type = keep_prop_tensor->data_type();
      if (tensor_type == TypeId::kNumberTypeFloat16) {
        (void)GetAndCheckKeepProp<float16>(keep_prop_tensor);
      } else if (tensor_type == TypeId::kNumberTypeFloat32) {
        (void)GetAndCheckKeepProp<float>(keep_prop_tensor);
      } else {
        (void)GetAndCheckKeepProp<double>(keep_prop_tensor);
      }
    }
  } else if (keep_prop->isa<abstract::AbstractScalar>()) {
    if (keep_prop_value != nullptr) {
      if (!keep_prop_value->isa<FloatImm>()) {
        MS_EXCEPTION(TypeError) << "For 'DropoutDoMask', the type of 'keep_prop' must be float, but got: "
                                << keep_prop_value->ToString() << ".";
      }
      auto value = GetValue<float>(keep_prop_value);
      if (value < 0 || value > 1) {
        MS_EXCEPTION(ValueError) << "For 'DropoutDoMask', the 'keep_prop' must in the range [0, 1], but got: " << value
                                 << ".";
      }
    }
  } else {
    MS_EXCEPTION(TypeError) << "For 'DropoutDoMask', the type of 'keep_prop' must be float or tensor, but got: "
                            << keep_prop_value->ToString() << ".";
  }
  return OP_CHECK_SUCCESS;
}
}  // namespace ops
}  // namespace mindspore

// 101-115有问题