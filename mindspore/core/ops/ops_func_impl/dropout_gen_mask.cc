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
#include "ops/ops_func_impl/dropout_gen_mask.h"
#include "utils/check_convert_utils.h"
#include "ops/op_utils.h"
#include "abstract/dshape.h"
#include "ops/op_name.h"
#include "utils/shape_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr DropoutGenMaskFuncImpl::InferShape(const PrimitivePtr &primitive,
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

TypePtr DropoutGenMaskFuncImpl::InferType(const PrimitivePtr &primitive,
                                          const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  auto x_type = input_args[kIndex0]->GetType();
  auto mask_type = input_args[kIndex0]->GetType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("mask", mask_type, {kUInt8}, op_name);
  return x_type;
}

int32_t DropoutGenMaskFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                                const std::vector<AbstractBasePtr> &input_args) const {
  return OP_CHECK_SUCCESS;
}
}  // namespace ops
}  // namespace mindspore

// 需要重写