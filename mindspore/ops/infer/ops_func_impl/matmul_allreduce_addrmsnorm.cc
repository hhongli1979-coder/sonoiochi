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

#include "infer/ops_func_impl/matmul_allreduce_addrmsnorm.h"
#include <memory>
#include <vector>
#include "abstract/abstract_value.h"
#include "abstract/dshape.h"
#include "abstract/ops/op_infer.h"
#include "abstract/utils.h"
#include "base/base.h"
#include "mindapi/base/shape_vector.h"
#include "mindapi/src/helper.h"
#include "mindspore/core/ops/nn_ops.h"
#include "ops/op_name.h"
#include "ops/op_utils.h"
#include "ops/primitive_c.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"
#include "utils/ms_context.h"
#include "utils/shape_utils.h"
#include "ops/ops_func_impl/simple_infer.h"

namespace mindspore {
namespace ops {
abstract::BaseShapePtr MatmulAllReduceAddRmsNormFuncImpl::InferShape(const PrimitivePtr &primitive,
                                  const std::vector<AbstractBasePtr> &input_args) const {
  // Get Input Tensor ShapePtr
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  // MS_LOG(ERROR) << "Call infershape1 start " << "op: " << op_name;
  auto x1_shapePtr = input_args[kInputIndex0]->GetShape();
  auto x2_shapePtr = input_args[kInputIndex1]->GetShape();
  auto bias_shapePtr = input_args[kInputIndex2]->GetShape();
  auto residual_shapePtr = input_args[kInputIndex3]->GetShape();
  auto gamma_shapePtr = input_args[kInputIndex4]->GetShape();
  MS_EXCEPTION_IF_NULL(x1_shapePtr);
  MS_EXCEPTION_IF_NULL(x2_shapePtr);
  MS_EXCEPTION_IF_NULL(bias_shapePtr);
  MS_EXCEPTION_IF_NULL(residual_shapePtr);
  MS_EXCEPTION_IF_NULL(gamma_shapePtr);

  // Get Input Tensor ShapeVector
  auto x1_shape = x1_shapePtr->GetShapeVector();
  auto x2_shape = x2_shapePtr->GetShapeVector();
  auto bias_shape = bias_shapePtr->GetShapeVector();
  auto residual_shape = residual_shapePtr->GetShapeVector();
  auto gamma_shape = gamma_shapePtr->GetShapeVector();

  // Return Dynamic Rank Shape
  if (IsDynamicRank(x1_shape) || IsDynamicRank(x2_shape) || IsDynamicRank(bias_shape) || IsDynamicRank(residual_shape)
      || IsDynamicRank(gamma_shape)) {
      auto any_shape =
        std::make_shared<abstract::TensorShape>(std::vector<int64_t>{abstract::TensorShape::kShapeRankAny});
      std::vector<BaseShapePtr> shapes_list = {any_shape, any_shape};
      return std::make_shared<abstract::TupleShape>(shapes_list);
  }

  // Return Output Shape
  ShapeVector y_shape = residual_shape;
  ShapeVector normOut_shape = residual_shape;
  // MS_LOG(ERROR) << "y_shape: ";
  // for (size_t i = 0; i < y_shape.size(); i++) {
  //   MS_LOG(ERROR) << y_shape[i] << " ";
  // }

  // MS_LOG(ERROR) << "normOut_shape: ";
  // for (size_t i = 0; i < normOut_shape.size(); i++) {
  //   MS_LOG(ERROR) << normOut_shape[i] << " ";
  // }

  std::vector<BaseShapePtr> shapes_list;
  (void)shapes_list.emplace_back(std::make_shared<abstract::TensorShape>(y_shape));
  (void)shapes_list.emplace_back(std::make_shared<abstract::TensorShape>(normOut_shape));

  return std::make_shared<abstract::TupleShape>(shapes_list);
}

TypePtr MatmulAllReduceAddRmsNormFuncImpl::InferType(const PrimitivePtr &primitive,
                                                     const std::vector<AbstractBasePtr> &input_args) const {
  // MS_LOG(ERROR) << "Call infertype1 start op MatmulAllReduceAddRmsNorm";
  MS_EXCEPTION_IF_NULL(primitive);
  auto residual_typePtr = input_args[kInputIndex3]->GetType();
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  std::vector<TypePtr> types_list = {residual_typePtr, residual_typePtr};

  return std::make_shared<Tuple>(types_list);
}

ShapeArray MatmulAllReduceAddRmsNormFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                         const ValuePtrList &input_values) const {
  // MS_LOG(ERROR) << "Call infershape2 start op MatmulAllReduceAddRmsNorm";
  MS_EXCEPTION_IF_NULL(primitive);
  const auto &residual_tensor = input_values[kInputIndex3]->cast<tensor::BaseTensorPtr>();
  MS_EXCEPTION_IF_NULL(residual_tensor);

  auto output_shape = residual_tensor->shape();
  return {output_shape, output_shape};
}

TypePtrList MatmulAllReduceAddRmsNormFuncImpl::InferType(const PrimitivePtr &primitive,
                                                         const ValuePtrList &input_values) const {
  // MS_LOG(ERROR) << "Call infertype2 start op MatmulAllReduceAddRmsNorm";
  MS_EXCEPTION_IF_NULL(primitive);
  const auto &residual_tensor = input_values[kInputIndex3]->cast<tensor::BaseTensorPtr>();
  MS_EXCEPTION_IF_NULL(residual_tensor);
  return {residual_tensor->Dtype(), residual_tensor->Dtype()};
}

REGISTER_SIMPLE_INFER(kNameMatmulAllReduceAddRmsNorm, MatmulAllReduceAddRmsNormFuncImpl)

}  // namespace ops
}  // namespace mindspore