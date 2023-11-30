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

#include "ops/ops_func_impl/addmm.h"
#include <vector>
#include <memory>
#include "ops/op_name.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr AddmmFuncImpl::InferShape(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  if (input_args.size() != kSize5) {
    MS_LOG(EXCEPTION) << "input args size should be 5, but got " << input_args.size();
  }
  auto input_shape_ptr = input_args[kInputIndex0]->GetShape();
  auto input_shape = input_shape_ptr->GetShapeVector();
  auto mat1_shape_ptr = input_args[kInputIndex1]->GetShape();
  auto mat1_shape = mat1_shape_ptr->GetShapeVector();
  auto mat2_shape_ptr = input_args[kInputIndex2]->GetShape();
  auto mat2_shape = mat2_shape_ptr->GetShapeVector();
  if (mat1_shape.size() != kShape2dDims) {
    MS_LOG(EXCEPTION) << "For '" << primitive->name()
                      << "', input 'mat1' must be a 2D Tensor, but got:" << mat1_shape.size();
  }

  if (mat2_shape.size() != kShape2dDims) {
    MS_LOG(EXCEPTION) << "For '" << primitive->name()
                      << "', input 'mat2' must be a 2D Tensor, but got:" << mat2_shape.size();
  }

  if (mat1_shape[kDim1] != mat2_shape[kDim0]) {
    MS_LOG(EXCEPTION) << "For '" << primitive->name() << "', first dimension of 'mat2' must be equal to 'mat1' "
                      << mat1_shape[kDim1] << " , but got:" << mat2_shape[kDim0];
  }
  ShapeVector ret_shape{mat1_shape[kDim0], mat2_shape[kDim1]};
  if (input_shape[input_shape.size() - 1] != ret_shape[ret_shape.size() - 1]) {
    MS_LOG(EXCEPTION) << "For addmm, input shape -1 dim  " << input_shape << " should be equal to shape of batch1@batch2 -1 dim "
                      << ret_shape;
  }
  return std::make_shared<abstract::TensorShape>(ret_shape);
}

TypePtr AddmmFuncImpl::InferType(const PrimitivePtr &primitive,
                                   const std::vector<AbstractBasePtr> &input_args) const {
  auto input_type = input_args[kInputIndex0]->GetType();
  return input_type->Clone();
}
}  // namespace ops
}  // namespace mindspore
