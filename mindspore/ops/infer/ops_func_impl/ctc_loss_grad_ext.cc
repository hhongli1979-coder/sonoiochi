/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include "infer/ops_func_impl/ctc_loss_grad_ext.h"

#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "mindspore/ops/ops_utils/op_utils.h"
#include "mindspore/ccsrc/include/common/utils/utils.h"
#include "mindspore/core/include/utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
int GetDimOfTwoTensors(const InferInfoPtr &tensor1, const InferInfoPtr &tensor2, const int dim1, const int dim2) {
  ShapeVector tensor1_shape = tensor1->GetShape();
  if (!tensor1->IsDynamicRank() && tensor1_shape[dim1] != abstract::Shape::kShapeDimAny) {
    return tensor1_shape[dim1];
  }

  ShapeVector tensor2_shape = tensor2->GetShape();
  if (!tensor2->IsDynamicRank() && tensor2_shape[dim2] != abstract::Shape::kShapeDimAny) {
    return tensor2_shape[dim2];
  }

  return abstract::Shape::kShapeDimAny;
}

int GetDimOfOneTensors(const InferInfoPtr &tensor1, const int dim) {
  ShapeVector tensor1_shape = tensor1->GetShape();
  if (!tensor1->IsDynamicRank() && tensor1_shape[dim] != abstract::Shape::kShapeDimAny) {
    return tensor1_shape[dim];
  }

  return abstract::Shape::kShapeDimAny;
}
}  // namespace

ShapeArray CTCLossGradExtFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  int shape_dim0 = 0;
  int shape_dim1 = 1;
  int shape_dim2 = 2;

  int64_t T = GetDimOfOneTensors(input_infos[kIndex1], shape_dim0);
  int64_t N = GetDimOfTwoTensors(input_infos[kIndex1], input_infos[kIndex2], shape_dim1, shape_dim0);
  int64_t C = GetDimOfOneTensors(input_infos[kIndex2], shape_dim2);
  ShapeVector output_shape = {T, N, C};

  return {output_shape};
}

std::vector<TypeId> CTCLossGradExtFuncImpl::InferType(const PrimitivePtr &primitive,
                                                 const InferInfoPtrList &input_args) const {
  auto type = input_args[kIndex1]->GetType();

  return {type};
}

}  // namespace ops
}  // namespace mindspore
