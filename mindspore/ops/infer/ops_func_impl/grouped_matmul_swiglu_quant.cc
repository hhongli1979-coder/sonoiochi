/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "infer/ops_func_impl/grouped_matmul_swiglu_quant.h"
#include <memory>
#include <set>
#include "mindspore/ops/ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr size_t kExpandXDim = 2;
constexpr size_t kSplitNum = 2;
ShapeArray GroupedMatmulSwigluQuantFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                        const InferInfoPtrList &input_infos) const {
  ShapeVector x_shape = input_infos[kInputIndex0]->GetShape();
  ShapeVector w_shape = input_infos[kInputIndex1]->GetShape();

  ShapeVector out_shape = {abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny};
  ShapeVector out_scale_shape = {abstract::Shape::kShapeDimAny};
  ShapeVector out_offset_shape = {abstract::Shape::kShapeDimAny};
  if (MS_LIKELY(!IsDynamicRank(x_shape))) {
    out_shape[kIndex0] = x_shape[kIndex0];
    out_scale_shape[kIndex0] = x_shape[kIndex0];
    out_offset_shape[kIndex0] = x_shape[kIndex0];
  }
  if (MS_LIKELY(!IsDynamicRank(w_shape))) {
    out_shape[kIndex1] = w_shape[kIndex2] / kSplitNum;
  }
  return {out_shape, out_scale_shape, out_offset_shape};
}

std::vector<TypeId> GroupedMatmulSwigluQuantFuncImpl::InferType(const PrimitivePtr &primitive,
                                                                const InferInfoPtrList &input_infos) const {
  TypeId out_type = input_infos[kInputIndex0]->GetType();
  TypeId out_scale_type = kNumberTypeFloat32;
  TypeId out_offset_type = kNumberTypeFloat32;
  return {out_type, out_scale_type, out_offset_type};
}
}  // namespace ops
}  // namespace mindspore
