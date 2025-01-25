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

#include <memory>
#include <cmath>
#include <set>
#include "mindspore/ops/op_def/op_name.h"
#include "infer/ops_func_impl/pdist.h"
#include "ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
const int64_t kPdistGradInputDimsMin  = 2;
static inline bool PdistIsValidType(TypeId t) {
  static const std::set<TypeId> valid_types = {kNumberTypeFloat16, kNumberTypeFloat32, kNumberTypeFloat64};
  return valid_types.find(t) != valid_types.end();
}

ShapeArray PdistFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  auto prim_name = primitive->name();
  const InferInfoPtr &x = input_infos[kIndex0];
  ShapeVector x_shape = x->GetShape();

  if (x->IsDynamicRank()) {
    return {ShapeVector{abstract::Shape::kShapeRankAny}};
  }
  ShapeVector out_shape;
  auto input_rank = x_shape.size();
  if (input_rank >= kPdistGradInputDimsMin ) {
    int64_t dim_R = x_shape[input_rank - kPdistGradInputDimsMin ];
    const float out_shape_used = 0.5;
    dim_R = FloatToLong(dim_R * (dim_R - 1) * out_shape_used);
    for (size_t i = 0; i < input_rank - kPdistGradInputDimsMin ; i++) {
      out_shape.push_back(x_shape[i]);
    }
    out_shape.push_back(dim_R);
    return {out_shape};
  }
  out_shape.push_back(-1);
  return {out_shape};
}

std::vector<TypeId> PdistFuncImpl::InferType(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  auto prim_name = primitive->name();
  auto x_type = input_infos[kInputIndex0]->GetType();
  if (!PdistIsValidType(x_type)) {
    MS_EXCEPTION(TypeError) << "For Primitive[" << prim_name
                            << "], the type of the input_x tensor must be [Float16, Float32, Float64], but got "
                            << TypeIdToString(x_type) << "!";
  }
  return {x_type};
}
}  // namespace ops
}  // namespace mindspore
