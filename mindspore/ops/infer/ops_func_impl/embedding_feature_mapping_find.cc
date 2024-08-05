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

#include "infer/ops_func_impl/embedding_feature_mapping_find.h"

#include <vector>
#include <string>
#include <memory>

#include "abstract/dshape.h"
#include "ir/dtype/number.h"
#include "mindapi/base/shape_vector.h"
#include "ops/ops_utils/op_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/ms_context.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr EmbeddingFeatureMappingFindFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                             const std::vector<AbstractBasePtr> &input_args) const {
  auto feature_size_opt = GetScalarValue<int64_t>(input_args[kIndex1]->GetValue());
  auto feature_size = feature_size_opt.value_or(abstract::Shape::kShapeDimAny);
  ShapeVector out_shape{feature_size};
  abstract::BaseShapePtrList shapes;
  for (size_t i = 0; i < kIndex2; ++i) {
    shapes.emplace_back(std::make_shared<abstract::TensorShape>(out_shape));
  }
  return std::make_shared<abstract::TupleShape>(std::move(shapes));
}

TypePtr EmbeddingFeatureMappingFindFuncImpl::InferType(const PrimitivePtr &primitive,
                                                       const std::vector<AbstractBasePtr> &input_args) const {
  std::vector<TypePtr> out_types{kInt64, kInt32};
  return std::make_shared<Tuple>(std::move(out_types));
}
}  // namespace ops
}  // namespace mindspore
