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

#include "infer/ops_func_impl/embedding_feature_mapping_import.h"

#include <cstdint>
#include <vector>
#include <string>
#include <memory>

#include "abstract/dshape.h"
#include "ir/anf.h"
#include "ir/dtype/number.h"
#include "ops/ops_utils/op_utils.h"
#include "symbolic_shape/symbol.h"
#include "utils/log_adapter.h"
#include "utils/ms_context.h"
#include "utils/check_convert_utils.h"
#include "utils/shape_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr EmbeddingFeatureMappingImportFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                               const std::vector<AbstractBasePtr> &input_args) const {
  auto feature_size_opt = GetScalarValue<int64_t>(input_args[kIndex2]->GetValue());
  auto feature_size = feature_size_opt.value_or(abstract::Shape::kShapeDimAny);
  ShapeVector out_shape{feature_size};
  abstract::BaseShapePtrList shapes;
  for (size_t i = 0; i < kIndex2; ++i) {
    shapes.emplace_back(std::make_shared<abstract::TensorShape>(out_shape));
  }
  auto dim_opt = GetScalarValue<int64_t>(input_args[kIndex3]->GetValue());
  if (MS_LIKELY(dim_opt.has_value() && feature_size != abstract::Shape::kShapeDimAny)) {
    out_shape[kIndex0] = dim_opt.value() * feature_size;
  }
  shapes.emplace_back(std::make_shared<abstract::TensorShape>(std::move(out_shape)));
  return std::make_shared<abstract::TupleShape>(std::move(shapes));
}

TypePtr EmbeddingFeatureMappingImportFuncImpl::InferType(const PrimitivePtr &primitive,
                                                         const std::vector<AbstractBasePtr> &input_args) const {
  std::vector<TypePtr> out_types{kInt64, kInt32, kFloat32};
  return std::make_shared<Tuple>(std::move(out_types));
}

int32_t EmbeddingFeatureMappingImportFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                                               const std::vector<AbstractBasePtr> &input_args) const {
  auto embedding_dim_opt = GetScalarValue<int64_t>(input_args[kIndex3]->GetValue());
  if (MS_UNLIKELY(!embedding_dim_opt.has_value())) {
    return OP_CHECK_RETRY;
  }
  auto embedding_dim = embedding_dim_opt.value();
  MS_CHECK_VALUE(embedding_dim > 0, CheckAndConvertUtils::FormatCheckIntegerMsg("embedding_dim", embedding_dim,
                                                                                kGreaterThan, 0, primitive));
  return OP_CHECK_SUCCESS;
}
}  // namespace ops
}  // namespace mindspore
