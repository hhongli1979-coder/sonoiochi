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

#include "infer/ops_func_impl/embedding_feature_mapping_export.h"
#include "infer/ops_func_impl/embedding_feature_mapping_insert.h"

#include <cstdint>
#include <vector>
#include <string>
#include <memory>

#include "mindapi/base/shape_vector.h"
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
namespace {
void EmbeddingFeatureMappingIOCheckRank(const PrimitivePtr &primitive, const std::vector<int64_t> &shape,
                                        const std::string &arg_name) {
  MS_CHECK_VALUE(shape.size() != 0,
                 CheckAndConvertUtils::FormatCheckIntegerMsg(arg_name + "'s rank", SizeToLong(shape.size()), kNotEqual,
                                                             int64_t(0), primitive));
}

void EmbeddingFeatureMappingIOCheckShapes(const PrimitivePtr &primitive, const std::vector<int64_t> &feature_id_shape,
                                          const std::vector<int64_t> &offset_id_shape,
                                          const std::vector<int64_t> &values_shape, bool skip_values_check = false) {
  EmbeddingFeatureMappingIOCheckRank(primitive, feature_id_shape, "feature_id");
  EmbeddingFeatureMappingIOCheckRank(primitive, offset_id_shape, "offset_id");
  if (MS_LIKELY(!(IsDynamicRank(feature_id_shape) || IsDynamicRank(offset_id_shape)))) {
    if (MS_UNLIKELY(feature_id_shape.size() != offset_id_shape.size())) {
      MS_EXCEPTION(RuntimeError) << "For " << primitive->name()
                                 << ", dim of feature_id and offset_id should be the same, but got "
                                 << feature_id_shape.size() << " and " << offset_id_shape.size();
    }
  }

  if (skip_values_check) {
    return;
  }
  if (MS_LIKELY(!(IsDynamic(feature_id_shape) || IsDynamic(values_shape)))) {
    if (MS_UNLIKELY(feature_id_shape != values_shape)) {
      MS_EXCEPTION(RuntimeError) << "For " << primitive->name()
                                 << ", feature_id and values should have same shape, but got " << feature_id_shape
                                 << " and " << values_shape;
    }
  }
}
}  // namespace
BaseShapePtr EmbeddingFeatureMappingExportFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                               const std::vector<AbstractBasePtr> &input_args) const {
  const auto &feature_id_shape = input_args[kIndex2]->GetShape()->GetShapeVector();
  const auto &offset_id_shape = input_args[kIndex3]->GetShape()->GetShapeVector();
  const auto &values_shape = input_args[kIndex4]->GetShape()->GetShapeVector();
  EmbeddingFeatureMappingIOCheckShapes(primitive, feature_id_shape, offset_id_shape, values_shape);
  return std::make_shared<abstract::TensorShape>(ShapeVector{});
}

TypePtr EmbeddingFeatureMappingExportFuncImpl::InferType(const PrimitivePtr &primitive,
                                                         const std::vector<AbstractBasePtr> &input_args) const {
  const auto &prim_name = primitive->name();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("feature_id", input_args[kIndex2]->GetType(), {kInt64}, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("offset_id", input_args[kIndex3]->GetType(), {kInt32}, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("values", input_args[kIndex4]->GetType(), {kFloat32}, prim_name);
  return std::make_shared<TensorType>(kInt32);
}

BaseShapePtr EmbeddingFeatureMappingInsertFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                               const std::vector<AbstractBasePtr> &input_args) const {
  const auto &feature_id_shape = input_args[kIndex1]->GetShape()->GetShapeVector();
  const auto &offset_id_shape = input_args[kIndex2]->GetShape()->GetShapeVector();
  EmbeddingFeatureMappingIOCheckShapes(primitive, feature_id_shape, offset_id_shape, ShapeVector{}, true);
  return std::make_shared<abstract::TensorShape>(ShapeVector{});
}

TypePtr EmbeddingFeatureMappingInsertFuncImpl::InferType(const PrimitivePtr &primitive,
                                                         const std::vector<AbstractBasePtr> &input_args) const {
  const auto &prim_name = primitive->name();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("feature_id", input_args[kIndex1]->GetType(), {kInt64}, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("offset_id", input_args[kIndex2]->GetType(), {kInt32}, prim_name);
  return std::make_shared<TensorType>(kInt32);
}

}  // namespace ops
}  // namespace mindspore
