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
#include <vector>
#include "ops/ops_func_impl/embedding_apply_ada_grad.h"
#include "utils/ms_context.h"
#include "utils/check_convert_utils.h"
#include "ops/op_name.h"

namespace mindspore {
namespace ops {
namespace {
constexpr auto kNameEmbeddingDim = "embedding_dim";
bool CheckRank(const ShapeVector &shape, int64_t rank) {
  if (rank > INT32_MAX) {
    MS_LOG(ERROR) << "rank[" << rank << "] cannot exceed int32max.";
    return false;
  }
  if (IsDynamicRank(shape)) {
    return true;
  }

  int64_t existing = shape.size();
  if (existing != rank) {
    MS_LOG(ERROR) << "rank[" << existing << "] must be [" << rank << "]";
    return false;
  }
  return true;
}
}  // namespace

BaseShapePtr EmbeddingApplyAdaGradFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                       const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  const std::string &op_name = primitive->name();
  auto table_shape_ptr = input_args[kInputIndex0]->GetShape();
  MS_EXCEPTION_IF_NULL(table_shape_ptr);
  auto table_shape = table_shape_ptr->GetShapeVector();
  if (!CheckRank(table_shape, 0)) {
    MS_LOG(EXCEPTION) << "For " << op_name << " input:0 must be scalar.";
  }
  if (!primitive->HasAttr(kNameEmbeddingDim)) {
    MS_LOG(EXCEPTION) << "For " << op_name << " get attr " << kNameEmbeddingDim << " failed.";
  }
  return std::make_shared<abstract::Shape>(ShapeVector(0));
}

TypePtr EmbeddingApplyAdaGradFuncImpl::InferType(const PrimitivePtr &primitive,
                                                 const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  return input_args[kInputIndex0]->GetType();
}
}  // namespace ops
}  // namespace mindspore