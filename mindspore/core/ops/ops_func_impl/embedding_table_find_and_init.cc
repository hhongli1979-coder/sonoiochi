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
#include "ops/ops_func_impl/embedding_table_find_and_init.h"
#include "utils/ms_context.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
constexpr size_t kKeyDimOne = 1;
constexpr size_t kKeyDimTwo = 2;
constexpr auto kNameEmbeddingDim = "embedding_dim";
constexpr auto kNameValueTotalLen = "value_total_len";
constexpr auto kNameFilterMode = "filter_mode";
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

BaseShapePtr EmbeddingTableFindAndInitFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                           const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  const std::string &op_name = primitive->name();
  auto table_shape_ptr = input_args[0]->GetShape();
  MS_EXCEPTION_IF_NULL(table_shape_ptr);
  auto table_shape = table_shape_ptr->GetShapeVector();
  if (!CheckRank(table_shape, 0)) {
    MS_LOG(EXCEPTION) << "For " << op_name << " input:0 must be scalar.";
  }
  auto keys_shape_ptr = input_args[1]->GetShape();
  MS_EXCEPTION_IF_NULL(keys_shape_ptr);
  auto keys_shape = keys_shape_ptr->GetShapeVector();
  auto keys_dims = keys_shape.size();
  if (keys_dims != kKeyDimOne && keys_dims != kKeyDimTwo) {
    MS_LOG(EXCEPTION) << "For " << op_name << " dim of keys should be 1 or 2, but got " << keys_dims;
  }
  if (!primitive->HasAttr(kNameEmbeddingDim)) {
    MS_LOG(EXCEPTION) << "For " << op_name << " get attr " << kNameEmbeddingDim << " failed.";
  }

  if (!primitive->HasAttr(kNameValueTotalLen)) {
    MS_LOG(EXCEPTION) << "For " << op_name << " get attr " << kNameValueTotalLen << " failed.";
  }
  auto filter_ptr = primitive->GetAttr(kNameFilterMode);
  MS_EXCEPTION_IF_NULL(filter_ptr);
  auto filter_mode = GetValue<std::string>(filter_ptr);
  if (filter_mode != "counter" && filter_mode != "no_filter") {
    MS_LOG(EXCEPTION) << "For " << op_name << " attr " << kNameFilterMode << " should be counter or no_filter, but got "
                      << filter_mode;
  }
  auto embedding_dim = GetValue<int64_t>(primitive->GetAttr(kNameEmbeddingDim));
  std::vector<int64_t> output_shape = {};
  if (IsDynamicShape(keys_shape)) {
    output_shape = std::vector<int64_t>({abstract::TensorShape::kShapeDimAny, embedding_dim});
    return std::make_shared<abstract::Shape>(output_shape);
  }
  output_shape = std::vector<int64_t>({keys_shape[0], embedding_dim});
  return std::make_shared<abstract::Shape>(output_shape);
}

TypePtr EmbeddingTableFindAndInitFuncImpl::InferType(const PrimitivePtr &primitive,
                                                     const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  return kFloat32;
}
}  // namespace ops
}  // namespace mindspore