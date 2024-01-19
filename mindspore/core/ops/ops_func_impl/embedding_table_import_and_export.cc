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

#include "ops/ops_func_impl/embedding_table_import.h"
#include "ops/ops_func_impl/embedding_table_export.h"
#include "utils/ms_context.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
constexpr auto kNameFileType = "file_type";
void CommonCheckShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto file_path_shape = input_args[0]->GetShape();
  MS_EXCEPTION_IF_NULL(file_path_shape);
  if (file_path_shape->GetShapeVector().size() == 0) {
    MS_LOG(EXCEPTION) << "Dim of file_path must be 0.";
  }
  auto ps_id_shape = input_args[1]->GetShape();
  MS_EXCEPTION_IF_NULL(ps_id_shape);
  if (ps_id_shape->GetShapeVector().size() == 0) {
    MS_LOG(EXCEPTION) << "Dim of ps_id must be 0.";
  }
  if (!primitive->HasAttr(kNameFileType)) {
    MS_LOG(EXCEPTION) << "Get attr[file_type] failed.";
  }
  std::string file_t = GetValue<std::string>(primitive->GetAttr(kNameFileType));
  if (file_t != "bin") {
    MS_LOG(EXCEPTION) << "Does not support Non-bin file.";
  }
}

void CommonCheckType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  const std::string &op_name = primitive->name();
  auto file_path_type = input_args[0]->GetType();
  MS_EXCEPTION_IF_NULL(file_path_type);
  const std::set<TypePtr> input0_types = {kString};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("file_path", file_path_type, input0_types, op_name);
  auto ps_id_type = input_args[1]->GetType();
  MS_EXCEPTION_IF_NULL(ps_id_type);
  auto table_id_type = input_args[2]->GetType();
  MS_EXCEPTION_IF_NULL(table_id_type);
  const std::set<TypePtr> valid_types = {kInt32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("ps_id", ps_id_type, valid_types, op_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("table_id", table_id_type, valid_types, op_name);
}

}  // namespace

BaseShapePtr EmbeddingTableExportFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                      const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  CommonCheckShape(primitive, input_args);
  return std::make_shared<abstract::TensorShape>(ShapeVector(1));
}

TypePtr EmbeddingTableExportFuncImpl::InferType(const PrimitivePtr &primitive,
                                                const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  CommonCheckType(primitive, input_args);
  return kInt32;
}

BaseShapePtr EmbeddingTableImportFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                      const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  CommonCheckShape(primitive, input_args);
  return std::make_shared<abstract::TensorShape>(ShapeVector(1));
}

TypePtr EmbeddingTableImportFuncImpl::InferType(const PrimitivePtr &primitive,
                                                const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  CommonCheckType(primitive, input_args);
  return kInt32;
}
}  // namespace ops
}  // namespace mindspore