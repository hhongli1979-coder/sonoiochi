/**
 * Copyright 2019-2021 Huawei Technologies Co., Ltd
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
#include "src/ops/populate/populate_register.h"
#include "nnacl/custom_parameter.h"

namespace mindspore {
namespace lite {
namespace {
OpParameter *PopulateCustomParameter(const void *prim) {
  auto *custom_param = reinterpret_cast<CustomParameter *>(malloc(sizeof(CustomParameter)));
  if (custom_param == nullptr) {
    MS_LOG(ERROR) << "malloc CustomParameter failed.";
    return nullptr;
  }
  memset(custom_param, 0, sizeof(CustomParameter));
  auto *primitive = static_cast<const schema::Primitive *>(prim);
  custom_param->op_parameter_.type_ = primitive->value_type();

  auto op = primitive->value_as_Custom();
  if (op->attr()->size() < 1) {
    MS_LOG(ERROR) << "There are at least 1 attribute of Custom";
    return nullptr;
  }
  bool has_outputs_shape = false;
  for (size_t i = 0; i < op->attr()->size(); i++) {
    if (op->attr()->Get(i)->name()->str() == "outputs_shape") {
      auto output_info = op->attr()->Get(i)->data();
      custom_param->output_info_size_ = static_cast<int>(output_info->size());
      for (int j = 0; j < custom_param->output_info_size_; j++) {
        custom_param->output_info_[j] = static_cast<char>(output_info->Get(i));
      }
      has_outputs_shape = true;
      break;
    }
  }
  if (!has_outputs_shape) {
    MS_LOG(ERROR) << "Custom op should have outputs shape.";
    return nullptr;
  }
  return reinterpret_cast<OpParameter *>(custom_param);
}
}  // namespace

Registry g_CustomParameterRegistry(schema::PrimitiveType_Custom, PopulateCustomParameter, SCHEMA_CUR);
}  // namespace lite
}  // namespace mindspore
