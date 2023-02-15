/**
 * Copyright 2019-2023 Huawei Technologies Co., Ltd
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
#include "src/common/ops/populate/populate_register.h"
#include "nnacl/grid_sample_3d_parameter.h"
using mindspore::schema::PrimitiveType_GridSampler3D;

namespace mindspore {
namespace lite {
OpParameter *PopulateGridSampler3DParameter(const void *prim) {
  auto primitive = static_cast<const schema::Primitive *>(prim);
  MS_CHECK_TRUE_RET(primitive != nullptr, nullptr);
  auto value = primitive->value_as_GridSampler3D();
  if (value == nullptr) {
    MS_LOG(ERROR) << "value is nullptr";
    return nullptr;
  }

  auto interpolation_mode = value->interpolation_mode();
  if (interpolation_mode == nullptr) {
    MS_LOG(ERROR) << "attr interpolation_mode must not be a nullptr.";
    return nullptr;
  }
  if (interpolation_mode->size() >= DEFAULT_GROUP_NAME_LEN) {
    MS_LOG(ERROR) << "attr interpolation_mode size error: ." << interpolation_mode->size() << " is larger than 100.";
    return nullptr;
  }

  auto padding_mode = value->padding_mode();
  if (padding_mode == nullptr) {
    MS_LOG(ERROR) << "attr padding_mode must not be a nullptr.";
    return nullptr;
  }
  if (padding_mode->size() >= DEFAULT_GROUP_NAME_LEN) {
    MS_LOG(ERROR) << "attr padding_mode size error: ." << padding_mode->size() << " is larger than 100.";
    return nullptr;
  }

  auto *param = reinterpret_cast<GridSample3DParameter *>(malloc(sizeof(GridSample3DParameter)));
  if (param == nullptr) {
    MS_LOG(ERROR) << "malloc GridSample3D Parameter failed.";
    return nullptr;
  }
  memset(param, 0, sizeof(GridSample3DParameter));
  (void)memcpy(param->interpolation_mode_, value->interpolation_mode()->c_str(), value->interpolation_mode()->size());
  (void)memcpy(param->padding_mode_, value->padding_mode()->c_str(), value->padding_mode()->size());
  param->op_parameter_.type_ = primitive->value_type();
  param->align_corners_ = static_cast<bool>(value->align_corners());
  return reinterpret_cast<OpParameter *>(param);
}

REG_POPULATE(PrimitiveType_GridSampler3D, PopulateGridSampler3DParameter, SCHEMA_CUR);
}  // namespace lite
}  // namespace mindspore
