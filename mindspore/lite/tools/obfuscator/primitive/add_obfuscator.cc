/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "primitive/add_obfuscator.h"

namespace mindspore {
namespace lite {
int AddObfuscator::TransformFromGenOP(mindspore::schema::PrimitiveT &primitive) {
  auto genOpParam = (schema::GenOPT *)primitive.value.value;
  auto addParam = std::make_unique<schema::AddFusionT>();
  if (addParam == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_ERROR;
  }
  addParam->activation_type = genOpParam->activation_type;

  primitive.value.type = schema::PrimitiveType_AddFusion;
  primitive.value.value = addParam.release();
  delete genOpParam;
  return RET_OK;
}

int AddObfuscator::TransformToGenOP(std::unique_ptr<mindspore::schema::PrimitiveT> &primitive) {
  auto addParam = (schema::AddFusionT *)primitive->value.value;
  // auto genOpParam = std::make_unique<schema::GenOPT>();
  auto genOpParam = new schema::GenOPT();
  if (genOpParam == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_ERROR;
  }
  genOpParam->activation_type = addParam->activation_type;

  primitive->value.type = schema::PrimitiveType_GenOP;
  // primitive->value.value = genOpParam.release();
  primitive->value.value = genOpParam;
  delete addParam;
  return RET_OK;
}

}  // namespace lite
}  // namespace mindspore
