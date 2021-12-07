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

#include "primitive/fullconnection_obfuscator.h"

namespace mindspore {
namespace lite {
int FullConnectionObfuscator::TransformFromGenOP(mindspore::schema::PrimitiveT &primitive) {
  auto genOpParam = (schema::GenOPT *)primitive.value.value;
  auto param = std::make_unique<schema::FullConnectionT>();
  if (param == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_ERROR;
  }
  param->activation_type = genOpParam->activation_type;
  param->axis = genOpParam->axis;
  param->use_axis = genOpParam->use_axis;
  param->has_bias = genOpParam->has_bias;

  primitive.value.type = schema::PrimitiveType_FullConnection;
  primitive.value.value = param.release();
  delete genOpParam;
  return RET_OK;
}

int FullConnectionObfuscator::TransformToGenOP(std::unique_ptr<mindspore::schema::PrimitiveT> &primitive) {
  auto genOpParam = std::make_unique<schema::GenOPT>();
  auto param = (schema::FullConnectionT *)primitive->value.value;
  if (genOpParam == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_ERROR;
  }

  genOpParam->activation_type = param->activation_type;
  genOpParam->axis = param->axis;
  genOpParam->use_axis = param->use_axis;
  genOpParam->has_bias = param->has_bias;

  primitive->value.type = schema::PrimitiveType_GenOP;
  primitive->value.value = genOpParam.release();
  delete param;
  return RET_OK;
}

}  // namespace lite
}  // namespace mindspore
