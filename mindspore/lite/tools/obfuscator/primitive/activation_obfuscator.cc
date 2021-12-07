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

#include "primitive/activation_obfuscator.h"

namespace mindspore {
namespace lite {
int ActivationObfuscator::TransformFromGenOP(mindspore::schema::PrimitiveT &primitive) {
  auto genOpParam = (schema::GenOPT *)primitive.value.value;
  auto activationParam = std::make_unique<schema::ActivationT>();
  if (activationParam == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_ERROR;
  }
  activationParam->activation_type = genOpParam->activation_type;
  activationParam->alpha = genOpParam->alpha;
  activationParam->max_val = genOpParam->max_val;
  activationParam->min_val = genOpParam->min_val;

  primitive.value.type = schema::PrimitiveType_Activation;
  primitive.value.value = activationParam.release();
  delete genOpParam;
  return RET_OK;
}

int ActivationObfuscator::TransformToGenOP(std::unique_ptr<mindspore::schema::PrimitiveT> &primitive) {
  auto activationParam = (schema::ActivationT *)primitive->value.value;
  auto genOpParam = std::make_unique<schema::GenOPT>();
  if (genOpParam == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_ERROR;
  }
  genOpParam->activation_type = activationParam->activation_type;
  genOpParam->alpha = activationParam->alpha;
  genOpParam->max_val = activationParam->max_val;
  genOpParam->min_val = activationParam->min_val;

  primitive->value.type = schema::PrimitiveType_GenOP;
  primitive->value.value = genOpParam.release();
  delete activationParam;
  return RET_OK;
}

}  // namespace lite
}  // namespace mindspore
