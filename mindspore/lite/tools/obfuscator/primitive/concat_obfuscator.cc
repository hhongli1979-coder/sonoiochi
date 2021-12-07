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

#include "concat_obfuscator.h"

namespace mindspore {
namespace lite {
int ConcatObfuscator::TransformFromGenOP(mindspore::schema::PrimitiveT &primitive) {
  auto genOpParam = (schema::GenOPT *)primitive.value.value;
  auto concatParam = std::make_unique<schema::ConcatT>();
  if (concatParam == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_ERROR;
  }
  concatParam->axis = genOpParam->axis;

  primitive.value.type = schema::PrimitiveType_Concat;
  primitive.value.value = concatParam.release();
  delete genOpParam;
  return RET_OK;
}

int ConcatObfuscator::TransformToGenOP(std::unique_ptr<mindspore::schema::PrimitiveT> &primitive) {
  auto concatParam = (schema::ConcatT *)primitive->value.value;
  auto genOpParam = std::make_unique<schema::GenOPT>();
  if (genOpParam == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_ERROR;
  }
  genOpParam->axis = concatParam->axis;

  primitive->value.type = schema::PrimitiveType_GenOP;
  primitive->value.value = genOpParam.release();
  delete concatParam;
  return RET_OK;
}

}  // namespace lite
}  // namespace mindspore
