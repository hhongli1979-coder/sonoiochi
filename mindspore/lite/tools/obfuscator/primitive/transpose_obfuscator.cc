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

#include "transpose_obfuscator.h"

namespace mindspore {
namespace lite {
int TransposeObfuscator::TransformFromGenOP(mindspore::schema::PrimitiveT &primitive) {
  auto genOpParam = (schema::GenOPT *)primitive.value.value;
  auto transParam = std::make_unique<schema::TransposeT>();
  if (transParam == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_ERROR;
  }

  primitive.value.type = schema::PrimitiveType_Transpose;
  primitive.value.value = transParam.release();
  delete genOpParam;
  return RET_OK;
}

int TransposeObfuscator::TransformToGenOP(std::unique_ptr<mindspore::schema::PrimitiveT> &primitive) {
  auto transParam = (schema::TransposeT *)primitive->value.value;
  auto genOpParam = std::make_unique<schema::GenOPT>();
  if (genOpParam == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_ERROR;
  }

  primitive->value.type = schema::PrimitiveType_GenOP;
  primitive->value.value = genOpParam.release();
  delete transParam;
  return RET_OK;
}

}  // namespace lite
}  // namespace mindspore
