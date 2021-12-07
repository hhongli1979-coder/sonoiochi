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

#include "matmul_obfuscator.h"

namespace mindspore {
namespace lite {
int MatMulObfuscator::TransformFromGenOP(mindspore::schema::PrimitiveT &primitive) {
  auto genOpParam = (schema::GenOPT *)primitive.value.value;
  auto matmulParam = std::make_unique<schema::MatMulT>();
  if (matmulParam == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_ERROR;
  }
  matmulParam->transpose_a = genOpParam->transpose_a;
  matmulParam->transpose_b = genOpParam->transpose_b;

  primitive.value.type = schema::PrimitiveType_MatMul;
  primitive.value.value = matmulParam.release();
  delete genOpParam;
  return RET_OK;
}

int MatMulObfuscator::TransformToGenOP(std::unique_ptr<mindspore::schema::PrimitiveT> &primitive) {
  auto matmulParam = (schema::MatMulT *)primitive->value.value;
  auto genOpParam = std::make_unique<schema::GenOPT>();
  if (genOpParam == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_ERROR;
  }
  genOpParam->transpose_b = matmulParam->transpose_b;
  genOpParam->transpose_a = matmulParam->transpose_a;

  primitive->value.type = schema::PrimitiveType_GenOP;
  primitive->value.value = genOpParam.release();
  delete matmulParam;
  return RET_OK;
}

}  // namespace lite
}  // namespace mindspore
