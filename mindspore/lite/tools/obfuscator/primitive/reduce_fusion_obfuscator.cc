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

#include "reduce_fusion_obfuscator.h"

namespace mindspore {
namespace lite {
int ReduceFusionObfuscator::TransformFromGenOP(mindspore::schema::PrimitiveT &primitive) {
  auto genOpParam = (schema::GenOPT *)primitive.value.value;
  auto reduceFusionParam = std::make_unique<schema::ReduceFusionT>();
  if (reduceFusionParam == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_ERROR;
  }
  reduceFusionParam->keep_dims = genOpParam->keep_dims;
  reduceFusionParam->mode = genOpParam->reduce_mode;
  reduceFusionParam->reduce_to_end = genOpParam->reduce_to_end;
  reduceFusionParam->coeff = genOpParam->coeff;
  primitive.value.type = schema::PrimitiveType_ReduceFusion;
  primitive.value.value = reduceFusionParam.release();
  delete genOpParam;
  return RET_OK;
}

int ReduceFusionObfuscator::TransformToGenOP(std::unique_ptr<mindspore::schema::PrimitiveT> &primitive) {
  auto reduceFusionParam = (schema::ReduceFusionT *)primitive->value.value;
  auto genOpParam = std::make_unique<schema::GenOPT>();
  if (genOpParam == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_ERROR;
  }
  genOpParam->keep_dims = reduceFusionParam->keep_dims;
  genOpParam->reduce_mode = reduceFusionParam->mode;
  genOpParam->reduce_to_end = reduceFusionParam->reduce_to_end;
  genOpParam->coeff = reduceFusionParam->coeff;
  primitive->value.type = schema::PrimitiveType_GenOP;
  primitive->value.value = genOpParam.release();
  delete reduceFusionParam;
  return RET_OK;
}

}  // namespace lite
}  // namespace mindspore
