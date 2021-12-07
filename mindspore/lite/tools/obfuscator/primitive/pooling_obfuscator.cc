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

#include "pooling_obfuscator.h"

namespace mindspore {
namespace lite {
int PoolingObfuscator::TransformFromGenOP(mindspore::schema::PrimitiveT &primitive) {
  auto genOpParam = (schema::GenOPT *)primitive.value.value;
  auto poolingParam = std::make_unique<schema::MaxPoolFusionT>();
  if (poolingParam == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_ERROR;
  }
  poolingParam->round_mode = genOpParam->round_mode;
  poolingParam->format = genOpParam->format;
  poolingParam->global = genOpParam->global;
  poolingParam->pad_mode = genOpParam->pad_mode;
  poolingParam->activation_type = genOpParam->activation_type;
  for (size_t i = 0; i < genOpParam->kernel_size.size(); i++) poolingParam->kernel_size.push_back(genOpParam->kernel_size[i]);
  for (size_t i = 0; i < genOpParam->stride.size(); i++) poolingParam->strides.push_back(genOpParam->stride[i]);
  for (size_t i = 0; i < genOpParam->pad.size(); i++) poolingParam->pad.push_back(genOpParam->pad[i]);

  primitive.value.type = schema::PrimitiveType_MaxPoolFusion;
  primitive.value.value = poolingParam.release();
  delete genOpParam;
  return RET_OK;
}

int PoolingObfuscator::TransformToGenOP(std::unique_ptr<mindspore::schema::PrimitiveT> &primitive) {
  auto poolingParam = (schema::MaxPoolFusionT *)primitive->value.value;
  auto genOpParam = std::make_unique<schema::GenOPT>();
  if (genOpParam == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_ERROR;
  }
  genOpParam->round_mode = poolingParam->round_mode;
  genOpParam->format = poolingParam->format;
  genOpParam->global = poolingParam->global;
  genOpParam->pad_mode = poolingParam->pad_mode;
  genOpParam->activation_type = poolingParam->activation_type;
  for (size_t i = 0; i < poolingParam->kernel_size.size(); i++) genOpParam->kernel_size.push_back(poolingParam->kernel_size[i]);
  for (size_t i = 0; i < poolingParam->strides.size(); i++) genOpParam->stride.push_back(poolingParam->strides[i]);
  for (size_t i = 0; i < poolingParam->pad.size(); i++) genOpParam->pad.push_back(poolingParam->pad[i]);

  primitive->value.type = schema::PrimitiveType_GenOP;
  primitive->value.value = genOpParam.release();

  delete poolingParam;
  return RET_OK;
}

}  // namespace lite
}  // namespace mindspore
