/**
 * Copyright 2019-2020 Huawei Technologies Co., Ltd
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

#include "nnacl/fp32_grad/layernormgrad_parameter.h"
#include "src/ops/layer_norm_grad.h"
#include "src/ops/primitive_c.h"
#include "src/ops/populate/populate_register.h"

namespace mindspore {
namespace lite {
OpParameter *PopulateLayerNormGradParameter(const mindspore::lite::PrimitiveC *primitive) {
  auto layer_norm_grad_parameter = reinterpret_cast<LayerNormGradParameter *>(malloc(sizeof(LayerNormGradParameter)));
  if (layer_norm_grad_parameter == nullptr) {
    MS_LOG(ERROR) << "malloc LayerNormParameter failed.";
    return nullptr;
  }
  memset(layer_norm_grad_parameter, 0, sizeof(LayerNormGradParameter));
  layer_norm_grad_parameter->op_parameter_.type_ = primitive->Type();
  auto param = reinterpret_cast<mindspore::lite::LayerNormGrad *>(const_cast<mindspore::lite::PrimitiveC *>(primitive));
  layer_norm_grad_parameter->begin_norm_axis_ = param->GetBeginNormAxis();
  layer_norm_grad_parameter->begin_params_axis_ = param->GetBeginParameterAxis();
  return reinterpret_cast<OpParameter *>(layer_norm_grad_parameter);
}

Registry LayerNormParameterGradRegistry(schema::PrimitiveType_LayerNormGrad, PopulateLayerNormGradParameter);
}  // namespace lite
}  // namespace mindspore
