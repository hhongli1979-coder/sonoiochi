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

#include "src/ops/uniform_real.h"
#include "src/ops/primitive_c.h"
#include "src/ops/populate/populate_register.h"
#include "nnacl/uniform_real_parameter.h"

namespace mindspore {
namespace lite {
OpParameter *PopulateUniformRealParameter(const mindspore::lite::PrimitiveC *primitive) {
  UniformRealParameter *param = reinterpret_cast<UniformRealParameter *>(malloc(sizeof(UniformRealParameter)));
  if (param == nullptr) {
    MS_LOG(ERROR) << "malloc UniformRealParameter failed.";
    return nullptr;
  }
  memset(param, 0, sizeof(UniformRealParameter));
  param->op_parameter_.type_ = primitive->Type();
  auto param_src =
    reinterpret_cast<mindspore::lite::UniformReal *>(const_cast<mindspore::lite::PrimitiveC *>(primitive));
  param->seed = param_src->GetSeed();
  param->seed2 = param_src->GetSeed2();
  return reinterpret_cast<OpParameter *>(param);
}
Registry UniformRealParameterRegistry(schema::PrimitiveType_UniformReal, PopulateUniformRealParameter);

}  // namespace lite
}  // namespace mindspore
