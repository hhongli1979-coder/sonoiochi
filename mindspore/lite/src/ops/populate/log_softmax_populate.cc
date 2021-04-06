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

#include "src/ops/log_softmax.h"
#include "src/ops/primitive_c.h"
#include "src/ops/populate/populate_register.h"
#include "nnacl/softmax_parameter.h"

namespace mindspore {
namespace lite {

OpParameter *PopulateLogSoftmaxParameter(const mindspore::lite::PrimitiveC *primitive) {
  auto softmax_primitive =
    reinterpret_cast<mindspore::lite::LogSoftmax *>(const_cast<mindspore::lite::PrimitiveC *>(primitive));
  SoftmaxParameter *log_softmax_param = reinterpret_cast<SoftmaxParameter *>(malloc(sizeof(SoftmaxParameter)));
  if (log_softmax_param == nullptr) {
    MS_LOG(ERROR) << "malloc LogSoftmaxParameter failed.";
    return nullptr;
  }
  memset(log_softmax_param, 0, sizeof(SoftmaxParameter));
  log_softmax_param->op_parameter_.type_ = primitive->Type();
  log_softmax_param->axis_ = softmax_primitive->GetAxis();
  return reinterpret_cast<OpParameter *>(log_softmax_param);
}

Registry LogSoftmaxParameterRegistry(schema::PrimitiveType_LogSoftmax, PopulateLogSoftmaxParameter);

}  // namespace lite
}  // namespace mindspore
