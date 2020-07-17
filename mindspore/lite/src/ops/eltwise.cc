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

#include "src/ops/ops.h"
#include "include/errorcode.h"
#include "utils/log_adapter.h"
#include "src/ir/tensor.h"

namespace mindspore::lite {
int Eltwise::InferShape(std::vector<tensor::Tensor *> inputs_, std::vector<tensor::Tensor *> outputs_) const {
  if (2 != inputs_.size() && 3 != inputs_.size()) {
    MS_LOG(ERROR) << "Add should has two or three inputs";
    return RET_ERROR;
  }
  if (1 != outputs_.size()) {
    MS_LOG(ERROR) << "Add should has one outputs";
    return RET_ERROR;
  }
  auto *input_tensor0 = inputs_.front();
  auto *input_tensor1 = inputs_.at(1);
  auto *out_tensor = outputs_.front();
  MS_ASSERT(input_tensor != nullptr);
  MS_ASSERT(out_tensor != nullptr);

  if (input_tensor0->shape() != input_tensor1->shape()) {
    MS_LOG(ERROR) << "Eltwise require inputs have same shape";
    return RET_ERROR;
  }
  if (input_tensor0->data_type() != input_tensor1->data_type()) {
    MS_LOG(ERROR) << "Eltwise require inputs have same data_type";
    return RET_ERROR;
  }
  if (input_tensor0->GetFormat() != input_tensor1->GetFormat()) {
    MS_LOG(ERROR) << "Eltwise require inputs have same format";
    return RET_ERROR;
  }

  out_tensor->set_shape(input_tensor0->shape());
  out_tensor->set_data_type(input_tensor0->data_type());
  out_tensor->SetFormat(input_tensor0->GetFormat());
  return RET_OK;
}
}  // namespace mindspore::lite
