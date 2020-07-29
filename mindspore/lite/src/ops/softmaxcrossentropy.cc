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

#include "src/ops/ops_ext.h"
#include "include/errorcode.h"
#include "utils/log_adapter.h"
#include "src/ir/tensor.h"

namespace mindspore::lite {
int SoftmaxCrossEntropy::InferShape(std::vector<tensor::Tensor *> inputs_, std::vector<tensor::Tensor *> outputs_) {
  if (inputs_.size() != kDoubleNum) {
    MS_LOG(ERROR) << "SoftmaxCrossEntropy should has two inputs";
    return RET_INPUT_TENSOR_ERROR;
  }
  if (outputs_.size() != kSingleNum) {
    MS_LOG(ERROR) << "SoftmaxCrossEntropy should has one outputs";
    return RET_INPUT_TENSOR_ERROR;
  }
  auto input1 = inputs_.front();
  MS_EXCEPTION_IF_NULL(input1);
  auto input2 = inputs_.at(1);
  MS_EXCEPTION_IF_NULL(input2);
  auto output = outputs_.front();
  MS_EXCEPTION_IF_NULL(output);
  if (kNumberTypeInt32 != input2->data_type()) {
    MS_LOG(ERROR) << "SoftmaxCrossEntropy inputs dataType is mismatch";
  }
  output->set_shape(input1->shape());
  output->set_data_type(input1->data_type());
  return RET_OK;
}
}  // namespace mindspore::lite
