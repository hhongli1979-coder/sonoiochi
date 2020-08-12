/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include <algorithm>
#include "utils/log_adapter.h"
#include "include/context.h"
#include "include/train_session.h"
#include "src/common/utils.h"
#include "mindspore/lite/src/ops/ops.h"
#include "mindspore/lite/src/ir/tensor.h"
#include "src/train/train_model_impl.h"
#include "src/train/train_populate_parameter.h"

namespace mindspore::session {

TrainSession::TrainSession() { kernel::PopulateTrainParameters(); }

int TrainSession::RunGraph(const session::KernelCallBack &before, const session::KernelCallBack &after) {
  auto ms_output_tensors = GetOutputs();
  this->outputs_.clear();
  for (auto ms_tensors : ms_output_tensors)
    for (auto ms_tensor : ms_tensors.second)
    this->outputs_.push_back((dynamic_cast<lite::tensor::LiteTensor*>(ms_tensor))->tensor());
  return LiteSession::RunGraph(before, after);
}

void TrainSession::train() {
  for (auto *kernel : kernels_) {
    MS_ASSERT(nullptr != kernel);
    kernel->train();
  }
  train_mode_ = true;
}

void TrainSession::eval() {
  for (auto *kernel : kernels_) {
    MS_ASSERT(nullptr != kernel);
    kernel->eval();
  }
  train_mode_ = false;
}


}  // namespace mindspore::session
