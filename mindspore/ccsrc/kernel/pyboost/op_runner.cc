/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "kernel/pyboost/op_runner.h"
#include "kernel/pyboost/pyboost_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
void OpRunner::CreateOutputTensorByInfer() {
  output_abs_ = PyBoostUtils::InferByOpDef(primitive_, input_abs_);
  MS_EXCEPTION_IF_NULL(output_abs_);
  MS_LOG(DEBUG) << "PyBoost infer output " << output_abs_->ToString();
  PyBoostUtils::CreateOutputTensor(output_abs_, &outputs_);
  abstract_cache_.Push(output_abs_);
}

void OpRunner::CreateOutputTensorByInfer(const std::shared_ptr<OpRunner> &op) {
  op->output_abs_ = PyBoostUtils::InferByOpDef(op->primitive(), op->input_abs_);
  PyBoostUtils::CreateOutputTensor(op->output_abs_, &op->outputs_);
  abstract_cache_.Push(op->output_abs_);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
