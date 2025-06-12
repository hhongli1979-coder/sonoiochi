/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "ms_extension/graph/graph_extension.h"
#include "mindspore/ccsrc/frontend/operator/custom/runner_setter.h"

namespace ms {
namespace graph {
void GraphRunner::Run(const std::vector<Tensor> &inputs, const std::vector<Tensor> &outputs) {
  _inputs_ = inputs;
  _outputs_ = outputs;
  RunnerSetter::GetInstance().SetRunner(shared_from_this());
}

void GraphRunner::SetKernelTensorInputs(const std::vector<KernelTensor *> &inputs) {
  for (size_t i = 0; i < _inputs_.size(); i++) {
    _inputs_[i].SetKernelTensor(inputs[i]);
  }
}
void GraphRunner::SetKernelTensorOutputs(const std::vector<KernelTensor *> &outputs) {
  for (size_t i = 0; i < _outputs_.size(); i++) {
    _outputs_[i].SetKernelTensor(outputs[i]);
  }
}
void GraphRunner::SetKernelTensorWorkspace(const std::vector<KernelTensor *> &ws) {}
}  // namespace graph
}  // namespace ms