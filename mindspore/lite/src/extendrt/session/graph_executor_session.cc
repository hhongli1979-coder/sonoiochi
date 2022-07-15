/**
 * Copyright 2019-2021 Huawei Technologies Co., Ltd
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

#include "extendrt/session/graph_executor_session.h"

namespace mindspore {
Status GraphExecutorSession::Init(const std::shared_ptr<Context> context) {
  MS_LOG(INFO) << "GraphExecutorSession::Init";
  kernel_graph_utils_ = std::make_shared<mindspore::KernelGraphUtils>();
  return kSuccess;
}
Status GraphExecutorSession::CompileGraph(FuncGraphPtr graph) {
  MS_LOG(INFO) << "GraphExecutorSession::CompileGraph";
  std::vector<KernelGraphPtr> all_out_graph;
  kernel_graph_ = kernel_graph_utils_->ConstructKernelGraph(graph, &all_out_graph, mindspore::device::DeviceType::kCPU);
  MS_EXCEPTION_IF_NULL(kernel_graph_);
  std::map<string, string> options;
  if (graph_executor_->CompileGraph(kernel_graph_, options)) {
    return kSuccess;
  }
  return kCoreFailed;
}

Status GraphExecutorSession::RunGraph() { return kSuccess; }
Status GraphExecutorSession::RunGraph(const std::vector<tensor::TensorPtr> &inputs,
                                      std::vector<tensor::TensorPtr> *outputs) {
  return kSuccess;
}
Status GraphExecutorSession::Resize(const std::vector<tensor::TensorPtr> &inputs,
                                    const std::vector<std::vector<int64_t>> &dims) {
  return kSuccess;
}
std::vector<tensor::TensorPtr> GraphExecutorSession::GetOutputs() { return std::vector<tensor::TensorPtr>(); }
std::vector<tensor::TensorPtr> GraphExecutorSession::GetInputs() { return std::vector<tensor::TensorPtr>(); }
std::vector<std::string> GraphExecutorSession::GetOutputNames() { return std::vector<std::string>(); }
std::vector<std::string> GraphExecutorSession::GetInputNames() { return std::vector<std::string>(); }
tensor::TensorPtr GraphExecutorSession::GetOutputByTensorName(const std::string &tensorName) { return nullptr; }
tensor::TensorPtr GraphExecutorSession::GetInputByTensorName(const std::string &name) { return nullptr; }
}  // namespace mindspore
