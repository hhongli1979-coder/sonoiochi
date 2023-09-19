/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "src/extendrt/delegate/ascend_ge/kernels/ascend_ge_subgraph_kernel.h"
#include <string>
#include <utility>
#include <vector>
#include <memory>
#include "src/extendrt/delegate/ascend_ge/ops/ascend_ge_subgraph.h"
#include "src/extendrt/delegate/graph_executor/litert/func_graph_reuse_manager.h"
#include "src/extendrt/utils/tensor_default_impl.h"
#include "src/extendrt/utils/tensor_utils.h"
#include "src/extendrt/utils/func_graph_utils.h"
#include "include/api/data_type.h"

namespace mindspore {
namespace kernel {
namespace {
std::mutex kernel_graph_mutex;
std::mutex g_build_graph_mutex;
}  // namespace

int AscendGESubgraphKernel::InitGeGraphExecutor() {
  if (context_ == nullptr) {
    MS_LOG(ERROR) << "context cannot be nullptr";
    return lite::RET_NULL_PTR;
  }
  graph_executor_ = std::make_shared<mindspore::GeGraphExecutor>(context_, config_infos_);
  if (graph_executor_ == nullptr) {
    MS_LOG(ERROR) << "Failed to create GeGraphExecutor";
    return lite::RET_NULL_PTR;
  }
  if (!graph_executor_->Init()) {
    MS_LOG(ERROR) << "Failed to init ge graph executor";
    return lite::RET_ERROR;
  }
  return lite::RET_OK;
}

Status AscendGESubgraphKernel::InitGraphInputsOutputs(const FuncGraphPtr &graph, DelegateGraphInfo *graph_info_ptr) {
  auto &info = *graph_info_ptr;
  std::vector<tensor::TensorPtr> graph_inputs, graph_outputs;
  {
    std::unique_lock<std::mutex> l(kernel_graph_mutex);
    FuncGraphReuseManager::GetInstance()->GetInOut(config_infos_, &graph_inputs, &graph_outputs, &info.input_names,
                                                   &info.output_names);
    if (graph_inputs.empty() || graph_outputs.empty() || info.input_names.empty() || info.output_names.empty()) {
      FuncGraphUtils::GetFuncGraphInputsInfo(graph, &graph_inputs, &info.input_names);
      FuncGraphUtils::GetFuncGraphOutputsInfo(graph, &graph_outputs, &info.output_names);
      FuncGraphReuseManager::GetInstance()->StoreInOut(config_infos_, graph_inputs, graph_outputs, info.input_names,
                                                       info.output_names);
    } else {
      MS_LOG(INFO) << "the input and output are the same as the last time. We do not need to construct, and we can "
                      "directly use the cached input and output info.";
    }
  }
  if (graph_inputs.size() != info.input_names.size()) {
    MS_LOG(ERROR) << "Graph input size " << graph_inputs.size() << " != input names size " << info.input_names.size();
    return kCoreFailed;
  }
  if (graph_outputs.size() != info.output_names.size()) {
    MS_LOG(ERROR) << "Graph output size " << graph_outputs.size() << " != output names size "
                  << info.output_names.size();
    return kCoreFailed;
  }
  info.inputs.clear();
  for (size_t i = 0; i < info.input_names.size(); i++) {
    auto &input = graph_inputs[i];
    auto data_type = static_cast<mindspore::DataType>(input->data_type());
    auto impl = std::make_shared<TensorDefaultImpl>(info.input_names[i], data_type, input->shape_c());
    info.inputs.push_back(impl);
  }
  info.outputs.clear();
  for (size_t i = 0; i < info.output_names.size(); i++) {
    auto &output = graph_outputs[i];
    auto data_type = static_cast<mindspore::DataType>(output->data_type());
    auto impl = std::make_shared<TensorDefaultImpl>(info.output_names[i], data_type, output->shape_c());
    info.outputs.push_back(impl);
  }
  return kSuccess;
}

Status AscendGESubgraphKernel::UpdateGraphInputsOutputs(uint32_t graph_id, DelegateGraphInfo *graph_info_ptr) {
  auto &info = *graph_info_ptr;
  auto new_inputs = graph_executor_->GetInputInfos(graph_id);
  auto generate_tensor_names = [](size_t size, const std::string &prefix) {
    std::vector<std::string> names;
    for (size_t i = 0; i < size; i++) {
      names.push_back(prefix + std::to_string(i));
    }
    return names;
  };
  if (!new_inputs.empty()) {
    info.input_names =
      !info.input_names.empty() ? info.input_names : generate_tensor_names(new_inputs.size(), "input_");
    if (new_inputs.size() != info.input_names.size()) {
      MS_LOG(ERROR) << "Input count " << new_inputs.size() << " get from executor != input names count "
                    << info.input_names.size();
      return kCoreFailed;
    }
    info.inputs.clear();
    for (size_t i = 0; i < new_inputs.size(); i++) {
      auto &input = new_inputs[i];
      auto data_type = static_cast<mindspore::DataType>(input.data_type());
      auto impl = std::make_shared<TensorDefaultImpl>(info.input_names[i], data_type, input.shape_c());
      info.inputs.push_back(impl);
    }
  }
  auto new_outputs = graph_executor_->GetOutputInfos(graph_id);
  if (!new_outputs.empty()) {
    info.output_names =
      !info.output_names.empty() ? info.output_names : generate_tensor_names(new_outputs.size(), "output_");
    if (new_outputs.size() != info.output_names.size()) {
      MS_LOG(ERROR) << "Output count " << new_outputs.size() << " get from executor != output names count "
                    << info.output_names.size();
      return kCoreFailed;
    }
    info.outputs.clear();
    for (size_t i = 0; i < new_outputs.size(); i++) {
      auto &output = new_outputs[i];
      auto data_type = static_cast<mindspore::DataType>(output.data_type());
      auto impl = std::make_shared<TensorDefaultImpl>(info.output_names[i], data_type, output.shape_c());
      info.outputs.push_back(impl);
    }
  }
  return kSuccess;
}

int AscendGESubgraphKernel::Prepare() {
  auto subgraph_prim = reinterpret_cast<ops::AscendGESubgraph *>(primitive_.base_operator.get());
  if (subgraph_prim == nullptr) {
    MS_LOG(ERROR) << "base_operator is nullptr.";
    return lite::RET_NULL_PTR;
  }
  subgraph_ = subgraph_prim->get_subgraph();
  if (subgraph_ == nullptr) {
    MS_LOG(ERROR) << "subgraph is nullptr.";
    return lite::RET_NULL_PTR;
  }
  auto ret = InitGeGraphExecutor();
  if (ret != lite::RET_OK) {
    MS_LOG(ERROR) << "init ge graph executor failed: " << ret;
    return ret;
  }

  auto status = InitGraphInputsOutputs(subgraph_, &graph_info_);
  if (!status.IsOk()) {
    MS_LOG(ERROR) << "Failed to get inputs and outputs info from graph: " << status;
    return lite::RET_ERROR;
  }
  if (!graph_executor_->CompileGraph(subgraph_, {}, &graph_id_)) {
    MS_LOG(ERROR) << "graph_executor compile graph failed";
    return lite::RET_ERROR;
  }
  status = UpdateGraphInputsOutputs(graph_id_, &graph_info_);
  if (!status.IsOk()) {
    MS_LOG(ERROR) << "Failed to update inputs and outputs info from graph executor";
    return lite::RET_ERROR;
  }
  // todo update graph input output tensor?
  return lite::RET_OK;
}

int AscendGESubgraphKernel::Execute() {
  MS_LOG(INFO) << "GraphSinkSession::RunGraph";
  auto inputs = TensorUtils::LiteTensorsToTensors(in_tensors_);
  std::vector<tensor::Tensor> outputs;
  if (!graph_executor_->RunGraph(graph_id_, inputs, &outputs, {})) {
    MS_LOG(ERROR) << "GraphSinkSession::RunGraph run graph failed";
    return kCoreFailed;
  }
  auto ret = TensorUtils::SyncTensorsToLiteTensors(outputs, &out_tensors_);
  if (ret != lite::RET_OK) {
    MS_LOG(ERROR) << "SyncTensorsToLiteTensors failed: " << ret;
    return kLiteError;
  }
  return kSuccess;
}
}  // namespace kernel
}  // namespace mindspore
