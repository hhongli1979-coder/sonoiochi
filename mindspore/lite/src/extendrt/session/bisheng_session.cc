/**
 * Copyright 2019-2023 Huawei Technologies Co., Ltd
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

#include "extendrt/session/bisheng_session.h"
#include <vector>
#include <string>
#include <mutex>
#include <memory>
#include "extendrt/utils/tensor_utils.h"
#include "src/extendrt/utils/kernel_build_utils.h"
#include "extendrt/delegate/factory.h"
#include "extendrt/session/factory.h"
#include "extendrt/utils/tensor_default_impl.h"
#include "src/extendrt/delegate/graph_executor/litert/func_graph_reuse_manager.h"
#include "src/extendrt/delegate/plugin/ascend_ge_executor_plugin.h"
#include "extendrt/utils/func_graph_utils.h"
#include "extendrt/delegate/bisheng/delegate.h"

namespace mindspore {
namespace {
constexpr auto kAscendProviderBisheng = "bisheng";
constexpr auto kDataFlowGraphType = "data_flow";
constexpr auto kIsAdapted = "is_adapted";
std::mutex kernel_graph_mutex;
std::mutex g_build_graph_mutex;
}  // namespace
BishengSession::~BishengSession() {
}

Status BishengSession::Init(const std::shared_ptr<Context> &context, const ConfigInfos &config_info) {
  MS_LOG(INFO) << "BishengSession::Init";
  if (graph_executor_ == nullptr) {
    MS_LOG(ERROR) << "BishengSession::Init failed, graph executor is nullptr.";
    return kLiteUninitializedObj;
  }
  auto device_list = context->MutableDeviceInfo();
  for (const auto &device_info : device_list) {
    if (device_info == nullptr) {
      MS_LOG(ERROR) << "BishengSession::Init failed, device info is nullptr.";
      return kLiteUninitializedObj;
    }
    if (device_info->GetDeviceType() == DeviceType::kAscend && device_info->GetProvider() == kAscendProviderGe) {
      MS_LOG(INFO) << "BishengSession::Init ascend helper";
      is_use_ascend_ge_ = true;
      GeDeviceContextInit(context, config_info);
      break;
    }
  }
  context_ = context;
  return kSuccess;
}

Status BishengSession::CompileGraph(FuncGraphPtr graph, const void *data, size_t size, uint32_t *graph_id) {
  MS_LOG(INFO) << "BishengSession::CompileGraph";

  if (delegate_ == nullptr) {
    MS_LOG(ERROT) << "delegate ptr is nullptr";
    return kLiteNullptr;
  }
  // call delegate replace nodes make the delegate replace the graph nodes
  delegate_->ReplaceNodes(graph);

  // for all the nodes in the graph, call the delegate isDelegateNode and CreateKernel interface to create kernels
  auto nodes = TopoSort(graph);

  // save graph inputs and outputs tensors

  for (auto node : nodes) {
    if (!node->isa<CNode>()) {
      // not CNode, skip
      continue;
    }

    if (delegate_->IsDelegateNode(node)) {
      auto kernel = delegate_->CreateKernel(node);
      if (kernel == nullptr) {
        MS_LOG(ERROR) << "delegate create kernel failed";
        return kLiteError;
      }
      auto kernel_exec = std::make_shared<infer::abstract::Kernel>(kernel);
      kernels_.emplace_back(kernel_exec);
    }
  }

  // call kernel prepare
  for (auto kernel : kernels_) {
    auto ret = kernels_->Prepare();
    if (ret != kSuccess) {
      MS_LOG(ERROR) << "kernel prepare failed with " << ret;
      return ret;
    }
  }

  return kSuccess;
}

Status BishengSession::RunGraph(uint32_t graph_id, const std::vector<tensor::Tensor> &inputs,
                                  std::vector<tensor::Tensor> *outputs, const MSKernelCallBack &before,
                                  const MSKernelCallBack &after) {
  MS_LOG(INFO) << "BishengSession::RunGraph";

  // get inputs and outputs tensors, set the data ptr for inputs


  // call kernel execute interface one by one
  for (auto kernel : kernels_) {
    auto ret = kernel->Execute();
    if (ret != kSuccess) {
      MS_LOG(ERROR) << "kernel execute failed with " << ret;
      return ret;
    }
  }

  // copy the data from outputs to user outputs tensors

  return kSuccess;
}

Status BishengSession::RunGraph(uint32_t graph_id, const std::vector<tensor::Tensor> &inputs,
                                  std::vector<tensor::Tensor> *outputs) {
  return RunGraph(graph_id, inputs, outputs, nullptr, nullptr);
}

Status BishengSession::Resize(uint32_t graph_id, const std::vector<tensor::Tensor> &inputs,
                                const std::vector<std::vector<int64_t>> &new_shapes) {
  MS_LOG(INFO) << "BishengSession::Resize";
  return kSuccess;
}
std::vector<MutableTensorImplPtr> BishengSession::GetOutputs(uint32_t graph_id) {
  auto info_it = graph_infos_.find(graph_id);
  if (info_it == graph_infos_.end()) {
    MS_LOG(ERROR) << "Failed to find graph id " << graph_id;
    return {};
  }
  auto &info = info_it->second;
  return info.outputs;
}
std::vector<MutableTensorImplPtr> BishengSession::GetInputs(uint32_t graph_id) {
  auto info_it = graph_infos_.find(graph_id);
  if (info_it == graph_infos_.end()) {
    MS_LOG(ERROR) << "Failed to find graph id " << graph_id;
    return {};
  }
  auto &info = info_it->second;
  return info.inputs;
}
std::vector<std::string> BishengSession::GetOutputNames(uint32_t graph_id) {
  auto info_it = graph_infos_.find(graph_id);
  if (info_it == graph_infos_.end()) {
    MS_LOG(ERROR) << "Failed to find graph id " << graph_id;
    return {};
  }
  auto &info = info_it->second;
  return info.output_names;
}
std::vector<std::string> BishengSession::GetInputNames(uint32_t graph_id) {
  auto info_it = graph_infos_.find(graph_id);
  if (info_it == graph_infos_.end()) {
    MS_LOG(ERROR) << "Failed to find graph id " << graph_id;
    return {};
  }
  auto &info = info_it->second;
  return info.input_names;
}
MutableTensorImplPtr BishengSession::GetOutputByTensorName(uint32_t graph_id, const std::string &tensorName) {
  auto info_it = graph_infos_.find(graph_id);
  if (info_it == graph_infos_.end()) {
    MS_LOG(ERROR) << "Failed to find graph id " << graph_id;
    return {};
  }
  auto &info = info_it->second;
  for (size_t i = 0; i < info.output_names.size(); i++) {
    if (info.output_names[i] == tensorName) {
      return info.outputs[i];
    }
  }
  return nullptr;
}
MutableTensorImplPtr BishengSession::GetInputByTensorName(uint32_t graph_id, const std::string &name) {
  auto info_it = graph_infos_.find(graph_id);
  if (info_it == graph_infos_.end()) {
    MS_LOG(ERROR) << "Failed to find graph id " << graph_id;
    return {};
  }
  auto &info = info_it->second;
  for (size_t i = 0; i < info.input_names.size(); i++) {
    if (info.input_names[i] == name) {
      return info.inputs[i];
    }
  }
  return nullptr;
}

static std::shared_ptr<InferSession> BishengSessionCreator(const std::shared_ptr<Context> &ctx,
                                                            const ConfigInfos &config_infos) {
  auto &device_contexts = ctx->MutableDeviceInfo();
  if (device_contexts.empty()) {
    return nullptr;
  }
  // auto device_type = device_contexts.at(0)->GetDeviceType();
  auto provider = device_contexts.at(0)->GetProvider();

  auto delegate = std::make_shared<mindspore::BishengDelegate>();
  if (delegate == nullptr) {
    return nullptr;
  }
  auto session = std::make_shared<BishengSession>(delegate);
  if (provider != kAscendProviderBisheng) {
    session->Init(ctx);
  }
  session->SetConfigInfo(config_infos);
  return session;
}
REG_SESSION(kBishengSession, BishengSessionCreator);
}  // namespace mindspore
