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
#include "cxx_api/graph/gpu/gpu_graph_impl.h"
#include <algorithm>
#include "include/api/context.h"
#include "cxx_api/factory.h"
#include "cxx_api/akg_kernel_register.h"
#include "utils/log_adapter.h"
#include "mindspore/core/base/base_ref_utils.h"
#include "backend/common/session/session_basic.h"
#include "backend/common/session/executor_manager.h"
#include "runtime/device/kernel_runtime_manager.h"
#include "plugin/device/gpu/hal/device/cuda_driver.h"

namespace mindspore {
API_GRAPH_REG(kGPUDevice, GPUGraphImpl);
namespace {
VectorRef GenerateInputsRef(const std::vector<tensor::TensorPtr> &inputs, const FuncGraphPtr &func_graph) {
  VectorRef results;
  std::size_t size = inputs.size();
  for (std::size_t i = 0; i < size; i++) {
    results.push_back(inputs[i]);
  }

  MS_EXCEPTION_IF_NULL(func_graph);
  std::vector<AnfNodePtr> graph_params = func_graph->parameters();
  std::size_t graph_params_size = graph_params.size();
  if (results.size() != graph_params_size) {
    // Maybe some default parameter
    for (std::size_t i = results.size(); i < graph_params_size; i++) {
      MS_EXCEPTION_IF_NULL(graph_params[i]);
      auto param_ptr = (graph_params[i])->cast_ptr<Parameter>();
      MS_EXCEPTION_IF_NULL(param_ptr);
      if (!param_ptr->has_default()) {
        MS_LOG(INTERNAL_EXCEPTION) << "Parameter[" << i << "] has no default param";
      }
      if (!param_ptr->default_param()->isa<Tensor>()) {
        MS_LOG(INTERNAL_EXCEPTION) << "Parameter[" << param_ptr->ToString()
                                   << "] is not initialized, need to call `.init_data()`";
      }
      results.push_back(param_ptr->default_param());
    }
  }
  return results;
}

uint32_t GetRootGraphIdFromActorInfo(const std::string &actor_info) {
  const std::string prefix = "kernel_graph_";
  auto pos = actor_info.find(prefix);
  if (pos == std::string::npos) {
    MS_LOG(INTERNAL_EXCEPTION) << "Cannot find prefix " << prefix << " from actor_info" << actor_info
                               << ", failed to get graph id.";
  }
  std::string first_num = "";
  for (size_t i = prefix.size(); i < actor_info.size(); ++i) {
    if (actor_info[i] >= '0' && actor_info[i] <= '9') {
      first_num.push_back(actor_info[i]);
    } else {
      break;
    }
  }
  return std::stoul(first_num);
}

void GetModelInputsInfo(const std::shared_ptr<KernelGraph> &kernel_graph, std::vector<tensor::TensorPtr> *inputs,
                        std::vector<std::string> *inputs_name) {
  MS_EXCEPTION_IF_NULL(kernel_graph);
  MS_EXCEPTION_IF_NULL(inputs);
  MS_EXCEPTION_IF_NULL(inputs_name);
  auto kernel_graph_inputs = kernel_graph->inputs();
  // find parameters of graph inputs
  for (size_t i = 0; i < kernel_graph_inputs.size(); ++i) {
    if (!kernel_graph_inputs[i]->isa<Parameter>()) {
      MS_LOG(ERROR) << "Kernel graph inputs have anfnode which is not Parameter.";
      continue;
    }
    auto parameter = kernel_graph_inputs[i]->cast<ParameterPtr>();
    if (!common::AnfAlgo::IsParameterWeight(parameter)) {
      auto input_shape = AnfAlgo::GetOutputDeviceShape(parameter, 0);
      auto kernel_build_info = AnfAlgo::GetSelectKernelBuildInfo(parameter);
      auto data_type = kernel_build_info->GetOutputDeviceType(0);
      auto ms_tensor = std::make_shared<tensor::Tensor>(data_type, input_shape);
      inputs->push_back(ms_tensor);
      inputs_name->push_back(parameter->name());
    }
  }
}

void GetModelOutputsInfo(const std::shared_ptr<KernelGraph> &kernel_graph, std::vector<tensor::TensorPtr> *outputs,
                         std::vector<std::string> *output_names) {
  MS_EXCEPTION_IF_NULL(kernel_graph);
  MS_EXCEPTION_IF_NULL(outputs);
  MS_EXCEPTION_IF_NULL(output_names);

  std::vector<tensor::TensorPtr> inputs;
  std::vector<std::string> input_names;
  GetModelInputsInfo(kernel_graph, &inputs, &input_names);

  VectorRef vector_outputs;
  std::map<tensor::TensorPtr, session::KernelWithIndex> tensor_to_node;
  session::KernelMapTensor node_to_tensor;
  auto anf_outputs = kernel_graph->outputs();
  for (auto &item : anf_outputs) {
    MS_EXCEPTION_IF_NULL(item);
    MS_LOG(INFO) << "Create node output[" << item->DebugString() << "]";
    vector_outputs.emplace_back(
      session::SessionBasic::CreateNodeOutputTensors(item, kernel_graph, inputs, &tensor_to_node, &node_to_tensor));
  }
  *outputs = TransformVectorRefToMultiTensor(vector_outputs);
  for (size_t i = 0; i < outputs->size(); i++) {
    output_names->push_back("output" + std::to_string(i));
  }
}
}  // namespace

GPUGraphImpl::GPUGraphImpl()
    : backend_(nullptr),
      actor_info_(""),
      kernel_graph_(),
      device_id_(0),
      inputs_info_(),
      outputs_info_(),
      input_names_(),
      output_names_(),
      init_flag_(false),
      load_flag_(false),
      set_device_id_flag_(false) {}

Status GPUGraphImpl::InitEnv() {
  if (init_flag_) {
    MS_LOG(WARNING) << "Initialized again, return success.";
    return kSuccess;
  }

  // Register op implemented with AKG.
  RegAllOp();
  auto ms_context = MsContext::GetInstance();
  if (ms_context == nullptr) {
    MS_LOG(ERROR) << "Get Context failed!";
    return kMCFailed;
  }
  ms_context->set_param<int>(MS_CTX_EXECUTION_MODE, kGraphMode);
  ms_context->set_param_inner<uint32_t>(MS_CTX_DEVICE_ID, device_id_);
  ms_context->set_param<std::string>(MS_CTX_DEVICE_TARGET, kGPUDevice);

  // Set device id for sync data to host as cudaSetDevice is thread level config.
  bool ret = device::gpu::CudaDriver::SetDevice(UintToInt(device_id_));
  if (!ret) {
    MS_LOG(ERROR) << "Failed to set device id:" << device_id_;
    return kMCDeviceError;
  }

  auto &device_infos = graph_context_->MutableDeviceInfo();
  if (device_infos.size() != 1) {
    return kMCDeviceError;
  }
  auto gpu_info = device_infos[0]->Cast<GPUDeviceInfo>();
  if (gpu_info == nullptr) {
    return kMCDeviceError;
  }
  ms_context->set_param<bool>(MS_CTX_ENABLE_INFER_OPT, true);
  ms_context->set_param<std::string>(MS_CTX_INFER_PRECISION_MODE, gpu_info->GetPrecisionMode());

  backend_ = std::make_shared<compile::MindRTBackend>(kMsConvert, kGPUDevice, device_id_);
  if (backend_ == nullptr) {
    MS_LOG(ERROR) << "DeviceContext create failed!, please make sure target device:" << kGpuInferenceDevice
                  << " is available.";
    return kMCFailed;
  }

  init_flag_ = true;
  return kSuccess;
}

Status GPUGraphImpl::FinalizeEnv() {
  if (!init_flag_) {
    MS_LOG(WARNING) << "Never initialize before, return success";
    return kSuccess;
  }

  MS_LOG_INFO << "Start finalize env";
  session::ExecutorManager::Instance().Clear();
  device::KernelRuntimeManager::Instance().ClearRuntimeResource();

  init_flag_ = false;
  MS_LOG(INFO) << "End finalize env";
  return kSuccess;
}

Status GPUGraphImpl::Load(uint32_t device_id) {
  // check graph type
  if (graph_->ModelType() != ModelType::kMindIR) {
    MS_LOG(ERROR) << "Unsupported model type " << graph_->ModelType();
    return kMCInvalidInput;
  }

  const auto &graph_data = GraphImpl::MutableGraphData();
  MS_EXCEPTION_IF_NULL(graph_data);
  auto func_graph = graph_data->GetFuncGraph();
  func_graph_ = func_graph;

  // init
  device_id_ = device_id;
  Status ret = InitEnv();
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "InitEnv failed.";
    return kMCDeviceError;
  }

  ret = CompileGraph(func_graph);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "Compile graph model failed";
    return kMCFailed;
  }
  auto kg = kernel_graph_.lock();
  MS_EXCEPTION_IF_NULL(backend_);
  MS_EXCEPTION_IF_NULL(kg);
  GetModelInputsInfo(kg, &inputs_info_, &input_names_);
  GetModelOutputsInfo(kg, &outputs_info_, &output_names_);
  if (inputs_info_.empty() || inputs_info_.size() != input_names_.size()) {
    MS_LOG_ERROR << "Get model inputs info failed";
    return kMCInvalidInput;
  }
  if (outputs_info_.empty() || outputs_info_.size() != output_names_.size()) {
    MS_LOG_ERROR << "Get model outputs info failed";
    return kMCInvalidInput;
  }
  load_flag_ = true;
  return kSuccess;
}

Status GPUGraphImpl::CompileGraph(const std::shared_ptr<FuncGraph> &func_graph) {
  MS_ASSERT(backend_ != nullptr);
  try {
    MS_EXCEPTION_IF_NULL(func_graph);
    // prepare func graph
    auto manager = MakeManager();
    manager->AddFuncGraph(func_graph);
    func_graph->set_manager(manager);
    actor_info_ = backend_->CompileGraphs(func_graph);
    kernel_graph_ = backend_->GetGraphById(GetRootGraphIdFromActorInfo(actor_info_));
    return kSuccess;
  } catch (std::exception &e) {
    MS_LOG(ERROR) << "CompileGraph failed: " << e.what();
    return kMCFailed;
  }
}

std::vector<tensor::TensorPtr> GPUGraphImpl::RunGraph(const std::vector<tensor::TensorPtr> &inputs) {
  try {
    VectorRef outputs;
    backend_->RunGraph(actor_info_, GenerateInputsRef(inputs, func_graph_.lock()), &outputs);
    return TransformVectorRefToMultiTensor(outputs);
  } catch (std::exception &e) {
    MS_LOG(ERROR) << "RunGraph failed: " << e.what();
    return std::vector<tensor::TensorPtr>();
  }
}

Status GPUGraphImpl::ExecuteModel(const std::vector<MSTensor> &request, std::vector<MSTensor> *reply) {
  MS_EXCEPTION_IF_NULL(reply);

  vector<tensor::TensorPtr> inputs;
  for (size_t i = 0; i < request.size(); i++) {
    auto &item = request[i];
    auto input = inputs_info_[i];
    if (input->Size() != item.DataSize()) {
      MS_LOG(ERROR) << "Input " << i << " data size " << item.DataSize() << " not match model input data size "
                    << input->Size();
      return kMCInvalidInput;
    }
    auto ret = memcpy_s(input->data_c(), input->Size(), item.Data().get(), item.DataSize());
    if (ret != kSuccess) {
      MS_LOG(ERROR) << "Tensor copy failed";
      return kMCFailed;
    }
    inputs.push_back(input);
  }
  last_inputs_ = inputs;
  std::vector<tensor::TensorPtr> outputs = RunGraph(inputs);
  if (outputs.empty()) {
    MS_LOG(ERROR) << "Execute Model Failed";
    return kMCFailed;
  }
  for (const auto &out : outputs) {
    out->data_sync();
  }
  last_outputs_ = outputs;
  reply->clear();
  *reply = GetOutputs();
  return kSuccess;
}

Status GPUGraphImpl::Run(const std::vector<MSTensor> &inputs, std::vector<MSTensor> *outputs) {
  MS_EXCEPTION_IF_NULL(outputs);
  if (!load_flag_) {
    Status ret = Load(device_id_);
    if (ret != kSuccess) {
      MS_LOG(ERROR) << "PrepareModel failed.";
      return ret;
    }
  }

  // The `Load()` and `Run()` running in two threads. `Run()` always running in same thread.
  // It should set device id once.
  if (!set_device_id_flag_) {
    bool ret = device::gpu::CudaDriver::SetDevice(UintToInt(device_id_));
    if (!ret) {
      MS_LOG(ERROR) << "Failed to set device id:" << device_id_;
      return kMCDeviceError;
    }
    set_device_id_flag_ = true;
  }

  if (inputs.size() != inputs_info_.size()) {
    MS_LOG(ERROR) << "inputs count not match, required count " << inputs_info_.size() << ", given count "
                  << inputs.size();
    return kMCInvalidInput;
  }

  for (size_t i = 0; i < inputs_info_.size(); ++i) {
    if (inputs[i].DataSize() != inputs_info_[i]->Size()) {
      MS_LOG(ERROR) << "input " << i << " data size not match, required size " << inputs_info_[i]->Size()
                    << ", given count " << inputs[i].DataSize();
      return kMCInvalidInput;
    }
  }
  if (ExecuteModel(inputs, outputs) != kSuccess) {
    MS_LOG(ERROR) << "Execute Model Failed";
    return kMCFailed;
  }
  if (outputs_info_.size() != outputs->size()) {
    MS_LOG(ERROR) << "Predict output size " << outputs->size() << " not match output size got from model info "
                  << outputs_info_.size();
    return kMCFailed;
  }

  return kSuccess;
}

std::vector<MSTensor> GPUGraphImpl::GetInputs() {
  if (!load_flag_) {
    Status ret = Load(device_id_);
    if (ret != kSuccess) {
      MS_LOG(ERROR) << "PrepareModel failed.";
      return {};
    }
  }

  std::vector<MSTensor> result(inputs_info_.size());
  for (size_t i = 0; i < inputs_info_.size(); ++i) {
    auto &tensor = inputs_info_[i];
    void *data = nullptr;
    size_t data_size = tensor->Size();
    if (i < last_inputs_.size()) {
      data = last_inputs_[i]->data_c();
      data_size = last_inputs_[i]->Size();
    }
    result[i] =
      MSTensor(input_names_[i], static_cast<enum DataType>(tensor->data_type()), tensor->shape(), data, data_size);
  }
  return result;
}

std::vector<MSTensor> GPUGraphImpl::GetOutputs() {
  if (!load_flag_) {
    Status ret = Load(device_id_);
    if (ret != kSuccess) {
      MS_LOG(ERROR) << "PrepareModel failed.";
      return {};
    }
  }

  std::vector<MSTensor> result(outputs_info_.size());
  for (size_t i = 0; i < outputs_info_.size(); ++i) {
    auto &tensor = outputs_info_[i];
    void *data = nullptr;
    size_t data_size = tensor->Size();
    if (i < last_outputs_.size()) {
      if (last_outputs_[i]->NeedSyncDeviceToHost()) {
        last_outputs_[i]->data_sync(false);
      }
      data = last_outputs_[i]->data_c();
      data_size = last_outputs_[i]->Size();
    }
    result[i] =
      MSTensor(output_names_[i], static_cast<enum DataType>(tensor->data_type()), tensor->shape(), data, data_size);
  }
  return result;
}

bool GPUGraphImpl::CheckDeviceSupport(mindspore::DeviceType device_type) { return device_type == kGPU; }
}  // namespace mindspore
