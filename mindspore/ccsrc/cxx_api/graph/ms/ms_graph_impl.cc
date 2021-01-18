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
#include "cxx_api/graph/ms/ms_graph_impl.h"
#include <algorithm>
#include "include/api/context.h"
#include "cxx_api/factory.h"
#include "cxx_api/python_utils.h"
#include "utils/log_adapter.h"
#include "utils/context/context_extends.h"
#include "mindspore/core/base/base_ref_utils.h"
#include "backend/session/session_factory.h"
#include "backend/session/executor_manager.h"
#include "runtime/device/kernel_runtime_manager.h"

namespace mindspore {
API_FACTORY_REG(GraphCell::GraphImpl, Ascend910, MsGraphImpl);

static DataType TransTypeId2InferDataType(TypeId type_id) {
  const std::map<TypeId, enum DataType> id2type_map {
    {TypeId::kNumberTypeBegin, kMsUnknown},
    {TypeId::kNumberTypeBool, kMsBool},
    {TypeId::kNumberTypeFloat64, kMsFloat64},
    {TypeId::kNumberTypeInt8, kMsInt8},
    {TypeId::kNumberTypeUInt8, kMsUint8},
    {TypeId::kNumberTypeInt16, kMsInt16},
    {TypeId::kNumberTypeUInt16, kMsUint16},
    {TypeId::kNumberTypeInt32, kMsInt32},
    {TypeId::kNumberTypeUInt32, kMsUint32},
    {TypeId::kNumberTypeInt64, kMsInt64},
    {TypeId::kNumberTypeUInt64, kMsUint64},
    {TypeId::kNumberTypeFloat16, kMsFloat16},
    {TypeId::kNumberTypeFloat32, kMsFloat32},
  };

  // cppcheck-suppress stlIfFind
  if (auto it = id2type_map.find(type_id); it != id2type_map.end()) {
    return it->second;
  }

  MS_LOG(WARNING) << "Unsupported data id " << type_id;
  return kMsUnknown;
}

MsGraphImpl::MsGraphImpl()
    : session_impl_(nullptr),
      graph_id_(0),
      device_type_("Ascend"),
      device_id_(Context::Instance().GetDeviceID()),
      context_(nullptr),
      inputs_info_(),
      outputs_info_(),
      input_names_(),
      output_names_(),
      init_flag_(false),
      load_flag_(false) {}

MsGraphImpl::~MsGraphImpl() { (void)FinalizeEnv(); }

Status MsGraphImpl::InitEnv() {
  if (init_flag_) {
    return kSuccess;
  }
  RegAllOp();
  auto ms_context = MsContext::GetInstance();
  if (ms_context == nullptr) {
    MS_LOG(ERROR) << "Get Context failed!";
    return kMCFailed;
  }

  ms_context->set_param<int>(MS_CTX_EXECUTION_MODE, kGraphMode);
  ms_context->set_param<uint32_t>(MS_CTX_DEVICE_ID, device_id_);
  ms_context->set_param<std::string>(MS_CTX_DEVICE_TARGET, kAscendDevice);
  if (!context::OpenTsd(ms_context)) {
    MS_LOG(ERROR) << "Session init OpenTsd failed!";
    return kMCFailed;
  }

  session_impl_ = session::SessionFactory::Get().Create(kDavinciInferenceDevice);
  if (session_impl_ == nullptr) {
    MS_LOG(ERROR) << "Session create failed!, please make sure target device:" << kDavinciInferenceDevice
                  << " is available.";
    return kMCFailed;
  }
  session_impl_->Init(device_id_);

  init_flag_ = true;
  return kSuccess;
}

Status MsGraphImpl::FinalizeEnv() {
  if (!init_flag_) {
    return kSuccess;
  }

  MS_LOG_INFO << "Start finalize env";
  session::ExecutorManager::Instance().Clear();
  device::KernelRuntimeManager::Instance().ClearRuntimeResource();

  auto ms_context = MsContext::GetInstance();
  if (ms_context == nullptr) {
    MS_LOG(ERROR) << "Get Context failed!";
    return kMCFailed;
  }

  {
    PythonEnvGuard guard;
    if (!context::CloseTsd(ms_context)) {
      MS_LOG(ERROR) << "CloseTsd failed!";
      return kMCFailed;
    }
  }

  init_flag_ = false;
  MS_LOG(INFO) << "End finalize env";
  return kSuccess;
}

Status MsGraphImpl::CompileGraph(const std::shared_ptr<FuncGraph> &funcGraphPtr) {
  MS_ASSERT(session_impl_ != nullptr);
  try {
    graph_id_ = session_impl_->CompileGraph(NOT_NULL(funcGraphPtr));
    return kSuccess;
  } catch (std::exception &e) {
    MS_LOG(ERROR) << "CompileGraph failed: " << e.what();
    return kMCFailed;
  }
}

std::vector<tensor::TensorPtr> MsGraphImpl::RunGraph(const std::vector<tensor::TensorPtr> &inputs) {
  try {
    VectorRef outputs;
    session_impl_->RunGraph(graph_id_, inputs, &outputs);
    return TransformVectorRefToMultiTensor(outputs);
  } catch (std::exception &e) {
    MS_LOG(ERROR) << "RunGraph failed: " << e.what();
    return std::vector<tensor::TensorPtr>();
  }
}

Status MsGraphImpl::CheckModelInputs(const std::vector<tensor::TensorPtr> &inputs) const {
  MS_ASSERT(session_impl_ != nullptr);
  std::string error_msg;
  if (!session_impl_->CheckModelInputs(graph_id_, inputs, &error_msg)) {
    return Status(kMCInvalidInput, error_msg);
  }
  return kSuccess;
}

Status MsGraphImpl::ExecuteModel(const std::vector<MSTensor> &request, std::vector<MSTensor> *reply) {
  MS_EXCEPTION_IF_NULL(reply);
  if (context_ == nullptr) {
    MS_LOG(ERROR) << "rtCtx is nullptr";
    return kMCDeviceError;
  }
  rtError_t rt_ret = rtCtxSetCurrent(context_);
  if (rt_ret != RT_ERROR_NONE) {
    MS_LOG(ERROR) << "Set Ascend rtCtx failed";
    return kMCDeviceError;
  }

  vector<tensor::TensorPtr> inputs;
  for (size_t i = 0; i < request.size(); i++) {
    auto item = request[i];
    auto input = inputs_info_[i];
    if (input->Size() != item.DataSize()) {
      MS_LOG(ERROR) << "Input " << i << " data size " << item.DataSize() << " not match model input data size "
                    << input->Size();
      return kMCInvalidInput;
    }
    auto ret = memcpy_s(input->data_c(), input->Size(), item.MutableData(), item.DataSize());
    if (ret != kSuccess) {
      MS_LOG(ERROR) << "MSTensor copy failed";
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
  last_outputs_ = outputs;
  reply->clear();
  *reply = GetOutputs();
  return kSuccess;
}

std::vector<MSTensor> MsGraphImpl::GetInputs() {
  if (!load_flag_) {
    Status ret = Load();
    if (ret != kSuccess) {
      MS_LOG(ERROR) << "PrepareModel failed.";
      return {};
    }
  }

  std::vector<MSTensor> result;
  for (size_t i = 0; i < inputs_info_.size(); ++i) {
    auto &tensor = inputs_info_[i];
    void *data = nullptr;
    size_t data_size = tensor->Size();
    if (i < last_inputs_.size()) {
      data = last_inputs_[i]->data_c();
      data_size = last_inputs_[i]->Size();
    }
    result.emplace_back(input_names_[i], TransTypeId2InferDataType(tensor->data_type()), tensor->shape(), data,
                        data_size);
  }
  return result;
}

std::vector<MSTensor> MsGraphImpl::GetOutputs() {
  if (!load_flag_) {
    Status ret = Load();
    if (ret != kSuccess) {
      MS_LOG(ERROR) << "PrepareModel failed.";
      return {};
    }
  }

  std::vector<MSTensor> result;
  for (size_t i = 0; i < outputs_info_.size(); ++i) {
    auto &tensor = outputs_info_[i];
    void *data = nullptr;
    size_t data_size = tensor->Size();
    if (i < last_outputs_.size()) {
      data = last_outputs_[i]->data_c();
      data_size = last_outputs_[i]->Size();
    }
    result.emplace_back(output_names_[i], TransTypeId2InferDataType(tensor->data_type()), tensor->shape(), data,
                        data_size);
  }
  return result;
}

Status MsGraphImpl::Load() {
  // check graph type
  if (graph_->ModelType() != ModelType::kMindIR) {
    MS_LOG(ERROR) << "Unsupported model type " << graph_->ModelType();
    return kMCInvalidInput;
  }

  const auto &graph_data = GraphImpl::MutableGraphData();
  MS_EXCEPTION_IF_NULL(graph_data);
  auto func_graph = graph_data->GetFuncGraph();

  // init
  Status ret = InitEnv();
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "InitEnv failed.";
    return ret;
  }

  // load model
  if (!load_flag_) {
    ret = CompileGraph(func_graph);
    if (ret != kSuccess) {
      MS_LOG(ERROR) << "Compile graph model failed";
      return ret;
    }
    session_impl_->GetModelInputsInfo(graph_id_, &inputs_info_, &input_names_);
    session_impl_->GetModelOutputsInfo(graph_id_, &outputs_info_, &output_names_);
    if (inputs_info_.empty() || inputs_info_.size() != input_names_.size()) {
      MS_LOG_ERROR << "Get model inputs info failed";
      return kMCInvalidInput;
    }
    if (outputs_info_.empty() || outputs_info_.size() != output_names_.size()) {
      MS_LOG_ERROR << "Get model outputs info failed";
      return kMCInvalidInput;
    }

    // save d context
    rtError_t rt_ret = rtCtxGetCurrent(&context_);
    if (rt_ret != RT_ERROR_NONE || context_ == nullptr) {
      MS_LOG(ERROR) << "the ascend device context is null";
      return kMCDeviceError;
    }

    MS_LOG(INFO) << "Load model success";
    load_flag_ = true;
  }

  rtError_t rt_ret = rtCtxSetCurrent(context_);
  if (rt_ret != RT_ERROR_NONE) {
    MS_LOG(ERROR) << "Set the ascend device context failed";
    return kMCDeviceError;
  }

  return kSuccess;
}

Status MsGraphImpl::Run(const std::vector<MSTensor> &inputs, std::vector<MSTensor> *outputs) {
  MS_EXCEPTION_IF_NULL(outputs);
  if (!load_flag_) {
    Status ret = Load();
    if (ret != kSuccess) {
      MS_LOG(ERROR) << "PrepareModel failed.";
      return ret;
    }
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

  Status ret = ExecuteModel(inputs, outputs);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "Execute Model Failed";
    return ret;
  }
  if (outputs_info_.size() != outputs->size()) {
    MS_LOG(ERROR) << "Predict output size " << outputs->size() << " not match output size got from model info "
                  << outputs_info_.size();
    return kMCFailed;
  }

  return kSuccess;
}
}  // namespace mindspore
