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
#include "cxx_api/graph/gpu/gpu_graph_impl.h"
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

namespace mindspore::api {
API_FACTORY_REG(GraphCell::GraphImpl, GPU, GPUGraphImpl);

GPUGraphImpl::GPUGraphImpl()
    : session_impl_(nullptr),
      graph_id_(0),
      device_type_("GPU"),
      device_id_(Context::Instance().GetDeviceID()),
      inputs_(),
      outputs_(),
      input_names_(),
      output_names_(),
      init_flag_(false),
      load_flag_(false) {}

GPUGraphImpl::~GPUGraphImpl() { (void)FinalizeEnv(); }

Status GPUGraphImpl::InitEnv() {
  auto ret = CudaDriver::set_current_device(SizeToInt(device_id_));
  if (ret) {
    MS_LOG(EXCEPTION) << "Failed to set device. device_id: " << device_id_ << ", error num: " << ret;
  }
  return SUCCESS;
}

Status GPUGraphImpl::FinalizeEnv() { MS_LOG(EXCEPTION) << "Not Implemented."; }

Status GPUGraphImpl::CompileGraph(const std::shared_ptr<FuncGraph> &funcGraphPtr) {
  MS_LOG(EXCEPTION) << "Not Implemented.";
}

std::vector<tensor::TensorPtr> GPUGraphImpl::RunGraph(const std::vector<tensor::TensorPtr> &inputs) {
  MS_LOG(EXCEPTION) << "Not Implemented.";
}

Status GPUGraphImpl::CheckModelInputs(const std::vector<tensor::TensorPtr> &inputs) const {
  MS_LOG(EXCEPTION) << "Not Implemented.";
}

Status GPUGraphImpl::ExecuteModel(const std::vector<Buffer> &request, std::vector<Buffer> *reply) {
  MS_LOG(EXCEPTION) << "Not Implemented.";
}

Status GPUGraphImpl::GetInputsInfo(std::vector<std::string> *names, std::vector<std::vector<int64_t>> *shapes,
                                   std::vector<DataType> *data_types, std::vector<size_t> *mem_sizes) {
  MS_LOG(EXCEPTION) << "Not Implemented.";
}

Status GPUGraphImpl::GetOutputsInfo(std::vector<std::string> *names, std::vector<std::vector<int64_t>> *shapes,
                                    std::vector<DataType> *data_types, std::vector<size_t> *mem_sizes) {
  MS_LOG(EXCEPTION) << "Not Implemented.";
}

Status GPUGraphImpl::Load() { MS_LOG(EXCEPTION) << "Not Implemented."; }

Status GPUGraphImpl::Run(const std::vector<Buffer> &inputs, std::vector<Buffer> *outputs) {
  MS_LOG(EXCEPTION) << "Not Implemented.";
}
}  // namespace mindspore::api
