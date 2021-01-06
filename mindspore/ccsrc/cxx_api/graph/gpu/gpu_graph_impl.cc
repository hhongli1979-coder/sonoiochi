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
#include "runtime/device/gpu/cuda_common.h"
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
#include "cxx_api/graph/gpu/trt/utils.h"
#include "cxx_api/graph/gpu/trt/singleton.h"
#include "cxx_api/graph/gpu/trt/logger.h"

namespace mindspore::api {
API_FACTORY_REG(GraphCell::GraphImpl, GPU, GPUGraphImpl);

GPUGraphImpl::GPUGraphImpl()
    : device_id_(Context::Instance().GetDeviceID()),
      inputs_(),
      outputs_(),
      input_names_(),
      output_names_(),
      load_flag_(false) {}

Status GPUGraphImpl::InitEnv() {
  auto ret = cudaSetDevice(device_id_);
  if (ret) {
    MS_LOG(ERROR) << "Failed to set device. device_id: " << device_id_ << ", error num: " << ret;
    return INVALID_INPUTS;
  }
  return SUCCESS;
}

Status GPUGraphImpl::Load() {
  Status ret = InitEnv();
  if (ret != SUCCESS) {
    MS_LOG(ERROR) << "InitEnv failed.";
    return FAILED;
  }

  ret = LoadOnnxModel();
  if (ret != SUCCESS) {
    MS_LOG(ERROR) << "Load Onnx model failed.";
    return FAILED;
  }

  return SUCCESS;
}

Status GPUGraphImpl::LoadOnnxModel() {
  if (load_flag_) {
    return SUCCESS;
  }

  if (graph_->ModelType() != ModelType::kONNX) {
    MS_LOG(ERROR) << "Unsupported model type " << graph_->ModelType();
    return INVALID_INPUTS;
  }
  const auto &graph_data = GraphImpl::MutableGraphData();
  MS_EXCEPTION_IF_NULL(graph_data);
  auto onnx_model = graph_data->GetOnnxModel();

  auto logger = Singleton<trt::Logger>::Instance();
  builder_ = trt::Object(nvinfer1::createInferBuilder(logger));
  MS_EXCEPTION_IF_NULL(builder_);

  auto batch_type = 1U << static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
  network_ = trt::Object(builder_->createNetworkV2(batch_type));
  MS_EXCEPTION_IF_NULL(network_);

  parser_ = trt::Object(nvonnxparser::createParser(*network_, logger));
  MS_EXCEPTION_IF_NULL(parser_);
  auto ret = parser_->parse(onnx_model.Data(), onnx_model.DataSize());
  if (ret != true) {
    MS_LOG(ERROR) << "Failed to parse onnx model.";
    return FAILED;
  }

  config_ = trt::Object(builder_->createBuilderConfig());
  MS_EXCEPTION_IF_NULL(config_);
  config_->setMaxWorkspaceSize(workspace_size_);
  builder_->setMaxBatchSize(batch_size_);
  engine_ = trt::Object(builder_->buildEngineWithConfig(*network_, *config_));
  MS_EXCEPTION_IF_NULL(engine_);

  // create multi-context for potential parallel inference.
  context_ = std::make_shared<trt::EngineContext>(engine_);
  MS_EXCEPTION_IF_NULL(context_);
  if (context_->Init() != SUCCESS) {
    MS_LOG(ERROR) << "Failed to init engine context.";
    return FAILED;
  }

  context_->GetInputsInfo(&input_names_, &inputs_);
  context_->GetOutputsInfo(&output_names_, &outputs_);

  load_flag_ = true;
  return SUCCESS;
}

Status GPUGraphImpl::Run(const std::vector<Buffer> &inputs, std::vector<Buffer> *outputs) {
  MS_EXCEPTION_IF_NULL(outputs);
  if (!load_flag_) {
    Status ret = Load();
    if (ret != SUCCESS) {
      MS_LOG(ERROR) << "PrepareModel failed.";
      return ret;
    }
  }

  auto ret = context_->Run(inputs, outputs);
  if (ret != SUCCESS) {
    MS_LOG(ERROR) << "Model predice failed.";
    return ret;
  }

  return SUCCESS;
}

Status GPUGraphImpl::GetInputsInfo(std::vector<std::string> *names, std::vector<std::vector<int64_t>> *shapes,
                                   std::vector<DataType> *data_types, std::vector<size_t> *mem_sizes) {
  if (!load_flag_) {
    Status ret = Load();
    if (ret != SUCCESS) {
      MS_LOG(ERROR) << "PrepareModel failed.";
      return ret;
    }
  }

  GraphUtils::ClearIfNotNull(names);
  GraphUtils::ClearIfNotNull(shapes);
  GraphUtils::ClearIfNotNull(data_types);
  GraphUtils::ClearIfNotNull(mem_sizes);
  for (size_t i = 0; i < inputs_.size(); i++) {
    auto &tensor = inputs_[i];
    GraphUtils::PushbackIfNotNull(names, input_names_[i]);
    GraphUtils::PushbackIfNotNull(shapes, tensor->shape());
    GraphUtils::PushbackIfNotNull(data_types, GraphUtils::TransTypeId2InferDataType(tensor->data_type()));
    GraphUtils::PushbackIfNotNull(mem_sizes, tensor->Size());
  }
  return SUCCESS;
}

Status GPUGraphImpl::GetOutputsInfo(std::vector<std::string> *names, std::vector<std::vector<int64_t>> *shapes,
                                    std::vector<DataType> *data_types, std::vector<size_t> *mem_sizes) {
  if (!load_flag_) {
    Status ret = Load();
    if (ret != SUCCESS) {
      MS_LOG(ERROR) << "PrepareModel failed.";
      return ret;
    }
  }

  GraphUtils::ClearIfNotNull(names);
  GraphUtils::ClearIfNotNull(shapes);
  GraphUtils::ClearIfNotNull(data_types);
  GraphUtils::ClearIfNotNull(mem_sizes);
  for (size_t i = 0; i < outputs_.size(); i++) {
    auto &tensor = outputs_[i];
    GraphUtils::PushbackIfNotNull(names, output_names_[i]);
    GraphUtils::PushbackIfNotNull(shapes, tensor->shape());
    GraphUtils::PushbackIfNotNull(data_types, GraphUtils::TransTypeId2InferDataType(tensor->data_type()));
    GraphUtils::PushbackIfNotNull(mem_sizes, tensor->Size());
  }
  return SUCCESS;
}

}  // namespace mindspore::api
