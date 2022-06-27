/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "src/extendrt/delegate/tensorrt/tensorrt_context.h"

namespace mindspore::lite {
TensorRTContext::~TensorRTContext() {
  if (network_ != nullptr) {
    network_->destroy();
    network_ = nullptr;
  }
}

bool TensorRTContext::Init() {
  network_ = runtime_->GetBuilder()->createNetworkV2(
    1U << static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH));
  if (network_ == nullptr) {
    MS_LOG(ERROR) << "New network init failed.";
    return false;
  }
  return true;
}

void TensorRTContext::SetRuntime(TensorRTRuntime *runtime) { runtime_ = runtime; }

nvinfer1::INetworkDefinition *TensorRTContext::network() { return network_; }

void TensorRTContext::RegisterLayer(nvinfer1::ILayer *layer, const std::string &basename) {
  if (layer == nullptr) {
    MS_LOG(ERROR) << "Register null layer!";
    return;
  }
  layer->setName((basename + "_" + std::to_string(counter_++)).c_str());
}

void TensorRTContext::RegisterTensor(nvinfer1::ITensor *tensor) { trt_name2trt_tensor_[tensor->getName()] = tensor; }

void TensorRTContext::RegisterOutputTensor(const std::string &out_name, const std::string &tensor_name) {
  out_ms_name2trt_name_[out_name] = tensor_name;
}

std::string TensorRTContext::GetOutputTensorByName(const std::string &name) { return out_ms_name2trt_name_[name]; }

void TensorRTContext::RegisterTensor(nvinfer1::ITensor *tensor, const std::string &basename) {
  if (tensor == nullptr) {
    MS_LOG(ERROR) << "Register null tensor!";
    return;
  }
  std::string trt_name = basename + "_" + std::to_string(counter_++);
  MS_LOG(DEBUG) << "ms_tensor " << basename << " register to " << trt_name;
  ms_name2trt_name_[basename] = trt_name;
  trt_name2trt_tensor_[trt_name] = tensor;
  tensor->setName(trt_name.c_str());
}

nvinfer1::ITensor *TensorRTContext::MsName2Tensor(const std::string &ms_name) {
  auto trt_name_opt = MsName2TrtName(ms_name);
  if (!trt_name_opt) {
    MS_LOG(ERROR) << "Can not find ITensor for " << ms_name;
    return nullptr;
  }
  return trt_name2trt_tensor_[ms_name2trt_name_[ms_name]];
}

std::experimental::optional<std::string> TensorRTContext::MsName2TrtName(const std::string &ms_name) {
  auto it = ms_name2trt_name_.find(ms_name);
  if (it == ms_name2trt_name_.end()) {
    return std::experimental::nullopt;
  }
  return std::experimental::optional<std::string>(it->first);
}
}  // namespace mindspore::lite
