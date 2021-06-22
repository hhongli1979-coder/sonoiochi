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

#include "src/delegate/tensorrt/tensorrt_builder.h"

namespace mindspore::lite {
TensorRTBuilder::~TensorRTBuilder() {
  // TODO clear all tensorrt_builders_
  for (auto inner_builder : tensorrt_builders_) {
    delete inner_builder->buffer_manager;
    inner_builder->buffer_manager = nullptr;
  }
  tensorrt_builders_.clear();
}
int TensorRTBuilder::AddNetwork(bool is_preprocess) {
  InnerBuilder *inner_builder = new InnerBuilder(is_preprocess);
  inner_builder->network_ =
    is_preprocess ? this->makeUnique(builder_->createNetworkV2(
                      1U << static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH)))
                  : this->makeUnique(builder_->createNetwork());
  inner_builder->config_ = this->makeUnique(builder_->createBuilderConfig());
  tensorrt_builders_.push_back(inner_builder);

  return (inner_builder->network_ != nullptr && inner_builder->config_ != nullptr) ? RET_OK : RET_ERROR;
}

int TensorRTBuilder::CreateBufferManagers() {
  if (NetworkCnt() == 0) {
    MS_LOG(ERROR) << "on network created for tensorrt_builder";
    return RET_ERROR;
  }
  for (InnerBuilder *inner_builder : tensorrt_builders_) {
    // TODO batch size
    inner_builder->buffer_manager = new (std::nothrow) BufferManager(inner_builder->engine_, batch_size_);
    if (inner_builder->buffer_manager == nullptr) {
      MS_LOG(ERROR) << "buffer_manager create failed";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int TensorRTBuilder::BuildEngine(InnerBuilder *inner_builder) {
  inner_builder->engine_ = std::shared_ptr<nvinfer1::ICudaEngine>(
    builder_->buildEngineWithConfig(*inner_builder->network_, *inner_builder->config_), InferDeleter());
  return (inner_builder->engine_ == nullptr) ? RET_ERROR : RET_OK;
}

int TensorRTBuilder::CreateExecutionContexts() {
  if (NetworkCnt() == 0) {
    MS_LOG(ERROR) << "on network created for tensorrt_builder";
    return RET_ERROR;
  }
  for (InnerBuilder *inner_builder : tensorrt_builders_) {
    if (CreateExecutionContext(inner_builder) != RET_OK) {
      MS_LOG(ERROR) << "context_ create failed";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int TensorRTBuilder::CreateExecutionContext(InnerBuilder *inner_builder) {
  if (inner_builder->engine_ == nullptr) {
    MS_LOG(ERROR) << "engine_ is null in this builder_";
    return RET_ERROR;
  }
  inner_builder->context_ = this->makeUnique(inner_builder->engine_->createExecutionContext());
  return (inner_builder->context_ == nullptr) ? RET_ERROR : RET_OK;
}

int TensorRTBuilder::Execute(InnerBuilder *inner_builder, int batch_size, void **bindings) {
  if (inner_builder->is_preprocess) {
    return inner_builder->context_->executeV2(bindings) ? RET_OK : RET_ERROR;
  } else {
    return inner_builder->context_->execute(batch_size, bindings) ? RET_OK : RET_ERROR;
  }
}
}  // namespace mindspore::lite