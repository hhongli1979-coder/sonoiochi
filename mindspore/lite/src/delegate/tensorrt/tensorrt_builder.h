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
#ifndef MINDSPORE_LITE_SRC_RUNTIME_DELEGATE_TENSORRT_BUILDER_
#define MINDSPORE_LITE_SRC_RUNTIME_DELEGATE_TENSORRT_BUILDER_
#include "include/NvInfer.h"
#include "include/errorcode.h"
#include "src/delegate/tensorrt/tensorrt_utils.h"
#include "src/delegate/tensorrt/tensorrt_buffers.h"
#define MAX_BATCH_SIZE 64

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;

namespace mindspore::lite {

class TensorRTLogger : public nvinfer1::ILogger {
  void log(Severity severity, const char *msg) override {
    if (severity == Severity::kINTERNAL_ERROR) {
      MS_LOG(ERROR) << msg;
    } else {
      MS_LOG(DEBUG) << msg;
    }
  }
};

class TensorRTBuilder {
  template <typename T>
  using TensorrtUniquePtr = std::unique_ptr<T, InferDeleter>;

 public:
  // TODO 是否可以去掉？
  struct InnerBuilder {
    InnerBuilder(bool is_preprocess) : is_preprocess(is_preprocess) {}
    bool is_preprocess = false;
    TensorrtUniquePtr<nvinfer1::INetworkDefinition> network_ = nullptr;
    TensorrtUniquePtr<nvinfer1::IBuilderConfig> config_ = nullptr;
    std::shared_ptr<nvinfer1::ICudaEngine> engine_ = nullptr;
    TensorrtUniquePtr<nvinfer1::IExecutionContext> context_ = nullptr;
    BufferManager *buffer_manager = nullptr;
  };

  TensorRTBuilder() {
    builder_ = TensorrtUniquePtr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(this->logger_));
    builder_->setMaxBatchSize(MAX_BATCH_SIZE);
  }

  ~TensorRTBuilder();

  int AddNetwork(bool is_preprocess);

  int Execute(InnerBuilder *inner_builder, int batch_size, void **bindings);

  TensorrtUniquePtr<nvinfer1::IBuilder> &GetBuilder() { return this->builder_; }

  int GetBatchSize() { return batch_size_; }

  void SetBatchSize(int batch_size) { batch_size_ = batch_size; }

  void SetMaxWorkspaceSize(size_t workspaceSize) {
    for (auto inner_builder : tensorrt_builders_) {
      inner_builder->config_->setMaxWorkspaceSize(workspaceSize);
    }
  }

  bool IsValid(InnerBuilder *inner_builder) {
    return (builder_ != nullptr && inner_builder->network_ != nullptr && inner_builder->config_ != nullptr);
  }

  size_t NetworkCnt() { return tensorrt_builders_.size(); }

  std::vector<InnerBuilder *> GetNetwork() { return tensorrt_builders_; }

  int BuildEngine(InnerBuilder *inner_builder);

  // TODO TensorRTAllocator
  int CreateBufferManagers();

  int CreateExecutionContexts();

 private:
  TensorrtUniquePtr<nvinfer1::IBuilder> builder_;
  TensorRTLogger logger_;
  int batch_size_ = 1;
  template <typename T>
  TensorrtUniquePtr<T> makeUnique(T *t) {
    if (!t) {
      throw std::runtime_error{"Failed to create TensorRT object"};
    }
    return TensorrtUniquePtr<T>{t};
  }
  std::vector<InnerBuilder *> tensorrt_builders_;

  int CreateExecutionContext(InnerBuilder *inner_builder);
};
}  // namespace mindspore::lite
#endif  // MINDSPORE_LITE_SRC_RUNTIME_DELEGATE_TENSORRT_BUILDER_