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

#ifndef MINDSPORE_CCSRC_CXX_API_GRAPH_MS_GPU_TRT_ENGINE_CONTEXT_H

#include <memory>
#include <string>
#include <vector>
#include <NvInfer.h>
#include <NvOnnxParserRuntime.h>
#include "utils/log_adapter.h"
#include "include/api/status.h"
#include "include/api/types.h"
#include "ir/tensor.h"

namespace mindspore::api::trt {
class EngineContext {
 public:
  explicit EngineContext(const std::shared_ptr<nvinfer1::ICudaEngine> &engine);
  virtual ~EngineContext();

  Status Init();
  void GetInputsInfo(std::vector<std::string> *names, std::vector<tensor::TensorPtr> *tensor) const;
  void GetOutputsInfo(std::vector<std::string> *names, std::vector<tensor::TensorPtr> *tensor) const;
  Status Run(const std::vector<Buffer> &inputs, std::vector<Buffer> *outputs);

 private:
  void InitDeviceBindingInfo();

  std::shared_ptr<nvinfer1::ICudaEngine> engine_;
  std::shared_ptr<nvinfer1::IExecutionContext> context_;
  cudaStream_t stream_;
  std::vector<std::string> input_names_;
  std::vector<tensor::TensorPtr> input_tensors_;
  std::vector<std::string> output_names_;
  std::vector<tensor::TensorPtr> output_tensors_;
  // using raw memory for 3rd API
  std::vector<void *> device_buffer_;
};

}  // namespace mindspore::api::trt

#endif  // MINDSPORE_CCSRC_CXX_API_GRAPH_MS_GPU_TRT_ENGINE_CONTEXT_H
