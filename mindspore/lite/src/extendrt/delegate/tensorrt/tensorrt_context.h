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
#ifndef MINDSPORE_LITE_SRC_DELEGATE_TENSORRT_TENSORRT_CONTEXT_H_
#define MINDSPORE_LITE_SRC_DELEGATE_TENSORRT_TENSORRT_CONTEXT_H_

#include <experimental/optional>
#include <NvInfer.h>
#include <string>
#include <unordered_map>
#include "src/extendrt/delegate/tensorrt/tensorrt_runtime.h"

namespace mindspore::lite {
class TensorRTContext {
 public:
  TensorRTContext() = default;
  ~TensorRTContext();
  bool Init();
  void SetRuntime(TensorRTRuntime *runtime);
  nvinfer1::INetworkDefinition *network();
  void RegisterLayer(nvinfer1::ILayer *layer, const std::string &basename);
  void RegisterTensor(nvinfer1::ITensor *tensor, const std::string &basename);
  void RegisterTensor(nvinfer1::ITensor *tensor);
  void RegisterOutputTensor(const std::string& ms_name, const std::string& trt_name);
  std::string GetOutputTensorByName(const std::string& name);
  std::experimental::optional<std::string> MsName2TrtName(const std::string& ms_name);
  nvinfer1::ITensor* MsName2Tensor(const std::string& ms_name);
 private:
  int counter_{0};
  nvinfer1::INetworkDefinition *network_{nullptr};
  std::unordered_map<std::string, std::string> ms_name2trt_name_;
  std::unordered_map<std::string, nvinfer1::ITensor*> trt_name2trt_tensor_;
  std::unordered_map<std::string, std::string> out_ms_name2trt_name_;
  TensorRTRuntime *runtime_{nullptr};
};
}  // namespace mindspore::lite
#endif  // MINDSPORE_LITE_SRC_DELEGATE_TENSORRT_TENSORRT_CONTEXT_H_
