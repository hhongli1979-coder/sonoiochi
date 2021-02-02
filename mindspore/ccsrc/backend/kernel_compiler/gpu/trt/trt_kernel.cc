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
#include "backend/kernel_compiler/gpu/trt/trt_kernel.h"

#include <memory>
#include <string>
#include <vector>
#include <functional>
#include "backend/kernel_compiler/gpu/data/dataset_utils.h"
#include "backend/kernel_compiler/gpu/trt/trt_utils.h"

namespace mindspore {
namespace kernel {
const std::vector<size_t> &TrtKernel::GetInputSizeList() const { return input_size_list_; }
const std::vector<size_t> &TrtKernel::GetOutputSizeList() const { return output_size_list_; }
const std::vector<size_t> &TrtKernel::GetWorkspaceSizeList() const { return workspace_size_list_; }

bool TrtKernel::Init(const CNodePtr &kernel_node) {
  size_t input_num = AnfAlgo::GetInputTensorNum(kernel_node);
  for (size_t i = 0; i < input_num; i++) {
    auto input_shape = AnfAlgo::GetInputDeviceShape(kernel_node, i);
    auto type_id = AnfAlgo::GetInputDeviceDataType(kernel_node, i);
    size_t unit_size = UnitSizeInBytes(type_id);
    auto size_in_byte = std::accumulate(input_shape.begin(), input_shape.end(), unit_size, std::multiplies<size_t>());
    input_size_list_.push_back(size_in_byte);
  }

  size_t output_num = AnfAlgo::GetOutputTensorNum(kernel_node);
  for (size_t j = 0; j < output_num; j++) {
    auto output_shape = AnfAlgo::GetInputDeviceShape(kernel_node, j);
    auto type_id = AnfAlgo::GetInputDeviceDataType(kernel_node, j);
    size_t unit_size = UnitSizeInBytes(type_id);
    auto size_in_byte = std::accumulate(output_shape.begin(), output_shape.end(), unit_size, std::multiplies<size_t>());
    input_size_list_.push_back(size_in_byte);
  }

  device_buffer_.reserve(input_num + output_num);
  serialize_ = GetAttr<std::string>(kernel_node, "serialize_model");

  auto logger = Singleton<TrtLogger>::Instance();
  runtime_ = TrtPtr(nvinfer1::createInferRuntime(logger));
  engine_ = TrtPtr(runtime_->deserializeCudaEngine(serialize_.c_str(), serialize_.size(), nullptr));
  context_ = TrtPtr(engine_->createExecutionContext());
  return true;
}

bool TrtKernel::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &,
                       const std::vector<AddressPtr> &outputs, void *stream) {
  if (inputs.size() + outputs.size() != device_buffer_.size()) {
    MS_LOG(EXCEPTION) << "Inputs and outputs num not match. Got: " << inputs.size() + outputs.size()
                      << ", expect: " << device_buffer_.size();
  }

  for (auto in : inputs) {
    device_buffer_.push_back(in->addr);
  }

  for (auto out : outputs) {
    device_buffer_.push_back(out->addr);
  }

  context_->enqueueV2(device_buffer_.data(), reinterpret_cast<cudaStream_t>(stream), nullptr);
  return true;
}
}  // namespace kernel
}  // namespace mindspore
