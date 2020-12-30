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

#include "cxx_api/graph/gpu/trt/engine_context.h"
#include <cuda_runtime_api.h>
#include "cxx_api/graph/gpu/trt/utils.h"
#include "runtime/device/gpu/gpu_common.h"

namespace mindspore::api::trt {
EngineContext::EngineContext(const std::shared_ptr<nvinfer1::ICudaEngine> &engine)
    : engine_(engine), context_(nullptr), stream_(nullptr) {}

EngineContext::~EngineContext() {
  (void)cudaStreamDestroy(stream_);
  for_each(device_buffer_.begin(), device_buffer_.end(), cudaFree);
}

Status EngineContext::Init() {
  context_ = trt::Object(engine_->createExecutionContext());
  if (context_ == nullptr) {
    MS_LOG(ERROR) << "Failed to create `Tensor-RT ExecutorContext`. Error: ";
    return FAILED;
  }
  auto ret = cudaStreamCreate(&stream_);
  if (ret) {
    MS_LOG(ERROR) << "Failed to create cuda stream. Error: " << ret;
    return FAILED;
  }

  InitDeviceBindingInfo();
  device_buffer_.resize(input_tensors_.size() + output_tensors_.size());
  for (size_t i = 0; i < input_tensors_.size(); ++i) {
    auto ret = cudaMalloc(&device_buffer_[i], input_tensors_[i]->Size());
    if (ret) {
      MS_LOG(ERROR) << "Failed to malloc device memory. Error: " << ret << ", size: " << input_tensors_[i]->Size();
      return FAILED;
    }
  }

  for (size_t j = 0; j < output_tensors_.size(); ++j) {
    const size_t offset = j + input_tensors_.size();
    auto ret = cudaMalloc(&device_buffer_[offset], input_tensors_[j]->Size());
    if (ret) {
      MS_LOG(ERROR) << "Failed to malloc device memory. Error: " << ret << ", size: " << input_tensors_[j]->Size();
      return FAILED;
    }
  }

  return SUCCESS;
}

void EngineContext::GetInputsInfo(std::vector<std::string> *names, std::vector<tensor::TensorPtr> *tensors) const {
  MS_EXCEPTION_IF_NULL(names);
  MS_EXCEPTION_IF_NULL(tensors);
  *names = input_names_;
  *tensors = input_tensors_;
}

void EngineContext::GetOutputsInfo(std::vector<std::string> *names, std::vector<tensor::TensorPtr> *tensors) const {
  MS_EXCEPTION_IF_NULL(names);
  MS_EXCEPTION_IF_NULL(tensors);
  *names = output_names_;
  *tensors = output_tensors_;
}

Status EngineContext::Run(const std::vector<Buffer> &inputs, std::vector<Buffer> *outputs) {
  if (inputs.size() != input_tensors_.size() || outputs->size() != output_tensors_.size()) {
    MS_LOG(ERROR) << "input or output num not consistent. predict input: " << inputs.size()
                  << ", graph input: " << input_tensors_.size() << ", predict output: " << outputs->size()
                  << ", graph output: " << output_tensors_.size();
    return FAILED;
  }

  // fill input
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (inputs[i].DataSize() != input_tensors_[i]->Size()) {
      MS_LOG(ERROR) << "input " << i << " size not consistent. predict input: " << inputs[i].DataSize()
                    << ", graph input: " << input_tensors_[i]->Size();
      return FAILED;
    }
    CHECK_OP_RET_WITH_EXCEPT(
      cudaMemcpyAsync(device_buffer_[i], inputs[i].Data(), inputs[i].DataSize(), cudaMemcpyHostToDevice, stream_),
      "cudaMemcpyAsync failed ");
  }

  auto ret = context_->enqueueV2(&device_buffer_[0], stream_, nullptr);
  if (ret) {
    MS_LOG(ERROR) << "IExecutionContext::enqueueV2 failed.";
    return FAILED;
  }

  // get output
  outputs->clear();
  for (size_t j = 0; j < output_tensors_.size(); ++j) {
    Buffer tmp;
    tmp.ResizeData(output_tensors_[j]->Size());

    auto offset = j + input_tensors_.size();
    CHECK_OP_RET_WITH_EXCEPT(
      cudaMemcpyAsync(device_buffer_[offset], tmp.MutableData(), tmp.DataSize(), cudaMemcpyDeviceToHost, stream_),
      "cudaMemcpyAsync failed ");
    outputs->push_back(tmp);
  }

  CHECK_OP_RET_WITH_EXCEPT(cudaStreamSynchronize(stream_), "cudaStreamSynchronize failed");
  return SUCCESS;
}

void EngineContext::InitDeviceBindingInfo() {
  const auto &binding_num = engine_->getNbBindings();
  for (int i = 0; i < binding_num; ++i) {
    auto name = engine_->getBindingName(i);
    auto trt_dtype = engine_->getBindingDataType(i);
    auto trt_shape = engine_->getBindingDimensions(i);

    auto ms_type = TrtUtils::GetMsDtype(trt_dtype);
    auto ms_shape = TrtUtils::GetMsShape(trt_shape);
    auto ms_tensor = std::make_shared<tensor::Tensor>(ms_type, ms_shape);
    if (engine_->bindingIsInput(i)) {
      input_names_.push_back(name);
      input_tensors_.push_back(ms_tensor);
    } else {
      output_names_.push_back(name);
      output_tensors_.push_back(ms_tensor);
    }
  }
  return;
}

}  // namespace mindspore::api::trt