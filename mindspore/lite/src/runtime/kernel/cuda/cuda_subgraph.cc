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

#include <set>
#include <map>
#include <utility>
#include <iomanip>
#include "include/errorcode.h"
#include "src/common/utils.h"
#include "src/runtime/kernel/cuda/cuda_kernel.h"
#include "src/runtime/kernel/cuda/cuda_subgraph.h"
#include "src/runtime/gpu/cuda/cuda_utils.h"

namespace mindspore::kernel {
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
CudaSubGraph::~CudaSubGraph() {
  if (default_cuda_exec_conext_ != nullptr) {
    default_cuda_exec_conext_->destroy();
  }
  if (cuda_engine_ != nullptr) {
    cuda_engine_->destroy();
  }
  if (cuda_network_ != nullptr) {
    cuda_network_->destroy();
  }
  if (cuda_tensor_bindings_ != nullptr) {
    delete[] cuda_tensor_bindings_;
  }
}

int CudaSubGraph::InputTensorsTranslate() {
  for (auto in_tensor : in_tensors_) {
    auto cuda_dtype = lite::cuda::GetCudaTypeByMsType(in_tensor->data_type());
    if (static_cast<int>(cuda_dtype) == -1) {
      MS_LOG(ERROR) << "Unsupported input data type " << in_tensor->data_type();
      return RET_ERROR;
    }
    auto in_cuda_tensor = cuda_network_->addInput(in_tensor->tensor_name().c_str(), cuda_dtype,
                                                  lite::cuda::GetCudaDimsByMsShape(in_tensor->shape()));
    if (in_tensor->shape().size() == 4) {
      auto shuffle_layer = cuda_network_->addShuffle(*in_cuda_tensor);
      static nvinfer1::Permutation nhwc2nchw{0, 3, 1, 2};
      shuffle_layer->setFirstTranspose(nhwc2nchw);
      in_cuda_tensor = shuffle_layer->getOutput(0);
    } else if (in_tensor->shape().size() == 3) {
      static nvinfer1::Permutation nhc2nch{0, 2, 1};
      auto shuffle_layer = cuda_network_->addShuffle(*in_cuda_tensor);
      shuffle_layer->setFirstTranspose(nhc2nch);
      in_cuda_tensor = shuffle_layer->getOutput(0);
    }
    ms_cuda_tensor_map_.insert(std::make_pair(in_tensor, in_cuda_tensor));
  }
  return RET_OK;
}

int CudaSubGraph::OutputTensorsTranslate() {
  for (auto tensor : out_tensors_) {
    auto out_cuda_tensor = ms_cuda_tensor_map_.find(tensor)->second;
    if (tensor->shape().size() == 4) {
      static nvinfer1::Permutation nchw2nhwc{0, 2, 3, 1};
      auto shuffle_layer = cuda_network_->addShuffle(*out_cuda_tensor);
      shuffle_layer->setFirstTranspose(nchw2nhwc);
      out_cuda_tensor = shuffle_layer->getOutput(0);
    } else if (tensor->shape().size() == 4) {
      static nvinfer1::Permutation nch2nhc{0, 2, 1};
      auto shuffle_layer = cuda_network_->addShuffle(*out_cuda_tensor);
      shuffle_layer->setFirstTranspose(nch2nhc);
      out_cuda_tensor = shuffle_layer->getOutput(0);
    }
    out_cuda_tensor->setName(tensor->tensor_name().c_str());
    cuda_network_->markOutput(*out_cuda_tensor);
  }

  // Debug: mark middle kernel out tensor as output
  if (cuda_runtime_->IsDebug()) {
    for (auto node : nodes_) {
      for (auto tensor : node->out_tensors()) {
        auto out_cuda_tensor = ms_cuda_tensor_map_.find(tensor)->second;
        out_cuda_tensor->setName(tensor->tensor_name().c_str());
        cuda_network_->markOutput(*out_cuda_tensor);
      }
    }
  }
  return RET_OK;
}

int CudaSubGraph::Prepare() {
  nvinfer1::NetworkDefinitionCreationFlags net_work_flags =
    1U << static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
  cuda_network_ = cuda_runtime_->GetBuilder()->createNetworkV2(net_work_flags);
  if (cuda_network_ == nullptr) {
    MS_LOG(ERROR) << "Create cuda network failed.";
    return RET_ERROR;
  }
  if (in_tensors_[0]->tensor_name().empty()) {
    for (size_t i = 0; i < in_tensors_.size(); i++) {
      in_tensors_[i]->set_tensor_name("input" + std::to_string(i));
    }
    for (size_t i = 0; i < out_tensors_.size(); i++) {
      out_tensors_[i]->set_tensor_name("output" + std::to_string(i));
    }
  }

  auto ret = InputTensorsTranslate();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "InputTensors Translate failed.";
    return ret;
  }

  for (auto kernel : nodes_) {
    auto cuda_kernel = reinterpret_cast<CudaKernel *>(kernel);
    ret = cuda_kernel->Prepare();
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "kernel " << cuda_kernel->name() << " prepare failed.";
      return ret;
    }
    // need support multi layer outputs
    auto output_layer = cuda_kernel->AddToQueue(cuda_network_, ms_cuda_tensor_map_);
    if (output_layer == nullptr) {
      MS_LOG(ERROR) << "Create cuda layer failed for kernel " << kernel->name();
      return RET_ERROR;
    }
    int out_number = cuda_kernel->out_tensors().size();
    if (output_layer->getNbOutputs() != out_number) {
      MS_LOG(ERROR) << "cuda kernel " << cuda_kernel->name() << "output number is not equal to cuda layer";
      return RET_ERROR;
    }
    for (int i = 0; i < out_number; i++) {
      ms_cuda_tensor_map_.insert(std::make_pair(cuda_kernel->out_tensors()[i], output_layer->getOutput(i)));
    }
  }

  ret = OutputTensorsTranslate();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "OutputTensors Translate failed.";
    return ret;
  }

  // Build enginee
  auto config = cuda_runtime_->GetBuilder()->createBuilderConfig();
  config->setMaxWorkspaceSize((static_cast<uint32_t>(1) << 31));
  cuda_engine_ = cuda_runtime_->GetBuilder()->buildEngineWithConfig(*cuda_network_, *config);
  config->destroy();
  cuda_network_->destroy();
  cuda_network_ = nullptr;
  if (cuda_engine_ == nullptr) {
    MS_LOG(ERROR) << "cuda build engine failed, please check error message.";
    return RET_ERROR;
  }
  // we can release host weight mem here
  int binding_num = cuda_engine_->getNbBindings();
  cuda_tensor_bindings_ = new (std::nothrow) void *[binding_num];
  if (cuda_tensor_bindings_ == nullptr) {
    MS_LOG(ERROR) << "malloc tensor binding array failed.";
    return RET_ERROR;
  }
  default_cuda_exec_conext_ = cuda_engine_->createExecutionContext();
  return RET_OK;
}

int CudaSubGraph::ReSize() { return RET_ERROR; }

int CudaSubGraph::Run() {
  for (auto tensor : in_tensors_) {
    cuda_runtime_->SyncMemInHostAndDevice(tensor, true);
  }
  auto ret = default_cuda_exec_conext_->enqueueV2(cuda_tensor_bindings_,
                                                  cuda_runtime_->GetCudaDevice()->GetCudaStream(), nullptr);
  if (!ret) {
    MS_LOG(ERROR) << "enqueue failed";
    return RET_ERROR;
  }
  for (auto tensor : out_tensors_) {
    cuda_runtime_->SyncMemInHostAndDevice(tensor, false);
  }
  cuda_runtime_->SyncQueue();
  if (cuda_runtime_->IsDebug()) {
    PrintData();
  }
  return RET_OK;
}

int CudaSubGraph::PreProcess() {
  for (auto tensor : in_tensors_) {
    auto device_ptr = cuda_runtime_->MallocDeviceMem(tensor);
    if (device_ptr == nullptr) {
      MS_LOG(ERROR) << "Malloc device memory failed.";
      return RET_ERROR;
    }
    int index = cuda_engine_->getBindingIndex(tensor->tensor_name().c_str());
    cuda_tensor_bindings_[index] = device_ptr;
  }
  for (auto node : nodes_) {
    for (auto tensor : node->out_tensors()) {
      MS_ASSERT(tensor != nullptr);
      bool is_out_tensor = std::find(out_tensors_.begin(), out_tensors_.end(), tensor) != out_tensors_.end();
      if (!is_out_tensor && !cuda_runtime_->IsDebug()) continue;
      if (tensor->ElementsNum() >= lite::MAX_MALLOC_SIZE / static_cast<int>(sizeof(int64_t))) {
        MS_LOG(ERROR) << "The size of output tensor is too big";
        return RET_ERROR;
      }
      auto ret = tensor->MallocData();
      tensor->set_allocator(cuda_runtime_->GetAllocator());
      if (ret != RET_OK) {
        MS_LOG(ERROR) << "MallocData failed";
        return ret;
      }
      auto device_ptr = cuda_runtime_->MallocDeviceMem(tensor);
      if (device_ptr == nullptr) {
        MS_LOG(ERROR) << "Malloc device memory failed.";
        return RET_ERROR;
      }
      int index = cuda_engine_->getBindingIndex(tensor->tensor_name().c_str());
      cuda_tensor_bindings_[index] = device_ptr;
    }
  }

  return RET_OK;
}

int CudaSubGraph::PostProcess() {
  for (auto *output : this->out_tensors()) {
    MS_ASSERT(output != nullptr);
    output->ResetRefCount();
  }
  return FreeInWorkTensor();
}

void PrintNHWCbyNCHWData(float *data, int N, int H, int W, int C, int max = 100) {
  for (int n = 0; n < N; n++) {
    for (int h = 0; h < H; h++) {
      for (int w = 0; w < W; w++) {
        for (int c = 0; c < C; c++) {
          if ((((n * H + h) * W + w) * C + c) < max)
            std::cout << std::setprecision(5) << std::fixed << data[((n * C + c) * H + h) * W + w] << ",";
        }
      }
    }
  }
}

void CudaSubGraph::PrintData() {
  for (auto node : nodes_) {
    auto tensor = node->out_tensors()[0];
    auto ret = cuda_runtime_->SyncMemInHostAndDevice(tensor, false, true);
    if (ret == RET_OK) {
      std::cout << node->name() << ":";
      auto host_data = reinterpret_cast<float *>(tensor->data_c());
      if (tensor->shape().size() == 4) {
        PrintNHWCbyNCHWData(host_data, tensor->shape()[0], tensor->shape()[1], tensor->shape()[2], tensor->shape()[3]);
      } else if (tensor->shape().size() == 3) {
        PrintNHWCbyNCHWData(host_data, tensor->shape()[0], 1, tensor->shape()[1], tensor->shape()[2]);
      } else if (tensor->shape().size() == 2) {
        PrintNHWCbyNCHWData(host_data, tensor->shape()[0], 1, 1, tensor->shape()[1]);
      }
      std::cout << std::endl;
    }
  }
}
}  // namespace mindspore::kernel
