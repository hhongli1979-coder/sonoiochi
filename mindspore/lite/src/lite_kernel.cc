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

#include "src/lite_kernel.h"
#include <algorithm>
#include <queue>
#include "src/tensor.h"

namespace mindspore::kernel {
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;

void *LiteKernel::workspace_ = nullptr;

void LiteKernel::AllocWorkspace(size_t size) {
  if (size == 0) return;
  workspace_ = malloc(size);
  if (workspace_ == nullptr) {
    MS_LOG(ERROR) << "fail to alloc " << size;
  }
}

void LiteKernel::FreeWorkspace() {
  free(workspace_);
  workspace_ = nullptr;
}

void LiteKernel::InitOutTensorRefCount() {
  for (auto *tensor : this->out_tensors_) {
    tensor->set_ref_count(this->out_kernels_.size());
  }
}

int LiteKernel::DecOutTensorRefCount() {
  for (auto *tensor : this->out_tensors_) {
    tensor->DecRefCount();
    if (0 >= tensor->ref_count()) {
      auto ret = tensor->FreeData();
      if (0 != ret) {
        MS_LOG(ERROR) << "Free tensor data failed";
        return ret;
      }
    }
  }
  return 0;
}

int LiteKernel::FreeWorkTensor() const {
  for (auto input_kernel : this->in_kernels()) {
    MS_ASSERT(input_kernel != nullptr);
    if (input_kernel->is_model_output()) {
      continue;
    }
    auto ret = input_kernel->DecOutTensorRefCount();
    if (0 != ret) {
      MS_LOG(WARNING) << "DecOutTensorRefCount for kernel" << this->name() << " failed";
    }
  }
  return RET_OK;
}

int LiteKernel::PreProcess() {
  if (!InferShapeDone()) {
    (const_cast<mindspore::lite::PrimitiveC *>(primitive_))->SetInferFlag(true);
    auto ret = (const_cast<mindspore::lite::PrimitiveC *>(primitive_))->InferShape(in_tensors_, out_tensors_);
    if (ret != 0) {
      (const_cast<mindspore::lite::PrimitiveC *>(primitive_))->SetInferFlag(false);
      MS_LOG(ERROR) << "InferShape fail!";
      return ret;
    }
    ret = ReSize();
    if (ret != 0) {
      MS_LOG(ERROR) << "ReSize fail!ret: " << ret;
      return ret;
    }
  }

  auto outputs = this->out_tensors();
  for (auto *output : outputs) {
    MS_ASSERT(output != nullptr);
    output->MallocData();
  }
  return RET_OK;
}

int LiteKernel::Run(const KernelCallBack &before, const KernelCallBack &after) {
  if (before != nullptr) {
    if (!before(TensorVectorCast(this->in_tensors_), TensorVectorCast(this->out_tensors_),
                {this->name_, this->type_str()})) {
      MS_LOG(WARNING) << "run kernel before_callback failed, name: " << this->name_;
    }
  }
  auto ret = Run();
  if (RET_OK != ret) {
    MS_LOG(ERROR) << "run kernel failed, name: " << this->name_;
    return ret;
  }
  if (after != nullptr) {
    if (!after(TensorVectorCast(this->in_tensors_), TensorVectorCast(this->out_tensors_),
               {this->name_, this->type_str()})) {
      MS_LOG(ERROR) << "run kernel after_callback failed, name: " << this->name_;
    }
  }
  return RET_OK;
}

std::string LiteKernel::ToString() const {
  std::ostringstream oss;
  oss << "LiteKernel: " << this->name_;
  oss << ", Type: " << this->type_str();
  oss << ", " << this->in_tensors_.size() << " InputTensors:";
  for (auto tensor : in_tensors_) {
    oss << " " << tensor;
  }
  oss << ", " << this->out_tensors_.size() << " OutputTensors:";
  for (auto tensor : out_tensors_) {
    oss << " " << tensor;
  }
  oss << ", " << this->in_kernels_.size() << " InputKernels:";
  for (auto in_kernel : in_kernels_) {
    oss << " " << in_kernel->name_;
  }
  oss << ", " << this->out_kernels_.size() << " OutputKernels:";
  for (auto out_kernel : out_kernels_) {
    oss << " " << out_kernel->name_;
  }
  return oss.str();
}

std::vector<kernel::LiteKernel *> LiteKernelUtil::SubgraphInputKernels(
  const std::vector<kernel::LiteKernel *> &kernels, const std::vector<lite::Tensor *> *graph_inputs) {
  std::vector<kernel::LiteKernel *> input_kernels;
  for (const auto &kernel : kernels) {
    for (const auto &tensor : kernel->in_tensors()) {
      if (std::find(graph_inputs->begin(), graph_inputs->end(), tensor) != graph_inputs->end() &&
          std::find(input_kernels.begin(), input_kernels.end(), kernel) == input_kernels.end()) {
        input_kernels.emplace_back(kernel);
        break;
      }
    }
    for (const auto &in_kernel : kernel->in_kernels()) {
      if (std::find(kernels.begin(), kernels.end(), in_kernel) == kernels.end() &&
          std::find(input_kernels.begin(), input_kernels.end(), kernel) == input_kernels.end()) {
        input_kernels.emplace_back(kernel);
        break;
      }
    }
  }
  return input_kernels;
}

std::vector<kernel::LiteKernel *> LiteKernelUtil::SubgraphOutputKernels(
  const std::vector<kernel::LiteKernel *> &kernels, const std::vector<lite::Tensor *> *graph_outputs) {
  std::vector<kernel::LiteKernel *> output_kernels;
  for (const auto &kernel : kernels) {
    for (const auto &tensor : kernel->out_tensors()) {
      if (std::find(graph_outputs->begin(), graph_outputs->end(), tensor) != graph_outputs->end() &&
          std::find(output_kernels.begin(), output_kernels.end(), kernel) == output_kernels.end()) {
        output_kernels.emplace_back(kernel);
        break;
      }
    }
    for (const auto &out_kernel : kernel->out_kernels()) {
      if (std::find(kernels.begin(), kernels.end(), out_kernel) == kernels.end() &&
          std::find(output_kernels.begin(), output_kernels.end(), kernel) == output_kernels.end()) {
        output_kernels.emplace_back(kernel);
        break;
      }
    }
  }
  return output_kernels;
}

std::vector<lite::Tensor *> LiteKernelUtil::SubgraphInputTensors(const std::vector<kernel::LiteKernel *> &kernels,
                                                                 const std::vector<lite::Tensor *> *graph_inputs) {
  std::vector<lite::Tensor *> input_tensors;
  std::vector<kernel::LiteKernel *> input_kernels = SubgraphInputKernels(kernels, graph_inputs);
  for (const auto &kernel : input_kernels) {
    for (const auto &tensor : kernel->in_tensors()) {
      if (std::find(graph_inputs->begin(), graph_inputs->end(), tensor) != graph_inputs->end() &&
          std::find(input_tensors.begin(), input_tensors.end(), tensor) == input_tensors.end()) {
        input_tensors.emplace_back(tensor);
      }
    }
    for (const auto &in_kernel : kernel->in_kernels()) {
      if (std::find(kernels.begin(), kernels.end(), in_kernel) != kernels.end()) {
        continue;
      }
      const auto &out_tensors = in_kernel->out_tensors();
      for (const auto &tensor : kernel->in_tensors()) {
        if (std::find(out_tensors.begin(), out_tensors.end(), tensor) != out_tensors.end() &&
            std::find(input_tensors.begin(), input_tensors.end(), tensor) == input_tensors.end()) {
          input_tensors.emplace_back(tensor);
        }
      }
    }
  }
  return input_tensors;
}

std::vector<lite::Tensor *> LiteKernelUtil::SubgraphOutputTensors(const std::vector<kernel::LiteKernel *> &kernels,
                                                                  const std::vector<lite::Tensor *> *graph_outputs) {
  std::vector<lite::Tensor *> output_tensors;
  std::vector<kernel::LiteKernel *> output_kernels = SubgraphOutputKernels(kernels, graph_outputs);
  for (const auto &kernel : output_kernels) {
    for (const auto &tensor : kernel->out_tensors()) {
      if (std::find(graph_outputs->begin(), graph_outputs->end(), tensor) != graph_outputs->end() &&
          std::find(output_tensors.begin(), output_tensors.end(), tensor) == output_tensors.end()) {
        output_tensors.emplace_back(tensor);
      }
    }
    for (const auto &out_kernel : kernel->out_kernels()) {
      if (std::find(kernels.begin(), kernels.end(), out_kernel) != kernels.end()) {
        continue;
      }
      const auto &in_tensors = out_kernel->in_tensors();
      for (const auto &tensor : kernel->out_tensors()) {
        if (std::find(in_tensors.begin(), in_tensors.end(), tensor) != in_tensors.end() &&
            std::find(output_tensors.begin(), output_tensors.end(), tensor) == output_tensors.end()) {
          output_tensors.emplace_back(tensor);
        }
      }
    }
  }
  return output_tensors;
}

int LiteKernelUtil::TopologicalSortKernels(std::vector<kernel::LiteKernel *> *kernels) {
  auto old_kernels = *kernels;
  kernels->clear();
  std::queue<kernel::LiteKernel *> kernel_queue;
  for (auto kernel : old_kernels) {
    if (kernel->in_kernels().empty()) {
      kernel_queue.push(kernel);
      kernels->emplace_back(kernel);
    }
  }
  while (!kernel_queue.empty()) {
    auto cur_kernel = kernel_queue.front();
    kernel_queue.pop();
    MS_ASSERT(cur_kernel != nullptr);
    auto next_kernels = cur_kernel->out_kernels();
    for (auto next_kernel : next_kernels) {
      auto in_kernels = next_kernel->in_kernels();
      if (lite::IsContain(*kernels, const_cast<kernel::LiteKernel *>(next_kernel))) {
        MS_LOG(ERROR) << "TopologicalSortKernels failed, loop exist";
        return RET_ERROR;
      }
      if (std::all_of(in_kernels.begin(), in_kernels.end(), [&](const kernel::LiteKernel *in_kernel) {
            return lite::IsContain(*kernels, const_cast<kernel::LiteKernel *>(in_kernel));
          })) {
        kernel_queue.push(next_kernel);
      }
    }
  }
  if (kernels->size() != old_kernels.size()) {
    MS_LOG(ERROR) << "TopologicalSortKernels failed, kernels size before sort: " << old_kernels.size()
                  << ", kernels size after sort: " << kernels->size();
    return RET_ERROR;
  }
  return RET_OK;
}

void LiteKernelUtil::InitIOKernels(std::vector<kernel::LiteKernel *> &kernels) {
  for (auto *kernel : kernels) {
    // clean io kernels
    kernel->SetInKernel({});
    kernel->SetOutKernel({});
    // find io kernels
    for (auto *search_kernel : kernels) {
      if (search_kernel == kernel) {
        continue;
      }
      for (auto *tensor : kernel->in_tensors()) {
        if (lite::IsContain(search_kernel->out_tensors(), tensor)) {
          kernel->AddInKernel(search_kernel);
        }
      }
      for (auto *tensor : kernel->out_tensors()) {
        if (lite::IsContain(search_kernel->in_tensors(), tensor)) {
          kernel->AddOutKernel(search_kernel);
        }
      }
    }
  }
}

void LiteKernelUtil::InitTensorRefCount(std::vector<kernel::LiteKernel *> &kernels) {
  for (auto *kernel : kernels) {
    kernel->InitOutTensorRefCount();
  }
}

int LiteKernelUtil::SetInput(LiteKernel &kernelMod, std::vector<lite::Tensor *> inputs) { return -1; }
}  // namespace mindspore::kernel
