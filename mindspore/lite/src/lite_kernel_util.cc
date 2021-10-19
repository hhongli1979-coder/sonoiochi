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

#include "src/lite_kernel_util.h"
#include <queue>
#include <unordered_map>
#include <algorithm>
#include <set>
#include "src/sub_graph_kernel.h"

namespace mindspore::kernel {
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;

std::unordered_map<lite::Tensor *, kernel::LiteKernel *> LiteKernelUtil::TensorPreKernel(
  const std::vector<kernel::LiteKernel *> &kernels) {
  std::unordered_map<lite::Tensor *, kernel::LiteKernel *> tensor_pre_kernel;
  for (auto *kernel : kernels) {
    for (auto *tensor : kernel->out_tensors()) {
      tensor_pre_kernel[tensor] = kernel;
    }
  }
  return tensor_pre_kernel;
}

std::unordered_map<lite::Tensor *, std::vector<kernel::LiteKernel *>> LiteKernelUtil::TensorPostKernels(
  const std::vector<kernel::LiteKernel *> &kernels) {
  std::unordered_map<lite::Tensor *, std::vector<kernel::LiteKernel *>> tensor_post_kernels;
  for (auto *kernel : kernels) {
    for (auto *tensor : kernel->in_tensors()) {
      (tensor_post_kernels[tensor]).push_back(kernel);
    }
  }
  return tensor_post_kernels;
}

std::vector<lite::Tensor *> LiteKernelUtil::SubgraphAllNonConstTensors(
  const std::vector<kernel::LiteKernel *> &kernels) {
  std::vector<lite::Tensor *> all_tensors{};
  std::set<lite::Tensor *> all_tensors_set{};
  for (auto kernel : kernels) {
    for (auto input : kernel->in_tensors()) {
      if (input->IsConst()) {
        continue;
      }
      if (all_tensors_set.find(input) != all_tensors_set.end()) {
        continue;
      }
      all_tensors.push_back(input);
      all_tensors_set.insert(input);
    }
    for (auto output : kernel->out_tensors()) {
      if (all_tensors_set.find(output) != all_tensors_set.end()) {
        continue;
      }
      all_tensors.push_back(output);
      all_tensors_set.insert(output);
    }
  }
  return all_tensors;
}

std::vector<kernel::LiteKernel *> LiteKernelUtil::SubgraphInputNodes(const std::vector<kernel::LiteKernel *> &kernels) {
  std::vector<kernel::LiteKernel *> input_nodes;
  auto subgraph_inputs = SubgraphInputTensors(kernels);
  std::unordered_map<lite::Tensor *, std::vector<kernel::LiteKernel *>> tensor_post_kernels =
    LiteKernelUtil::TensorPostKernels(kernels);
  for (auto input : subgraph_inputs) {
    if (tensor_post_kernels.find(input) == tensor_post_kernels.end()) {
      continue;
    }
    std::copy(tensor_post_kernels[input].begin(), tensor_post_kernels[input].end(), std::back_inserter(input_nodes));
  }
  return input_nodes;
}

std::vector<kernel::LiteKernel *> LiteKernelUtil::SubgraphOutputNodes(
  const std::vector<kernel::LiteKernel *> &kernels) {
  std::vector<kernel::LiteKernel *> output_nodes;
  auto subgraph_outputs = SubgraphOutputTensors(kernels);
  std::unordered_map<lite::Tensor *, kernel::LiteKernel *> tensor_pre_kernel = LiteKernelUtil::TensorPreKernel(kernels);
  for (auto output : subgraph_outputs) {
    if (tensor_pre_kernel.find(output) == tensor_pre_kernel.end()) {
      continue;
    }
    output_nodes.push_back(tensor_pre_kernel[output]);
  }
  return output_nodes;
}

std::vector<lite::Tensor *> LiteKernelUtil::SubgraphInputTensors(const std::vector<kernel::LiteKernel *> &kernels) {
  std::unordered_map<lite::Tensor *, kernel::LiteKernel *> tensor_pre_kernel = LiteKernelUtil::TensorPreKernel(kernels);
  std::vector<lite::Tensor *> all_tensors = LiteKernelUtil::SubgraphAllNonConstTensors(kernels);
  std::vector<lite::Tensor *> input_tensors;
  for (auto tensor : all_tensors) {
    if (tensor->IsGraphInput()) {
      input_tensors.push_back(tensor);
      continue;
    }
    if (tensor_pre_kernel.find(tensor) == tensor_pre_kernel.end()) {
      input_tensors.push_back(tensor);
    }
  }
  return input_tensors;
}

std::vector<lite::Tensor *> LiteKernelUtil::SubgraphOutputTensors(const std::vector<kernel::LiteKernel *> &kernels) {
  std::unordered_map<lite::Tensor *, std::vector<kernel::LiteKernel *>> tensor_post_kernels =
    LiteKernelUtil::TensorPostKernels(kernels);
  std::vector<lite::Tensor *> all_tensors = LiteKernelUtil::SubgraphAllNonConstTensors(kernels);
  std::vector<lite::Tensor *> output_tensors;
  for (auto tensor : all_tensors) {
    if (tensor->IsGraphOutput()) {
      output_tensors.push_back(tensor);
      continue;
    }
    if (tensor_post_kernels.find(tensor) == tensor_post_kernels.end()) {
      output_tensors.push_back(tensor);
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

void LiteKernelUtil::InitTensorInitRefCount(const std::vector<kernel::LiteKernel *> &kernels) {
  for (auto *kernel : kernels) {
    kernel->InitOutTensorInitRefCount(&kernels);
  }
}

int LiteKernelUtil::SetInput(const LiteKernel &kernelMod, const std::vector<lite::Tensor *> &inputs) { return -1; }

#ifndef CONTROLFLOW_TENSORLIST_CLIP
bool LiteKernelUtil::IsSwitchCall(kernel::LiteKernel *kernel) {
#ifndef DELEGATE_CLIP
  if (kernel->desc().arch == kernel::kDelegate) {
    return false;
  }
#endif
  auto *subgraph_kernel = reinterpret_cast<kernel::SubGraphKernel *>(kernel);
  if (subgraph_kernel == nullptr) {
    return false;
  }
  for (auto &node : subgraph_kernel->nodes()) {
    if (node->type() == schema::PrimitiveType_Switch &&
        InputsContainsSpecificNode(node, schema::PrimitiveType_PartialFusion) && node->out_kernels().size() == 1 &&
        node->out_kernels().front()->type() == schema::PrimitiveType_Call) {
      return true;
    }
  }

  return false;
}
#endif

kernel::LiteKernel *LiteKernelUtil::GetInputsSpecificNode(const kernel::LiteKernel *kernel,
                                                          const schema::PrimitiveType &primitive_type) {
  for (auto input : kernel->in_kernels()) {
    if (input->type() == primitive_type) {
      return input;
    }
  }
  return nullptr;
}

bool LiteKernelUtil::InputsContainsSpecificNode(const kernel::LiteKernel *kernel,
                                                const schema::PrimitiveType &primitive_type) {
  if (GetInputsSpecificNode(kernel, primitive_type)) {
    return true;
  }
  return false;
}

void LiteKernelUtil::FindAllInoutKernels(const std::vector<kernel::LiteKernel *> &kernels) {
  std::unordered_map<lite::Tensor *, kernel::LiteKernel *> tensor_pre_kernel = LiteKernelUtil::TensorPreKernel(kernels);
  std::unordered_map<lite::Tensor *, std::vector<kernel::LiteKernel *>> tensor_post_kernels =
    LiteKernelUtil::TensorPostKernels(kernels);

  for (auto *kernel : kernels) {
    kernel->set_in_kernels({});
    for (auto *tensor : kernel->in_tensors()) {
      auto iter = tensor_pre_kernel.find(tensor);
      if (iter != tensor_pre_kernel.end() && kernel != iter->second) {
        kernel->AddInKernel(iter->second);
      }
    }
    kernel->set_out_kernels({});
    for (auto *tensor : kernel->out_tensors()) {
      auto iter = tensor_post_kernels.find(tensor);
      if (iter != tensor_post_kernels.end()) {
        for (auto *find_kernel : iter->second) {
          if (kernel == find_kernel) {
            continue;
          }
          kernel->AddOutKernel(find_kernel);
        }
      }
    }
  }
}

}  // namespace mindspore::kernel
