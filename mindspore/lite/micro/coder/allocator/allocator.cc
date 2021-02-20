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

#include "coder/allocator/allocator.h"
#include <string>
#include <map>
#include "coder/allocator/memory_manager.h"
#include "coder/opcoders/op_coder.h"

namespace mindspore::lite::micro {
void MemoryAllocator::Free() {
  for (auto &item : packed_weights_addr_) {
    Tensor *tensor = item.first;
    delete tensor;
    tensor = nullptr;
  }
  packed_weights_addr_.clear();
  for (auto &item : allocated_) {
    free(item);
    item = nullptr;
  }
  allocated_.clear();
}

void *MemoryAllocator::Malloc(TypeId type_id, size_t size, MallocType type) {
  if (size == 0 && size >= UINT_MAX) {
    return nullptr;
  }
  if (type != kWorkspace) {
    return MallocWeightTensor(type_id, size, type);
  }
  void *buffer = malloc(size);
  if (buffer == nullptr) {
    MS_LOG(ERROR) << "malloc memory failed";
    return nullptr;
  }
  node_workspaces_.push_back({buffer, size});
  allocated_.push_back(buffer);
  return buffer;
}

void *MemoryAllocator::MallocWeightTensor(TypeId type_id, size_t size, MallocType type) {
  static const std::map<TypeId, size_t> size_map = {{kNumberTypeFloat32, sizeof(float)},
                                                    {kNumberTypeInt32, sizeof(int)},
                                                    {kNumberTypeInt32, sizeof(int32_t)},
                                                    {kNumberTypeInt16, sizeof(int16_t)},
                                                    {kNumberTypeInt8, sizeof(int8_t)}};
  auto item = size_map.find(type_id);
  MS_CHECK_TRUE_RET_NULL(item != size_map.end(), "unsupported type idnex");
  size_t type_size = item->second;
  std::vector<int> shape = {1, static_cast<int>(size / type_size)};
  auto cate = type == kOfflinePackWeight ? Tensor::Category::CONST_TENSOR : Tensor::Category::VAR;
  Tensor *weight = new (std::nothrow) lite::Tensor(type_id, shape, schema::Format_NHWC, cate);
  MS_CHECK_PTR_RET_NULL(weight);
  std::string runtime_addr = weight_name_ + std::to_string(weight_index_++);
  packed_weights_addr_.insert(std::make_pair(weight, runtime_addr));
  if (type == kOfflinePackWeight) {
    saved_weights_addr_.insert(std::make_pair(runtime_addr, weight));
  }
  MS_CHECK_RET_CODE_RET_NULL(weight->MallocData(), "weight malloc data failed!");
  return weight->data_c();
}

void MemoryAllocator::SetRuntimeAddrs(const std::string &input_name, const std::string &buffer_name,
                                      const std::string &weight_name) {
  input_name_ = input_name;
  buffer_name_ = buffer_name;
  weight_name_ = weight_name;
}

void MemoryAllocator::EnableNext() {
  nodes_workspaces_.push_back(node_workspaces_);
  node_workspaces_.clear();
}

void MemoryAllocator::AssignOriginWeights(const std::vector<std::unique_ptr<OperatorCoder>> &nodes) {
  for (const auto &node : nodes) {
    std::vector<Tensor *> node_inputs = node->input_tensors();
    std::for_each(node_inputs.begin(), node_inputs.end(), [&](Tensor *tensor) {
      if (tensor->category() != Tensor::Category::CONST_TENSOR) {
        return;
      }
      std::string runtime_addr = weight_name_ + std::to_string(weight_index_);
      origin_weights_addr_.insert(std::make_pair(tensor, runtime_addr));
      weight_index_++;
    });
  }
}

int MemoryAllocator::AssignTensors(const std::vector<std::unique_ptr<OperatorCoder>> &nodes) {
  if (nodes.size() != nodes_workspaces_.size()) {
    MS_LOG(ERROR) << "node info is mismatch, node: " << nodes.size() << "workspaces: " << nodes_workspaces_.size();
    return RET_ERROR;
  }
  std::vector<std::unique_ptr<NodeInfo>> nodes_info;
  for (size_t i = 0; i < nodes.size(); ++i) {
    auto &node = nodes[i];
    auto workspaces = nodes_workspaces_[i];
    auto node_info = std::make_unique<NodeInfo>(node->ID(), node->input_tensors(), node->output_tensors(), workspaces);
    nodes_info.push_back(std::move(node_info));
  }
  auto manager = std::make_unique<MemoryManager>();
  int ret = manager->AssignMemory(nodes_info);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "assign memory failed";
    return RET_ERROR;
  }
  total_buffer_size_ = manager->GetAllocatedSize();
  std::map<void *, size_t> offsets = manager->variables_offset();
  std::for_each(offsets.begin(), offsets.end(), [&](const std::pair<void *, size_t> &p) {
    variable_offset_.insert(std::make_pair(p.first, buffer_name_ + std::to_string(p.second)));
  });
  return RET_OK;
}

int MemoryAllocator::Assign(const std::vector<Tensor *> &inputs,
                            const std::vector<std::unique_ptr<OperatorCoder>> &nodes) {
  // assign graph inputs
  size_t num = inputs.size();
  for (size_t i = 0; i < num; ++i) {
    inputs_addr_.insert(std::make_pair(inputs.at(i), input_name_ + std::to_string(i)));
  }
  AssignOriginWeights(nodes);
  return AssignTensors(nodes);
}
}  // namespace mindspore::lite::micro
