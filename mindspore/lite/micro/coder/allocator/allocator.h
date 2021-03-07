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

#ifndef MINDSPORE_LITE_MICRO_CODER_MEMORY_ALLOCATOR_H_
#define MINDSPORE_LITE_MICRO_CODER_MEMORY_ALLOCATOR_H_
#include <map>
#include <vector>
#include <memory>
#include <utility>
#include <string>
#include "coder/allocator/memory_manager.h"
#include "coder/log.h"
#include "coder/utils/type_cast.h"
#include "src/tensor.h"
#include "src/common/log_adapter.h"

namespace mindspore::lite::micro {
/*
 * kOfflinePackWeight, pack weight tensor data when opcode Prepare
 * kOnlinePackWeight, pack weight tensor data when WeightInit function before the Inference
 */
enum MallocType { kOfflinePackWeight = 0, kOnlinePackWeight = 1, kWorkspace = 2 };
inline std::string wrap(const std::string &a) { return "(" + a + ")"; }
/*
 *  while using Malloc(size, kOnlinePackWeight), the size is actually not necessary,
 *  it could be any value that is a multiple of sizeof(T)
 *  it just need a size, so we set kOnlineSize to avoid magic number.
 */
const int kOnlineSize = 4;

class OperatorCoder;
class MemoryAllocator {
 public:
  static MemoryAllocator *GetInstance() {
    static MemoryAllocator allocator;
    return &allocator;
  }

  MemoryAllocator(const MemoryAllocator &) = delete;
  MemoryAllocator &operator=(const MemoryAllocator &) = delete;

  /*
   * assign model's input, original weights and all tensors memory addr
   */
  int Assign(const std::vector<Tensor *> &inputs, const std::vector<std::unique_ptr<OperatorCoder>> &nodes);
  /*
   * malloc new weight or bias at Prepare
   * in view of weight, bias and workspace
   */
  void *Malloc(TypeId type_id, size_t size, MallocType type);
  /*
   * allocator holds the space malloced by opcoders, will free before session coder destroy
   */
  void Free();
  /*
   * Record Runtime's addrs of model
   */
  void SetRuntimeAddrs(const std::string &input_name, const std::string &buffer_name, const std::string &weight_name);
  /*
   * get the actual runtime address with it's type,
   * including tensor, workspace
   */
  template <typename T>
  std::string GetRuntimeAddr(T t, bool is_const = false) {
    if (!t) {
      return "NULL";
    }
    std::string type_info = is_const ? "const " : "";
    std::string type_name;
    if (std::type_index(typeid(T)) == std::type_index(typeid(Tensor *))) {
      type_name = GetTensorDataType(reinterpret_cast<Tensor *>(t)->data_type()) + " *";
    } else {
      type_name = GetVariableTypeName<T>();
    }
    type_info = wrap(type_info + type_name);

    void *variable = reinterpret_cast<void *>(t);
    auto item = inputs_addr_.find(variable);
    if (item != inputs_addr_.end()) {
      return type_info + item->second;
    }
    item = variable_offset_.find(variable);
    if (item != variable_offset_.end()) {
      return type_info + wrap(item->second);
    }
    // find variable in weights map
    auto iter =
      std::find_if(packed_weights_addr_.begin(), packed_weights_addr_.end(),
                   [&variable](const std::pair<Tensor *, std::string> &a) { return variable == (a.first)->data_c(); });
    if (iter != packed_weights_addr_.end()) {
      return iter->second;
    }
    // origin weight
    iter = std::find_if(origin_weights_addr_.begin(), origin_weights_addr_.end(),
                        [&variable](const std::pair<Tensor *, std::string> &a) { return variable == a.first; });
    if (iter != origin_weights_addr_.end()) {
      saved_weights_addr_.insert(std::make_pair(iter->second, reinterpret_cast<Tensor *>(variable)));
      return iter->second;
    }
    MS_LOG(ERROR) << "uninitialized memory";
    return "";
  }

  /**
   * @return weight tensor map
   */
  std::map<std::string, Tensor *> saved_weights() const { return saved_weights_addr_; }
  std::map<Tensor *, std::string> packed_weights() const { return packed_weights_addr_; }

  size_t total_buffer_size() const { return total_buffer_size_; }
  void EnableNext();

 private:
  void *MallocWeightTensor(TypeId type_id, size_t size, MallocType type);
  void AssignOriginWeights(const std::vector<std::unique_ptr<OperatorCoder>> &nodes);
  int AssignTensors(const std::vector<std::unique_ptr<OperatorCoder>> &nodes);

 private:
  MemoryAllocator() = default;
  ~MemoryAllocator() = default;

  std::map<void *, std::string> variable_offset_;
  size_t total_buffer_size_{0};
  size_t weight_index_{0};

  std::vector<void *> allocated_;
  std::map<std::string, Tensor *> saved_weights_addr_;
  std::map<Tensor *, std::string> origin_weights_addr_;
  std::map<Tensor *, std::string> packed_weights_addr_;
  std::map<void *, std::string> inputs_addr_;

  std::vector<std::vector<Workspace>> nodes_workspaces_;
  std::vector<Workspace> node_workspaces_;

  std::string input_name_;
  std::string buffer_name_;
  std::string weight_name_;
};
}  // namespace mindspore::lite::micro
#endif  // MINDSPORE_LITE_MICRO_CODER_MEMORY_ALLOCATOR_H_
