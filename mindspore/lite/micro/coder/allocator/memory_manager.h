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

#ifndef MINDSPORE_LITE_MICRO_CODER_MEMORY_MANAGER_H_
#define MINDSPORE_LITE_MICRO_CODER_MEMORY_MANAGER_H_

#include <map>
#include <string>
#include <vector>
#include <memory>
#include <utility>
#include "src/tensor.h"

namespace mindspore::lite::micro {
typedef struct {
  void *addr_;
  size_t size_;
} Workspace;

enum Status { kUnused = 0, kReused = 1 };
class Membuf {
 public:
  Membuf(Status status, size_t size, size_t offset) : status_(status), size_(size), offset_(offset) {}
  Membuf(void *key, Status status, size_t size, size_t offset)
      : key_(key), status_(status), size_(size), offset_(offset) {}
  ~Membuf() = default;
  void *key_ = nullptr;
  Status status_;
  size_t size_;
  size_t offset_;
};
using MembufPtr = std::shared_ptr<Membuf>;

class NodeInfo {
 public:
  NodeInfo(const std::string &name, const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs,
           const std::vector<Workspace> &workspaces)
      : name_(name), inputs_(inputs), outputs_(outputs), workspaces_(workspaces) {}
  std::string name() { return name_; }
  std::vector<Tensor *> inputs() { return inputs_; }
  std::vector<Tensor *> outputs() { return outputs_; }
  std::vector<Workspace> workspaces() { return workspaces_; }

 private:
  std::string name_;
  std::vector<Tensor *> inputs_;
  std::vector<Tensor *> outputs_;
  std::vector<Workspace> workspaces_;
};

class MemoryManager {
 public:
  MemoryManager() = default;
  ~MemoryManager() = default;

  int AssignMemory(const std::vector<std::unique_ptr<NodeInfo>> &nodes);
  std::map<void *, size_t> variables_offset() { return variables_offset_; }
  size_t GetAllocatedSize() const;

 private:
  void ReleaseInputs(const std::unique_ptr<NodeInfo> &node);
  void SplitMembuf(size_t index, size_t size);
  void MergeMembuf();
  void Assign(void *key, size_t size);
  void AssignNewMembuf(void *key, size_t size);
  void ReuseExistedMembuf(size_t index, void *key, size_t size);

 private:
  std::vector<MembufPtr> membuf_list_;
  std::vector<std::pair<size_t, std::vector<MembufPtr>>> all_membuf_list_info_;
  std::map<void *, size_t> variables_offset_;
};

}  // namespace mindspore::lite::micro
#endif  // MINDSPORE_LITE_MICRO_CODER_MEMORY_MANAGER_H_
