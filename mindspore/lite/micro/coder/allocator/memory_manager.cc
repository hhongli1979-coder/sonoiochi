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

#include "coder/allocator/memory_manager.h"
#include <vector>
#include "coder/log.h"

namespace mindspore::lite::micro {

static constexpr size_t kDefaultMemAlignSize = 8;
size_t AlignMemorySize(size_t size) {
  return ((size + kDefaultMemAlignSize - 1) / kDefaultMemAlignSize) * kDefaultMemAlignSize;
}

int MemoryManager::AssignMemory(const std::vector<std::unique_ptr<NodeInfo>> &nodes) {
  for (const auto &node : nodes) {
    for (const auto &tensor : node->outputs()) {
      MS_CHECK_PTR(tensor);
      Assign(tensor, tensor->Size());
    }
    for (const auto &workspace : node->workspaces()) {
      Assign(workspace.addr_, workspace.size_);
    }
    ReleaseInputs(node);
  }
  return RET_OK;
}

size_t MemoryManager::GetAllocatedSize() const {
  return membuf_list_.empty() ? 0 : membuf_list_.back()->offset_ + membuf_list_.back()->size_;
}

void MemoryManager::Assign(void *key, size_t size) {
  size = AlignMemorySize(size);
  std::map<size_t, size_t> size_map;
  for (size_t i = 0; i < membuf_list_.size(); ++i) {
    auto membuf = membuf_list_[i];
    auto index = i;
    if (membuf->status_ == kUnused && membuf->size_ >= size) {
      (void)size_map.insert(std::make_pair(membuf->size_, index));
    }
  }
  if (size_map.empty()) {
    AssignNewMembuf(key, size);
  } else {
    size_t membuf_index = size_map.begin()->second;
    ReuseExistedMembuf(membuf_index, key, size);
  }
}

void MemoryManager::ReleaseInputs(const std::unique_ptr<NodeInfo> &node) {
  // release node input and workspace
  auto find_and_free = [&](const void *key) {
    auto item = std::find_if(membuf_list_.begin(), membuf_list_.end(),
                             [key](const MembufPtr &membuf) { return membuf->key_ == key; });
    if (item == membuf_list_.end()) {
      return;
    }
    auto membuf = *item;
    membuf->status_ = kUnused;
  };
  for (const auto &input : node->inputs()) {
    MS_CHECK_PTR_IF_NULL(input);
    if (input->category() != Tensor::VAR && input->data_c() != nullptr) {
      continue;
    }
    input->DecRefCount();
    if (input->ref_count() > 0) {
      continue;
    }
    find_and_free(input);
  }
  for (const auto &workspace : node->workspaces()) {
    find_and_free(workspace.addr_);
  }
  MergeMembuf();
}

void MemoryManager::AssignNewMembuf(void *key, size_t size) {
  MS_LOG(DEBUG) << "assign new membuf: " << size;
  size_t offset = GetAllocatedSize();
  auto membuf = std::make_shared<Membuf>(key, kReused, size, offset);
  membuf_list_.push_back(membuf);
  variables_offset_.insert(std::make_pair(key, offset));
}

void MemoryManager::ReuseExistedMembuf(size_t index, void *key, size_t size) {
  MembufPtr membuf = membuf_list_[index];
  membuf->status_ = kReused;
  membuf->key_ = key;
  variables_offset_.insert(std::make_pair(key, membuf->offset_));
  if (membuf->size_ > size) {
    SplitMembuf(index, size);
  }
}

void MemoryManager::SplitMembuf(size_t index, size_t size) {
  if (index >= membuf_list_.size()) {
    MS_LOG(ERROR) << "Index out of vector range.";
  }
  auto membuf = membuf_list_[index];
  size_t bias = membuf->size_ - size;
  if (bias < 32) {
    return;
  }
  membuf->size_ = size;
  auto new_membuf = std::make_shared<Membuf>(kUnused, bias, membuf->offset_ + membuf->size_);
  (void)membuf_list_.insert(membuf_list_.begin() + index + 1, new_membuf);
}

void MemoryManager::MergeMembuf() {
  if (membuf_list_.empty()) return;
  size_t index = 0;
  std::vector<MembufPtr> temp;
  while (index < membuf_list_.size()) {
    MembufPtr membuf = membuf_list_[index];
    temp.emplace_back(membuf);
    while (++index < membuf_list_.size() && membuf_list_[index]->status_ == kUnused) {
      membuf->size_ += membuf_list_[index]->size_;
    }
  }
  membuf_list_ = temp;
}
}  // namespace mindspore::lite::micro
