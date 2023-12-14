/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "src/extendrt/cxx_api/llm_engine/cache_block_manager.h"
#include "src/common/utils.h"
#include <memory>
#include <algorithm>
#include <map>
#include <string>

namespace mindspore {
namespace llm {
void CacheManager::Init(size_t block_num) {
  std::shared_lock init_lock(lock_);
  free_list_.resize(block_num);
  for (size_t i = 0; i < block_num; i++) {
    free_list_.at(i) = i;
  }
  used_list_.clear();
}

std::vector<uint64_t> CacheManager::AllocBlocks(size_t block_num) {
  std::shared_lock alloc_lock(lock_);

  std::vector<uint64_t> alloc_list;
  if (free_list_.size() < block_num) {
    return alloc_list;
  }

  alloc_list.insert(alloc_list.end(), free_list_.begin(), free_list_.begin() + block_num);
  free_list_.erase(free_list_.begin(), free_list_.begin() + block_num);
  used_list_.insert(used_list_.end(), alloc_list.begin(), alloc_list.end());

  return alloc_list;
}

void CacheManager::Free(std::vector<uint64_t> block_ids) {
  std::shared_lock alloc_lock(lock_);
  for (size_t i = 0; i < block_ids.size(); i++) {
    uint64_t bid = block_ids.at(i);
    for (auto iter = used_list_.begin(); iter != used_list_.end(); iter++) {
      if (*iter == bid) {
        iter = used_list_.erase(iter);
        break;
      }
    }
  }
  free_list_.insert(free_list_.end(), block_ids.begin(), block_ids.end());
}
}  // namespace llm
}  // namespace mindspore
