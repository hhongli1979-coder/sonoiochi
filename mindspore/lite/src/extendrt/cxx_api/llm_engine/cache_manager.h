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

#ifndef MINDSPORE_LITE_SRC_EXTENDRT_CACHE_MANAGER_MANAGER_H_
#define MINDSPORE_LITE_SRC_EXTENDRT_CACHE_MANAGER_MANAGER_H_

#include <functional>
#include <set>
#include <string>
#include <memory>
#include <utility>
#include "src/extendrt/cxx_api/llm_engine/ms_llm_config.h"
#include "extendrt/cxx_api/model/model_impl.h"

namespace mindspore {
namespace llm {
class CacheManager {
 public:
  CacheManager() {}
  ~CacheManager();

  CacheManager(const CacheManager &) = delete;
  CacheManager &operator=(const CacheManager &) = delete;

  static CacheManager &GetInstance() {
    static CacheManager instance;
    return instance;
  }

  void Init(size_t block_num);
  std::vector<uint64_t> AllocBlocks(size_t block_num);
  void Free(std::vector<uint64_t> block_ids);

  size_t GetBlockNum() { return block_num_; }
  size_t GetBlockSize() { return block_size_; }

 private:
  std::shared_mutex lock_;
  std::vector<uint64_t> free_list_;
  std::vector<uint64_t> used_list_;
  size_t block_num_;   // block_num_ * block_size_ = kv_cache
  size_t block_size_;  // block = block_size_ * tokens
};
}  // namespace llm
}  // namespace mindspore

#endif  // MINDSPORE_LITE_SRC_EXTENDRT_CACHE_MANAGER_MANAGER_H_
