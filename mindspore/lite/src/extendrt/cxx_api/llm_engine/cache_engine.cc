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

#include "src/extendrt/cxx_api/llm_engine/cache_engine.h"
#include "src/extendrt/cxx_api/llm_engine/cache_manager.h"

namespace mindspore {
namespace llm {
void CacheEngine::Prefill(size_t tokens_num) {
    auto cache_manager = CacheManager::GetInstance();

  auto alloc_list = CacheManager::GetInstance().AllocBlocks(tokens_num);
  block_table_.insert(block_table_.end(), alloc_list.begin(), alloc_list.end());
  slot_mapping_
}

void CacheEngine::Decoder();
}  // namespace llm
}  // namespace mindspore
