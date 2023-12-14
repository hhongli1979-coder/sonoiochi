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

#ifndef MINDSPORE_LITE_SRC_EXTENDRT_CACHE_ENGINE_MANAGER_H_
#define MINDSPORE_LITE_SRC_EXTENDRT_CACHE_ENGINE_MANAGER_H_

#include <functional>
#include <set>
#include <string>
#include <memory>
#include <utility>
#include "src/extendrt/cxx_api/llm_engine/ms_llm_config.h"
#include "extendrt/cxx_api/model/model_impl.h"

namespace mindspore {
namespace llm {
class CacheEngine {
 public:
  CacheEngine() {}
  ~CacheEngine();

  std::vector<uint64_t> Prefill(size_t tokens_num);
  std::vector<uint64_t> Decoder();
  std::vector<uint64_t> GetBlockTables() { return block_table_; }

 private:
  std::shared_mutex lock_;
  std::vector<uint64_t> block_table_;
  std::vector<uint64_t> slot_mapping_;
};
}  // namespace llm
}  // namespace mindspore

#endif  // MINDSPORE_LITE_SRC_EXTENDRT_CACHE_ENGINE_MANAGER_H_
