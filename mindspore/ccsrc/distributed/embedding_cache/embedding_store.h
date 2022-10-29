/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_DISTRIBUTED_EMBEDDING_CACHE_EMBEDDING_STORE_H_
#define MINDSPORE_CCSRC_DISTRIBUTED_EMBEDDING_CACHE_EMBEDDING_STORE_H_

#include <string>
#include "include/backend/visible.h"

namespace mindspore {
namespace distributed {
template <typename K, typename V>
class BACKEND_EXPORT EmbeddingStore {
 public:
  EmbeddingStore(std::string, size_t, size_t) {}
  ~EmbeddingStore() = default;

  bool Initialize();
  bool Finalize();

  bool Get(const void *input, size_t key_num, const void *keys, void *values) const;
  bool Get(size_t key_num, const void *keys, void *values) const;

  bool Put(void *input, size_t key_num, const void *keys, const void *values);

  bool Flush(void *input);
};

template <typename K, typename V>
bool EmbeddingStore<K, V>::Initialize() {
  return true;
}

template <typename K, typename V>
bool EmbeddingStore<K, V>::Finalize() {
  return true;
}

template <typename K, typename V>
bool EmbeddingStore<K, V>::Get(const void *input, size_t key_num, const void *keys, void *values) const {
  return true;
}

template <typename K, typename V>
bool EmbeddingStore<K, V>::Get(size_t key_num, const void *keys, void *values) const {
  return true;
}

template <typename K, typename V>
bool EmbeddingStore<K, V>::Put(void *input, size_t key_num, const void *keys, const void *values) {
  return true;
}

template <typename K, typename V>
bool EmbeddingStore<K, V>::Flush(void *input) {
  return true;
}
}  // namespace distributed
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_DISTRIBUTED_EMBEDDING_CACHE_EMBEDDING_STORE_H_
