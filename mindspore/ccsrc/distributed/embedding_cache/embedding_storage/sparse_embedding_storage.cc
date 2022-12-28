/**
 * Copyright 2022 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License"){}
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

#include "distributed/embedding_cache/embedding_storage/sparse_embedding_storage.h"

namespace mindspore {
namespace distributed {
namespace storage {
template <typename KeyType, typename ValueType, typename Allocator>
void SparseEmbeddingStorage<KeyType, ValueType, Allocator>::Initialize(const DeviceAddress *device_address) {}

template <typename KeyType, typename ValueType, typename Allocator>
void SparseEmbeddingStorage<KeyType, ValueType, Allocator>::Finalize() {}

template <typename KeyType, typename ValueType, typename Allocator>
bool SparseEmbeddingStorage<KeyType, ValueType, Allocator>::Get(const KeyType *keys, size_t key_num,
                                                                ValueType *values) {
  // 1. Calculate the cache hit/miss keys and update the location of cache hit elements (cache refresh).
  // 2. Copy the value from the cache to the returned value.
  // 3. Leave space in the cache for cache miss keys (if there is enough space in the cache, do nothing), and write the
  // evicted element to SSD.
  // 4. Read the cache miss element from the SSD.
  // 5. Insert the cache miss elements into the cache, and copy them to the returned values.
  return true;
}

template <typename KeyType, typename ValueType, typename Allocator>
bool SparseEmbeddingStorage<KeyType, ValueType, Allocator>::Put(const KeyType *keys, size_t key_num,
                                                                const ValueType *values) {
  // 1. Calculate the cache hit/miss keys and update the location of cache hit elements (cache refresh).
  // 2. Update the embedding values to the cache.
  // 3. Reserve space for cache miss keys in the cache (if there is enough space in the cache, then do nothing), write
  // the evicted element to SSD, and record the space in the cache, using the space in the cache first.
  // 4. Insert the cache miss element into the cache.
  return true;
}

template class SparseEmbeddingStorage<int32_t, float>;
template class SparseEmbeddingStorage<int32_t, double>;
template class SparseEmbeddingStorage<int64_t, float>;
template class SparseEmbeddingStorage<int64_t, double>;
}  // namespace storage
}  // namespace distributed
}  // namespace mindspore