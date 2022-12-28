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

#include "distributed/embedding_cache/embedding_storage/dense_embedding_storage.h"

namespace mindspore {
namespace distributed {
namespace storage {
template <typename KeyType, typename ValueType, typename Allocator>
void DenseEmbeddingStorage<KeyType, ValueType, Allocator>::Initialize(const DeviceAddress *device_address) {
  MS_EXCEPTION_IF_NULL(device_address);
  EmbeddingStorage<KeyType, ValueType, Allocator>::Initialize(device_address);
  embedding_param_ptr_ = reinterpret_cast<ValueType *>(device_address->GetMutablePtr());
  MS_EXCEPTION_IF_NULL(embedding_param_ptr_);
  empty_slots_.resize(this->capacity_);
  std::iota(empty_slots_.rbegin(), empty_slots_.rend(), 0);
}

template <typename KeyType, typename ValueType, typename Allocator>
void DenseEmbeddingStorage<KeyType, ValueType, Allocator>::Finalize() {
  empty_slots_.clear();
  embedding_param_ptr_ = nullptr;
}

template <typename KeyType, typename ValueType, typename Allocator>
bool DenseEmbeddingStorage<KeyType, ValueType, Allocator>::Get(const KeyType *keys, size_t key_num, ValueType *values) {
  MS_EXCEPTION_IF_NULL(keys);
  MS_EXCEPTION_IF_NULL(values);
  MS_EXCEPTION_IF_NULL(embedding_param_ptr_);
  MS_EXCEPTION_IF_NULL(this->cache_);
  // 1. Count the keys of cache hit/miss, update the positions of cache hit elements in the cache (cache refresh), and
  // get the index of each key in the Tensor.
  size_t cache_miss_cnt = 0;
  int *cache_miss_offsets = this->template AllocateMemory<int>(sizeof(int) * key_num);
  MS_EXCEPTION_IF_NULL(cache_miss_offsets);
  int *indices = this->template AllocateMemory<int>(sizeof(int) * key_num);
  MS_EXCEPTION_IF_NULL(indices);
  for (size_t i = 0; i < key_num; i++) {
    if (!this->cache_->Exists(keys[i])) {
      indices[i] = -1;
      cache_miss_offsets[cache_miss_cnt++] = i;
      continue;
    }
    indices[i] = this->cache_->Get(keys[i]);
  }

  // 2. Copy the embeddings from cache to the returned values.
  for (size_t i = 0; i < key_num; i++) {
    if (indices[i] < 0) {
      continue;
    }
    auto ret =
      memcpy_s(values + this->embedding_dim_ * i, this->embedding_dim_ * sizeof(ValueType),
               embedding_param_ptr_ + this->embedding_dim_ * indices[i], this->embedding_dim_ * sizeof(ValueType));
    if (ret != EOK) {
      MS_LOG(ERROR) << "Memcpy for output value failed, output index[" << i << "], errno[" << ret << "]";
      return false;
    }
  }

  if (cache_miss_cnt == 0) {
    return true;
  }
  // 3. Reserve space for cache miss keys in the cache (if there is enough space in the cache, then do nothing), write
  // the evicted element to SSD, and record the space in the cache, using the space in the cache first.
  std::vector<CacheElement> evicted_elements;
  this->cache_->TryEvict(cache_miss_cnt, &evicted_elements);
  if (evicted_elements.size() > 0) {
    KeyType *evicted_keys = this->template AllocateMemory<KeyType>(evicted_elements.size() * sizeof(KeyType));
    int *evicted_indices = this->template AllocateMemory<int>(evicted_elements.size() * sizeof(int));
    MS_EXCEPTION_IF_NULL(evicted_keys);
    MS_EXCEPTION_IF_NULL(evicted_indices);

    size_t evicted_cnt = 0;
    (void)std::for_each(evicted_elements.begin(), evicted_elements.end(), [&, this](const CacheElement &element) {
      evicted_keys[evicted_cnt] = element.first;
      evicted_indices[evicted_cnt++] = element.second;
    });

    (void)empty_slots_.insert(empty_slots_.end(), evicted_indices, evicted_indices + evicted_elements.size());
    ValueType *evicted_values =
      this->template AllocateMemory<ValueType>(evicted_elements.size() * this->embedding_dim_ * sizeof(ValueType));
    MS_EXCEPTION_IF_NULL(evicted_values);
    for (size_t i = 0; i < evicted_elements.size(); i++) {
      auto ret = memcpy_s(evicted_values + this->embedding_dim_ * i, this->embedding_dim_ * sizeof(ValueType),
                          embedding_param_ptr_ + this->embedding_dim_ * evicted_indices[i],
                          this->embedding_dim_ * sizeof(ValueType));
      if (ret != EOK) {
        MS_LOG(ERROR) << "Memcpy for evicted value failed, errno[" << ret << "]";
        return false;
      }
    }
    // Note: write evicted element to SSD.
    this->FreeMemory(evicted_keys);
    this->FreeMemory(evicted_indices);
    this->FreeMemory(evicted_values);
  }

  // 4. Read the cache miss element from the SSD.
  KeyType *cache_miss_keys = this->template AllocateMemory<KeyType>(cache_miss_cnt * sizeof(KeyType));
  MS_EXCEPTION_IF_NULL(cache_miss_keys);
  for (size_t i = 0; i < cache_miss_cnt; i++) {
    cache_miss_keys[i] = keys[cache_miss_offsets[i]];
  }

  ValueType *cache_miss_values =
    this->template AllocateMemory<ValueType>(cache_miss_cnt * this->embedding_dim_ * sizeof(ValueType));
  MS_EXCEPTION_IF_NULL(cache_miss_values);
  // Note: Read the cache miss element from the SSD.

  // 5. Insert the cache miss elements into the cache, and copy them to the returned values.
  if (empty_slots_.size() < cache_miss_cnt) {
    MS_LOG(EXCEPTION) << "There is no enough empty slot in embedding storage.";
  }
  for (size_t i = 0; i < cache_miss_cnt; i++) {
    // Insert the cache miss elements(key-value pairs) into the cache.
    this->cache_->Put(cache_miss_keys[i], empty_slots_[empty_slots_.size() - i - 1]);
  }
  for (size_t i = 0; i < cache_miss_cnt; i++) {
    // Copy cache miss values to the cache.
    int insert_index = empty_slots_[empty_slots_.size() - i - 1];
    auto ret =
      memcpy_s(embedding_param_ptr_ + this->embedding_dim_ * insert_index, this->embedding_dim_ * sizeof(ValueType),
               cache_miss_values + this->embedding_dim_ * i, this->embedding_dim_ * sizeof(ValueType));
    if (ret != EOK) {
      MS_LOG(ERROR) << "Memcpy for inserting cache miss value failed, errno[" << ret << "]";
      return false;
    }
    // Copy cache miss values to the returned values.
    ret = memcpy_s(values + this->embedding_dim_ * cache_miss_offsets[i], this->embedding_dim_ * sizeof(ValueType),
                   cache_miss_values + this->embedding_dim_ * i, this->embedding_dim_ * sizeof(ValueType));
    if (ret != EOK) {
      MS_LOG(ERROR) << "Memcpy for cache miss value failed, errno[" << ret << "]";
      return false;
    }
  }

  size_t remain_empty_slot_num = empty_slots_.size() - cache_miss_cnt;
  (void)empty_slots_.erase(empty_slots_.begin() + remain_empty_slot_num, empty_slots_.end());
  this->FreeMemory(cache_miss_keys);
  this->FreeMemory(cache_miss_values);
  this->FreeMemory(indices);
  this->FreeMemory(cache_miss_offsets);
  return true;
}

template <typename KeyType, typename ValueType, typename Allocator>
bool DenseEmbeddingStorage<KeyType, ValueType, Allocator>::Put(const KeyType *keys, size_t key_num,
                                                               const ValueType *values) {
  MS_EXCEPTION_IF_NULL(keys);
  MS_EXCEPTION_IF_NULL(values);
  MS_EXCEPTION_IF_NULL(embedding_param_ptr_);
  MS_EXCEPTION_IF_NULL(this->cache_);
  // 1. Count the keys of cache hit/miss, update the positions of cache hit elements in the cache (cache refresh), and
  // get the index of each key in the Tensor.
  size_t cache_miss_cnt = 0;
  int *cache_miss_offsets = this->template AllocateMemory<int>(sizeof(int) * key_num);
  MS_EXCEPTION_IF_NULL(cache_miss_offsets);
  int *indices = this->template AllocateMemory<int>(sizeof(int) * key_num);
  MS_EXCEPTION_IF_NULL(indices);
  for (size_t i = 0; i < key_num; i++) {
    if (!this->cache_->Exists(keys[i])) {
      indices[i] = -1;
      cache_miss_offsets[cache_miss_cnt++] = i;
      continue;
    }
    indices[i] = this->cache_->Get(keys[i]);
  }

  // 2. Update the embedding value to the cache.
  for (size_t i = 0; i < key_num; i++) {
    if (indices[i] < 0) {
      continue;
    }
    auto ret =
      memcpy_s(embedding_param_ptr_ + this->embedding_dim_ * indices[i], this->embedding_dim_ * sizeof(ValueType),
               values + this->embedding_dim_ * i, this->embedding_dim_ * sizeof(ValueType));
    if (ret != EOK) {
      MS_LOG(ERROR) << "Memcpy for inserting embedding value failed, output index[" << i << "], errno[" << ret << "]";
      return false;
    }
  }

  if (cache_miss_cnt == 0) {
    return true;
  }
  // 3. Reserve space for cache miss keys in the cache (if there is enough space in the cache, then do nothing), write
  // the evicted element to SSD, and record the space in the cache, using the space in the cache first.
  std::vector<CacheElement> evicted_elements;
  this->cache_->TryEvict(cache_miss_cnt, &evicted_elements);
  if (evicted_elements.size() > 0) {
    KeyType *evicted_keys = this->template AllocateMemory<KeyType>(evicted_elements.size() * sizeof(KeyType));
    int *evicted_indices = this->template AllocateMemory<int>(evicted_elements.size() * sizeof(int));
    MS_EXCEPTION_IF_NULL(evicted_keys);
    MS_EXCEPTION_IF_NULL(evicted_indices);

    size_t evicted_cnt = 0;
    (void)std::for_each(evicted_elements.begin(), evicted_elements.end(), [&, this](const CacheElement &element) {
      evicted_keys[evicted_cnt] = element.first;
      evicted_indices[evicted_cnt++] = element.second;
    });

    (void)empty_slots_.insert(empty_slots_.end(), evicted_indices, evicted_indices + evicted_elements.size());
    ValueType *evicted_values =
      this->template AllocateMemory<ValueType>(evicted_elements.size() * this->embedding_dim_ * sizeof(ValueType));
    MS_EXCEPTION_IF_NULL(evicted_values);
    for (size_t i = 0; i < evicted_elements.size(); i++) {
      auto ret = memcpy_s(evicted_values + this->embedding_dim_ * i, this->embedding_dim_ * sizeof(ValueType),
                          embedding_param_ptr_ + this->embedding_dim_ * evicted_indices[i],
                          this->embedding_dim_ * sizeof(ValueType));
      if (ret != EOK) {
        MS_LOG(ERROR) << "Memcpy for evicted value failed, errno[" << ret << "]";
        return false;
      }
    }
    // Note: write evicted element to SSD.
    this->FreeMemory(evicted_keys);
    this->FreeMemory(evicted_indices);
    this->FreeMemory(evicted_values);
  }

  // 4. Insert the cache miss element into the cache.
  if (empty_slots_.size() < cache_miss_cnt) {
    MS_LOG(EXCEPTION) << "There is no enough empty slot in embedding storage.";
  }

  for (size_t i = 0; i < cache_miss_cnt; i++) {
    // Insert the cache miss elements(key-value pairs) into the cache.
    this->cache_->Put(keys[cache_miss_offsets[i]], empty_slots_[empty_slots_.size() - i - 1]);
  }

  for (size_t i = 0; i < cache_miss_cnt; i++) {
    // Copy cache miss values to the cache.
    int insert_index = empty_slots_[empty_slots_.size() - i - 1];
    auto ret =
      memcpy_s(embedding_param_ptr_ + this->embedding_dim_ * insert_index, this->embedding_dim_ * sizeof(ValueType),
               values + this->embedding_dim_ * cache_miss_offsets[i], this->embedding_dim_ * sizeof(ValueType));
    if (ret != EOK) {
      MS_LOG(ERROR) << "Memcpy for inserting cache miss value failed, errno[" << ret << "]";
      return false;
    }
  }

  size_t remain_empty_slot_num = empty_slots_.size() - cache_miss_cnt;
  (void)empty_slots_.erase(empty_slots_.begin() + remain_empty_slot_num, empty_slots_.end());
  this->FreeMemory(indices);
  this->FreeMemory(cache_miss_offsets);
  return true;
}

template class DenseEmbeddingStorage<int32_t, float>;
template class DenseEmbeddingStorage<int32_t, double>;
template class DenseEmbeddingStorage<int64_t, float>;
template class DenseEmbeddingStorage<int64_t, double>;
}  // namespace storage
}  // namespace distributed
}  // namespace mindspore