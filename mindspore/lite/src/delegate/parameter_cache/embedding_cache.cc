/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include <cmath>
#include <cstring>
#include "src/delegate/parameter_cache/embedding_cache.h"
#include "src/delegate/parameter_cache/gpu/gpu_ps_cache.h"
#include "src/common/log_adapter.h"
#include <cuda_runtime.h>
#include "include/errorcode.h"

namespace mindspore {
namespace cache {

void LookUpTableTask(size_t indices_lens, size_t first_dim_size, const char *input_addr, const int *indices_addr,
                     char *output_addr, size_t embedding_len) {
  for (size_t i = 0; i < indices_lens; ++i) {
    int index = indices_addr[i];
    if (index >= 0 && index < static_cast<int>(first_dim_size)) {
      size_t pos = index * embedding_len;
      memcpy(output_addr, (char *)input_addr + pos, embedding_len);
    } else {
      memset(output_addr, 0, embedding_len);
    }
    output_addr += embedding_len;
  }
}

Status EmbeddingCache::Init() {
  cache_ = std::make_shared<LFUCacheAlgorithm>(device_cache_size_, mix_host_index_, max_host_index_);
  if (cache_ == nullptr) {
    MS_LOG(ERROR) << "malloc LFUCacheAlgorithm failed";
    return kLiteMemoryFailed;
  }
  device_cache_ = std::make_shared<gpu::GPUCacheMem>();

  //       ps::PsCacheFactory::Get().ps_cache("GPU");
  if (device_cache_ == nullptr) {
    MS_LOG(ERROR) << "get cache failed";
    return kLiteMemoryFailed;
  }

  //  device_addr_ = device_cache_->MallocMemory(sizeof_data_type_ * device_cache_size_);
  //  if (device_addr_ == nullptr) {
  //    MS_LOG(ERROR) << "malloc device data failed, malloc size " << sizeof_data_type_ * device_cache_size_;
  //    return kLiteMemoryFailed;
  //  }

  //
  MS_LOG(INFO) << "rank_group_size_ num:" << rank_group_size_ << ", rank id:" << rank_id_
               << ", index begin:" << mix_host_index_ << ", index end:" << max_host_index_;

  auto hash_swap_value_size = embedding_size_ * batch_elements_ * sizeof_data_type_;
  hash_swap_value_device_addr_ = device_cache_->MallocMemory(hash_swap_value_size);
  if (hash_swap_value_device_addr_ == nullptr) {
    MS_LOG(ERROR) << "malloc hash_swap_value_device failed, malloc size " << hash_swap_value_size;
    return kLiteMemoryFailed;
  }
  hash_swap_value_addr_ = malloc(hash_swap_value_size);
  if (hash_swap_value_addr_ == nullptr) {
    MS_LOG(ERROR) << "malloc hash_swap_value failed, malloc size " << hash_swap_value_size;
    return kLiteMemoryFailed;
  }

  // data type of index
  hash_swap_index_addr_ = static_cast<int *>(device_cache_->MallocMemory(batch_elements_ * sizeof(int)));
  if (hash_swap_index_addr_ == nullptr) {
    MS_LOG(ERROR) << "malloc hash_swap_index failed, malloc size " << batch_elements_ * sizeof(int);
    return kLiteMemoryFailed;
  }

  return kSuccess;
}

Status EmbeddingCache::SetHostCacheAddr(void *addr, size_t size) {
  if (sizeof_data_type_ * host_cache_size_ * embedding_size_ != size) {
    return kLiteParamInvalid;
  }
  host_addr_ = addr;

  // copy part of host mem to device
  auto ret =
    device_cache_->CopyHostMemToDevice(device_addr_, addr, sizeof_data_type_ * device_cache_size_ * embedding_size_);
  if (!ret) {
    MS_LOG(ERROR) << "CopyHostMemToDevice failed, copy size "
                  << sizeof_data_type_ * device_cache_size_ * embedding_size_;
    return kLiteMemoryFailed;
  }

  // init cache, todo: load train cache value
  auto index_num = device_cache_size_;
  for (size_t i = 0; i < index_num; i++) {
    cache_->Put(mix_host_index_ + i, i);
  }

  return kSuccess;
}

Status EmbeddingCache::SetDeviceCacheAddr(void *device_mem_addr, size_t size) {
  if (sizeof_data_type_ * device_cache_size_ * embedding_size_ != size) {
    return kLiteParamInvalid;
  }

  device_addr_ = device_mem_addr;

  // todo for debug
  SetHostCacheAddr(host_addr_, sizeof_data_type_ * host_cache_size_ * embedding_size_);

  return kSuccess;
}

Status EmbeddingCache::CheckCacheHit(const int *batch_ids, const size_t batch_ids_len, int *cache_index) {
  std::vector<int> need_swap_indies;
  std::vector<int> need_swap_indies_cache_index;
  auto ret =
    cache_->CheckCacheHit(batch_ids, batch_ids_len, cache_index, need_swap_indies, need_swap_indies_cache_index);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "CheckCacheHit failed";
    return ret;
  }
  auto swap_indices_size = need_swap_indies.size();
  if (swap_indices_size > 0) {
    // 将index对应的值拷贝到一块连续内存里
    LookUpTableTask(swap_indices_size, host_cache_size_, static_cast<char *>(host_addr_), need_swap_indies.data(),
                    static_cast<char *>(hash_swap_value_addr_), embedding_size_ * sizeof_data_type_);

    // copy data
    auto device_cache_ret = device_cache_->CopyHostMemToDevice(hash_swap_value_device_addr_, hash_swap_value_addr_,
                                                               swap_indices_size * embedding_size_ * sizeof_data_type_);
    if (!device_cache_ret) {
      MS_LOG(ERROR) << "CopyHostMemToDevice failed";
      return kLiteMemoryFailed;
    }

    device_cache_ret = device_cache_->CopyHostMemToDevice(hash_swap_index_addr_, need_swap_indies_cache_index.data(),
                                                          swap_indices_size * sizeof(int));
    if (!device_cache_ret) {
      MS_LOG(ERROR) << "CopyHostMemToDevice failed";
      return kLiteMemoryFailed;
    }

    device_cache_ret = device_cache_->HashSwapIn(device_addr_, hash_swap_value_device_addr_, hash_swap_index_addr_,
                                                 device_cache_size_, embedding_size_, swap_indices_size);
    if (!device_cache_ret) {
      MS_LOG(ERROR) << "HashSwapIn failed";
      return kLiteMemoryFailed;
    }

  }

  return kSuccess;
}

}  // namespace cache
}  // namespace mindspore
