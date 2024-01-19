/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_INTERNAL_TILING_CACHE_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_INTERNAL_TILING_CACHE_H_

#include <unordered_map>
#include <string>
#include <functional>
#include <vector>
#include "kernel/kernel.h"
#include "./internal_kernel.h"

namespace mindspore::kernel {
// Set the max cache size to avoid memory leak. one buf 8192/8/1024 = 1kb, total MAXSIZE kb.
constexpr size_t MAXSIZE = 10240;

struct TilingCacheElement {
  internal::DeviceRawBuf device_buf_;
  internal::RunInfo run_info_;

  TilingCacheElement() {
    this->device_buf_.size_ = 0;
    this->device_buf_.addr_ = nullptr;
  }

  TilingCacheElement(const TilingCacheElement &other) {
    this->device_buf_ = other.device_buf_;
    other.run_info_.CopyTo(this->run_info_);
  }

  const TilingCacheElement &operator=(const TilingCacheElement &other) {
    this->device_buf_ = other.device_buf_;
    other.run_info_.CopyTo(this->run_info_);
    return *this;
  }
};

// Store the device tiling buffer with cache key.
extern std::unordered_map<std::string, TilingCacheElement> cache_buf_;

constexpr int buf_size = 8192;
constexpr int buf_max_size = buf_size + 1024;
extern thread_local char buf[buf_size];
extern thread_local int offset;

void InitCache();

// Generate tiling cache key by input, kernel should provide the specific data which will change
// the tiling tactics.
template <typename... Args>
std::string GenCacheKey(const std::string &name, const Args &...args) {
  InitCache();
  GenCache(name, args...);
  std::string str(buf);
  return str;
}

// Generate tiling cache key by default inputs. All of the input shape, type, format and depend value
// will be the cache key. It's a normal way, which means some non-essential data will be part of the key.
// In this situation, it will cache miss if only the non-essential data changed. So this function is not
// recommended unless we don't know the data which influence the tiling result.
std::string GenCacheKey(const std::string &name, PrimitivePtr prim, const std::vector<KernelTensor *> &inputs);

// Get the device tiling buffer form cache if exist, else create a new one.
TilingCacheElement GetOrCreateDevBuf(const std::string &key,
                                     const std::function<int(internal::HostRawBuf, internal::RunInfo &)> &tiling_func,
                                     size_t tiling_size);

////////////////// detial functions ////////////////////////
// concat all the data which influence tiling result into an array[char].
inline void ConcatKey(const void *data, size_t size) {
  if (size == 0) {
    return;
  }
  if (offset + size >= buf_size) {
    offset = buf_max_size;
    return;
  }
  auto ret = memcpy_sp(buf + offset, buf_size - offset, data, size);
  if (ret != EOK) {
    MS_LOG(EXCEPTION) << "Memcpy Failed !";
  }
  offset += size;
}
// cache for string, eg. some attributes
void GenCache(const string &);
// cache for scalar, eg. depend value
void GenCache(const ScalarPtr &);
// cache for type, eg. input type
void GenCache(const TypePtr &);
// cache for vector<T>, eg. input shape
template <typename T>
void GenCache(const std::vector<T> &values) {
  ConcatKey(values.data(), values.size() * sizeof(T));
}
// cache for value, eg. const value from attribute
template <typename T>
void GenCache(const T &value) {
  ConcatKey(&value, sizeof(T));
}
// cache for KernelTensor, eg. raw depend value
void GenCache(mindspore::kernel::KernelTensor *);
// cache for Format, eg. NCHW..
void GenCache(const mindspore::Format &);
// cache for typeid, eg. enum kNumberFloat32
void GenCache(TypeId type_id);
// cache input recursively
template <typename T, typename... Args>
void GenCache(const T &arg, const Args &...args) {
  GenCache(arg);
  GenCache(args...);
}
}  // namespace mindspore::kernel

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_INTERNAL_TILING_CACHE_H_
