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
#include <plugin/device/ascend/kernel/internal/tiling_cache.h>

#include <set>

#include "acl/acl_rt.h"
#include "ops/op_utils.h"

namespace mindspore::kernel {
std::unordered_map<std::string, TilingCacheElement> cache_buf_;
thread_local char buf[buf_size];
thread_local int offset = 0;

void InitCache() {
  offset = 0;
  auto ret = memset_s(buf, sizeof(buf), 0, sizeof(buf));
  if (ret != EOK) {
    MS_LOG(EXCEPTION) << "Init cache failed!";
  }
}

// std::string GenCacheKey(const std::string &name, const Args &... args) {
//   InitCache();
//   GenCache(name, args...);
//   std::string str(buf);
//   return str;
// }

std::string GenCacheKey(const std::string &name, PrimitivePtr prim, const std::vector<KernelTensor *> &inputs) {
  InitCache();
  ConcatKey(name.c_str(), static_cast<int64_t>(name.size()));
  std::set<int64_t> value_depend_list = ops::GetInputDependValueList(prim);
  for (size_t i = 0; i < inputs.size(); i++) {
    GenCache(inputs[i]);
    if (value_depend_list.find(i) != value_depend_list.end()) {
      // all the depend value has host value.
      ConcatKey(inputs[i]->GetHostData()->addr, inputs[i]->GetHostData()->size);
    }
  }
  std::string str(buf);
  return str;
}

void AppendToCache(const std::string &key, TilingCacheElement &tiling_cache_elem) {
  if (cache_buf_.size() >= MAXSIZE) {
    // TODO(sl): Need free the dev mem after launch when the cache is full.
    MS_LOG(WARNING) << "Cache buffer is full, stop cache tiling buf.";
    return;
  }
  cache_buf_[key] = tiling_cache_elem;
  // tiling_cache_elem.CopyTo(cache_buf_[key]);
}

TilingCacheElement &GetOrCreateDevBuf(const std::string &key,
                                     const std::function<int(internal::HostRawBuf, internal::RunInfo &)> &tiling_func,
                                     size_t tiling_size) {
  // check in cache_buf_
  if (cache_buf_.find(key) != cache_buf_.end()) {
    MS_LOG(DEBUG) << "Find cache, cache key: " << key;
    return cache_buf_[key];
  }

  TilingCacheElement tiling_cache_elem;

  internal::HostRawBuf host_tiling_buf;
  host_tiling_buf.addr_ = malloc(tiling_size);
  host_tiling_buf.size_ = tiling_size;

  auto ret = tiling_func(host_tiling_buf, tiling_cache_elem.run_info_);
  if (ret != 0) {
    MS_LOG(EXCEPTION) << "Tiling failed!";
  }

  // allocate device tiling buf
  tiling_cache_elem.device_buf_.size_ = tiling_size;
  ret = aclrtMalloc(&tiling_cache_elem.device_buf_.addr_, tiling_size, ACL_MEM_MALLOC_HUGE_FIRST);
  if (ret != 0) {
    MS_LOG(EXCEPTION) << "Alloc device tiling buf failed!";
  }
  ret = aclrtMemcpy(tiling_cache_elem.device_buf_.addr_, tiling_cache_elem.device_buf_.size_, host_tiling_buf.addr_,
                    host_tiling_buf.size_, ACL_MEMCPY_HOST_TO_DEVICE);
  free(host_tiling_buf.addr_);
  // TODO(sl): how to free HostRawBuf
  if (ret != 0) {
    MS_LOG(EXCEPTION) << "ACL_MEMCPY_HOST_TO_DEVICE failed!";
  }
  AppendToCache(key, tiling_cache_elem);

  return tiling_cache_elem;
}

void GenCache(const string &s) { ConcatKey(s.c_str(), static_cast<int64_t>(s.size())); }

void GenCache(const ScalarPtr &scalar) {
  MS_EXCEPTION_IF_NULL(scalar);
  if (scalar->isa<BoolImm>()) {
    auto value = GetValue<bool>(scalar);
    ConcatKey(&value, sizeof(bool));
  } else if (scalar->isa<Int64Imm>()) {
    auto value = GetValue<int64_t>(scalar);
    ConcatKey(&value, sizeof(int64_t));
  } else if (scalar->isa<FP32Imm>()) {
    auto value = GetValue<float>(scalar);
    ConcatKey(&value, sizeof(float));
  } else if (scalar->isa<Int32Imm>()) {
    auto value = GetValue<int32_t>(scalar);
    ConcatKey(&value, sizeof(int32_t));
  } else {
    MS_LOG(EXCEPTION) << "Currently not support value: " << scalar->ToString();
  }
}

void GenCache(const TypePtr &type) {
  const auto type_id = type->type_id();
  ConcatKey(&type_id, sizeof(int));
}

void GenCache(TypeId type_id) { ConcatKey(&type_id, sizeof(int)); }

void GenCache(const mindspore::Format &format) { ConcatKey(&format, sizeof(int)); }

void GenCache(mindspore::kernel::KernelTensor *input) {
  if (input == nullptr) {
    return;
  }
  // shape
  auto shape = input->GetShapeVector();
  const auto dim = shape.size();
  if (!shape.empty()) {
    ConcatKey(shape.data(), static_cast<int64_t>(dim * sizeof(int64_t)));
  }
  // type
  auto type = input->dtype_id();
  ConcatKey(&type, sizeof(int));
  // format
  auto format = input->format();
  ConcatKey(&format, sizeof(int));
}

}  // namespace mindspore::kernel
