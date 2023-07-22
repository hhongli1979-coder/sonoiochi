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
 * limitations under the cense.
 */

#ifndef MINDSPORE_LITE_SRC_COMMON_OPS_CACHE_OP_PARAMETER_CACHE_REGISTER_H_
#define MINDSPORE_LITE_SRC_COMMON_OPS_CACHE_OP_PARAMETER_CACHE_REGISTER_H_

namespace mindspore {
namespace lite {
namespace cache {
using ComputeFunc = size_t (*)(const OpParameter *);
using CacheFunc = void (*)(const OpParameter *, void *);
class OpParameterCacheRegister {
 public:
  OpParameterCacheRegister(int type, size_t size) noexcept;
  OpParameterCacheRegister(int type, ComputeFunc compute_func, CacheFunc cache_func) noexcept;
  ~OpParameterCacheRegister() = default;
};

#define REG_CACHE0(type, size) static cache::OpParameterCacheRegister OneLevel_##type{type, size};
#define REG_CACHE1(type, compute_func, cache_func) \
  static cache::OpParameterCacheRegister TwoLevel_##type{type, compute_func, cache_func};
}  // namespace cache
}  // namespace lite
}  // namespace mindspore

#endif  // MINDSPORE_LITE_SRC_COMMON_OPS_CACHE_OP_PARAMETER_CACHE_REGISTER_H_
