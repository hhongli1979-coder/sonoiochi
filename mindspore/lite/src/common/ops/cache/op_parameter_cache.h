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

#ifndef MINDSPORE_LITE_SRC_COMMON_OPS_CACHE_OP_PARAMETER_CACHE_H_
#define MINDSPORE_LITE_SRC_COMMON_OPS_CACHE_OP_PARAMETER_CACHE_H_

#include <map>
#include <vector>
#include "nnacl/op_base.h"
#include "schema/inner/cache_generated.h"

namespace mindspore {
namespace lite {
namespace cache {
class OpParameterCache {
 public:
  OpParameterCache() = default;
  virtual ~OpParameterCache() = default;
  int Cache(const std::vector<OpParameter *> &op_parameters, mindspore::cache::CacheT *container);

 private:
  std::vector<size_t> CountEachOpParameter(const std::vector<OpParameter *> &op_parameters);
  void DoCache(const std::vector<OpParameter *> &op_parameters, mindspore::cache::CacheT *container,
               const std::vector<size_t> &sizes);
};
}  // namespace cache
}  // namespace lite
}  // namespace mindspore

#endif  // MINDSPORE_LITE_SRC_COMMON_OPS_CACHE_OP_PARAMETER_CACHE_H_
