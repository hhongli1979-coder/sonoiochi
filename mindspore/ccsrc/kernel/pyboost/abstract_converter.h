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

#ifndef MINDSPORE_MINDSPORE_CCSRC_KERNEL_PYBOOST_ABSTRACT_CONVERTER_H_
#define MINDSPORE_MINDSPORE_CCSRC_KERNEL_PYBOOST_ABSTRACT_CONVERTER_H_
#include "include/backend/visible.h"
#include "ir/value.h"
#include "ir/base_tensor.h"
#include "abstract/abstract_value.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
// For get abstract from value and cache abstract
class BACKEND_EXPORT AbstractConvertFunc {
 public:
  static void CacheAbstract(const AbstractBasePtr &abstract);
  static AbstractBasePtr ConvertAbstract(const ValuePtr &t);
  // Tensor is held by Abstract, may lead to memory leak.
  static AbstractBasePtr ConvertAbstract(const tensor::BaseTensorPtr &t);
  static AbstractBasePtr ConvertAbstract(const ValueTuplePtr &t);

  template <typename T>
  static AbstractBasePtr ConvertAbstract(const std::optional<T> &t) {
    if (!t.has_value()) {
      return kNone->ToAbstract();
    }
    return ConvertAbstract(t.value());
  }
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_KERNEL_PYBOOST_ABSTRACT_CONVERTER_H_
