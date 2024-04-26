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

#include <memory>
#include "kernel/pyboost/abstract_converter.h"
#include "kernel/pyboost/ring_buffer.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
constexpr size_t kAbstractCacheSize = 8192;
using AbstractCache = RingBuffer<AbstractBasePtr, kAbstractCacheSize>;
AbstractCache kAbstractCache;
}  // namespace

void AbstractConvertFunc::CacheAbstract(const AbstractBasePtr &abstract) { kAbstractCache.Push(abstract); }

AbstractBasePtr AbstractConvertFunc::ConvertAbstract(const ValuePtr &t) { return t->ToAbstract(); }

// Tensor is held by Abstract, may lead to memory leak.
AbstractBasePtr AbstractConvertFunc::ConvertAbstract(const tensor::BaseTensorPtr &t) {
  auto abs = t->GetAbstractCache();
  abs->set_value(kValueAny);
  t->set_abstract(abs);
  kAbstractCache.Push(abs);
  return abs;
}

AbstractBasePtr AbstractConvertFunc::ConvertAbstract(const ValueTuplePtr &t) {
  AbstractBasePtrList abs_list(t->value().size());
  for (size_t i = 0; i < t->value().size(); ++i) {
    auto &val = t->value()[i];
    AbstractBasePtr abs = nullptr;
    if (val->isa<tensor::BaseTensor>()) {
      auto tensor = val->cast<tensor::BaseTensorPtr>();
      abs = ConvertAbstract(tensor);
    } else {
      abs = val->ToAbstract();
    }
    abs_list[i] = abs;
  }
  return std::make_shared<abstract::AbstractTuple>(abs_list);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
