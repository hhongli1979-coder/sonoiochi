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
#ifndef MINDSPORE_CORE_OPS_CompareAndBitpack_H
#define MINDSPORE_CORE_OPS_CompareAndBitpack_H

#include <vector>
#include <memory>

#include "abstract/abstract_value.h"
#include "ops/primitive_c.h"

namespace mindspore {
namespace ops {
constexpr auto kNameCompareAndBitpack = "CompareAndBitpack";

class MS_CORE_API CompareAndBitpack : public PrimitiveC {
 public:
  CompareAndBitpack() : PrimitiveC(kNameCompareAndBitpack) { InitIOName({"x", "threshold"}, {"y"}); }
  ~CompareAndBitpack() = default;
  MS_DECLARE_PARENT(CompareAndBitpack, PrimitiveC);
};

AbstractBasePtr CompareAndBitpackInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                               const std::vector<AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore
#endif  // MINDSPORE_CORE_OPS_CompareAndBitpack_H