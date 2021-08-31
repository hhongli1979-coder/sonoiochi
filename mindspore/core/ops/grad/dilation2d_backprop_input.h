/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_OPS_DILATION2D_BACKPROP_INPUT_H_
#define MINDSPORE_CORE_OPS_DILATION2D_BACKPROP_INPUT_H_

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "abstract/abstract_value.h"
#include "ops/op_utils.h"
#include "ops/primitive_c.h"

namespace mindspore {
namespace ops {
constexpr auto kNameDilation2DBackpropInput = "Dilation2DBackpropInput";
class MS_CORE_API Dilation2DBackpropInput : public PrimitiveC {
 public:
  Dilation2DBackpropInput() : PrimitiveC(kNameDilation2DBackpropInput) {
    InitIOName({"x", "filter", "out_backprop"}, {"y"});
  }
  ~Dilation2DBackpropInput() = default;
  MS_DECLARE_PARENT(Dilation2DBackpropInput, PrimitiveC);
};

AbstractBasePtr Dilation2DBackpropInputInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                             const std::vector<AbstractBasePtr> &input_args);
using PrimDilation2DBackpropInputPtr = std::shared_ptr<Dilation2DBackpropInput>;
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_DILATION2D_BACKPROP_INPUT_H_
