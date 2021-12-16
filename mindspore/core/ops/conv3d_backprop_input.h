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

#ifndef MINDSPORE_CORE_OPS_CONV3D_BACKPROP_INPUT
#define MINDSPORE_CORE_OPS_CONV3D_BACKPROP_INPUT
#include <map>
#include <vector>
#include <string>
#include <memory>
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameConv3DBackpropInput = "Conv3DBackpropInput";
class MS_CORE_API Conv3DBackpropInput : public PrimitiveC {
 public:
  Conv3DBackpropInput() : PrimitiveC(kNameConv3DBackpropInput) {
    InitIOName({"w", "dout", "x_size"}, {"y"});
  }
  ~Conv3DBackpropInput() = default;
  MS_DECLARE_PARENT(Conv3DBackpropInput, PrimitiveC);
};
AbstractBasePtr Conv3DBackpropInputInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                 const std::vector<AbstractBasePtr> &input_args);

using kPrimConv3DBackpropInputPtr = std::shared_ptr<Conv3DBackpropInput>;
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_CONV3D_BACKPROP_INPUT_H_
