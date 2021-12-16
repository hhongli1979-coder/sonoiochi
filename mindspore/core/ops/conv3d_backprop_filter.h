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

#ifndef MINDSPORE_CORE_OPS_CONV3D_BACKPROP_FILTER_H_
#define MINDSPORE_CORE_OPS_CONV3D_BACKPROP_FILTER_H_
#include <vector>
#include <memory>

#include "ops/op_utils.h"
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"
namespace mindspore {
namespace ops {
constexpr auto kNameConv3DBackpropFilter = "Conv3DBackpropFilter";
class MS_CORE_API Conv3DBackpropFilter : public PrimitiveC {
 public:
  Conv3DBackpropFilter() : PrimitiveC(kNameConv3DBackpropFilter) { InitIOName({"x", "dout", "w_size"}, {"y"}); }
  ~Conv3DBackpropFilter() = default;
  MS_DECLARE_PARENT(Conv3DBackpropFilter, PrimitiveC);
};
AbstractBasePtr Conv3DBackpropFilterInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                          const std::vector<AbstractBasePtr> &input_args);
using kPrimConv3DBackpropFilter = std::shared_ptr<Conv3DBackpropFilter>;
}  // namespace ops
}  // namespace mindspore
#endif  // MINDSPORE_CORE_OPS_CONV3D_BACKPROP_FILTER_H_
